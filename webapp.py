"""
Helper layer between the Flask website and the algorithm engine (courier_planner.py).
Contains: plan runner, SVG route-map renderer, benchmark runner, chart renderer.
"""
from __future__ import annotations

import base64
import io
import math
import random
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from courier_planner import (  # noqa: E402
    Parcel, RoadGraph, merge_sort, quick_sort, prioritize_parcels, knapsack_01,
    dijkstra_shortest_path, reconstruct_road_path, compute_all_pairs_shortest_paths,
    nearest_neighbor_tsp, two_opt_refinement, held_karp_exact_tsp, mst_2approx_tsp,
    plan_courier_operations,
)

COLORS = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2"]


# --------------------------------------------------------------------------- #
# Random dataset
# --------------------------------------------------------------------------- #
def random_dataset(points: int, parcels: int, seed: int):
    rng = random.Random(seed)
    graph = RoadGraph.generate_random(points, rng, k_neighbors=min(4, points - 1))
    plist = [
        Parcel(pid=i + 1, dest=rng.randint(1, points - 1), weight=rng.randint(2, 22),
               priority=rng.randint(1, 10), deadline=rng.randint(1, 12), customer=f"Client_{i + 1}")
        for i in range(parcels)
    ]
    return plist, graph


# --------------------------------------------------------------------------- #
# SVG map
# --------------------------------------------------------------------------- #
def render_map_svg(graph: RoadGraph, trips=None, size: int = 560) -> str:
    pad = 30
    sc = (size - 2 * pad) / 100.0

    def X(v): return pad + v * sc
    def Y(v): return size - (pad + v * sc)

    out = [f'<svg viewBox="0 0 {size} {size}" xmlns="http://www.w3.org/2000/svg" class="map">',
           '<defs>' + "".join(
               f'<marker id="ar{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
               f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
               for i, c in enumerate(COLORS)) + '</defs>']
    for u, nb in graph.adj.items():
        for v, w in nb.items():
            if u < v:
                a, b = graph.points[u], graph.points[v]
                out.append(f'<line x1="{X(a.x):.1f}" y1="{Y(a.y):.1f}" x2="{X(b.x):.1f}" y2="{Y(b.y):.1f}" '
                           f'class="road"><title>{u}–{v}: {w} km</title></line>')
    for i, t in enumerate(trips or []):
        col = COLORS[i % len(COLORS)]
        path = t.full_road_path
        for a_id, b_id in zip(path, path[1:]):
            a, b = graph.points[a_id], graph.points[b_id]
            out.append(f'<line x1="{X(a.x):.1f}" y1="{Y(a.y):.1f}" x2="{X(b.x):.1f}" y2="{Y(b.y):.1f}" '
                       f'stroke="{col}" stroke-width="3" stroke-opacity=".85" marker-end="url(#ar{i % len(COLORS)})"/>')
    stops = {s for t in (trips or []) for s in t.stop_sequence}
    for pid, p in graph.points.items():
        if pid == 0:
            out.append(f'<rect x="{X(p.x) - 9:.1f}" y="{Y(p.y) - 9:.1f}" width="18" height="18" rx="3" class="depot"/>'
                       f'<text x="{X(p.x):.1f}" y="{Y(p.y) + 4:.1f}" class="lbl depot-lbl">D</text>')
        else:
            cls = "node stop" if pid in stops else "node"
            out.append(f'<circle cx="{X(p.x):.1f}" cy="{Y(p.y):.1f}" r="10" class="{cls}"><title>{p.name} ({p.address})</title></circle>'
                       f'<text x="{X(p.x):.1f}" y="{Y(p.y) + 4:.1f}" class="lbl">{pid}</text>')
    out.append("</svg>")
    return "".join(out)


# --------------------------------------------------------------------------- #
# Full pipeline with all evidence for phases 2 and 3
# --------------------------------------------------------------------------- #
def run_pipeline(parcels: List[Parcel], graph: RoadGraph, vehicles: int, capacity: int,
                 strategy: str, use_2opt: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sorted_parcels = prioritize_parcels(parcels, strategy)
    t_sort = time.perf_counter() - t0

    t0 = time.perf_counter()
    knap = knapsack_01(sorted_parcels, capacity)
    t_dp = time.perf_counter() - t0

    t0 = time.perf_counter()
    plan = plan_courier_operations(parcels, graph, num_vehicles=vehicles, vehicle_capacity=capacity,
                                   sort_strategy=strategy, use_2opt=use_2opt, verbose=False)
    t_plan = time.perf_counter() - t0

    # Phase 3 evidence: Dijkstra from depot + leg-by-leg detail per trip
    dist0, prev0 = dijkstra_shortest_path(graph.adj, 0)
    depot_table = [{"node": n, "name": graph.points[n].name, "dist": round(dist0[n], 2),
                    "path": reconstruct_road_path(prev0, 0, n)} for n in sorted(graph.points)]

    all_dist, all_prev = compute_all_pairs_shortest_paths(graph.adj)
    trip_details = []
    for t in plan.trips:
        legs, nn_only = [], None
        for a, b in zip(t.stop_sequence, t.stop_sequence[1:]):
            legs.append({"from": a, "to": b, "dist": round(all_dist[a][b], 2),
                         "path": reconstruct_road_path(all_prev[a], a, b)})
        nodes = sorted(set(t.stop_sequence))
        matrix = [[round(all_dist[u][v], 1) for v in nodes] for u in nodes]
        # NN-only length for comparison with the refined tour
        idx = {n: i for i, n in enumerate(nodes)}
        cm = [[all_dist[u][v] for v in nodes] for u in nodes]
        nn_dist, _ = nearest_neighbor_tsp(cm, start_idx=0)
        trip_details.append({"trip": t, "legs": legs, "nodes": nodes, "matrix": matrix,
                             "nn_dist": round(nn_dist, 2)})

    step = max(1, capacity // 24)
    dp_cols = list(range(0, capacity + 1, step))
    if dp_cols[-1] != capacity:
        dp_cols.append(capacity)
    picked, cw = set(), capacity
    for i in range(len(sorted_parcels), 0, -1):
        if knap.dp_table[i][cw] != knap.dp_table[i - 1][cw]:
            picked.add(i)
            cw -= sorted_parcels[i - 1].weight

    return {
        "dp_cols": dp_cols, "dp_picked": picked,
        "sorted": sorted_parcels, "knap": knap, "plan": plan, "depot_table": depot_table,
        "trip_details": trip_details, "map_svg": render_map_svg(graph, plan.trips),
        "timings": {"sort_ms": t_sort * 1000, "dp_ms": t_dp * 1000, "plan_ms": t_plan * 1000},
        "knap_items": sorted_parcels,
    }


# --------------------------------------------------------------------------- #
# Benchmarks (Phase 4)
# --------------------------------------------------------------------------- #
def _time(fn, trials=3) -> float:
    best = float("inf")
    for _ in range(trials):
        s = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - s)
    return best * 1000.0


def _euclid_matrix(n: int, rng: random.Random):
    pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]
    return [[math.hypot(a[0] - b[0], a[1] - b[1]) for b in pts] for a in pts]


def run_benchmarks(seed: int = 7) -> Dict[str, Any]:
    rng = random.Random(seed)
    res: Dict[str, Any] = {}

    sizes = [100, 500, 1000, 2000, 4000]
    s = {"sizes": sizes, "merge": [], "quick": [], "builtin": []}
    for n in sizes:
        data = [Parcel(i, 1, rng.randint(1, 20), rng.randint(1, 10), rng.randint(1, 12)) for i in range(n)]
        key = lambda p: (p.deadline, -p.priority, p.weight)
        s["merge"].append(_time(lambda: merge_sort(data, key)))
        s["quick"].append(_time(lambda: quick_sort(data, key)))
        s["builtin"].append(_time(lambda: sorted(data, key=key)))
    res["sorting"] = s

    ns = [10, 25, 50, 100, 200, 400]
    k = {"n": ns, "ms": []}
    for n in ns:
        items = [Parcel(i, 1, rng.randint(2, 20), rng.randint(1, 10)) for i in range(n)]
        k["ms"].append(_time(lambda: knapsack_01(items, 100)))
    caps = [25, 50, 100, 200, 400]
    items = [Parcel(i, 1, rng.randint(2, 20), rng.randint(1, 10)) for i in range(100)]
    k["caps"] = caps
    k["cap_ms"] = [_time(lambda c=c: knapsack_01(items, c)) for c in caps]
    res["knapsack"] = k

    nodes = [20, 50, 100, 200, 400]
    d = {"nodes": nodes, "sssp": [], "apsp": []}
    for n in nodes:
        g = RoadGraph.generate_random(n, random.Random(n), k_neighbors=4)
        d["sssp"].append(_time(lambda: dijkstra_shortest_path(g.adj, 0)))
        d["apsp"].append(_time(lambda: compute_all_pairs_shortest_paths(g.adj), trials=1) if n <= 200 else None)
    res["dijkstra"] = d

    stops = [5, 7, 9, 11]
    t = {"stops": stops, "nn_ms": [], "opt2_ms": [], "hk_ms": [], "nn_ratio": [], "opt2_ratio": [], "mst_ratio": []}
    for n in stops:
        cm = _euclid_matrix(n + 1, random.Random(n * 31))
        nn_d, nn_t = nearest_neighbor_tsp(cm, 0)
        o_d, _ = two_opt_refinement(nn_t, cm)
        hk_d, _ = held_karp_exact_tsp(cm)
        m_d, _ = mst_2approx_tsp(cm)
        t["nn_ms"].append(_time(lambda: nearest_neighbor_tsp(cm, 0)))
        t["opt2_ms"].append(_time(lambda: two_opt_refinement(nn_t, cm)))
        t["hk_ms"].append(_time(lambda: held_karp_exact_tsp(cm), trials=1))
        t["nn_ratio"].append(round(nn_d / hk_d, 3))
        t["opt2_ratio"].append(round(o_d / hk_d, 3))
        t["mst_ratio"].append(round(m_d / hk_d, 3))
    big = [15, 30, 60, 100]
    t["big"] = big
    t["big_nn_ms"], t["big_2opt_ms"] = [], []
    for n in big:
        cm = _euclid_matrix(n + 1, random.Random(n))
        nn_d, nn_t = nearest_neighbor_tsp(cm, 0)
        t["big_nn_ms"].append(_time(lambda: nearest_neighbor_tsp(cm, 0)))
        t["big_2opt_ms"].append(_time(lambda: two_opt_refinement(nn_t, cm), trials=1))
    res["tsp"] = t

    # end-to-end on the 3 shipped datasets
    from courier_planner import load_dataset_json
    e2e = []
    for name, veh in (("small", 2), ("medium", 3), ("large", 5)):
        parcels, graph = load_dataset_json(f"data/{name}_sample.json")
        ms = _time(lambda: plan_courier_operations(parcels, graph, num_vehicles=veh, vehicle_capacity=50, verbose=False), trials=2)
        plan = plan_courier_operations(parcels, graph, num_vehicles=veh, vehicle_capacity=50, verbose=False)
        e2e.append({"name": name, "parcels": len(parcels), "points": len(graph.points), "vehicles": veh,
                    "ms": ms, "distance": plan.total_distance,
                    "priority_pct": round(plan.total_priority_delivered / plan.total_system_priority * 100, 1),
                    "deferred": len(plan.deferred_parcels)})
    res["e2e"] = e2e
    return res


def _fig_b64(fig, save_as: str | None = None) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    if save_as:
        fig.savefig(save_as, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def render_charts(r: Dict[str, Any], out_dir: str | None = None) -> Dict[str, str]:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
    sv = lambda n: f"{out_dir}/{n}.png" if out_dir else None
    charts = {}

    s = r["sorting"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(s["sizes"], s["merge"], "o-", label="Merge Sort (custom)", color=COLORS[0])
    ax.plot(s["sizes"], s["quick"], "s-", label="Quick Sort 3-way (custom)", color=COLORS[1])
    ax.plot(s["sizes"], s["builtin"], "^-", label="Python sorted() (Timsort)", color=COLORS[2])
    ax.set_xlabel("Number of parcels"); ax.set_ylabel("Time (ms)"); ax.set_title("Phase 2 – Sorting runtime"); ax.legend()
    charts["sorting"] = _fig_b64(fig, sv("sorting_runtime"))

    k = r["knapsack"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
    a.plot(k["n"], k["ms"], "o-", color=COLORS[0]); a.set_xlabel("Parcels n (W=100)"); a.set_ylabel("Time (ms)"); a.set_title("Knapsack DP vs n")
    b.plot(k["caps"], k["cap_ms"], "o-", color=COLORS[3]); b.set_xlabel("Capacity W (n=100)"); b.set_title("Knapsack DP vs W")
    charts["knapsack"] = _fig_b64(fig, sv("knapsack_runtime"))

    d = r["dijkstra"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(d["nodes"], d["sssp"], "o-", label="Single-source Dijkstra", color=COLORS[0])
    xs = [n for n, v in zip(d["nodes"], d["apsp"]) if v is not None]
    ax.plot(xs, [v for v in d["apsp"] if v is not None], "s-", label="All-pairs (V × Dijkstra)", color=COLORS[1])
    ax.set_yscale("log"); ax.set_xlabel("Graph nodes"); ax.set_ylabel("Time (ms, log)"); ax.set_title("Phase 3 – Dijkstra runtime"); ax.legend()
    charts["dijkstra"] = _fig_b64(fig, sv("dijkstra_runtime"))

    t = r["tsp"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
    a.plot(t["stops"], t["hk_ms"], "o-", label="Held-Karp (exact)", color=COLORS[1])
    a.plot(t["stops"], t["nn_ms"], "s-", label="Nearest-Neighbor", color=COLORS[0])
    a.plot(t["stops"], t["opt2_ms"], "^-", label="2-Opt", color=COLORS[2])
    a.set_yscale("log"); a.set_xlabel("Delivery stops"); a.set_ylabel("Time (ms, log)"); a.set_title("Exact vs approximation"); a.legend()
    b.plot(t["stops"], t["nn_ratio"], "s-", label="Nearest-Neighbor", color=COLORS[0])
    b.plot(t["stops"], t["opt2_ratio"], "^-", label="NN + 2-Opt", color=COLORS[2])
    b.plot(t["stops"], t["mst_ratio"], "d-", label="MST 2-approx", color=COLORS[3])
    b.axhline(1.0, color="#555", ls="--", lw=1); b.set_xlabel("Delivery stops"); b.set_ylabel("Tour length ÷ optimal"); b.set_title("Approximation ratio"); b.legend()
    charts["tsp"] = _fig_b64(fig, sv("tsp_comparison"))
    return charts
