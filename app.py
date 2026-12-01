"""
Intelligent Courier Planning System - Web Application (Flask)
Run:  python app.py   ->  http://127.0.0.1:5000
"""
import json
import os
import tempfile

from flask import Flask, Response, render_template, request

from courier_planner import export_dataset_json, load_dataset_json
from webapp import random_dataset, render_charts, render_map_svg, run_benchmarks, run_pipeline

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
_bench_cache = {}

DATASETS = {"small": "Small (10 parcels, 6 points)", "medium": "Medium (35 parcels, 16 points)",
            "large": "Large (100 parcels, 41 points)", "random": "Generate random", "upload": "Upload JSON dataset"}
STRATEGIES = {"deadline_priority": "Earliest Deadline First (deadline, then priority)",
              "priority_deadline": "Highest Priority First (priority, then deadline)",
              "priority_weight": "Priority first, lighter parcels first"}


def load_named(name):
    return load_dataset_json(os.path.join(BASE, "data", f"{name}_sample.json"))


@app.route("/")
def design():
    parcels, graph = load_named("small")
    return render_template("design.html", page="design", parcels=parcels, graph=graph,
                           map_svg=render_map_svg(graph))


@app.route("/planner", methods=["GET", "POST"])
def planner():
    f = request.form
    form = {"dataset": f.get("dataset", "small"), "vehicles": int(f.get("vehicles", 2)),
            "capacity": int(f.get("capacity", 50)), "strategy": f.get("strategy", "deadline_priority"),
            "use_2opt": (f.get("use_2opt") == "on") if request.method == "POST" else True,
            "points": int(f.get("points", 12)), "n_parcels": int(f.get("n_parcels", 30)), "seed": int(f.get("seed", 42))}
    ctx = dict(page="planner", form=form, datasets=DATASETS, strategies=STRATEGIES, result=None, error=None)
    if request.method == "POST":
        try:
            form["vehicles"] = max(1, min(form["vehicles"], 8))
            form["capacity"] = max(5, min(form["capacity"], 500))
            if form["dataset"] == "random":
                parcels, graph = random_dataset(max(3, min(form["points"], 60)), max(1, min(form["n_parcels"], 300)), form["seed"])
            elif form["dataset"] == "upload":
                up = request.files.get("file")
                if not up or not up.filename:
                    raise ValueError("Please choose a JSON dataset file to upload.")
                with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as tmp:
                    up.save(tmp)
                try:
                    parcels, graph = load_dataset_json(tmp.name)
                finally:
                    os.unlink(tmp.name)
            else:
                parcels, graph = load_named(form["dataset"])
            bad = [p.pid for p in parcels if p.dest not in graph.points]
            if bad:
                raise ValueError(f"Parcels {bad[:5]} point to non-existent delivery nodes.")
            ctx["result"] = run_pipeline(parcels, graph, form["vehicles"], form["capacity"], form["strategy"], form["use_2opt"])
            ctx["parcels_total"] = len(parcels)
            ctx["points_total"] = len(graph.points)
        except Exception as e:  # show friendly message instead of a stack trace
            ctx["error"] = f"{type(e).__name__}: {e}"
    return render_template("planner.html", **ctx)


@app.route("/performance", methods=["GET", "POST"])
def performance():
    if request.method == "POST" or "r" not in _bench_cache:
        _bench_cache["r"] = run_benchmarks(seed=int(request.form.get("seed", 7)) if request.method == "POST" else 7)
        _bench_cache["charts"] = render_charts(_bench_cache["r"], out_dir=os.path.join(BASE, "assets"))
    return render_template("performance.html", page="performance", r=_bench_cache["r"], charts=_bench_cache["charts"])


@app.route("/report")
def report():
    parcels, graph = load_named("medium")
    res = run_pipeline(parcels, graph, 3, 50, "deadline_priority", True)
    return render_template("report.html", page="report", res=res, n_parcels=len(parcels), n_points=len(graph.points))


@app.route("/download/<name>.json")
def download(name):
    if name not in ("small_sample", "medium_sample", "large_sample"):
        return Response("Not found", 404)
    with open(os.path.join(BASE, "data", f"{name}.json"), encoding="utf-8") as fh:
        return Response(fh.read(), mimetype="application/json",
                        headers={"Content-Disposition": f"attachment; filename={name}.json"})


@app.route("/api/plan")
def api_plan():
    """JSON output of a plan, e.g. /api/plan?dataset=medium&vehicles=3&capacity=50"""
    name = request.args.get("dataset", "small")
    if name not in ("small", "medium", "large"):
        return {"error": "dataset must be small, medium or large"}, 400
    parcels, graph = load_named(name)
    res = run_pipeline(parcels, graph, int(request.args.get("vehicles", 2)), int(request.args.get("capacity", 50)),
                       request.args.get("strategy", "deadline_priority"), True)
    p = res["plan"]
    return {"total_distance_km": p.total_distance, "priority_delivered": p.total_priority_delivered,
            "fleet_utilization_pct": p.fleet_utilization_pct,
            "deferred_parcels": [x.pid for x in p.deferred_parcels],
            "trips": [{"vehicle": t.vehicle_id, "stops": t.stop_sequence, "road_path": t.full_road_path,
                       "distance_km": t.route_distance, "weight": t.total_weight,
                       "parcels": [x.pid for x in t.loaded_parcels]} for t in p.trips]}


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
