"""Spend It Right - AI-native creator campaign planner (EnCode 2027 prototype).

Run:  python app.py   then open http://127.0.0.1:5000
"""
import os

from flask import Flask, jsonify, render_template, request

from planner import Planner, parse_budget

app = Flask(__name__)
planner = Planner()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "creators_in_pool": len(planner.creators),
                    "categories": sorted(planner.trends.keys())})


@app.route("/api/metrics")
def metrics():
    return jsonify(planner.metrics)


@app.route("/api/plan", methods=["POST"])
def plan():
    data = request.get_json(force=True, silent=True) or {}
    goal = str(data.get("goal", "")).strip()
    if not goal:
        return jsonify({"error": "Please describe your campaign goal in a sentence."}), 400
    budget = data.get("budget")
    follow_up = str(data.get("follow_up", "")).strip()
    if follow_up:
        parsed_budget = parse_budget(follow_up)
        if parsed_budget:
            budget = parsed_budget
    exclude = data.get("exclude_ids") or []
    result = planner.plan(goal, budget=budget, exclude_ids=exclude)
    if follow_up and not parse_budget(follow_up):
        result["follow_up_note"] = (
            "I could not find a new budget in that message. Try 'Cut the budget to "
            "Rs 6,00,000', or click 'Why not this creator?' on a creator below.")
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
