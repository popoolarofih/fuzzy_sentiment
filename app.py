"""
app.py
Flask web application for the Fuzzy Logic-Based Sentiment Analysis System.
Author: Samuel Emeka Ogbonna
"""

import os, json, time
import numpy as np
from flask import Flask, render_template, request, jsonify

from utils.preprocessor import full_pipeline
from utils.feature_extractor import extract_features
from utils.fuzzy_engine import infer, score_to_label, OS_UOD
from utils.visualizer import generate_all_charts, plot_evaluation_results

app = Flask(__name__)
app.config["SECRET_KEY"] = os.urandom(24)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
REPORT_PATH = os.path.join(MODELS_DIR, "evaluation_report.json")


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided."}), 400
    if len(text) > 5000:
        return jsonify({"error": "Text too long (max 5000 characters)."}), 400

    t0 = time.time()

    # Preprocessing
    prep = full_pipeline(text)

    # Feature extraction
    feats = extract_features(prep)

    # Fuzzy inference
    result = infer(
        feats["sentiment_score"],
        feats["negation_density"],
        feats["intensifier_ratio"],
    )

    # Generate charts
    charts = generate_all_charts(result, feats)

    elapsed = round(time.time() - t0, 3)

    # Top activated rules
    top_rules = sorted(result.activated_rules,
                        key=lambda r: r["strength"], reverse=True)[:5]

    response = {
        "score": result.crisp_score,
        "label": result.label,
        "features": {
            "sentiment_score":   round(feats["sentiment_score"], 4),
            "negation_density":  round(feats["negation_density"], 4),
            "intensifier_ratio": round(feats["intensifier_ratio"], 4),
        },
        "preprocessing": {
            "token_count": len(prep["tokens"]),
            "clean_text_preview": prep["clean_text"][:200],
            "negated_tokens": [t for t in prep["neg_tagged_tokens"]
                               if t.startswith("NEG_")][:10],
        },
        "ss_memberships": {k: round(v, 4)
                           for k, v in result.ss_memberships.items()},
        "nd_memberships": {k: round(v, 4)
                           for k, v in result.nd_memberships.items()},
        "ir_memberships": {k: round(v, 4)
                           for k, v in result.ir_memberships.items()},
        "top_rules": top_rules,
        "charts": charts,
        "processing_time_s": elapsed,
    }
    return jsonify(response)


@app.route("/batch", methods=["POST"])
def batch_analyze():
    """Analyze multiple texts at once (up to 20)."""
    data = request.get_json(force=True)
    texts = data.get("texts", [])
    if not texts or not isinstance(texts, list):
        return jsonify({"error": "Provide a JSON list under key 'texts'."}), 400
    if len(texts) > 20:
        return jsonify({"error": "Maximum 20 texts per batch."}), 400

    results = []
    for txt in texts:
        txt = str(txt).strip()
        if not txt:
            results.append({"error": "empty"})
            continue
        prep = full_pipeline(txt)
        feats = extract_features(prep)
        r = infer(feats["sentiment_score"],
                  feats["negation_density"],
                  feats["intensifier_ratio"])
        results.append({
            "text_preview": txt[:80],
            "score": r.crisp_score,
            "label": r.label,
            "features": {
                "ss": round(feats["sentiment_score"], 4),
                "nd": round(feats["negation_density"], 4),
                "ir": round(feats["intensifier_ratio"], 4),
            },
        })
    return jsonify({"results": results})


@app.route("/evaluation")
def evaluation():
    """Serve the model evaluation report page."""
    if not os.path.exists(REPORT_PATH):
        return render_template("evaluation.html", report=None,
                               charts=None, message=(
            "No evaluation report found. "
            "Run <code>python evaluate_model.py</code> first."
        ))

    with open(REPORT_PATH) as f:
        report = json.load(f)

    labels = report.get("labels", ["positive", "negative"])
    cm = np.array(report["confusion_matrix"])
    cr = report["classification_report"]

    charts = plot_evaluation_results(cr, cm, labels)

    return render_template("evaluation.html",
                           report=report, charts=charts, message=None)


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "system": "Fuzzy Sentiment Analysis"})


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
