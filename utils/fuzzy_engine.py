"""
utils/fuzzy_engine.py
Mamdani Fuzzy Inference System for sentiment analysis.
Implements: membership functions, rule base, inference, aggregation,
and centroid defuzzification.
"""

import numpy as np
from typing import NamedTuple

# ─────────────────────────────────────────────────────────────────────────────
# Universe of Discourse
# ─────────────────────────────────────────────────────────────────────────────
SS_UOD = np.linspace(0, 1, 200)   # Sentiment Score input
ND_UOD = np.linspace(0, 1, 200)   # Negation Density input
IR_UOD = np.linspace(0, 1, 200)   # Intensifier Ratio input
OS_UOD = np.linspace(0, 1, 200)   # Overall Sentiment output


# ─────────────────────────────────────────────────────────────────────────────
# Membership Function Helpers
# ─────────────────────────────────────────────────────────────────────────────
def trimf(x: np.ndarray, abc: tuple) -> np.ndarray:
    """Triangular membership function.  abc = (a, b, c)"""
    a, b, c = abc
    y = np.zeros_like(x, dtype=float)
    if b > a:
        mask = (x >= a) & (x <= b)
        y[mask] = (x[mask] - a) / (b - a)
    if c > b:
        mask = (x > b) & (x <= c)
        y[mask] = (c - x[mask]) / (c - b)
    y[x == b] = 1.0
    return y


def trapmf(x: np.ndarray, abcd: tuple) -> np.ndarray:
    """Trapezoidal membership function.  abcd = (a, b, c, d)"""
    a, b, c, d = abcd
    y = np.zeros_like(x, dtype=float)
    if b > a:
        mask = (x >= a) & (x < b)
        y[mask] = (x[mask] - a) / (b - a)
    mask = (x >= b) & (x <= c)
    y[mask] = 1.0
    if d > c:
        mask = (x > c) & (x <= d)
        y[mask] = (d - x[mask]) / (d - c)
    return y


# ─────────────────────────────────────────────────────────────────────────────
# Membership Functions for each linguistic variable
# ─────────────────────────────────────────────────────────────────────────────

# --- Sentiment Score (SS) ---
SS_MF = {
    "very_negative": trapmf(SS_UOD, (0.0, 0.0, 0.1, 0.25)),
    "negative":      trimf(SS_UOD,  (0.1, 0.3, 0.5)),
    "neutral":       trimf(SS_UOD,  (0.35, 0.5, 0.65)),
    "positive":      trimf(SS_UOD,  (0.5, 0.7, 0.9)),
    "very_positive": trapmf(SS_UOD, (0.75, 0.9, 1.0, 1.0)),
}

# --- Negation Density (ND) ---
ND_MF = {
    "low":    trapmf(ND_UOD, (0.0, 0.0, 0.1, 0.25)),
    "medium": trimf(ND_UOD,  (0.1, 0.3, 0.5)),
    "high":   trapmf(ND_UOD, (0.35, 0.55, 1.0, 1.0)),
}

# --- Intensifier Ratio (IR) ---
IR_MF = {
    "low":    trapmf(IR_UOD, (0.0, 0.0, 0.1, 0.25)),
    "medium": trimf(IR_UOD,  (0.1, 0.3, 0.5)),
    "high":   trapmf(IR_UOD, (0.35, 0.55, 1.0, 1.0)),
}

# --- Overall Sentiment (OS) output ---
OS_MF = {
    "very_negative": trapmf(OS_UOD, (0.0, 0.0, 0.1, 0.25)),
    "negative":      trimf(OS_UOD,  (0.1, 0.3, 0.5)),
    "neutral":       trimf(OS_UOD,  (0.35, 0.5, 0.65)),
    "positive":      trimf(OS_UOD,  (0.5, 0.7, 0.9)),
    "very_positive": trapmf(OS_UOD, (0.75, 0.9, 1.0, 1.0)),
}


# ─────────────────────────────────────────────────────────────────────────────
# Helper: get membership degree for a crisp value
# ─────────────────────────────────────────────────────────────────────────────
def _membership(crisp_val: float, uod: np.ndarray, mf_array: np.ndarray) -> float:
    """Interpolate membership degree for a crisp value."""
    idx = np.searchsorted(uod, crisp_val)
    idx = max(0, min(len(uod) - 1, idx))
    return float(mf_array[idx])


def ss_degree(label: str, value: float) -> float:
    return _membership(value, SS_UOD, SS_MF[label])

def nd_degree(label: str, value: float) -> float:
    return _membership(value, ND_UOD, ND_MF[label])

def ir_degree(label: str, value: float) -> float:
    return _membership(value, IR_UOD, IR_MF[label])


# ─────────────────────────────────────────────────────────────────────────────
# Rule Base  (45 rules)
# Format: (ss_label, nd_label, ir_label, output_label)
# ─────────────────────────────────────────────────────────────────────────────
RULES = [
    # ── Very Positive SS ─────────────────────────────────────────────────────
    ("very_positive", "low",    "low",    "very_positive"),
    ("very_positive", "low",    "medium", "very_positive"),
    ("very_positive", "low",    "high",   "very_positive"),
    ("very_positive", "medium", "low",    "positive"),
    ("very_positive", "medium", "medium", "positive"),
    ("very_positive", "medium", "high",   "very_positive"),
    ("very_positive", "high",   "low",    "neutral"),
    ("very_positive", "high",   "medium", "positive"),
    ("very_positive", "high",   "high",   "positive"),
    # ── Positive SS ──────────────────────────────────────────────────────────
    ("positive",      "low",    "low",    "positive"),
    ("positive",      "low",    "medium", "positive"),
    ("positive",      "low",    "high",   "very_positive"),
    ("positive",      "medium", "low",    "neutral"),
    ("positive",      "medium", "medium", "positive"),
    ("positive",      "medium", "high",   "positive"),
    ("positive",      "high",   "low",    "negative"),
    ("positive",      "high",   "medium", "neutral"),
    ("positive",      "high",   "high",   "neutral"),
    # ── Neutral SS ───────────────────────────────────────────────────────────
    ("neutral",       "low",    "low",    "neutral"),
    ("neutral",       "low",    "medium", "neutral"),
    ("neutral",       "low",    "high",   "positive"),
    ("neutral",       "medium", "low",    "neutral"),
    ("neutral",       "medium", "medium", "neutral"),
    ("neutral",       "medium", "high",   "neutral"),
    ("neutral",       "high",   "low",    "neutral"),
    ("neutral",       "high",   "medium", "negative"),
    ("neutral",       "high",   "high",   "neutral"),
    # ── Negative SS ──────────────────────────────────────────────────────────
    ("negative",      "low",    "low",    "negative"),
    ("negative",      "low",    "medium", "negative"),
    ("negative",      "low",    "high",   "very_negative"),
    ("negative",      "medium", "low",    "neutral"),
    ("negative",      "medium", "medium", "negative"),
    ("negative",      "medium", "high",   "negative"),
    ("negative",      "high",   "low",    "positive"),
    ("negative",      "high",   "medium", "neutral"),
    ("negative",      "high",   "high",   "neutral"),
    # ── Very Negative SS ─────────────────────────────────────────────────────
    ("very_negative", "low",    "low",    "very_negative"),
    ("very_negative", "low",    "medium", "very_negative"),
    ("very_negative", "low",    "high",   "very_negative"),
    ("very_negative", "medium", "low",    "negative"),
    ("very_negative", "medium", "medium", "negative"),
    ("very_negative", "medium", "high",   "very_negative"),
    ("very_negative", "high",   "low",    "neutral"),
    ("very_negative", "high",   "medium", "negative"),
    ("very_negative", "high",   "high",   "negative"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Inference + Aggregation + Defuzzification
# ─────────────────────────────────────────────────────────────────────────────
class InferenceResult(NamedTuple):
    crisp_score: float        # defuzzified value in [0,1]
    label: str                # qualitative label
    ss_memberships: dict      # SS membership degrees
    nd_memberships: dict      # ND membership degrees
    ir_memberships: dict      # IR membership degrees
    aggregated_output: np.ndarray   # aggregated fuzzy output (for plotting)
    activated_rules: list     # list of (rule, firing_strength)


def infer(ss: float, nd: float, ir: float) -> InferenceResult:
    """
    Run the full Mamdani inference pipeline.
    ss, nd, ir are crisp floats in [0, 1].
    """
    # 1. Membership degrees for each input
    ss_mem = {lbl: ss_degree(lbl, ss) for lbl in SS_MF}
    nd_mem = {lbl: nd_degree(lbl, nd) for lbl in ND_MF}
    ir_mem = {lbl: ir_degree(lbl, ir) for lbl in IR_MF}

    # 2. Evaluate rules → clipped output MFs
    aggregated = np.zeros_like(OS_UOD)
    activated = []
    for (ss_lbl, nd_lbl, ir_lbl, out_lbl) in RULES:
        alpha = min(ss_mem[ss_lbl], nd_mem[nd_lbl], ir_mem[ir_lbl])
        if alpha > 0:
            clipped = np.minimum(alpha, OS_MF[out_lbl])
            aggregated = np.maximum(aggregated, clipped)   # max-aggregation
            activated.append({
                "ss": ss_lbl, "nd": nd_lbl, "ir": ir_lbl,
                "output": out_lbl, "strength": round(alpha, 4)
            })

    # 3. Defuzzification – centroid method
    if aggregated.sum() == 0:
        crisp = 0.5
    else:
        crisp = float(np.sum(OS_UOD * aggregated) / np.sum(aggregated))
    crisp = max(0.0, min(1.0, crisp))

    # 4. Map to label
    label = score_to_label(crisp)

    return InferenceResult(
        crisp_score=round(crisp, 4),
        label=label,
        ss_memberships=ss_mem,
        nd_memberships=nd_mem,
        ir_memberships=ir_mem,
        aggregated_output=aggregated,
        activated_rules=activated,
    )


def score_to_label(score: float) -> str:
    if score <= 0.20:
        return "Very Negative"
    elif score <= 0.40:
        return "Negative"
    elif score <= 0.60:
        return "Neutral"
    elif score <= 0.80:
        return "Positive"
    else:
        return "Very Positive"
