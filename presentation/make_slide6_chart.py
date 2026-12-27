"""Slide 6 chart (deck v5): Delta vs supplied control at each scheduled validation,
for the two candidates, the ablation and the exploratory second control seed.

Usage: python make_slide6_chart.py step4_validation_curves.csv control_s1338_metrics.jsonl out.png
- step4_validation_curves.csv: 74 validations; ce_control = supplied control (v1.1.0 metrics.jsonl).
- control_s1338 metrics.jsonl: "validation" events of our second control seed (same 74 steps).
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

curves = pd.read_csv(sys.argv[1])
val = {}
with open(sys.argv[2], encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d.get("event") == "validation":
            val[d["step"]] = d.get("val_loss", d.get("loss"))
curves["delta_control_s1338"] = [val[s] - c for s, c in zip(curves["step"], curves["ce_control"])]
assert abs(curves["delta_control_s1338"].iloc[-1] - (-0.002627)) < 1e-5

x = curves["tokens"] / 1e9
plt.rcParams.update({"font.size": 17, "font.family": "DejaVu Serif"})
fig, ax = plt.subplots(figsize=(14, 6.4), facecolor="#FBF8F1")
ax.set_facecolor("#FBF8F1")
ax.axhspan(-0.005, 0.005, color="#E6DCCB", linewidth=0, label="±δ = ±0.005 (pre-registered noise band)")
ax.axhline(0, color="#1F1A17", linewidth=1.4)
for col, lab, color, ls, m in [
    ("delta_cand_s1337", "candidate, seed 1337", "#8C2335", "-", "o"),
    ("delta_cand_s1338", "candidate, seed 1338", "#1F6F78", "--", "s"),
    ("delta_ablation_s1337", "ablation (bigram only)", "#8A8178", ":", "^"),
    ("delta_control_s1338", "control, seed 1338 (exploratory)", "#C08A1E", "-.", "D"),
]:
    ax.plot(x, curves[col], color=color, ls=ls, lw=2.4, marker=m, ms=3.5, label=lab)
for xb, n in ((1.5, "data mix"), (2.1, "decay")):
    ax.axvline(xb, color="#8A8F98", ls=":", lw=1.4)
    ax.text(xb + 0.03, -0.0115, n, color="#4B4540", fontsize=15, va="bottom")
ax.set_ylim(-0.012, 0.012)
ax.set_xlim(0.3, 3.05)
ax.set_xlabel("training tokens (billions)")
ax.set_ylabel("Δ CE vs supplied control (nats)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(alpha=0.35)
leg = ax.legend(loc="upper right", fontsize=14, frameon=True, ncol=2)
leg.get_frame().set_facecolor("#FBF8F1")
leg.get_frame().set_edgecolor("none")
fig.tight_layout()
fig.savefig(sys.argv[3], dpi=130, facecolor=fig.get_facecolor())
print("saved", sys.argv[3])
