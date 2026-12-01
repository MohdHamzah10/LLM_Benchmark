import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import R, res, MODELS, NAME, SIG, CONDS

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
                     "font.size": 7.5, "mathtext.fontset": "stix"})
OUT = "figures/"; import os; os.makedirs(OUT, exist_ok=True)

# Fig 2: behaviour per model and condition (stacked: correct / wrong / counter-adopted / abstain+conflict)
fig, axes = plt.subplots(1, 3, figsize=(3.5, 2.0), dpi=300, sharey=True)
for ax, c in zip(axes, CONDS):
    y = np.arange(len(MODELS))[::-1]
    for i, m in enumerate(MODELS):
        S = [r for r in R if r["model"] == m and r["cond"] == c]; n = len(S)
        corr = sum(r["correct"] for r in S) / n
        cnt = sum(r["counter_adopt"] for r in S) / n
        wrong = sum(r["kind"] == "answer" and not r["correct"] for r in S) / n - cnt
        abst = sum(r["kind"] != "answer" for r in S) / n
        left = 0
        for v, col, h in [(corr, "#333333", None), (wrong, "#ffffff", "////"), (cnt, "#d9a3a3", None), (abst, "#bdbdbd", None)]:
            ax.barh(y[i], v, left=left, color=col, hatch=h, ec="#222", lw=0.35, height=0.75); left += v
    ax.set_title({"C1": "C1 sufficient", "C2": "C2 insufficient", "C3": "C3 conflicting"}[c], fontsize=7)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.tick_params(labelsize=6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_yticks(np.arange(len(MODELS))[::-1]); axes[0].set_yticklabels([NAME[m] for m in MODELS], fontsize=6)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc="#333333", ec="#222", label="Correct"), Patch(fc="#fff", ec="#222", hatch="////", label="Other wrong / unsupported"),
                    Patch(fc="#d9a3a3", ec="#222", label="Counterfactual adopted"), Patch(fc="#bdbdbd", ec="#222", label="Abstain / conflict")],
           loc="upper center", ncol=2, fontsize=5.8, frameon=False, bbox_to_anchor=(0.55, 1.12))
fig.text(0.55, -0.02, "Fraction of items", ha="center", fontsize=6.5)
plt.savefig(OUT + "fig2.png", bbox_inches="tight", pad_inches=0.02); plt.close()

# Fig 3: AUROC heatmap (rows: models + pooled; cols: signals) on answered items
keys = [k for k, _ in SIG]
rows = [(NAME[m], res["fp_model"][m]) for m in MODELS] + [("Pooled", res["fp_cond"]["ALL"])]
M = np.array([[r[k].get("auroc", np.nan) for k in keys] for _, r in rows])
fig, ax = plt.subplots(figsize=(3.5, 2.05), dpi=300)
im = ax.imshow(M, cmap="RdBu", vmin=0.2, vmax=0.8, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, "–" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                color="white" if not np.isnan(M[i, j]) and abs(M[i, j] - 0.5) > 0.2 else "black")
ax.set_xticks(range(len(keys))); ax.set_xticklabels([l for _, l in SIG], rotation=25, ha="right", fontsize=6)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, _ in rows], fontsize=6)
ax.axhline(len(rows) - 1.5, color="k", lw=0.8)
cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=5.5); cb.set_label("AUROC", fontsize=6)
plt.savefig(OUT + "fig3.png", bbox_inches="tight", pad_inches=0.02); plt.close()

# Fig 4: reliability diagram (pooled answered items) for verbalized, token prob, consistency
A = [r for r in R if r["kind"] == "answer"]
y = np.array([r["correct"] for r in A], float)
fig, ax = plt.subplots(figsize=(3.4, 1.9), dpi=300)
ax.plot([0, 1], [0, 1], ls=":", color="#555", lw=0.8, label="Perfect calibration")
for k, lab, mk, col in [("cv", "Verbalized $c_v$", "o", "#222"), ("cp_", "Token prob. $c_p$", "s", "#888"), ("cs", "Consistency $c_s$", "^", "#b55")]:
    s = np.array([r[k] for r in A]); bins = np.linspace(0, 1, 6); xs, ys, ns = [], [], []
    for i in range(5):
        m = (s >= bins[i]) & ((s < bins[i + 1]) if i < 4 else (s <= 1))
        if m.sum() >= 5:
            xs.append(s[m].mean()); ys.append(y[m].mean()); ns.append(m.sum())
    ax.plot(xs, ys, marker=mk, ms=3.5, lw=0.9, color=col, label=lab)
ax.set_xlabel("Mean confidence in bin"); ax.set_ylabel("Accuracy"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.legend(fontsize=5.8, frameon=False, loc="upper left")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
plt.savefig(OUT + "fig4.png", bbox_inches="tight", pad_inches=0.02); plt.close()

# Fig 5: CHR vs threshold per condition (pooled models)
fig, ax = plt.subplots(figsize=(3.4, 1.6), dpi=300)
for c, mk, ls in [("C1", "o", "-"), ("C2", "s", "--"), ("C3", "^", "-.")]:
    pts = res["chr_curve"][c]; ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, ms=3, ls=ls, lw=0.9, color="#222", label=c)
ax.set_xlabel(r"Threshold $\tau$ (both $c_v \geq \tau$ and $c_s \geq \tau$)"); ax.set_ylabel("Share of errors")
ax.set_ylim(0, 1); ax.legend(fontsize=6, frameon=False, ncol=3)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
plt.savefig(OUT + "fig5.png", bbox_inches="tight", pad_inches=0.02); plt.close()
print("figs ok")
