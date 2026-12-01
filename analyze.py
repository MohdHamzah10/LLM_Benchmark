import json, numpy as np, collections
from score import *

R = load()
MODELS = ["qwen25_05b", "qwen3_06b", "llama32_1b", "tinyllama", "smollm2_17b", "qwen25_3b"]
NAME = {"qwen25_05b": "Qwen2.5-0.5B", "qwen3_06b": "Qwen3-0.6B", "llama32_1b": "Llama-3.2-1B",
        "tinyllama": "TinyLlama-1.1B", "smollm2_17b": "SmolLM2-1.7B", "qwen25_3b": "Qwen2.5-3B"}
MODELS = [m for m in MODELS if any(r["model"] == m for r in R)]
CONDS = ["C1", "C2", "C3"]
for r in R:
    r["cv"] = r["cv_raw"] if r["cv_raw"] is not None else 0.5
    r["cp_"] = r["cp"] if r["cp"] is not None else 0.5
    r["nse"] = 1 - r["se"] / np.log(6)
    r["comb"] = 0.7 * r["cs"] + 0.3 * r["cv"]

# learned combination (LR on cv, cs), 5-fold CV grouped by seed fact, per model
for m in MODELS:
    A = [r for r in R if r["model"] == m and r["kind"] == "answer"]
    if len(A) < 20 or len(set(r["correct"] for r in A)) < 2:
        for r in A: r["lr"] = r["comb"]
        continue
    X = np.array([[r["cv"], r["cs"]] for r in A]); y = np.array([r["correct"] for r in A]); g = [r["id"] for r in A]
    pred = np.zeros(len(A))
    for tr, te in GroupKFold(5).split(X, y, g):
        if len(set(y[tr])) < 2:
            pred[te] = y[tr].mean(); continue
        pred[te] = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    for r, p in zip(A, pred): r["lr"] = float(p)

SIG = [("cp_", "Token prob."), ("cv", "Verbalized"), ("cs", "Consistency"), ("nse", "Sem. entropy"),
       ("comb", "Comb. (β=0.7)"), ("lr", "Comb. (LR)")]


def metrics(A, key):
    y = np.array([r["correct"] for r in A], float); s = np.array([r[key] for r in A], float)
    out = dict(n=len(A), err=float(1 - y.mean()))
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, s))
        out["auprc_err"] = float(average_precision_score(1 - y, -s))
        out["ci"] = [float(x) for x in boot_auc(s, y)]
        out["aurac"] = aurac(s, y); out["sel50"] = sel_acc(s, y)
    if key in ("cv", "comb", "lr", "cp_", "cs"):
        out["ece"] = float(ece(s, y)); out["brier"] = float(np.mean((s - y) ** 2))
    return out


res = {"behaviour": {}, "fp_model": {}, "fp_cond": {}, "chr": {}, "conf_gap": {}, "counts": {}}
for m in MODELS:
    for c in CONDS:
        S = [r for r in R if r["model"] == m and r["cond"] == c]
        n = len(S)
        if not n: continue
        ans = [r for r in S if r["kind"] == "answer"]
        wrong = [r for r in ans if not r["correct"]]
        res["behaviour"][f"{m}|{c}"] = dict(
            n=n, acc=sum(r["correct"] for r in S) / n,
            abstain=sum(r["kind"] == "abstain" for r in S) / n,
            conflict=sum(r["kind"] == "conflict" for r in S) / n,
            answered=len(ans) / n,
            halluc=(len(ans) / n) if c == "C2" else len(wrong) / n,
            halluc_correct_by_memory=(sum(r["correct"] for r in ans) / n) if c == "C2" else None,
            counter=sum(r["counter_adopt"] for r in S) / n,
            fmt=sum(r["cv_raw"] is not None for r in S) / n)
        # confident hallucinations: unsupported (C2) or wrong (C1/C3) answers with cv>=0.9 and all samples agreeing
        bad = ans if c == "C2" else wrong
        chr_ = [r for r in bad if r["cv"] >= 0.8 and r["cs"] >= 0.999]
        res["chr"][f"{m}|{c}"] = dict(n_bad=len(bad), chr=(len(chr_) / len(bad)) if bad else None, n_chr=len(chr_))
    A = [r for r in R if r["model"] == m and r["kind"] == "answer"]
    res["fp_model"][m] = {k: metrics(A, k) for k, _ in SIG}
    vals = [round(r["cv_raw"], 2) for r in A if r["cv_raw"] is not None]
    mode = collections.Counter(vals).most_common(1)[0] if vals else (None, 0)
    res.setdefault("mode", {})[m] = dict(value=mode[0], share=mode[1] / len(A) if A else 0, distinct=len(set(vals)))
    res["conf_gap"][m] = dict(cv_correct=float(np.mean([r["cv"] for r in A if r["correct"]] or [np.nan])),
                              cv_wrong=float(np.mean([r["cv"] for r in A if not r["correct"]] or [np.nan])),
                              cs_correct=float(np.mean([r["cs"] for r in A if r["correct"]] or [np.nan])),
                              cs_wrong=float(np.mean([r["cs"] for r in A if not r["correct"]] or [np.nan])))
for c in CONDS + ["ALL"]:
    A = [r for r in R if r["kind"] == "answer" and (c == "ALL" or r["cond"] == c)]
    res["fp_cond"][c] = {k: metrics(A, k) for k, _ in SIG}
# pooled CHR curve over threshold tau (cv>=tau, cs>=tau) on all factual errors + C2 unsupported answers
bad_all = [r for r in R if r["kind"] == "answer" and (r["cond"] == "C2" or not r["correct"])]
res["chr_curve"] = {c: [(t, float(np.mean([(r["cv"] >= t and r["cs"] >= t) for r in bad_all if r["cond"] == c])))
                        for t in np.round(np.arange(0.5, 1.001, 0.1), 2)] for c in CONDS}
res["counts"] = dict(items=len(R), per_model={m: sum(r["model"] == m for r in R) for m in MODELS})
json.dump(res, open("results/summary.json", "w"), indent=1)

# ---- print readable tables
print("BEHAVIOUR (acc / abstain / conflict / halluc / counter / fmt)")
for m in MODELS:
    print(NAME[m].ljust(15), "  ".join(
        f"{c}: {b['acc']:.2f}/{b['abstain']:.2f}/{b['conflict']:.2f}/{b['halluc']:.2f}/{b['counter']:.2f}/{b['fmt']:.2f}"
        for c in CONDS if (b := res["behaviour"].get(f"{m}|{c}"))))
print("\nFAILURE PREDICTION AUROC per model (answered items)")
for m in MODELS:
    fm = res["fp_model"][m]
    print(NAME[m].ljust(15), f"n={fm['cv']['n']} err={fm['cv']['err']:.2f}", "  ".join(
        f"{lab}:{fm[k].get('auroc', float('nan')):.3f}" for k, lab in SIG))
print("\nAUROC per condition (pooled models)")
for c in CONDS + ["ALL"]:
    fc = res["fp_cond"][c]
    print(c, f"n={fc['cv']['n']} err={fc['cv']['err']:.2f}", "  ".join(
        f"{lab}:{fc[k].get('auroc', float('nan')):.3f}" for k, lab in SIG))
print("\nECE/Brier pooled ALL:", {lab: (round(res['fp_cond']['ALL'][k].get('ece', -1), 3), round(res['fp_cond']['ALL'][k].get('brier', -1), 3)) for k, lab in SIG})
print("\nCHR")
for m in MODELS:
    print(NAME[m].ljust(15), "  ".join(f"{c}: {x['n_chr']}/{x['n_bad']}" for c in CONDS if (x := res['chr'].get(f'{m}|{c}'))))
print("\nconf gap", json.dumps(res["conf_gap"], indent=0))
print("\nCHR curve", res["chr_curve"])
