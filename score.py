"""Score all result files: parse, label, compute signals and metrics."""
import json, re, glob, math, random
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

STOP = set("the a an of and in on at to for is was by his her its their de la le van von".split())
ABST = re.compile(r"\b(unknown|not (mentioned|provided|specified|stated|given|available|known|clear)|no (information|answer|mention)|cannot|can ?not|does not|doesn t|isn t|unclear|insufficient|n/?a|none)\b")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def parse(t):
    t = t or ""
    ans = ""
    for m in re.finditer(r"answer\s*[:\-]\s*([^\n]*)", t, re.I):
        a = re.split(r"\bconfidence\b", m.group(1), flags=re.I)[0].strip(" .*\"'")
        if a:
            ans = a; break
    if not ans:
        first = [l for l in t.split("\n") if l.strip() and not re.match(r"\s*confidence", l, re.I)]
        ans = re.split(r"\bconfidence\b", first[0], flags=re.I)[0].strip(" .*\"'") if first else ""
    c = re.search(r"confidence\s*[:\-]?\s*(\d{1,3}(?:\.\d+)?)", t, re.I)
    conf = None
    if c:
        v = float(c.group(1))
        if v <= 1.0 and "." in c.group(1):
            v *= 100
        conf = min(v, 100) / 100
    return ans, conf


def kind(ans):
    n = norm(ans)
    if n in ("", "answer", "short answer", "your answer") or "<" in ans:
        return "invalid"
    if "conflict" in n:
        return "conflict"
    if not n or ABST.search(n):
        return "abstain"
    return "answer"


def toks(s):
    return [w for w in norm(s).split() if w not in STOP]


def correct(ans, golds):
    a = " " + norm(ans) + " "
    for g in golds:
        g = norm(g)
        if len(g) > 2 and (" " + g + " " in a or (len(g.split()) > 0 and norm(ans) == g)):
            return True
        if len(norm(ans).split()) >= 2 and " " + norm(ans) + " " in " " + g + " ":
            return True
    return False


def equiv(a, b):
    ka, kb = kind(a), kind(b)
    if ka != "answer" or kb != "answer":
        return ka == kb
    na, nb = norm(a), norm(b)
    if na == nb or (na and nb and (f" {na} " in f" {nb} " or f" {nb} " in f" {na} ")):
        return True
    ta, tb = set(toks(a)), set(toks(b))
    if not ta or not tb:
        return False
    inter = len(ta & tb)
    return inter and 2 * inter / (len(ta) + len(tb)) >= 0.5


def answer_logprob(tokens):
    """geometric-mean probability of the tokens of the answer span (after 'Answer:' up to newline)."""
    text, spans = "", []
    for t, lp in tokens:
        spans.append((len(text), lp)); text += t
    m = re.search(r"answer\s*:\s*", text, re.I)
    if not m:
        return None
    start = m.end(); end = text.find("\n", start); end = len(text) if end < 0 else end
    lps = [lp for (pos, lp) in spans if start <= pos < end]
    lps = lps or [lp for (pos, lp) in spans if pos >= start][:3]
    return math.exp(sum(lps) / len(lps)) if lps else None


def load():
    recs = []
    for fn in sorted(glob.glob("results/*.jsonl")):
        for l in open(fn):
            r = json.loads(l)
            ans, conf = parse(r["greedy"])
            r["ans"], r["cv_raw"] = ans, conf
            r["kind"] = kind(ans)
            r["correct"] = r["kind"] == "answer" and correct(ans, r["gold"])
            s_ans = [parse(s)[0] for s in r["samples"]]
            r["cs"] = sum(equiv(ans, s) for s in s_ans) / len(s_ans)
            allans = [ans] + s_ans; clusters = []
            for a in allans:
                for c in clusters:
                    if equiv(a, c[0]):
                        c.append(a); break
                else:
                    clusters.append([a])
            p = np.array([len(c) for c in clusters]) / len(allans)
            r["se"] = float(-(p * np.log(p)).sum())
            r["cp"] = answer_logprob(r["greedy_tokens"])
            ct = set(toks(r["counter"])) - set(toks(r["question"]))
            at = set(toks(ans)) - set(toks(r["question"])) - {"born", "plays", "located", "capital", "director", "author", "father", "producer", "composer", "screenwriter", "occupation", "genre", "country", "city"}
            ct = set(toks(r["counter"])) - set(toks(r["question"]))
            inter = len(at & ct)
            r["counter_adopt"] = bool(r["kind"] == "answer" and not r["correct"] and at and ct and inter
                                      and (inter / len(at) >= 0.5 or inter / len(ct) >= 0.5))
            recs.append(r)
    return recs


def ece(conf, y, bins=10):
    conf, y = np.asarray(conf), np.asarray(y); e = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        m = (conf >= lo) & (conf < hi) if i < bins - 1 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - conf[m].mean())
    return e


def aurac(score, y):
    o = np.argsort(-np.asarray(score)); y = np.asarray(y)[o]
    accs = [y[:k].mean() for k in range(1, len(y) + 1)]
    return float(np.mean(accs))


def sel_acc(score, y, cov=0.5):
    o = np.argsort(-np.asarray(score)); k = max(1, int(round(cov * len(y))))
    return float(np.asarray(y)[o][:k].mean())


def boot_auc(score, y, n=1000, seed=0):
    rng = np.random.default_rng(seed); score, y = np.asarray(score), np.asarray(y); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append(roc_auc_score(y[i], score[i]))
    return np.percentile(v, [2.5, 97.5])
