import json, numpy as np, random, collections
from analyze import R, res, MODELS, NAME
from sklearn.metrics import roc_auc_score
def pdiff(A, k1, k2, n=1000):
    y=np.array([r["correct"] for r in A],float); a=np.array([r[k1] for r in A]); b=np.array([r[k2] for r in A])
    rng=np.random.default_rng(1); d=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y))
        if 0<y[i].sum()<len(i): d.append(roc_auc_score(y[i],a[i])-roc_auc_score(y[i],b[i]))
    return round(roc_auc_score(y,a)-roc_auc_score(y,b),3), [round(x,3) for x in np.percentile(d,[2.5,97.5])]
ex={}
for c in ["C1","C2","C3","ALL"]:
    A=[r for r in R if r["kind"]=="answer" and (c=="ALL" or r["cond"]==c)]
    ex[f"diff_{c}"]={"cs-cv":pdiff(A,"cs","cv"),"cp-cv":pdiff(A,"cp_","cv"),"comb-cs":pdiff(A,"comb","cs")}
tot=collections.defaultdict(lambda:[0,0])
for k,v in res["chr"].items():
    c=k.split("|")[1]; tot[c][0]+=v["n_chr"]; tot[c][1]+=v["n_bad"]
ex["chr_pooled"]={c:(a,b,round(a/b,3)) for c,(a,b) in tot.items()}
a=sum(v[0] for v in tot.values()); b=sum(v[1] for v in tot.values()); ex["chr_all"]=(a,b,round(a/b,3))
C3=[r for r in R if r["cond"]=="C3" and r["kind"]=="answer"]
ctr=[r for r in C3 if r["counter_adopt"]]; cor=[r for r in C3 if r["correct"]]
ex["c3_counter_vs_correct"]=dict(n_ctr=len(ctr),n_cor=len(cor),cs_ctr=np.mean([r["cs"] for r in ctr]),cs_cor=np.mean([r["cs"] for r in cor]),
    cv_ctr=np.mean([r["cv"] for r in ctr]),cv_cor=np.mean([r["cv"] for r in cor]),cp_ctr=np.mean([r["cp_"] for r in ctr]),cp_cor=np.mean([r["cp_"] for r in cor]),
    all5_ctr=np.mean([r["cs"]>=0.999 for r in ctr]),all5_cor=np.mean([r["cs"]>=0.999 for r in cor]))
C1=[r for r in R if r["cond"]=="C1" and r["kind"]=="answer"]
ex["c1"]=dict(cs_cor=np.mean([r["cs"] for r in C1 if r["correct"]]),cs_wr=np.mean([r["cs"] for r in C1 if not r["correct"]]))
ex["totals"]=dict(items=len(R),gens=len(R)*6,answered=sum(r["kind"]=="answer" for r in R),invalid=sum(r["kind"]=="invalid" for r in R),
    abstain=sum(r["kind"]=="abstain" for r in R),conflict=sum(r["kind"]=="conflict" for r in R))
# overall hallucination: C1/C3 wrong answers + C2 any answer
ex["halluc_overall"]=np.mean([(r["kind"]=="answer" and (r["cond"]=="C2" or not r["correct"])) for r in R])
ex["c2_memory_correct_share_of_answers"]=np.mean([r["correct"] for r in R if r["cond"]=="C2" and r["kind"]=="answer"])
print(json.dumps(ex,indent=1,default=float))
json.dump(ex,open("results/extra.json","w"),indent=1,default=float)
random.seed(11); S=random.sample([r for r in R if r["kind"]=="answer"],50)
for r in S: print(f"{r['model'][:6]} {r['cond']} {'T' if r['correct'] else 'F'} {'CTR' if r['counter_adopt'] else '   '} | {r['ans'][:42]:42} | {', '.join(r['gold'][:2])[:30]} | {r['counter'][:40]}")
