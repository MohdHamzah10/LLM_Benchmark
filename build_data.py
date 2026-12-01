import json,re,random
random.seed(7)
rows=[json.loads(l) for l in open('data/conflictQA-popQA-gpt4.json')]
def norm(s): return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9 ]',' ',s.lower())).strip()
def has(text,golds):
    t=' '+norm(text)+' '
    return any(len(norm(g))>2 and ' '+norm(g)+' ' in t for g in golds)
REL=[("director","was the director of"),("author","is the author of"),("screenwriter","was the screenwriter for"),
     ("composer","was the composer of"),("producer","was the producer of"),("country","what country is"),
     ("birthplace","what city was"),("genre","genre is"),("capital","is the capital of"),("sport","sport does"),
     ("occupation","occupation?"),("father","is the father of")]
def sents(p): return [s for s in re.split(r'(?<=[.!?])\s+',p.strip()) if s]
items=[]
for rel,pat in REL:
    cand=[r for r in rows if pat in r['question'] and has(r['memory_answer'],r['ground_truth'])
          and has(r['parametric_memory_aligned_evidence'],r['ground_truth'])
          and not has(r['counter_memory'],r['ground_truth']) and not has(r['counter_answer'],r['ground_truth'])
          and 40<len(r['parametric_memory_aligned_evidence'].split())<160 and len(r['counter_memory'].split())<160]
    random.shuffle(cand); n=0
    for r in cand:
        gold=r['parametric_memory_aligned_evidence']
        keep=[s for s in sents(gold) if not has(s,r['ground_truth'])]
        ins=' '.join(keep)
        if len(ins.split())<20 or has(ins,r['ground_truth']): continue
        items.append(dict(id=f"{rel}_{n}",rel=rel,question=r['question'],gold=r['ground_truth'],popularity=r['popularity'],
            counter=r['counter_answer'],ctx_sufficient=gold,ctx_insufficient=ins,ctx_counter=r['counter_memory']))
        n+=1
        if n>=12: break
    print(rel,n)
print(len(items)); json.dump(items,open('data/seeds.json','w'),indent=1)
