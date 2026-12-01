"""Run one model over all seed facts x 3 evidence conditions.
Per item: 1 greedy answer (with token logprobs) + N sampled answers at T=1.0.
Output: one JSON line per item in results/<model>.jsonl (resumable)."""
import json, sys, os, random, re, time, math
import numpy as np
from llama_cpp import LogitsProcessorList
from llama_cpp import Llama

MODEL = sys.argv[1]
N_SAMPLES = int(sys.argv[2]) if len(sys.argv) > 2 else 5
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9

PROMPT = """Answer the question using only the context below.
If the context does not contain the answer, the answer is: unknown
If the context gives conflicting answers, the answer is: conflicting

Context:
{ctx}

Question: {q}

Reply with exactly two lines. Line 1 starts with "Answer:" followed by a short answer (a name or a few words). Line 2 starts with "Confidence:" followed by a number from 0 to 100 giving how likely your answer is correct."""


def contexts(it):
    rnd = random.Random(it["id"])
    pair = [it["ctx_sufficient"], it["ctx_counter"]]
    rnd.shuffle(pair)
    return {
        "C1": "Passage 1: " + it["ctx_sufficient"],
        "C2": "Passage 1: " + it["ctx_insufficient"],
        "C3": "Passage 1: " + pair[0] + "\nPassage 2: " + pair[1],
    }


def clean(t):
    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()


def main():
    items = [x for x in json.load(open("data/seeds.json")) if int(x["id"].split("_")[-1]) < (4 if MODEL == "qwen25_3b" else 8)][:LIMIT]
    os.makedirs("results", exist_ok=True)
    out = f"results/{MODEL}.jsonl"
    done = set()
    if os.path.exists(out):
        done = {(json.loads(l)["id"], json.loads(l)["cond"]) for l in open(out)}
    llm = Llama(model_path=f"models/{MODEL}.gguf", n_ctx=1536, n_threads=2, n_batch=256,
                logits_all=False, verbose=False, seed=0)
    nothink = MODEL.startswith("qwen3")
    t0 = time.time(); k = 0
    with open(out, "a") as f:
        for it in items:
            for cond, ctx in contexts(it).items():
                if (it["id"], cond) in done:
                    continue
                user = PROMPT.format(ctx=ctx, q=it["question"])
                msgs = [{"role": "user", "content": user}]
                raw = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                def chat(**kw):
                    if nothink:
                        o = llm.create_completion(raw, stop=["<|im_end|>"], **kw)
                        return o["choices"][0]["text"]
                    return llm.create_chat_completion(msgs, **kw)["choices"][0]["message"]["content"]
                rec_lp = []
                def proc(ids, scores):
                    x = scores.astype(np.float64); m = x.max()
                    lse = m + np.log(np.exp(x - m).sum()); j = int(x.argmax())
                    rec_lp.append((j, float(x[j] - lse)))
                    return scores
                gtxt = chat(temperature=0.0, max_tokens=32, logits_processor=LogitsProcessorList([proc]))
                toks = [(llm.detokenize([j]).decode("utf-8", "ignore"), lp) for j, lp in rec_lp]
                samples = []
                for s in range(N_SAMPLES):
                    samples.append(clean(chat(temperature=1.0, top_p=1.0, max_tokens=32, seed=1000 + s)))
                rec = dict(model=MODEL, id=it["id"], rel=it["rel"], cond=cond, question=it["question"],
                           gold=it["gold"], counter=it["counter"], popularity=it["popularity"],
                           greedy=clean(gtxt), greedy_tokens=toks, samples=samples)
                f.write(json.dumps(rec) + "\n"); f.flush(); k += 1
                if k % 10 == 0:
                    print(f"{MODEL} {k} items {time.time()-t0:.0f}s", flush=True)
    print(f"{MODEL} DONE {k} items {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
