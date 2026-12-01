# Do LLMs Know When They Are Wrong? Code and outputs

- build_data.py: selects 96 seed facts from ConflictQA-popQA (GPT-4 split) and builds C1/C2/C3 contexts -> data/seeds.json
- run.py MODEL N: runs one GGUF model (llama-cpp-python 0.3.38, CPU) with greedy + N samples -> results/MODEL.jsonl
- score.py: parsing, grading, consistency, semantic entropy, token probability
- analyze.py / extra.py / tables.py / figs_results.py: metrics, bootstrap CIs, tables, figures
- results/*.jsonl: raw per-prompt outputs for all six models (1,584 prompts, 9,504 generations)

Models (Q4_K_M GGUF, SHA-256 verified against the official Hugging Face files): Qwen2.5-0.5B/3B-Instruct, Qwen3-0.6B,
Llama-3.2-1B-Instruct, TinyLlama-1.1B-Chat-v1.0, SmolLM2-1.7B-Instruct.

## Reproduce
```bash
pip install llama-cpp-python numpy scikit-learn matplotlib
# put ConflictQA-popQA-gpt4.json in data/ (github.com/OSU-NLP-Group/LLM-Knowledge-Conflict)
python build_data.py
# put the Q4_K_M GGUF files in models/ as <model>.gguf (e.g. models/qwen25_05b.gguf)
python run.py qwen25_05b 5
python analyze.py && python extra.py
```
Note: scripts read data/ and results/ relative to the repo root.

Paper: M. Hamzah, "Do LLMs Know When They Are Wrong? An Empirical Study of Confidence, Self-Consistency, and Hallucination Under Varying Evidence."
