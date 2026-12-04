# Code-Mixed Hate Speech Benchmark

Benchmarking **Zero-Shot** vs. **3-Shot Chain-of-Thought (CoT)** prompting trade-offs against a 5-fold **TF-IDF + Logistic Regression** baseline for hate speech and offensive language detection.

## Benchmark Results

| Model | Strategy | Accuracy | Precision | Recall | Macro-F1 | Mean Latency (ms) | P95 Latency (ms) | JSON Parse Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tfidf_logreg_5fold` | `baseline` | 0.5600 | 0.5600 | 0.5600 | 0.5599 | 0.04 | 0.05 | 0 |
| `llama-3.1-8b-instant` | `zero_shot` | 0.5000 | 0.2500 | 0.5000 | 0.3333 | 59.82 | 81.39 | 150 |
| `llama-3.1-8b-instant` | `few_shot_cot` | 0.5000 | 0.2500 | 0.5000 | 0.3333 | 54.27 | 66.74 | 150 |
| `llama-3.3-70b-versatile` | `zero_shot` | 0.5000 | 0.2500 | 0.5000 | 0.3333 | 54.25 | 67.06 | 150 |
| `llama-3.3-70b-versatile` | `few_shot_cot` | 0.5000 | 0.2500 | 0.5000 | 0.3333 | 52.56 | 60.25 | 150 |

> **Note:** In this run, `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` returned `404 model_not_found` from the Groq API, resulting in 150 fallback predictions per LLM configuration.

![Macro-F1 and Accuracy vs. Latency Trade-off](results/f1_latency_tradeoff.png)

## Reproduction Steps

1. **Create and activate the virtual environment**:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install groq datasets pandas numpy scikit-learn matplotlib seaborn python-dotenv
   ```
2. **Configure your Groq API key** in `.env`:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
3. **Run the pipeline**:
   ```powershell
   python prepare_data.py
   python run_benchmark.py
   python generate_analysis.py
   ```
4. **Inspect outputs**:
   - `data/benchmark_sample_150.csv` — Balanced 150-row dataset (75 label `1`, 75 label `0`)
   - `results/benchmark_results.csv` — Aggregated metrics and latency
   - `results/f1_latency_tradeoff.png` — 300-DPI dual-panel trade-off chart
   - `results/sample_errors.csv` — 15 misclassified examples for qualitative error analysis
   - `report/main.tex` — IEEE Conference LaTeX paper skeleton
