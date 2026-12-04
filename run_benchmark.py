import json
import os
import time
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold


def run_tfidf_baseline(df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Run 5-fold CV TF-IDF + Logistic Regression baseline."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_true_all, y_pred_all, latencies_ms = [], [], []
    pred_rows = []

    X = df["text"].values
    y = df["label"].values
    ids = df["id"].values

    for train_idx, test_idx in skf.split(X, y):
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        X_train = vec.fit_transform(X[train_idx])
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train, y[train_idx])

        t0 = time.perf_counter()
        X_test = vec.transform(X[test_idx])
        preds = clf.predict(X_test)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_sample_ms = elapsed_ms / len(test_idx)

        for idx, pred in zip(test_idx, preds):
            y_true_all.append(int(y[idx]))
            y_pred_all.append(int(pred))
            latencies_ms.append(per_sample_ms)
            pred_rows.append(
                {
                    "id": int(ids[idx]),
                    "text": X[idx],
                    "true_label": int(y[idx]),
                    "model": "tfidf_logreg_5fold",
                    "strategy": "baseline",
                    "pred_label": int(pred),
                    "confidence": None,
                    "reasoning": "",
                    "latency_ms": round(per_sample_ms, 3),
                    "parse_error": False,
                }
            )

    metrics = {
        "model": "tfidf_logreg_5fold",
        "strategy": "baseline",
        "accuracy": round(accuracy_score(y_true_all, y_pred_all), 4),
        "precision": round(precision_score(y_true_all, y_pred_all, average="macro", zero_division=0), 4),
        "recall": round(recall_score(y_true_all, y_pred_all, average="macro", zero_division=0), 4),
        "macro_f1": round(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0), 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "json_parse_errors": 0,
    }
    return metrics, pred_rows


def parse_llm_json(raw: str) -> tuple[int | None, float | None, str, bool]:
    """Parse JSON response from LLM, stripping optional markdown fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        ).strip()
    try:
        data = json.loads(cleaned)
        label = int(data.get("label"))
        if label not in (0, 1):
            return None, None, "", True
        conf = data.get("confidence")
        conf = float(conf) if conf is not None else None
        reasoning = str(data.get("reasoning", ""))
        return label, conf, reasoning, False
    except Exception:
        return None, None, "", True


def evaluate_groq_model(
    client: Groq,
    model_name: str,
    strategy_name: str,
    prompt_cfg: dict,
    df: pd.DataFrame,
) -> tuple[dict, list[dict]]:
    """Evaluate a Groq model with a given prompting strategy on the dataset."""
    y_true, y_pred, latencies_ms = [], [], []
    parse_errors = 0
    pred_rows = []

    system_prompt = prompt_cfg["system"]
    user_template = prompt_cfg["user_template"]

    for _, row in df.iterrows():
        user_msg = user_template.format(text=row["text"])
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=256,
            )
            raw_text = resp.choices[0].message.content or ""
        except Exception as exc:
            raw_text = ""
            print(f"API error ({model_name} / {strategy_name} / id={row['id']}): {exc}")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)

        pred_label, conf, reasoning, is_err = parse_llm_json(raw_text)
        if is_err:
            parse_errors += 1
            eval_pred = 0  # fallback for metric computation
        else:
            eval_pred = pred_label

        y_true.append(int(row["label"]))
        y_pred.append(eval_pred)
        pred_rows.append(
            {
                "id": int(row["id"]),
                "text": row["text"],
                "true_label": int(row["label"]),
                "model": model_name,
                "strategy": strategy_name,
                "pred_label": pred_label if not is_err else -1,
                "confidence": conf,
                "reasoning": reasoning,
                "latency_ms": round(latency_ms, 2),
                "parse_error": is_err,
            }
        )

    metrics = {
        "model": model_name,
        "strategy": strategy_name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "json_parse_errors": parse_errors,
    }
    return metrics, pred_rows


def main() -> None:
    load_dotenv()
    os.makedirs("results", exist_ok=True)

    data_path = os.path.join("data", "benchmark_sample_150.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run prepare_data.py first.")

    df = pd.read_csv(data_path)
    with open(os.path.join("prompts", "prompt_templates.json"), "r", encoding="utf-8") as f:
        prompts = json.load(f)

    all_metrics = []
    all_predictions = []

    print("Running 5-fold TF-IDF + Logistic Regression baseline...")
    base_metrics, base_preds = run_tfidf_baseline(df)
    all_metrics.append(base_metrics)
    all_predictions.extend(base_preds)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in .env. Please add your Groq API key.")

    client = Groq(api_key=api_key)
    models = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"]
    strategies = ["zero_shot", "few_shot_cot"]

    for model_name in models:
        for strategy_name in strategies:
            print(f"Evaluating {model_name} with {strategy_name}...")
            m, preds = evaluate_groq_model(
                client, model_name, strategy_name, prompts[strategy_name], df
            )
            all_metrics.append(m)
            all_predictions.extend(preds)

    results_df = pd.DataFrame(all_metrics)
    results_path = os.path.join("results", "benchmark_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"Saved benchmark summary to {results_path}")

    preds_df = pd.DataFrame(all_predictions)
    preds_path = os.path.join("results", "predictions_error_analysis.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"Saved full predictions to {preds_path}")


if __name__ == "__main__":
    main()
