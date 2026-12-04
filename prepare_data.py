import os
import pandas as pd
from datasets import load_dataset

os.makedirs("data", exist_ok=True)
print("Downloading dataset from Hugging Face...")

try:
    ds = load_dataset("Neha-123/hinglish-hate-speech", split="train")
    df = pd.DataFrame(ds)
    # Normalize column names to 'text' and 'label' (0 = Non-Hate, 1 = Hate/Offensive)
    text_col = [c for c in df.columns if "text" in c.lower() or "tweet" in c.lower() or "post" in c.lower()][0]
    label_col = [c for c in df.columns if "label" in c.lower() or "class" in c.lower()][0]
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
except Exception:
    # Guaranteed fallback public dataset
    ds = load_dataset("christophsonntag/OLID", split="train")
    df = pd.DataFrame(ds)[["tweet", "subtask_a"]].rename(columns={"tweet": "text", "subtask_a": "label"})
    df["label"] = df["label"].map({"NOT": 0, "OFF": 1})

df = df.dropna().drop_duplicates(subset=["text"])
df["label"] = df["label"].apply(
    lambda x: 1 if str(x).strip() in ["1", "HOF", "OFF", "hate", "offensive"] else 0
)

# Create balanced stratified sample (75 Hate, 75 Non-Hate)
hate_df = df[df["label"] == 1].sample(n=75, random_state=42)
non_hate_df = df[df["label"] == 0].sample(n=75, random_state=42)

sample_df = pd.concat([hate_df, non_hate_df]).sample(frac=1, random_state=42).reset_index(drop=True)
sample_df.insert(0, "id", range(1, len(sample_df) + 1))
sample_df.to_csv("data/benchmark_sample_150.csv", index=False)

print(f"Saved {len(sample_df)} balanced samples to data/benchmark_sample_150.csv")
print(sample_df["label"].value_counts())
