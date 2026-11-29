"""Score every approach on the test set and write the comparison.

    python -m eval.report
"""

from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")                     # draw to a file, no window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from glc.accounts import ACCOUNT_NAMES
from glc.metrics import score

RESULTS = Path("results")
CHOSEN = "ft_r32"                         # picked on val in Lesson 4b
LABELS = {"tfidf": "TF-IDF + logistic regression",
          "zero_shot": "Llama 3.2 1B, zero-shot",
          "few_shot": "Llama 3.2 1B, 5-shot",
          "ft_r16": "Llama 3.2 1B + QLoRA r16 (not selected; shown for transparency)",
          "ft_r32": "Llama 3.2 1B + QLoRA r32 (chosen on val)"}



BENCH = {"tfidf": "tfidf", "zero_shot": "zero_shot", "few_shot": "few_shot",
         "ft_r32": "ft_r32_merged"}          # r32 is served merged
GPU_USD_HOUR = 0.35                          # T4 on demand, an assumption: state it in the README
CPU_USD_HOUR = 0.04                          # one CPU core


def speed(name):
    """p50 latency, best throughput and cost per 1,000 from results/bench/<name>.json."""
    path = RESULTS / "bench" / f"{BENCH.get(name, '')}.json"
    if not path.exists():
        return {}
    runs = json.loads(path.read_text())
    single = next((r for r in runs if r["concurrency"] == 1), None)
    best = max(runs, key=lambda r: r["req_per_s"])
    price = CPU_USD_HOUR if name == "tfidf" else GPU_USD_HOUR
    cost = price / 3600 / best["req_per_s"] * 1000
    return {"p50 latency": f"{single['p50_ms']:.1f} ms",
            "Throughput": f"{best['req_per_s']:.0f} req/s",
            "Cost per 1,000": f"${cost:.5f}" if cost >= 0.00001 else "under $0.00001"}









def main():
    preds = {p.stem: pd.read_csv(p, keep_default_na=False)
             for p in sorted((RESULTS / "preds").glob("*.csv"))}

    # 1. Headline table
    rows = []
    for name, df in preds.items():

        s = score(df.account, df.pred)
        invalid = (df.pred == "").mean()
        rows.append({
            "Approach": LABELS.get(name, name),
            "Accuracy": round(s["accuracy"], 3),
            "Macro-F1": round(s["macro_f1"], 3),
            "Invalid": f"{invalid:.1%}",
            **speed(name)
        })
        pass
    table = pd.DataFrame(rows).sort_values("Macro-F1")
    table = table.fillna("—")

    table.to_markdown(RESULTS / "summary.md", index=False)
    print(table.to_markdown(index=False))
    # 2. Per-account F1, one column per approach

    per_account = pd.DataFrame(index=ACCOUNT_NAMES)
    for name, df in preds.items():
        f1 = f1_score(df.account, df.pred, labels=ACCOUNT_NAMES, average=None, zero_division=0)
        per_account[LABELS.get(name, name)] = f1
    per_account.to_csv(RESULTS / "per_account.csv")
    print("wrote results/per_account.csv")

    # 3. Confusion matrix of the chosen model
    df = preds[CHOSEN]
    cm = confusion_matrix(df.account, df.pred, labels=ACCOUNT_NAMES)
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(20), ACCOUNT_NAMES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(20), ACCOUNT_NAMES, fontsize=8)
    for i in range(20):
        for j in range(20):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Test confusion matrix: {LABELS[CHOSEN]}")
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_{CHOSEN}.png", dpi=150)
    print("wrote results/summary.md, per_account.csv, confusion_" + CHOSEN + ".png")


if __name__ == "__main__":
    main()


