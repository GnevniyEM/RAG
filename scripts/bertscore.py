import pandas as pd
import torch
from bert_score import score

FILES = {
    "zero_shot": "data/zero_shot_baseline_predictions.csv",
    "few_shot": "data/few_shot_baseline_predictions.csv",
    "rag": "data/rag_predictions.csv",
    
}

device = "cuda" if torch.cuda.is_available() else "cpu"
results = []

for name, path in FILES.items():
    df = pd.read_csv(path)

    refs = df["gold_answer"].astype(str).tolist()
    cands = df["prediction"].astype(str).tolist()

    P, R, F1 = score(
        cands,
        refs,
        model_type="xlm-roberta-base",
        device=device,
        batch_size=16
    )

    results.append({
        "run": name,
        "bert_precision": P.mean().item(),
        "bert_recall": R.mean().item(),
        "bert_f1": F1.mean().item(),
    })

result_df = pd.DataFrame(results)
result_df.to_csv("data/bert_score_results.csv", index=False, encoding="utf-8")

print(result_df)