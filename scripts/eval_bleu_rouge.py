import pandas as pd
import evaluate
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

FILES = {
    "zero_shot": "data/zero_shot_baseline_predictions.csv",
    "few_shot": "data/few_shot_baseline_predictions.csv",
    "rag": "data/rag_predictions.csv",
    
}

rouge = evaluate.load("rouge")
smooth = SmoothingFunction().method1

results = []

for name, path in FILES.items():
    df = pd.read_csv(path)

    refs = df["gold_answer"].astype(str).tolist()
    preds = df["prediction"].astype(str).tolist()

    bleu_references = [[ref.split()] for ref in refs]
    bleu_predictions = [pred.split() for pred in preds]

    bleu = corpus_bleu(
        bleu_references,
        bleu_predictions,
        smoothing_function=smooth,
    )

    rouge_scores = rouge.compute(
        predictions=preds,
        references=refs,
    )

    results.append({
        "run": name,
        "bleu": bleu,
        "rouge1": rouge_scores["rouge1"],
        "rouge2": rouge_scores["rouge2"],
        "rougeL": rouge_scores["rougeL"],
    })

result_df = pd.DataFrame(results)
result_df.to_csv("data/bleu_rouge_results.csv", index=False, encoding="utf-8")

print(result_df)