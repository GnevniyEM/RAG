import pandas as pd
import matplotlib.pyplot as plt

BERT_PATH = "data/bert_score_results.csv"
BLEU_ROUGE_PATH = "data/bleu_rouge_results.csv"
JUDGE_PATH = "data/llm_judge_results.csv"
RETRIEVER_PATH = "data/retriever_results.csv"

OUT_GENERATION_CSV = "data/final_generation_results.csv"
OUT_RETRIEVER_CSV = "data/final_retriever_results.csv"

OUT_GENERATION_IMG = "data/final_generation_results.png"
OUT_RETRIEVER_IMG = "data/final_retriever_results.png"

bert_df = pd.read_csv(BERT_PATH)
bleu_rouge_df = pd.read_csv(BLEU_ROUGE_PATH)
judge_df = pd.read_csv(JUDGE_PATH)
retriever_df = pd.read_csv(RETRIEVER_PATH)

generation_df = bleu_rouge_df.merge(bert_df, on="run").merge(judge_df, on="run")
generation_df = generation_df.rename(columns={"run": "method"})
generation_df = generation_df[
    [
        "method",
        "bleu",
        "rouge1",
        "rouge2",
        "rougeL",
        "bert_precision",
        "bert_recall",
        "bert_f1",
        "judge_mean_score",
    ]
].round(4)

retriever_row = {"method": "rag"}
for _, row in retriever_df.iterrows():
    retriever_row[row["metric"]] = row["value"]

retriever_out_df = pd.DataFrame([retriever_row]).round(4)

generation_df.to_csv(OUT_GENERATION_CSV, index=False, encoding="utf-8")
retriever_out_df.to_csv(OUT_RETRIEVER_CSV, index=False, encoding="utf-8")


def save_table_image(df, out_path, font_size=10, scale_y=1.6):
    fig, ax = plt.subplots(figsize=(max(10, len(df.columns) * 1.5), max(2, len(df) * 0.8 + 1.5)))
    ax.axis("off")

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, scale_y)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


save_table_image(generation_df, OUT_GENERATION_IMG)
save_table_image(retriever_out_df, OUT_RETRIEVER_IMG)

print("done")