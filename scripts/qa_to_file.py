import csv
import json

QA_PATH = "data/qa_pairs.csv"
GAZETA_PATH = "data/preprocessed/gazeta_test.jsonl"
OUT_PATH = "data/qa_pairs_with_text.csv"

with open(QA_PATH, "r", encoding="utf-8", newline="") as f:
    qa_rows = list(csv.DictReader(f))

with open(GAZETA_PATH, "r", encoding="utf-8") as f:
    texts = [json.loads(line)["text"] for line in f]

with open(OUT_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["text", "question", "answer"])

    for qa, text in zip(qa_rows, texts):
        question = qa["question"].replace("Вопрос: ", "", 1).strip()
        answer = qa["answer"].replace("Ответ: ", "", 1).strip()
        writer.writerow([text, question, answer])

print("done")