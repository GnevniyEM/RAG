import os
import csv
import json
import time
from google import genai
API_KEY = "AIzaSyCFTH1kqT-4CnP0aQirqkMH5b_x7MMYmUo" #Вставь ключ сюда
FILE_PATH = "/content/gazeta_test.jsonl"
OUT_PATH = "/content/qa_pairs.csv"
MODEL_NAME = "gemini-2.5-flash"

client = genai.Client(api_key=API_KEY)


def parse_qa(raw_text):
    question = ""
    answer = ""

    for line in raw_text.splitlines():
        line = line.strip()
        if line.startswith("Вопрос:") and not question:
            question = line
        elif line.startswith("Ответ:") and not answer:
            answer = line

    return question, answer


processed = 0
if os.path.exists(OUT_PATH):
    with open(OUT_PATH, "r", encoding="utf-8", newline="") as f:
        processed = max(sum(1 for _ in f) - 1, 0)

with open(FILE_PATH, "r", encoding="utf-8") as fin, open(
    OUT_PATH, "a", encoding="utf-8", newline=""
) as fout:
    writer = csv.writer(fout)

    if processed == 0:
        writer.writerow(["question", "answer"])
        fout.flush()
        print("header saved", flush=True)

    for i, line in enumerate(fin):
        if i < processed:
            continue

        article = json.loads(line)
        text = article["text"]

        prompt = f"""
Прочитай новость и сгенерируй ровно один вопрос и ровно один ответ только по её содержанию.

Требования:
- вопрос только на русском языке
- ответ только на русском языке
- без английского
- без пояснений
- верни строго в виде:

Вопрос: ...
Ответ: ...

Новость:
{text}
"""

        print(f"{i + 1}: request", flush=True)

        while True:

            try:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                )
                raw = response.text.strip()
                print(f"{i + 1}: response received", flush=True)
                break
            except Exception as e:
                msg = str(e)

                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    print(f"{i + 1}: 429, sleep 15 sec", flush=True)
                    time.sleep(15)
                    continue

                print(f"{i + 1}: error -> {e}", flush=True)
                raise

        question, answer = parse_qa(raw)

        writer.writerow([question, answer])
        fout.flush()

        print(f"{i + 1}: saved", flush=True)

        time.sleep(13) 

print("done", flush=True)