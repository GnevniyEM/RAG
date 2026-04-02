import csv

from transformers import AutoTokenizer, AutoModelForCausalLM

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

QA_PATH = "data/qa_pairs_with_text.csv"
INDEX_DIR = "data/faiss_gazeta_index"
OUT_PATH = "data/rag_predictions.csv"

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

TOP_K = 3

with open(QA_PATH, "r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
vectorstore = FAISS.load_local(
    INDEX_DIR,
    embeddings,
    allow_dangerous_deserialization=True,
)

tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
model = AutoModelForCausalLM.from_pretrained(
    LLM_NAME,
    dtype="auto",
    device_map="auto",
)

with open(OUT_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["question", "gold_answer", "prediction"])

    for row in rows:
        docs = vectorstore.similarity_search(row["question"], k=TOP_K)
        context = "\n\n".join(doc.page_content for doc in docs)

        messages = [
            {
                "role": "system",
                "content": "Отвечай только по данному контексту. Если ответа в контексте нет, так и напиши.",
            },
            {
                "role": "user",
                "content": f"Контекст:\n{context}\n\nВопрос: {row['question']}",
            },
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        output_ids = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
        )

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        prediction = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        writer.writerow([
            row["question"],
            row["answer"],
            prediction,
        ])

print("done")