import csv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

QA_PATH = "data/qa_pairs_with_text.csv"
INDEX_DIR = "data/faiss_gazeta_index"
OUT_PATH = "data/retriever_results.csv"

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
KS = [1, 3, 5]

with open(QA_PATH, "r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
vectorstore = FAISS.load_local(
    INDEX_DIR,
    embeddings,
    allow_dangerous_deserialization=True,
)

results = []

for k in KS:
    hits = 0

    for i, row in enumerate(rows):
        docs = vectorstore.similarity_search(row["question"], k=k)
        retrieved_article_ids = {doc.metadata["article_id"] for doc in docs}

        if i in retrieved_article_ids:
            hits += 1

    results.append({
        "metric": f"hit@{k}",
        "value": hits / len(rows),
    })

with open(OUT_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["metric", "value"])
    writer.writeheader()
    writer.writerows(results)

print("done")