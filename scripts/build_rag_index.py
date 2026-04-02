import csv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

GAZETA_PATH = "data/qa_pairs_with_text.csv"
INDEX_DIR = "data/faiss_gazeta_index"

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

with open(GAZETA_PATH, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    article_texts = [row["text"] for row in reader]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)

chunks = []
metadatas = []

for article_id, text in enumerate(article_texts):
    split_chunks = splitter.split_text(text)

    for chunk_id, chunk in enumerate(split_chunks):
        chunks.append(chunk)
        metadatas.append({
            "article_id": article_id,
            "chunk_id": chunk_id,
        })

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
vectorstore = FAISS.from_texts(
    texts=chunks,
    embedding=embeddings,
    metadatas=metadatas,
)

vectorstore.save_local(INDEX_DIR)

print("done")