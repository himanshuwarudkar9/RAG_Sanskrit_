import os
import glob
from docx import Document
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from config import DATA_DIR, CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL


def load_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def load_txt(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def load_all_documents(data_dir: str) -> list[dict]:
    docs = []
    for fp in glob.glob(os.path.join(data_dir, "*.docx")):
        docs.append({"text": load_docx(fp), "source": os.path.basename(fp)})
    for fp in glob.glob(os.path.join(data_dir, "*.txt")):
        docs.append({"text": load_txt(fp), "source": os.path.basename(fp)})
    for fp in glob.glob(os.path.join(data_dir, "*.pdf")):
        from pypdf import PdfReader
        reader = PdfReader(fp)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        docs.append({"text": text, "source": os.path.basename(fp)})
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]


def ingest():
    print("Loading documents...")
    documents = load_all_documents(DATA_DIR)
    if not documents:
        raise FileNotFoundError(f"No .docx/.txt/.pdf found in {DATA_DIR}")

    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Fresh collection each run
    try:
        client.delete_collection("sanskrit_rag")
    except Exception:
        pass
    collection = client.create_collection("sanskrit_rag", embedding_function=embed_fn)

    all_chunks, all_ids, all_metas = [], [], []
    for doc in documents:
        chunks = chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{doc['source']}_{i}")
            all_metas.append({"source": doc["source"], "chunk_index": i})

    print(f"Indexing {len(all_chunks)} chunks from {len(documents)} document(s)...")
    # Batch upsert (ChromaDB limit: 5000 per call)
    batch = 500
    for i in range(0, len(all_chunks), batch):
        collection.add(
            documents=all_chunks[i:i+batch],
            ids=all_ids[i:i+batch],
            metadatas=all_metas[i:i+batch],
        )

    print("Ingestion complete. Vector store saved to:", CHROMA_DIR)


if __name__ == "__main__":
    ingest()