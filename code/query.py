# import chromadb
# from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
# from llama_cpp import Llama
# from config import CHROMA_DIR, EMBED_MODEL, TOP_K, LLM_MODEL_PATH, MAX_TOKENS, TEMPERATURE


# def load_retriever():
#     embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
#     client = chromadb.PersistentClient(path=CHROMA_DIR)
#     collection = client.get_collection("sanskrit_rag", embedding_function=embed_fn)
#     return collection


# def retrieve(collection, query: str, top_k: int = TOP_K) -> list[str]:
#     results = collection.query(query_texts=[query], n_results=top_k)
#     return results["documents"][0]  # list of chunk strings


# def build_prompt(context_chunks: list[str], query: str) -> str:
#     context = "\n\n---\n\n".join(context_chunks)
#     return (
#         f"<|system|>\nUse the context below to answer the question. "
#         f"Be concise and direct.\n\nContext:\n{context}\n</s>\n"
#         f"<|user|>\n{query}\n</s>\n"
#         f"<|assistant|>\n"
#     )

# def load_llm():
#     print("Loading LLM (CPU only)...")
#     return Llama(
#         model_path=LLM_MODEL_PATH,
#         n_ctx=2048,
#         n_threads=4,       # adjust to your CPU core count
#         n_gpu_layers=0,    # CPU only
#         verbose=False,
#     )


# def answer(llm, prompt: str) -> str:
#     output = llm(
#         prompt,
#         max_tokens=MAX_TOKENS,
#         temperature=TEMPERATURE,
#         repeat_penalty=1.3, 
#         stop=["</s>", "<|user|>"],
#     )
#     return output["choices"][0]["text"].strip()


# def run_query_loop():
#     collection = load_retriever()
#     llm = load_llm()
#     print("\nSanskrit RAG ready. Type your query (or 'quit' to exit).\n")

#     while True:
#         query = input("Query: ").strip()
#         if query.lower() in ("quit", "exit", "q"):
#             break
#         if not query:
#             continue

#         chunks = retrieve(collection, query)
#         print(f"\n[Retrieved {len(chunks)} chunks]")

#         prompt = build_prompt(chunks, query)
#         response = answer(llm, prompt)
#         print(f"\nAnswer:\n{response}\n")
#         print("-" * 60)


# if __name__ == "__main__":
#     run_query_loop()

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from llama_cpp import Llama
from config import CHROMA_DIR, EMBED_MODEL, TOP_K, LLM_MODEL_PATH, MAX_TOKENS


def load_retriever():
    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection("sanskrit_rag", embedding_function=embed_fn)
    return collection


def retrieve(collection, query: str, top_k: int = TOP_K) -> list[str]:
    results = collection.query(query_texts=[query], n_results=top_k)
    return results["documents"][0]


def build_prompt(context_chunks: list[str], query: str) -> str:
    context = "\n\n".join(
        f"[Chunk {i+1}]: {chunk}" for i, chunk in enumerate(context_chunks)
    )
    # Prompt is fully in English to avoid TinyLlama Devanagari confusion
    return f"""Below are excerpts from Sanskrit documents (with English mixed in):

{context}

Based only on the excerpts above, answer this question in English:
{query}

Answer:"""


def load_llm():
    print("Loading LLM (CPU only)...")
    return Llama(
        model_path=LLM_MODEL_PATH,
        n_ctx=2048,
        n_threads=4,
        n_gpu_layers=0,
        verbose=False,
    )


def answer(llm, prompt: str) -> str:
    output = llm(
        prompt,
        max_tokens=300,
        temperature=0.1,
        repeat_penalty=1.3,
        stop=["Question:", "Based only", "Below are", "\n\n\n"],
    )
    return output["choices"][0]["text"].strip()


def run_query_loop():
    collection = load_retriever()
    llm = load_llm()
    print("\nSanskrit RAG ready. Type your query (or 'quit' to exit).")
    print("Tip: query in Sanskrit for retrieval, answer will be in English.\n")

    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        chunks = retrieve(collection, query)
        print(f"\n[Retrieved {len(chunks)} chunks]")

        # For LLM prompt, also accept English translation of query
        english_query = input("Translate your query to English (or press Enter to use as-is): ").strip()
        if not english_query:
            english_query = query

        prompt = build_prompt(chunks, english_query)
        response = answer(llm, prompt)
        print(f"\nAnswer:\n{response}\n")
        print("-" * 60)


if __name__ == "__main__":
    run_query_loop()