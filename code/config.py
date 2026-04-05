import os

# Paths
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_store")

# Chunking
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Retrieval
TOP_K = 3

# Embedding model (multilingual, CPU-friendly, handles Devanagari)
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# LLM — download TinyLlama GGUF and set path here
# Download from: https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF
LLM_MODEL_PATH = os.path.join(os.path.dirname(__file__), "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")

# Generation
MAX_TOKENS = 512
TEMPERATURE = 0.1