import os

# === Root Paths ===
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
FAILED_ENTRIES_DIR = os.path.join(DATA_DIR, 'failed_entries')

EMBEDDINGS_DIR = os.path.join(PROJECT_ROOT, 'embeddings')
FAISS_INDEX_DIR = os.path.join(EMBEDDINGS_DIR, 'faiss_index')
METADATA_FILE = os.path.join(EMBEDDINGS_DIR, 'metadata.json')

# === Logging (future use) ===
LOG_DIR = os.path.join(PROJECT_ROOT, 'logs')
os.makedirs(LOG_DIR, exist_ok=True)  # Ensure it exists for future logging

# === Model Configuration ===
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384  # Vector dimension of the model above

# === Chunking Settings ===
CHUNK_SIZE = 300  # Words per chunk
CHUNK_OVERLAP = 50  # Optional overlap between chunks

# === Search Settings ===
TOP_K_RESULTS = 3

# === File Extensions Supported ===
SUPPORTED_EXTENSIONS = ('.pdf', '.docx', '.txt')  # You can expand this
# === Admin Password =======
ADMIN_PASSWORD = "crikey123"
#==== LLM Feedback DIR =====
FEEDBACK_DIR = "feedback"
#====== Rejection Threashold =====
REJECTION_THRESHOLD = 1.5 #Beyond this distance, the model should reject prompts
#==========Training Time for the model==============
TRAINING_TIME = "03:00" #This is the time of day when the model updates
