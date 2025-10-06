from sentence_transformers import SentenceTransformer
import numpy as np
from config import EMBEDDING_MODEL_NAME

class Embedder:
    def __init__(self, model_name=EMBEDDING_MODEL_NAME):
        print(f"[INFO] Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def encode(self, texts, batch_size=32, normalize=True):
        """
        Encodes a list of strings into vector embeddings.
        Returns a NumPy array of float32 shape (N, D)
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=normalize
        )
        return np.array(embeddings).astype('float32')
