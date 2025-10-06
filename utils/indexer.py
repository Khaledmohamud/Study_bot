import faiss
import os
import json
import numpy as np
from config import FAISS_INDEX_DIR, METADATA_FILE, EMBEDDING_DIM, TOP_K_RESULTS, EMBEDDINGS_DIR

class Indexer:
    def __init__(self):
        self.index = faiss.IndexFlatL2(EMBEDDING_DIM)
        self.text_chunks = []  # Used for in-memory lookup after query
        self.metadata = []

    def add_to_index(self, vectors, chunks, metadatas):
        """
        Adds vectors to the index along with text chunks and metadata.
        """
        self.index.add(vectors)
        self.text_chunks.extend(chunks)
        self.metadata.extend(metadatas)

    def search(self, query_vector, top_k=TOP_K_RESULTS):
        """
        Searches for the top_k most similar vectors.
        """
        distances, indices = self.index.search(query_vector, top_k)
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.text_chunks):
                results.append({
                    "chunk": self.text_chunks[idx],
                    "metadata": self.metadata[idx],
                    "distance": float(dist)
                })
        return results

    def save_index(self, course_name):
        course_dir = os.path.join(EMBEDDINGS_DIR, course_name)
        os.makedirs(course_dir, exist_ok=True)

        index_path = os.path.join(course_dir, "faiss.index")
        metadata_path = os.path.join(course_dir, "metadata.json")

        faiss.write_index(self.index, index_path)
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump({
                "chunks": self.text_chunks,
                "metadata": self.metadata
            }, f, indent=2)

        print(f"[💾] Saved FAISS index and metadata for course '{course_name}'")


    def load_index(self, course_name):

        index_path = os.path.join(EMBEDDINGS_DIR, course_name, "faiss.index")
        metadata_path = os.path.join(EMBEDDINGS_DIR, course_name, "metadata.json")

        if not os.path.exists(index_path) or not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Missing index or metadata for course: {course_name}")

        self.index = faiss.read_index(index_path)

        with open(metadata_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.text_chunks = data["chunks"]
            self.metadata = data["metadata"]

