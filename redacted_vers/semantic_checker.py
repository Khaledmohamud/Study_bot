import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
import spacy
from utils.indexer import Indexer

class SemanticChecker:
    def __init__(self, course_name, model_name="sentence-transformers/all-MiniLM-L6-v2", threshold=0.9):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.threshold = threshold
        self.indexer = Indexer()
        self.indexer.load_index(course_name)
        self.course_vectors = np.array(self.indexer.index.reconstruct_n(0, self.indexer.index.ntotal))

        # ✅ Normalize course vectors
        norms = np.linalg.norm(self.course_vectors, axis=1, keepdims=True)
        self.course_vectors = self.course_vectors / norms

        # ✅ Load spaCy for POS tagging
        self.spacy = spacy.load("en_core_web_sm")

    def get_token_embeddings(self, query):
        inputs = self.tokenizer(query, return_tensors='pt', truncation=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        token_embeddings = outputs.last_hidden_state.squeeze(0)
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        return list(zip(tokens, token_embeddings))

    def compute_similarity(self, token_vec):
        token_vec = token_vec.detach().numpy().astype('float32')
        token_vec /= np.linalg.norm(token_vec) + 1e-8  # ✅ Normalize token vector
        similarities = np.inner(self.course_vectors, token_vec)
        return float(np.max(similarities))

    def check_query(self, query):
        # ✅ Step 1: Use spaCy to extract important words by POS
        doc = self.spacy(query)
        important_words = {token.text.lower() for token in doc if token.pos_ in {"NOUN", "VERB", "ADJ"}}

        # ✅ Step 2: Tokenize and embed the query
        token_data = self.get_token_embeddings(query)
        covered = 0
        valid_token_count = 0

        for token, vector in token_data:
            plain_token = token.lower().strip("#▁")

            # ✅ Only count if it's one of the important content words
            if plain_token not in important_words:
                continue

            sim_score = self.compute_similarity(vector)
            print(f"[🔎] Token '{plain_token}' → similarity: {sim_score:.2f}")
            valid_token_count += 1

            if sim_score >= self.threshold:
                covered += 1

        if valid_token_count == 0:
            # 🧠 Fallback: Check overall semantic alignment of full query
            print("[⚠️] No matched tokens. Trying fallback check on full sentence.")
            full_data = self.get_token_embeddings(query)
            scores = [self.compute_similarity(vec) for _, vec in full_data]
            avg_score = sum(scores) / len(scores)
            print(f"[🧠] Fallback query average similarity: {avg_score:.2f}")
            return 1.0 if avg_score >= self.threshold else 0.0

        coverage = covered / valid_token_count
        return coverage

