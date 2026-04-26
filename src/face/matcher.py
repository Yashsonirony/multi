import numpy as np


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(np.dot(vec_a, vec_b) / ((np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) + 1e-8))


def predict_identity(query_embedding: np.ndarray, db_embeddings: np.ndarray, db_labels: np.ndarray):
    sims = db_embeddings @ query_embedding
    best_idx = int(np.argmax(sims))
    return db_labels[best_idx], float(sims[best_idx])

