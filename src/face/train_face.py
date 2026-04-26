import numpy as np
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # Allows direct execution: python src/face/train_face.py
    from src.face.config import (
        ARTIFACT_DIR,
        DETECTION_CONFIDENCE,
        EMBEDDING_DB_PATH,
        FACE_DATASET_DIR,
        FACE_MODEL_PATH,
        FACE_PROTO_PATH,
    )
    from src.face.detector import OpenCVFaceDetector
    from src.face.embedder import FaceNetEmbedder
    from src.face.preprocess import build_face_embedding_dataset
else:
    from .config import (
        ARTIFACT_DIR,
        DETECTION_CONFIDENCE,
        EMBEDDING_DB_PATH,
        FACE_DATASET_DIR,
        FACE_MODEL_PATH,
        FACE_PROTO_PATH,
    )
    from .detector import OpenCVFaceDetector
    from .embedder import FaceNetEmbedder
    from .preprocess import build_face_embedding_dataset


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    detector = OpenCVFaceDetector(
        proto_path=FACE_PROTO_PATH,
        model_path=FACE_MODEL_PATH,
        conf_threshold=DETECTION_CONFIDENCE,
    )
    embedder = FaceNetEmbedder()

    embeddings, labels, skipped = build_face_embedding_dataset(FACE_DATASET_DIR, detector, embedder)
    if len(embeddings) == 0:
        raise RuntimeError("No embeddings were generated. Check dataset path and detector threshold.")
    
    # Load old DB with error handling
    try:
        old = np.load(EMBEDDING_DB_PATH, allow_pickle=True)
    except FileNotFoundError:
        print(f"File not found: {EMBEDDING_DB_PATH}. Starting with an empty database.")
        old = {"embeddings": np.empty((0, 512)), "labels": np.array([])}

    # Append new data
    new_embeddings = embeddings
    new_labels = labels

    embeddings = np.vstack([old["embeddings"], new_embeddings])
    labels = np.concatenate([old["labels"], new_labels])

    # Save updated database
    np.savez_compressed(EMBEDDING_DB_PATH, embeddings=embeddings, labels=labels)
    print(f"Saved embeddings: {len(embeddings)}")
    print(f"Unique identities: {len(set(labels.tolist()))}")
    print(f"Skipped images: {skipped}")
    print(f"DB path: {EMBEDDING_DB_PATH}")


if __name__ == "__main__":
    main()

