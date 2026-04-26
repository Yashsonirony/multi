from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from .config import FACE_INPUT_SIZE, MAX_IMAGES_PER_IDENTITY, MIN_IMAGES_PER_IDENTITY


def iter_lfw_identities(dataset_dir: Path) -> Dict[str, List[Path]]:
    data = {}
    for person_dir in sorted(dataset_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        images = sorted(person_dir.glob("*.jpg"))[:MAX_IMAGES_PER_IDENTITY]
        if len(images) >= MIN_IMAGES_PER_IDENTITY:
            data[person_dir.name] = images
    return data


def crop_and_resize(frame_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, FACE_INPUT_SIZE, interpolation=cv2.INTER_AREA)
    return rgb


def build_face_embedding_dataset(dataset_dir, detector, embedder):
    embeddings = []
    labels = []
    skipped = 0

    identities = iter_lfw_identities(dataset_dir)
    for identity, image_paths in tqdm(identities.items(), desc="Processing identities"):
        for p in image_paths:
            img = cv2.imread(str(p))
            if img is None:
                skipped += 1
                continue
            det = detector.detect_largest_face(img)
            if det is None:
                skipped += 1
                continue
            x1, y1, x2, y2, _ = det
            face = crop_and_resize(img, (x1, y1, x2, y2))
            if face is None:
                skipped += 1
                continue
            emb = embedder.embed(face)
            embeddings.append(emb)
            labels.append(identity)

    return np.array(embeddings, dtype=np.float32), np.array(labels), skipped

