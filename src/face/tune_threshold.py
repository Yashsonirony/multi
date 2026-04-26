import argparse
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

if __package__ is None or __package__ == "":
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.face.config import EMBEDDING_DB_PATH, THRESHOLD_PATH
    from src.face.matcher import cosine_similarity
else:
    from .config import EMBEDDING_DB_PATH, THRESHOLD_PATH
    from .matcher import cosine_similarity


def _exhaustive_pairs(embeddings, labels, n):
    pos_scores = []
    neg_scores = []
    for i, j in itertools.combinations(range(n), 2):
        s = cosine_similarity(embeddings[i], embeddings[j])
        if labels[i] == labels[j]:
            pos_scores.append(s)
        else:
            neg_scores.append(s)
    return pos_scores, neg_scores


def _sample_pairs(embeddings, labels, max_pos, max_neg, seed):
    rng = np.random.default_rng(seed)
    n = len(embeddings)
    by_label = defaultdict(list)
    for idx, lab in enumerate(labels):
        by_label[lab].append(idx)
    multi = [idxs for idxs in by_label.values() if len(idxs) >= 2]
    if not multi:
        raise SystemExit("No identity has 2+ embeddings; cannot sample positive pairs.")

    pos_scores = []
    attempts = 0
    max_attempts = max(max_pos * 20, 10_000)
    while len(pos_scores) < max_pos and attempts < max_attempts:
        attempts += 1
        idxs = multi[int(rng.integers(0, len(multi)))]
        a, b = rng.choice(np.asarray(idxs, dtype=np.int64), size=2, replace=False)
        pos_scores.append(cosine_similarity(embeddings[a], embeddings[b]))

    neg_scores = []
    attempts = 0
    max_attempts = max(max_neg * 50, 10_000)
    while len(neg_scores) < max_neg and attempts < max_attempts:
        attempts += 1
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if i == j or labels[i] == labels[j]:
            continue
        neg_scores.append(cosine_similarity(embeddings[i], embeddings[j]))

    if len(neg_scores) < max_neg // 10:
        raise SystemExit("Too few negative pairs sampled; try increasing --max-neg or --seed.")

    return pos_scores, neg_scores


def parse_args():
    p = argparse.ArgumentParser(description="Tune cosine acceptance threshold from pair scores")
    p.add_argument(
        "--full",
        action="store_true",
        help="Score every pair (slow for large embedding DBs)",
    )
    p.add_argument("--max-pos", type=int, default=100_000, help="Max positive pairs when sampling")
    p.add_argument("--max-neg", type=int, default=100_000, help="Max negative pairs when sampling")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--exhaustive-max-pairs",
        type=int,
        default=400_000,
        help="Use exhaustive mode when total pairs are at most this many (unless --full)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    data = np.load(EMBEDDING_DB_PATH, allow_pickle=True)
    embeddings = data["embeddings"]
    labels = data["labels"]

    n = len(embeddings)
    total_pairs = n * (n - 1) // 2
    use_exhaustive = args.full or total_pairs <= args.exhaustive_max_pairs

    if use_exhaustive:
        pos_scores, neg_scores = _exhaustive_pairs(embeddings, labels, n)
        mode = "exhaustive"
    else:
        pos_scores, neg_scores = _sample_pairs(
            embeddings, labels, args.max_pos, args.max_neg, args.seed
        )
        mode = f"sampled (seed={args.seed}, max_pos={args.max_pos}, max_neg={args.max_neg})"

    y_true = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
    y_score = np.array(pos_scores + neg_scores)

    best_t = 0.6
    best_f1 = -1.0
    for t in np.linspace(0.3, 0.95, 131):
        y_pred = (y_score >= t).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)

    THRESHOLD_PATH.write_text(f"{best_t:.4f}", encoding="utf-8")
    print(f"Mode: {mode}")
    print(f"Total embeddings: {n}")
    if not use_exhaustive:
        print(f"Total possible pairs (if exhaustive): {total_pairs}")
    print(f"Positive pairs: {len(pos_scores)}")
    print(f"Negative pairs: {len(neg_scores)}")
    print(f"Best threshold: {best_t:.4f}")
    print(f"Best F1: {best_f1:.4f}")
    print(f"Saved: {THRESHOLD_PATH}")


if __name__ == "__main__":
    main()

