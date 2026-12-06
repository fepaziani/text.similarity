"""Group Portuguese documents by meaning.

Each .txt file becomes a spaCy document vector. The vectors are clustered with
Ward linkage, and the number of groups is the one with the best silhouette
score. Outputs: clusters.csv, silhouette.csv and dendrogram.png.

    python cluster_documents.py --input sample_data/docs --out results
    python cluster_documents.py --input sample_data/docs --truth sample_data/labels.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spacy
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score


def load_texts(folder: Path) -> tuple[list[str], list[str]]:
    files = sorted(folder.rglob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files under {folder}")
    return [f.name for f in files], [f.read_text(encoding="utf-8") for f in files]


def doc_vector(doc) -> np.ndarray:
    """Average of the content words only. Stop words, numbers and punctuation
    are shared by every document and pull all the vectors together."""
    words = [t.vector for t in doc if t.is_alpha and not t.is_stop and t.has_vector]
    return np.mean(words, axis=0) if words else doc.vector


def embed(nlp, texts: list[str]) -> tuple[np.ndarray, list]:
    docs = list(nlp.pipe(texts))
    vectors = np.array([doc_vector(d) for d in docs])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise SystemExit("Some documents have no word vectors; use a model with vectors (md or lg).")
    return vectors / norms, docs


def best_k(Z, vectors: np.ndarray, max_k: int) -> tuple[int, list[tuple[int, float]]]:
    scores = []
    for k in range(2, min(max_k, len(vectors) - 1) + 1):
        labels = fcluster(Z, k, criterion="maxclust")
        if len(set(labels)) > 1:
            scores.append((k, float(silhouette_score(vectors, labels, metric="cosine"))))
    k = max(scores, key=lambda s: s[1])[0]
    return k, scores


def top_terms(docs, labels, n: int = 5) -> dict[int, list[str]]:
    counts: dict[int, Counter] = {}
    for doc, label in zip(docs, labels):
        words = [t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop and len(t) > 2]
        counts.setdefault(int(label), Counter()).update(words)
    return {k: [w for w, _ in c.most_common(n)] for k, c in sorted(counts.items())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument("--model", default="pt_core_news_md")
    parser.add_argument("--max-k", default=15, type=int)
    parser.add_argument("--truth", type=Path, help="optional CSV with file,topic to score the result")
    args = parser.parse_args()

    names, texts = load_texts(args.input)
    nlp = spacy.load(args.model)
    vectors, docs = embed(nlp, texts)

    Z = linkage(vectors, method="ward")
    k, scores = best_k(Z, vectors, args.max_k)
    labels = fcluster(Z, k, criterion="maxclust")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "clusters.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("file", "cluster"), *zip(names, labels.tolist())])
    with open(args.out / "silhouette.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("k", "silhouette"), *[(kk, round(s, 4)) for kk, s in scores]])

    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(Z, labels=names, leaf_rotation=90, leaf_font_size=7, ax=ax, color_threshold=Z[-k + 1, 2])
    ax.axhline(Z[-k + 1, 2], color="#B33", linestyle="--", linewidth=1)
    ax.set_title(f"{len(names)} documents, {k} groups chosen by silhouette score")
    ax.set_ylabel("Ward distance")
    fig.tight_layout()
    fig.savefig(args.out / "dendrogram.png", dpi=150)

    print(f"{len(names)} documents -> {k} groups (silhouette {dict(scores)[k]:.3f})")
    for cluster, words in top_terms(docs, labels).items():
        size = int((labels == cluster).sum())
        print(f"  group {cluster} ({size} docs): {', '.join(words)}")
    if args.truth:
        truth = {row["file"]: row["topic"] for row in csv.DictReader(open(args.truth, encoding="utf-8"))}
        ari = adjusted_rand_score([truth[n] for n in names], labels)
        print(f"Adjusted Rand index against {args.truth.name}: {ari:.3f}")


if __name__ == "__main__":
    main()
