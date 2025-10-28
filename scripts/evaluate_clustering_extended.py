#!/usr/bin/env python3
"""
evaluate_clustering_extended.py

Compares multiple clustering outputs (Excel files) and evaluates:
  - Label distributions
  - Silhouette Scores (recomputed using TF-IDF)
  - Pairwise ARI / NMI scores
  - ARI & NMI heatmaps

Usage (PowerShell friendly):
  python scripts/evaluate_clustering_extended.py `
    --inputs outputs/output_kmeans_with_seed.xlsx outputs/output_lda_with_seed.xlsx outputs/output_dbscan_with_seed.xlsx outputs/output_gmm_with_seed.xlsx `
    --name-map data\name_map.json `
    --output outputs/eval_summary_extended.json `
    --recompute-tfidf
"""

import argparse
import json
import os
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
import matplotlib.pyplot as plt


# ------------------- Utility Functions -------------------
def load_name_map(arg):
    """Accept either a path to a JSON file or a JSON string."""
    if not arg:
        return {}
    if os.path.exists(arg):
        with open(arg, "r", encoding="utf-8") as f:
            return json.load(f)
    try:
        return json.loads(arg)
    except Exception as e:
        raise ValueError(f"--name-map must be a path or valid JSON string. Error: {e}")


def infer_labels_column(df):
    """Try to find a likely cluster label column."""
    candidates = [
        "Cluster_Label", "Cluster_ID", "Topic_ID", "cluster_id",
        "cluster_label", "label", "labels"
    ]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: numeric column with few uniques
    for c in df.columns:
        s = df[c]
        if s.dtype.kind in "iuf" and s.nunique() < 500:
            return c
    return None


def get_summary_column(df):
    """Find the best column containing text for TF-IDF."""
    for c in ["summary", "case_summary", "case_title", "Summary", "text"]:
        if c in df.columns:
            return c
    return None


# ------------------- Main Evaluation -------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="List of Excel files to compare")
    parser.add_argument("--name-map", default=None, help="Path or JSON mapping file->short name")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--recompute-tfidf", action="store_true", help="Recompute TF-IDF for Silhouette score")
    parser.add_argument("--tfidf-max-features", type=int, default=2000)
    parser.add_argument("--tfidf-ngram-range", type=str, default="1,2")
    args = parser.parse_args()

    name_map = load_name_map(args.name_map)
    files = args.inputs

    results = {}
    all_labels = {}
    silhouette_scores = {}
    summaries_for_tfidf = {}

    for f in files:
        if not os.path.exists(f):
            raise FileNotFoundError(f"Missing input file: {f}")
        df = pd.read_excel(f)
        short = name_map.get(f, os.path.basename(f))

        label_col = infer_labels_column(df)
        summary_col = get_summary_column(df)
        n_records = len(df)
        n_clusters = df[label_col].nunique() if label_col else None

        # store info
        results[short] = {
            "path": f,
            "records": n_records,
            "label_col": label_col,
            "summary_col": summary_col,
            "unique_labels": n_clusters,
            "label_distribution": Counter(df[label_col].fillna("NA")) if label_col else None
        }

        all_labels[short] = df[label_col].fillna("NA").astype(str).tolist() if label_col else None
        if args.recompute_tfidf and summary_col:
            summaries_for_tfidf[short] = df[summary_col].fillna("").astype(str).tolist()

    # --- TF-IDF Silhouette computation ---
    if args.recompute_tfidf:
        for short, texts in summaries_for_tfidf.items():
            labels = all_labels[short]
            if labels and len(set(labels)) > 1:
                ng = tuple(map(int, args.tfidf_ngram_range.split(",")))
                vec = TfidfVectorizer(max_features=args.tfidf_max_features, ngram_range=ng)
                X = vec.fit_transform(texts)
                labs = LabelEncoder().fit_transform(labels)
                try:
                    sil = silhouette_score(X, labs, metric="cosine")
                    silhouette_scores[short] = round(float(sil), 4)
                except Exception as e:
                    silhouette_scores[short] = None
            else:
                silhouette_scores[short] = None

    # --- Pairwise ARI/NMI ---
    pairwise = {}
    for i, f1 in enumerate(files):
        short1 = name_map.get(f1, os.path.basename(f1))
        for j, f2 in enumerate(files):
            if j <= i:
                continue
            short2 = name_map.get(f2, os.path.basename(f2))
            labs1 = all_labels[short1]
            labs2 = all_labels[short2]
            if labs1 is None or labs2 is None or len(labs1) != len(labs2):
                pairwise[f"{short1}↔{short2}"] = {"ari": None, "nmi": None}
                continue
            ari = adjusted_rand_score(labs1, labs2)
            nmi = normalized_mutual_info_score(labs1, labs2)
            pairwise[f"{short1}↔{short2}"] = {
                "ari": round(float(ari), 4),
                "nmi": round(float(nmi), 4)
            }

    # --- Heatmap ---
    shorts = [name_map.get(f, os.path.basename(f)) for f in files]
    n = len(shorts)
    ari_mat = np.full((n, n), np.nan)
    nmi_mat = np.full((n, n), np.nan)

    for i in range(n):
        for j in range(n):
            if i == j:
                ari_mat[i, j] = 1
                nmi_mat[i, j] = 1
            else:
                key = f"{shorts[min(i, j)]}↔{shorts[max(i, j)]}"
                if key in pairwise:
                    ari_mat[i, j] = pairwise[key]["ari"] or 0
                    nmi_mat[i, j] = pairwise[key]["nmi"] or 0

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, title, cmap in zip(
        axes, [ari_mat, nmi_mat], ["Adjusted Rand Index", "Normalized Mutual Info"], ["viridis", "plasma"]
    ):
        im = ax.imshow(mat, vmin=0, vmax=1, cmap=cmap)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(shorts, rotation=45, ha="right")
        ax.set_yticklabels(shorts)
        ax.set_title(title)
        for (i, j), val in np.ndenumerate(mat):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white", fontsize=8)
    plt.tight_layout()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap_path = out_path.with_name(out_path.stem + "_heatmap.png")
    plt.savefig(heatmap_path, dpi=150)
    plt.close(fig)

    # --- Save JSON summary ---
    summary = {
        "files": results,
        "silhouette_scores": silhouette_scores,
        "pairwise_metrics": pairwise
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Extended evaluation summary saved to {out_path}")
    print(f"📊 Heatmap saved to {heatmap_path}\n")


if __name__ == "__main__":
    main()
