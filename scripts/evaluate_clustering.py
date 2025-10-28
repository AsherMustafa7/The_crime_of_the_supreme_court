#!/usr/bin/env python3
"""
scripts/evaluate_clustering.py

Compare multiple clustering outputs (e.g. KMeans, LDA, DBSCAN, GMM).
Prints per-method statistics (all labels + counts), computes optional silhouette
scores (requires feature matrix OR will TF-IDF summaries), and computes pairwise
agreement metrics (Adjusted Rand Index, Normalized Mutual Info).

Usage example (PowerShell safe):
    python scripts/evaluate_clustering.py ^
      --inputs outputs/output_kmeans_with_seed.xlsx outputs/output_lda_with_seed.xlsx outputs/output_dbscan_with_seed.xlsx outputs/output_gmm_with_seed.xlsx ^
      --name-map-file data/name_map.json ^
      --feature-matrix data/features.npy ^
      --output outputs/eval_summary.json
"""

import argparse
import json
import pandas as pd
from collections import Counter, defaultdict
import numpy as np
import sys
import os
import math

# optional ML imports
try:
    from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:
    silhouette_score = None
    adjusted_rand_score = None
    normalized_mutual_info_score = None
    TfidfVectorizer = None

# ---------------- Helper functions ----------------
def load_excel_clusters(path):
    """Load Excel and attempt to find cluster/label/identifier columns."""
    df = pd.read_excel(path)
    cols_lower = {c.lower(): c for c in df.columns}
    # tries for cluster id columns
    cluster_col = None
    for cand in ("cluster_id", "cluster", "topic_id", "topic", "kmeans_label", "lda_label"):
        if cand in cols_lower:
            cluster_col = cols_lower[cand]
            break
    # fallback: any column containing 'cluster' or 'topic'
    if not cluster_col:
        for c in df.columns:
            if "cluster" in c.lower() or "topic" in c.lower():
                cluster_col = c
                break
    # label col (seed labels)
    label_col = None
    for cand in ("cluster_label", "label", "topic_label"):
        if cand in cols_lower:
            label_col = cols_lower[cand]
            break
    if not label_col:
        for c in df.columns:
            if "label" in c.lower() and "cluster" not in c.lower():
                label_col = c
                break
    # identifiers to align across files
    id_col = None
    for cand in ("file_name", "case_title", "doc_id", "id", "file", "id_row"):
        if cand in cols_lower:
            id_col = cols_lower[cand]
            break
    # summaries (for optional TF-IDF)
    summary_col = None
    for cand in ("summary", "case_summary", "case_title"):
        if cand in cols_lower:
            summary_col = cols_lower[cand]
            break
    return df, cluster_col, label_col, id_col, summary_col

def describe_labels_all(df, label_col):
    """Return counts for all labels sorted descending."""
    if not label_col or label_col not in df.columns:
        return {}
    cnt = Counter(df[label_col].fillna("unlabeled").astype(str))
    return dict(cnt.most_common())

def safe_to_numeric_cluster(series):
    """Map arbitrary cluster values (str or numeric) to consecutive ints and return mapping."""
    vals = list(pd.Series(series).fillna("nan").astype(str).tolist())
    mapping = {}
    numeric = []
    for v in vals:
        if v not in mapping:
            mapping[v] = len(mapping)
        numeric.append(mapping[v])
    return np.array(numeric), mapping

def safe_silhouette(X, labels, metric="cosine"):
    """
    Compute silhouette safely.
    - X: matrix (sparse/dense) length == len(labels)
    - labels: array-like, may contain -1 for noise (these are removed)
    - metric: 'cosine' or 'euclidean' — using 'cosine' by default for TF-IDF
    Returns (score_or_None, note)
    """
    if silhouette_score is None:
        return None, "sklearn.metrics not available"

    labels = np.asarray(labels)
    if labels.shape[0] != (X.shape[0] if hasattr(X, "shape") else len(X)):
        return None, f"len_mismatch_labels_vs_features ({labels.shape[0]} vs {getattr(X, 'shape', (len(X),))[0]})"

    # remove noise labels -1 (DBSCAN)
    mask = labels != "-1" if labels.dtype.type is np.str_ else labels != -1
    if mask.sum() == 0:
        return None, "all_noise"
    labels_sub = labels[mask]
    # convert to numeric ints
    labels_sub_num, _ = safe_to_numeric_cluster(labels_sub)
    unique = np.unique(labels_sub_num)
    if unique.size < 2:
        return None, "need >=2 clusters (after removing noise)"
    # ensure each cluster has at least 2 samples
    for u in unique:
        if np.sum(labels_sub_num == u) < 2:
            return None, "cluster_with_singleton"

    try:
        # silhouette_score accepts sparse too; prefer cosine for TF-IDF
        sc = silhouette_score(X[mask] if hasattr(X, '__getitem__') else X, labels_sub_num, metric=metric)
        return float(round(float(sc), 4)), None
    except Exception as e:
        # try fallback: dense + cosine
        try:
            arr = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
            sc = silhouette_score(arr[mask], labels_sub_num, metric=metric)
            return float(round(float(sc), 4)), None
        except Exception as e2:
            return None, f"silhouette_error:{e} | fallback_err:{e2}"

def pairwise_agreement(metrics_map):
    """Compute ARI and NMI pairwise across provided label arrays (dict name->numeric labels)."""
    if adjusted_rand_score is None or normalized_mutual_info_score is None:
        return {"error": "sklearn.metrics not available"}
    names = list(metrics_map.keys())
    res = {}
    for i, a in enumerate(names):
        for b in names[i+1:]:
            la = metrics_map[a]
            lb = metrics_map[b]
            # length check
            if len(la) != len(lb):
                res[f"{a}↔{b}"] = {"ari": None, "nmi": None, "note": "length_mismatch"}
                continue
            try:
                ari = adjusted_rand_score(la, lb)
                nmi = normalized_mutual_info_score(la, lb)
                res[f"{a}↔{b}"] = {"ari": round(float(ari), 4), "nmi": round(float(nmi), 4)}
            except Exception as e:
                res[f"{a}↔{b}"] = {"ari": None, "nmi": None, "error": str(e)}
    return res

def load_json_bom_safe(path):
    """Load JSON using utf-8-sig to tolerate BOM if present."""
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)

# ---------------- Main ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="List of Excel files with clustering outputs")
    parser.add_argument("--name-map", type=str, default="{}", help="JSON string mapping path->shortname")
    parser.add_argument("--name-map-file", type=str, default=None, help="Optional JSON file with mapping (recommended)")
    parser.add_argument("--feature-matrix", type=str, default=None,
                        help="Optional feature matrix (npz / npy / csv). If absent, script will attempt to TF-IDF vectorize summaries.")
    parser.add_argument("--output", required=True, help="Output summary JSON path")
    args = parser.parse_args()

    # ---- Name map ----
    if args.name_map_file:
        name_map = load_json_bom_safe(args.name_map_file)
    else:
        try:
            name_map = json.loads(args.name_map)
        except Exception as e:
            raise ValueError(f"Failed to parse --name-map JSON string: {e}\nValue was: {args.name_map!r}")

    # ---- Load dataframes and detect columns ----
    info_list = []
    for path in args.inputs:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file not found: {path}")
        df, cluster_col, label_col, id_col, summary_col = load_excel_clusters(path)
        name = name_map.get(path, os.path.basename(path))
        info_list.append({
            "path": path, "name": name, "df": df,
            "cluster_col": cluster_col, "label_col": label_col, "id_col": id_col, "summary_col": summary_col
        })

    # ---- Decide how to align rows across files ----
    common_id_col = None
    # detect if a same id_col name exists in all files
    id_cols = [info["id_col"] for info in info_list]
    if all(id_cols) and len(set([c.lower() for c in id_cols if c])) == 1:
        common_id_col = id_cols[0]

    if not common_id_col:
        lengths = [len(info["df"]) for info in info_list]
        if len(set(lengths)) == 1:
            align_mode = "index"
        else:
            align_mode = "best-effort"
    else:
        align_mode = "id"

    # Prepare a merged frame of cluster assignments aligned
    merged = None
    if align_mode == "id":
        merged = None
        for info in info_list:
            df = info["df"]
            col = info["cluster_col"] or "_CLUSTER_NONE_"
            df_local = df.copy()
            if info["cluster_col"] is None:
                df_local["_CLUSTER_NONE_"] = pd.Series(["unlabeled"] * len(df_local), index=df_local.index)
            src = df_local[[info["id_col"], col]].rename(columns={info["id_col"]: "align_id", col: f"cluster__{info['name']}"})
            if merged is None:
                merged = src
            else:
                merged = merged.merge(src, on="align_id", how="inner")
        if merged is None:
            raise RuntimeError("Failed to align by id columns.")
    elif align_mode == "index":
        merged = pd.DataFrame(index=range(len(info_list[0]["df"])))
        for info in info_list:
            df = info["df"].reset_index(drop=True)
            col = info["cluster_col"]
            if col is None:
                merged[f"cluster__{info['name']}"] = ["unlabeled"] * len(df)
            else:
                merged[f"cluster__{info['name']}"] = df[col].astype(str)
        # also carry an align_id as stringified index for reference
        merged["align_id"] = merged.index.astype(str)
    else:
        # best-effort fallback: align by index for the smallest common prefix
        print("⚠️ Could not confidently align by id or index. Falling back to index alignment (truncated to min length).", file=sys.stderr)
        min_len = min(len(info["df"]) for info in info_list)
        merged = pd.DataFrame(index=range(min_len))
        for info in info_list:
            df = info["df"].reset_index(drop=True)
            col = info["cluster_col"]
            if col is None:
                merged[f"cluster__{info['name']}"] = ["unlabeled"] * min_len
            else:
                merged[f"cluster__{info['name']}"] = df[col].astype(str).iloc[:min_len]
        merged["align_id"] = merged.index.astype(str)

    # ---- Build aligned summaries for TF-IDF (so X rows == merged rows) ----
    aligned_summaries = None
    # Prefer using a summary column from the first info that has it, but aligned to merged rows
    # If align_mode == id we can merge summary into merged; if index/best-effort we take by position
    if align_mode == "id":
        # attempt to attach summary from the same file that provided the align id (prefer first info that has summary_col)
        aligned_summaries = None
        for info in info_list:
            sc = info["summary_col"]
            if sc and sc in info["df"].columns:
                # take this file, get (align_id, summary) and merge
                df_local = info["df"].copy()
                df_local = df_local.rename(columns={info["id_col"]: "align_id", sc: f"summary__{info['name']}"})
                merged = merged.merge(df_local[["align_id", f"summary__{info['name']}"]], on="align_id", how="left")
                aligned_summaries = merged[f"summary__{info['name']}"].fillna("").astype(str).tolist()
                break
        if aligned_summaries is None:
            # try any id-bearing file's 'case_title' as a fallback
            for info in info_list:
                if "case_title" in info["df"].columns:
                    df_local = info["df"].copy().rename(columns={info["id_col"]: "align_id", "case_title": "summary_fallback"})
                    merged = merged.merge(df_local[["align_id", "summary_fallback"]], on="align_id", how="left")
                    aligned_summaries = merged["summary_fallback"].fillna("").astype(str).tolist()
                    break
    else:
        # index/best-effort: take summaries from the first file that has a summary_col and use top-N rows matching merged
        aligned_summaries = None
        for info in info_list:
            sc = info["summary_col"]
            if sc and sc in info["df"].columns:
                s_series = info["df"][sc].fillna("").astype(str).reset_index(drop=True)
                aligned_summaries = s_series.iloc[: merged.shape[0]].tolist()
                break
        if aligned_summaries is None:
            # fallback to case_title
            for info in info_list:
                if "case_title" in info["df"].columns:
                    s_series = info["df"]["case_title"].fillna("").astype(str).reset_index(drop=True)
                    aligned_summaries = s_series.iloc[: merged.shape[0]].tolist()
                    break

    # ---- Optional: load or build feature matrix ----
    X = None
    feat_note = None
    if args.feature_matrix:
        fm = args.feature_matrix
        if not os.path.exists(fm):
            print(f"⚠️ feature-matrix specified but file not found: {fm}", file=sys.stderr)
        else:
            try:
                if fm.endswith(".npy"):
                    X = np.load(fm)
                elif fm.endswith(".npz"):
                    npz = np.load(fm)
                    # try common keys
                    if "arr_0" in npz:
                        X = npz["arr_0"]
                    else:
                        # pick first array found
                        X = next((npz[k] for k in npz.files), None)
                elif fm.endswith(".csv"):
                    X = np.loadtxt(fm, delimiter=",")
                else:
                    X = np.load(fm)
                feat_note = f"loaded_from:{fm}"
            except Exception as e:
                print(f"⚠️ Failed to load feature matrix: {e}", file=sys.stderr)
                X = None

    # If X is None, and we have aligned_summaries, compute TF-IDF on them
    if X is None:
        if TfidfVectorizer is None:
            feat_note = "no_sklearn_no_features"
        else:
            if aligned_summaries is None:
                feat_note = "no_summaries_found_for_aligned_rows"
            else:
                try:
                    vec = TfidfVectorizer(max_features=2000, ngram_range=(1,2))
                    X = vec.fit_transform(aligned_summaries)  # sparse matrix, rows == merged rows
                    feat_note = "tfidf_from_aligned_summaries"
                except Exception as e:
                    feat_note = f"tfidf_error:{e}"

    # ---- Per-method stats and silhouette ----
    summary_out = {}
    numeric_label_map_for_pairwise = {}
    for info in info_list:
        name = info["name"]
        df = info["df"]
        cluster_col = info["cluster_col"]
        label_col = info["label_col"]
        print(f"\n=== {name.upper()} ===")
        print(f"File: {info['path']}")
        print(f"Records: {len(df)}")
        # list all labels and counts (seed labels if present)
        all_labels = describe_labels_all(df, label_col)
        print(f"Unique labels (count): {len(all_labels)}")
        for lbl, cnt in all_labels.items():
            print(f"   {lbl:40s} {cnt}")
        # number of clusters (if numeric cluster column exists)
        nclusters = len(df[cluster_col].unique()) if cluster_col and cluster_col in df.columns else None
        print(f"Clusters (distinct values in cluster column): {nclusters}")

        # prepare numeric labels for pairwise metrics from merged frame if possible
        merged_col = f"cluster__{name}"
        if merged_col in merged.columns:
            arr_str = merged[merged_col].astype(str).tolist()
            numeric, mapping = safe_to_numeric_cluster(arr_str)
            numeric_label_map_for_pairwise[name] = numeric
        else:
            # fallback to df-based mapping (may not align across files)
            if cluster_col and cluster_col in df.columns:
                numeric, mapping = safe_to_numeric_cluster(df[cluster_col].astype(str).tolist())
                numeric_label_map_for_pairwise[name] = numeric
            else:
                numeric_label_map_for_pairwise[name] = np.array([])

        # silhouette: use X and merged labels if possible (ensures lengths match)
        sil_val = None
        sil_note = None
        if X is not None and f"cluster__{name}" in merged.columns:
            labels_for_sil = merged[f"cluster__{name}"].fillna("unlabeled").astype(str).tolist()
            sil_val, sil_note = safe_silhouette(X, labels_for_sil, metric="cosine")
        else:
            # If X aligns with df directly (rare), try that
            if X is not None and len(X) == len(df) and cluster_col and cluster_col in df.columns:
                labels_for_sil = df[cluster_col].astype(str).tolist()
                sil_val, sil_note = safe_silhouette(X, labels_for_sil, metric="cosine")
            else:
                sil_val = None
                sil_note = "feature_matrix_missing_or_shape_mismatch"

        print(f"Silhouette: {sil_val}  (note: {sil_note})")
        summary_out[name] = {
            "file": info["path"],
            "n_cases": len(df),
            "n_clusters": nclusters,
            "labels_counts": all_labels,
            "silhouette": sil_val,
            "silhouette_note": sil_note
        }

    # ---- Pairwise agreement metrics ----
    pairwise = pairwise_agreement(numeric_label_map_for_pairwise)
    print("\n=== Pairwise agreement (ARI / NMI) ===")
    for k, v in pairwise.items():
        print(f"{k}: {v}")
    summary_out["pairwise"] = pairwise
    summary_out["feature_note"] = feat_note

    # ---- Save summary JSON ----
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Evaluation summary saved to {args.output}")

if __name__ == "__main__":
    main()
