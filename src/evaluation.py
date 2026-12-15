"""Evaluation metrics of learned cell embeddings (published states, within-tumour, neighbourhood, cell cycle).

These metrics complement the shared clustering protocol of `src/clustering.py`; they take any embedding and the
per-cell table `obs` (columns `patient`, `state4`, `state6`, `has_state_label`, `is_pure`, `cycling`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


REPRESENTATION_METRICS = (
    "ARI_state4_all",
    "NMI_state4_all",
    "ARI_state4_pure",
    "NMI_state4_pure",
    "ARI_state6_all",
    "NMI_state6_all",
    "ARI_state6_pure",
    "NMI_state6_pure",
    "ARI_within",
    "NMI_within",
    "n_tumours_within",
    "patient_mixing",
    "knn_purity_state4",
    "knn_purity_other_patients",
    "NMI_cycling",
    "NMI_state4_same_cells",
)


def cluster_kmeans(embed, k, seed=0):
    """Partition the embedding into `k` clusters (k-means, 10 initialisations) and return the labels."""
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(embed)


def agreement(pred, y):
    """Return (ARI, NMI) between two partitions."""
    return adjusted_rand_score(pred, y), normalized_mutual_info_score(pred, y)


def evaluate_published_states(embed, obs, seed=0):
    """ARI and NMI of k-means (k=4 against state4, k=6 against state6) on the annotated cells (`all`) and the
    pure cells (`pure`). Returns a dict with keys `ARI_<state>_<subset>` and `NMI_<state>_<subset>`.
    """
    out = {}
    labelled = obs["has_state_label"].to_numpy(dtype=bool)
    pure = obs["is_pure"].to_numpy(dtype=bool)
    for col, k in (("state4", 4), ("state6", 6)):
        clusters = cluster_kmeans(embed, k, seed)
        for name, mask in (("all", labelled), ("pure", pure)):
            ari, nmi = agreement(obs[col].to_numpy()[mask], clusters[mask])
            out[f"ARI_{col}_{name}"], out[f"NMI_{col}_{name}"] = ari, nmi
    return out


def evaluate_within_tumour(embed, obs, seed=0, min_cells=30, min_cells_per_state=10, min_states=2):
    """Cluster each tumour separately (k = number of sufficiently represented states) and compare with state4.
    Only tumours with enough cells and enough states are kept.
    Returns (mean ARI/NMI over tumours, per-tumour details).
    """
    rows = []
    labelled = obs["has_state_label"].to_numpy(dtype=bool)
    patients = obs["patient"].to_numpy()
    state4 = obs["state4"].to_numpy()
    for p in np.unique(patients):
        idx = np.where((patients == p) & labelled)[0]
        if len(idx) < min_cells:
            continue
        counts = pd.Series(state4[idx]).value_counts()
        kept_states = counts[counts >= min_cells_per_state].index
        if len(kept_states) < min_states:
            continue
        idx = idx[np.isin(state4[idx], kept_states)]
        clusters = cluster_kmeans(embed[idx], len(kept_states), seed)
        ari, nmi = agreement(state4[idx], clusters)
        rows.append(dict(patient=p, n_cells=len(idx), k=len(kept_states), ARI=ari, NMI=nmi))
    per_tumour = pd.DataFrame(rows)
    if per_tumour.empty:
        return {"ARI_within": np.nan, "NMI_within": np.nan, "n_tumours_within": 0}, per_tumour
    return {"ARI_within": per_tumour["ARI"].mean(), "NMI_within": per_tumour["NMI"].mean(),
            "n_tumours_within": len(per_tumour)}, per_tumour


def neighbourhood_metrics(embed, obs, n_neighbors=30):
    """Nearest-neighbour metrics: patient mixing (relative to the value expected by chance) and state4 purity.
    Returns a dict.
    """
    nn_model = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(embed)   # +1: the point is its own nearest neighbour
    ind = nn_model.kneighbors(embed, return_distance=False)[:, 1:]        # drop the point itself
    out = {}
    patient = pd.Categorical(obs["patient"]).codes
    frac_other = 1 - (patient[ind] == patient[:, None]).mean()
    shares = np.bincount(patient) / len(patient)
    expected = 1 - np.sum(shares ** 2)
    out["patient_mixing"] = frac_other / expected
    state = obs["state4"].to_numpy()
    labelled = obs["has_state_label"].to_numpy(dtype=bool)
    purity = []
    for i in np.where(labelled)[0]:
        neighbours = ind[i][labelled[ind[i]]]
        if len(neighbours):
            purity.append(np.mean(state[neighbours] == state[i]))
    out["knn_purity_state4"] = np.mean(purity)
    return out


def cycling_dependence(embed, obs, k=4, seed=0):
    """NMI between the k-means clusters and the `cycling` status, with, as a reference, the NMI between these
    clusters and state4 on the same annotated cells.
    """
    clusters = cluster_kmeans(embed, k, seed)
    labelled = obs["has_state_label"].to_numpy(dtype=bool)
    cycling = obs["cycling"].to_numpy(dtype=bool)
    return {
        "NMI_cycling": normalized_mutual_info_score(cycling[labelled], clusters[labelled]),
        "NMI_state4_same_cells": normalized_mutual_info_score(obs["state4"].to_numpy()[labelled], clusters[labelled]),
    }


def knn_purity_other_patients(embed, obs, n_neighbors=30, chunk=1000):
    """state4 purity among neighbours taken only from OTHER patients (annotated cells).
    Computed by blocks to avoid an N x N matrix. Returns the mean.
    """
    pat = pd.Categorical(obs["patient"]).codes
    state = obs["state4"].astype(object).to_numpy()
    labelled = obs["has_state_label"].to_numpy(dtype=bool)
    purity = []
    for start in range(0, len(embed), chunk):
        idx = np.arange(start, min(start + chunk, len(embed)))
        D = pairwise_distances(embed[idx], embed)           # distances from the block to all cells
        D[pat[idx][:, None] == pat[None, :]] = np.inf       # exclude cells of the SAME patient (and the cell itself)
        D[:, ~labelled] = np.inf                            # exclude unlabelled neighbours
        nb = np.argpartition(D, n_neighbors, axis=1)[:, :n_neighbors]   # nearest remaining cells
        for r, i in enumerate(idx):
            if labelled[i]:
                purity.append(np.mean(state[nb[r]] == state[i]))        # share of neighbours with the same state
    return float(np.mean(purity))


def evaluate_embedding(embed, obs, name="method", seed=0):
    """Evaluate one embedding using the shared protocol and return its row as a dict."""
    result = evaluate_embeddings({name: [embed]}, obs, seeds=(seed,))
    return result.iloc[0].to_dict()


def evaluate_embeddings(
    embedding_sets: Mapping[str, Sequence],
    obs: pd.DataFrame,
    seeds: Sequence[int] = tuple(range(5)),
    embedding_seeds: Mapping[str, Sequence[int]] | None = None,
) -> pd.DataFrame:
    """Evaluate named embeddings with one shared protocol and return one row per seed.

    Each mapping value contains one or more embeddings for a method. Metrics that do not
    depend on the k-means seed are computed once per embedding. ``embedding_seed`` records
    supplied replicate identifiers. Summaries distinguish methods with multiple embeddings
    from single embeddings, whose variability comes from the k-means seed instead.
    """
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("at least one k-means seed is required")
    if not embedding_sets:
        raise ValueError("at least one named embedding set is required")

    rows = []
    for name, embedding_values in embedding_sets.items():
        if isinstance(embedding_values, np.ndarray) and embedding_values.ndim == 2:
            embeddings = [embedding_values]
        else:
            embeddings = list(embedding_values)
        if not embeddings:
            raise ValueError(f"embedding set {name!r} must contain at least one embedding")

        replicate_ids = (
            list(embedding_seeds[name])
            if embedding_seeds is not None and name in embedding_seeds
            else list(range(len(embeddings)))
        )
        if len(replicate_ids) != len(embeddings):
            raise ValueError(f"embedding seed count for {name!r} must match its embedding count")

        for replicate_id, embedding in zip(replicate_ids, embeddings):
            values = np.asarray(embedding, dtype=np.float64)
            if values.ndim != 2 or values.shape[0] != len(obs):
                raise ValueError(f"embedding {name!r} must be 2D with one row per observation")
            values = StandardScaler().fit_transform(values)
            common = {
                "method": name,
                "embedding_seed": replicate_id,
                "n_dims": values.shape[1],
            }
            common.update(neighbourhood_metrics(values, obs))
            common["knn_purity_other_patients"] = knn_purity_other_patients(values, obs)

            for seed in seeds:
                row = {**common, "seed": seed}
                row.update(evaluate_published_states(values, obs, seed))
                within, _ = evaluate_within_tumour(values, obs, seed)
                row.update(within)
                row.update(cycling_dependence(values, obs, seed=seed))
                rows.append(row)

    return pd.DataFrame(rows)


def train_seed_ari(embeds, k=4, seeds=range(5)):
    """ARI between the k-means clusterings of embeddings obtained with different training seeds.
    Embeddings are standardised as in `evaluate_embedding` and k-means is re-run with several seeds.
    With a SINGLE embedding (e.g. PCA), the k-means seeds are compared with each other instead: this is the
    stability reference.
    """
    embeds = [StandardScaler().fit_transform(np.asarray(e, dtype=np.float64)) for e in embeds]
    aris = []
    if len(embeds) == 1:
        cl = [cluster_kmeans(embeds[0], k, s) for s in seeds]
        aris = [adjusted_rand_score(cl[a], cl[b]) for a in range(len(cl)) for b in range(a + 1, len(cl))]
    else:
        for s in seeds:
            cl = [cluster_kmeans(e, k, s) for e in embeds]
            aris += [adjusted_rand_score(cl[a], cl[b]) for a in range(len(cl)) for b in range(a + 1, len(cl))]
    return {"stability_ARI": float(np.mean(aris)), "stability_ARI_std": float(np.std(aris))}


def seed_summary(df, cols):
    """Mean and standard deviation BETWEEN seeds: metrics are first averaged over the k-means seeds, then the
    standard deviation is taken over the training seeds (autoencoders), the ICA seeds (ICA) or, for the
    deterministic PCA, the k-means seeds.
    """
    cols = list(cols)
    d = df.copy()
    if "embedding_seed" in d:
        embedding_units = d.groupby("method")["embedding_seed"].transform("nunique")
        d["unit"] = d["embedding_seed"].where(
            (embedding_units > 1) & d["embedding_seed"].notna(),
            d["seed"],
        )
    else:
        if "train_seed" not in d:
            d["train_seed"] = np.nan
        if "ica_seed" in d:
            d["train_seed"] = d["train_seed"].fillna(d["ica_seed"])
        d["unit"] = d["train_seed"].where(d["train_seed"].notna(), d["seed"])
    g = d.groupby(["method", "unit"])[cols].mean().groupby("method")
    return pd.concat([g.mean().round(3), g.std().round(3).add_suffix("_std")], axis=1)
