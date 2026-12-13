"""Stability of clustering metrics across the number of clusters, seeds and resampling.

Shared by notebooks 02 (baseline) and 03 (autoencoders) so that both are evaluated by
exactly the same protocol. Every embedding goes through ``cluster_embedding`` and
``compare_with_oracle`` from :mod:`src.clustering`.

Three sources of variability are measured for k = ``config.k_values``:

* the **clustering seed** (KMeans, Leiden and the silhouette subsample);
* the **embedding seed** (ICA initialisation, or autoencoder training seed);
* the **cells used**: pairs of random subsamples are clustered independently and
  compared by ARI on their common cells (KMeans only).
"""

from __future__ import annotations

import itertools
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from src.clustering import cluster_embedding, compare_with_oracle

REPORT_COLS = (
    "silhouette", "davies_bouldin", "knn_purity",
    "ARI_state4_pure", "NMI_state4_pure", "ARI_state6_pure", "NMI_state6_pure",
    "n_pred_clusters", "hit_target",
)
DEFAULT_METRICS = ("ARI_state4_pure", "NMI_state4_pure", "silhouette")


@dataclass(frozen=True)
class StabilityConfig:
    """Parameters of the stability protocol (all passed explicitly, no globals)."""

    k_values: Sequence[int] = tuple(range(3, 9))  # target cluster counts (reference states: 4 and 6)
    seeds: Sequence[int] = tuple(range(10))        # clustering seeds
    leiden: bool = False                           # False: KMeans only (much faster)
    silhouette_sample: int = 2000                  # 300 in cluster_embedding is too noisy to compare seeds
    resampling: bool = True                        # resampling stability (KMeans only)
    resample_pairs: int = 8                        # pairs of subsamples per (embedding, k)
    resample_frac: float = 0.8                     # fraction of cells per subsample
    resample_n_init: int = 3                       # KMeans n_init in the resampling runs (cost)
    standardize: bool = False                      # standardise each embedding dimension first
    report_cols: Sequence[str] = field(default=REPORT_COLS)


def prepare_embedding(embedding, standardize: bool) -> np.ndarray:
    """Float64 array, standardised per dimension if ``standardize``."""
    e = np.asarray(embedding, dtype=np.float64)
    return StandardScaler().fit_transform(e) if standardize else e


def sweep_seeds(e, oracle_labels, oracle_masks, config: StabilityConfig):
    """One ``cluster_embedding`` call per seed (all k at once), then ``compare_with_oracle``.

    Returns one row per (algorithm, k, seed) and the partitions keyed by (algorithm, k, seed).
    DBSCAN has no k and is deterministic, so it is never run here.
    """
    algorithms = ("kmeans", "leiden") if config.leiden else ("kmeans",)
    rows, labels_all = [], {}
    for s in config.seeds:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res, meta, labels = cluster_embedding(
                e, target_clusters=tuple(config.k_values), seed=s,
                silhouette_sample_size=config.silhouette_sample,
                label_suffix="stab", algorithms=algorithms,
            )
        res = res.copy()
        res["label_key"] = meta["label_key"].to_numpy()
        oracle = compare_with_oracle(labels, oracle_labels, masks=oracle_masks)
        wide = oracle.pivot_table(index="label_key", columns=["oracle", "subset"], values=["ARI", "NMI"])
        wide.columns = [f"{metric}_{o}_{subset}" for metric, o, subset in wide.columns]
        res = res.merge(wide, left_on="label_key", right_index=True, how="left")
        res["k"] = res["target_clusters"].astype(int)
        res["hit_target"] = (res["n_pred_clusters"] == res["k"]).astype(float)
        res["seed"] = s
        for r in res.itertuples():
            labels_all[(r.algorithm, r.k, s)] = labels[r.label_key]
        rows.append(res.drop(columns=["label_key", "target_clusters"]))
    return pd.concat(rows, ignore_index=True), labels_all


def resample_stability(e, config: StabilityConfig, rng_seed: int = 0) -> pd.DataFrame:
    """Two random subsamples are clustered independently (KMeans), then compared by ARI
    on the cells they share. The same subsamples are used for every k."""
    n = len(e)
    m = int(config.resample_frac * n)
    rng = np.random.default_rng(rng_seed)
    pairs = [
        (np.sort(rng.choice(n, m, replace=False)), np.sort(rng.choice(n, m, replace=False)))
        for _ in range(config.resample_pairs)
    ]
    rows = []
    for k in config.k_values:
        aris = []
        for p, (i1, i2) in enumerate(pairs):
            common = np.intersect1d(i1, i2)
            l1 = KMeans(n_clusters=k, n_init=config.resample_n_init, random_state=p).fit_predict(e[i1])
            l2 = KMeans(n_clusters=k, n_init=config.resample_n_init, random_state=p + 1000).fit_predict(e[i2])
            aris.append(adjusted_rand_score(l1[np.searchsorted(i1, common)], l2[np.searchsorted(i2, common)]))
        rows.append({"algorithm": "kmeans", "k": k,
                     "resample_ARI_mean": np.mean(aris), "resample_ARI_std": np.std(aris)})
    return pd.DataFrame(rows)


def run_stability(embedding_sets: Mapping[str, Sequence], oracle_labels, oracle_masks,
                  config: StabilityConfig = StabilityConfig()) -> dict[str, pd.DataFrame]:
    """Run the protocol on ``{name: [embedding_for_seed_0, embedding_for_seed_1, ...]}``.

    A one-element list is a deterministic embedding (PCA, raw features); several elements
    are one embedding per ICA initialisation or autoencoder training seed.
    Returns the tables ``runs``, ``partition`` and ``resampling``.
    """
    if len(config.seeds) < 2:
        raise ValueError("at least two clustering seeds are required")
    runs, parts, resamp = [], [], []
    for name, embs in embedding_sets.items():
        t0 = time.time()
        labels_by_ts = {}
        for ts, emb in enumerate(embs):
            e = prepare_embedding(emb, config.standardize)
            df, labels = sweep_seeds(e, oracle_labels, oracle_masks, config)
            df.insert(0, "train_seed", ts)
            df.insert(0, "method", name)
            runs.append(df)
            labels_by_ts[ts] = labels
            for algo, k in sorted({(a, k) for a, k, _ in labels}):  # agreement between clustering seeds
                a = [adjusted_rand_score(labels[(algo, k, x)], labels[(algo, k, y)])
                     for x, y in itertools.combinations(config.seeds, 2)]
                parts.append({"method": name, "algorithm": algo, "k": k, "source": "seed", "train_seed": ts,
                              "ARI_mean": np.mean(a), "ARI_min": np.min(a)})
            if config.resampling:
                r = resample_stability(e, config)
                r.insert(0, "train_seed", ts)
                r.insert(0, "method", name)
                resamp.append(r)
        if len(embs) > 1:  # agreement between training / ICA seeds, at fixed clustering seed
            for algo, k in sorted({(a, k) for a, k, _ in labels_by_ts[0]}):
                a = [adjusted_rand_score(labels_by_ts[x][(algo, k, s)], labels_by_ts[y][(algo, k, s)])
                     for s in config.seeds for x, y in itertools.combinations(labels_by_ts, 2)]
                parts.append({"method": name, "algorithm": algo, "k": k, "source": "train_seed",
                              "train_seed": np.nan, "ARI_mean": np.mean(a), "ARI_min": np.min(a)})
        print(f"{name:<32} {len(embs)} embedding(s) | {time.time() - t0:7.1f} s")
    return {
        "runs": pd.concat(runs, ignore_index=True),
        "partition": pd.DataFrame(parts),
        "resampling": pd.concat(resamp, ignore_index=True) if resamp else pd.DataFrame(),
    }


def summarise_stability(res: Mapping[str, pd.DataFrame], cols: Sequence[str] = REPORT_COLS) -> pd.DataFrame:
    """Mean and standard deviation of each metric per (method, algorithm, target k).

    * ``*_std``: standard deviation BETWEEN independent units (training / ICA seeds; for a
      deterministic embedding, clustering seeds), after averaging over clustering seeds;
    * ``*_std_init``: standard deviation due to the clustering seed alone, averaged over embeddings.
    """
    runs = res["runs"].copy()
    cols = [c for c in cols if c in runs]
    n_units = runs.groupby("method")["train_seed"].nunique()
    runs["unit"] = np.where(runs["method"].map(n_units) > 1, runs["train_seed"], runs["seed"])
    keys = ["method", "algorithm", "k"]
    per_unit = runs.groupby(keys + ["unit"])[cols].mean()
    g = per_unit.groupby(keys)
    within = runs.groupby(keys + ["train_seed"])[cols].std().groupby(keys).mean()
    summary = pd.concat([g.mean().add_suffix("_mean"), g.std().add_suffix("_std"),
                         within.add_suffix("_std_init")], axis=1)
    summary["n_units"] = g.size()

    part = res["partition"].groupby(keys + ["source"])["ARI_mean"].mean().unstack("source")
    summary = summary.join(part.add_prefix("partition_ARI_"))
    if len(res["resampling"]):
        rs = res["resampling"].groupby(keys)[["resample_ARI_mean", "resample_ARI_std"]].mean()
        summary = summary.join(rs)
    return summary


def plot_stability(summary: pd.DataFrame, metrics: Sequence[str] = DEFAULT_METRICS, title: str = ""):
    """``summary``: table of ONE algorithm, indexed by (method, k)."""
    methods = summary.index.get_level_values("method").unique()
    cmap = plt.get_cmap("tab10" if len(methods) <= 10 else "tab20")
    colors = {m: cmap(i) for i, m in enumerate(methods)}
    panels = [(f"{m}: mean ± std across seeds", m) for m in metrics]
    panels += [("Agreement between clustering seeds (ARI)", "partition_ARI_seed"),
               ("Agreement between training / ICA seeds (ARI)", "partition_ARI_train_seed"),
               ("Resampling stability (ARI, KMeans)", "resample_ARI_mean")]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    for ax, (panel_title, col) in zip(axes.ravel(), panels):
        has_data = False
        for m in methods:
            s = summary.xs(m, level="method")
            if col in metrics:
                y, sd = s[f"{col}_mean"], s[f"{col}_std"].fillna(0)
            elif col in s and s[col].notna().any():
                y, sd = s[col], None
            else:
                continue
            has_data = True
            ax.plot(s.index, y, marker="o", ms=3, color=colors[m], label=m)
            if sd is not None:
                ax.fill_between(s.index, y - sd, y + sd, color=colors[m], alpha=0.15)
        ax.set_title(panel_title, fontsize=10)
        ax.set_xlabel("target number of clusters k")
        ax.set_xticks(list(summary.index.get_level_values("k").unique()))
        ax.grid(alpha=0.3)
        if col.startswith(("partition_ARI", "resample_ARI")):
            ax.set_ylim(0, 1.02)
        if not has_data:
            ax.text(0.5, 0.5, "not applicable to these embeddings", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", fontsize=8)
    fig.suptitle(title, fontsize=13)
    plt.show()


def report_stability(res: Mapping[str, pd.DataFrame], title: str = "",
                     metrics: Sequence[str] = DEFAULT_METRICS,
                     cols: Sequence[str] = REPORT_COLS) -> pd.DataFrame:
    """Display the tables and figures, one block per algorithm; return the summary table."""
    summary = summarise_stability(res, cols)
    for algo in summary.index.get_level_values("algorithm").unique():
        s = summary.xs(algo, level="algorithm")
        print(f"\n==================== {algo} ====================")
        # 1) one table per method: variability averaged over all k
        shown = ([f"{c}_std" for c in metrics] + [f"{c}_std_init" for c in metrics]
                 + [c for c in ("partition_ARI_seed", "partition_ARI_train_seed", "resample_ARI_mean") if c in s])
        print("Mean variability over all k (std of the metrics; ARI between partitions):")
        display(s[shown].groupby("method").mean().round(3))
        # 2) per-k detail of the partition-stability measures
        for c in ("partition_ARI_seed", "partition_ARI_train_seed", "resample_ARI_mean"):
            if c in s and s[c].notna().any():
                print(f"\n{c} by k:")
                display(s[c].unstack("method").round(3))
        # 3) number of clusters actually obtained (Leiden targets k only approximately)
        if algo == "leiden":
            print("\nLeiden: mean number of clusters obtained / share of seeds reaching the target:")
            display(pd.concat({"n_obtained": s["n_pred_clusters_mean"].unstack("method"),
                               "target_reached": s["hit_target_mean"].unstack("method")}, axis=1).round(2))
        # 4) k that maximises stability (resampling, else seed agreement) and silhouette
        stab_col = ("resample_ARI_mean" if "resample_ARI_mean" in s and s["resample_ARI_mean"].notna().any()
                    else "partition_ARI_seed")
        best = {f"k_max_{c}": s[c].groupby("method").idxmax().map(lambda t: t[1])
                for c in (stab_col, "silhouette_mean") if c in s and s[c].notna().any()}
        if best:
            print("\nk that maximises stability / silhouette:")
            display(pd.DataFrame(best))
        plot_stability(s, metrics=metrics, title=f"{title} — {algo}")
    return summary


def save_stability(res: Mapping[str, pd.DataFrame], summary: pd.DataFrame,
                   out_dir: Path, prefix: str) -> None:
    """Write ``<prefix>_{runs,partition,resampling,summary}.csv`` to ``out_dir``."""
    out_dir = Path(out_dir)
    for name in ("runs", "partition", "resampling"):
        res[name].to_csv(out_dir / f"{prefix}_{name}.csv", index=False)
    summary.to_csv(out_dir / f"{prefix}_summary.csv")
