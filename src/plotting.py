"""Matplotlib plots of the result tables of the autoencoder notebook (matplotlib only, no seaborn).

Every function takes the DataFrame that the notebook displays (or the raw table it is computed from) and returns
the matplotlib `Figure`; the caller decides whether to show or save it. Error bars and bands always show the
standard deviation BETWEEN independent seeds (training seeds), as in `evaluation.seed_summary`.
"""

from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Column names used by older versions of the notebook (French) -> current names; applied on entry.
FRENCH_TO_ENGLISH = {
    "comparaison": "comparison", "part_cellules_appariees": "matched_fraction",
    "corr_signatures_moy": "signature_corr_mean", "corr_signatures_min": "signature_corr_min",
    "taille": "size", "corr_cycle": "cycle_corr",
    "part_attendue_hasard_global": "expected_matched_global",
    "part_attendue_hasard_dans_patient": "expected_matched_within_patient",
    "p_hasard_global": "p_global", "p_hasard_dans_patient": "p_within_patient",
    "p_hasard_global_bonferroni": "p_global_bonferroni",
    "p_hasard_dans_patient_bonferroni": "p_within_patient_bonferroni",
    "cellules_communes": "shared_cells", "part_du_cluster_a": "share_of_cluster_a",
    "part_du_cluster_b": "share_of_cluster_b", "state4_dominant": "dominant_state4",
    "part_state4_dominant": "dominant_state4_share", "part_pures": "pure_share",
    "part_cycling": "cycling_share", "patient_dominant": "dominant_patient",
    "part_patient_dominant": "dominant_patient_share", "groupes_reaction_top5": "top5_reaction_groups",
}


def _english(df):
    """Rename the French column names of older tables to the current English ones."""
    return df.rename(columns=FRENCH_TO_ENGLISH)


DEFAULT_METRICS = ["ARI_state4_all", "ARI_state4_pure", "ARI_within", "patient_mixing",
                   "knn_purity_other_patients", "NMI_cycling"]

LABELS = {
    "ARI_state4_all": "ARI vs state4 (all labelled cells)",
    "ARI_state4_pure": "ARI vs state4 (pure cells)",
    "ARI_state6_all": "ARI vs state6 (all labelled cells)",
    "ARI_state6_pure": "ARI vs state6 (pure cells)",
    "NMI_state4_pure": "NMI vs state4 (pure cells)",
    "ARI_within": "ARI within tumour",
    "patient_mixing": "Patient mixing (1 = chance)",
    "knn_purity_state4": "kNN purity (state4)",
    "knn_purity_other_patients": "kNN purity (other patients)",
    "NMI_cycling": "NMI with cycling status",
    "NMI_patient": "NMI with patient",
    "patient_pcr": "Variance explained by patient (PCR)",
    "patient_pcr_within_state": "PCR within state4",
    "NMI_state4_same_cells": "NMI vs state4 (same cells)",
    "NMI_within": "NMI within tumour",
    "matched_fraction": "Matched cells (share)",
    "signature_corr_mean": "Signature correlation (mean)",
    "signature_corr_min": "Signature correlation (min)",
    "silhouette": "Silhouette",
    "knn_purity": "kNN purity",
    "ARI": "ARI",
    "NMI": "NMI",
}


def _label(name):
    return LABELS.get(name, str(name).replace("_", " "))


def _colors(names, families=True):
    """Stable colour per method: same colour for the same model family in every figure.
    With `families=False` (free-text categories such as comparison names) the plain colour cycle is used."""
    fixed = [("tauFixed0p2", "tab:pink"), ("tauFixed1", "tab:cyan"), ("permEnc", "tab:green"), ("permMask", "tab:red"), ("permBoth", "tab:purple"),
             ("gpr", "tab:blue"), ("dense", "tab:orange"), ("PCA", "tab:gray"), ("ICA", "tab:olive"),
             ("raw", "tab:brown")]
    cycle = plt.get_cmap("tab10")
    out = {}
    for i, name in enumerate(names):
        match = next((c for key, c in fixed if key in str(name)), None) if families else None
        out[name] = match if match is not None else cycle(i % 10)
    return out


def _grid(n_panels, ncols=3, width=4.6, height=3.6, sharey=False):
    ncols = min(ncols, max(n_panels, 1))
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows), squeeze=False,
                             sharey=sharey, constrained_layout=True)
    flat = axes.ravel()
    for ax in flat[n_panels:]:
        ax.set_visible(False)
    return fig, flat[:n_panels]


def _metrics_present(table, metrics, need_std=False):
    metrics = metrics if metrics is not None else DEFAULT_METRICS
    return [m for m in metrics if m in table and (not need_std or f"{m}_std" in table)]


def _across_seed_stats(df, group_cols, metrics, unit_col="train_seed"):
    """Mean over the k-means seeds inside each training seed, then mean and std over the training seeds."""
    per_unit = df.groupby(group_cols + [unit_col], dropna=False)[metrics].mean()
    g = per_unit.groupby(group_cols, dropna=False)
    return g.mean(), g.std().fillna(0.0)


# ---------------------------------------------------------------------------------------------- summaries
def plot_seed_summary(summary, metrics=None, per_unit=None, title=None, ncols=3):
    """One dot per method and metric, with the between-seed standard deviation as error bar.

    `summary` is the table returned by `evaluation.seed_summary` (index = method, columns = metric and
    metric_std). `per_unit` (optional) is a table indexed by (method, train_seed) with the same metric columns,
    e.g. `model_results.groupby(['method', 'train_seed'])[cols].mean()`: its rows are overlaid as small points.
    """
    metrics = _metrics_present(summary, metrics, need_std=True)
    methods = list(summary.index)
    colors = _colors(methods)
    y = np.arange(len(methods))[::-1]
    fig, axes = _grid(len(metrics), ncols=ncols, width=4.4, height=0.55 * len(methods) + 1.6, sharey=True)
    for ax, metric in zip(axes, metrics):
        for yi, method in zip(y, methods):
            if per_unit is not None and metric in per_unit and method in per_unit.index.get_level_values(0):
                vals = per_unit.loc[method][metric].to_numpy()
                ax.scatter(vals, np.full(len(vals), yi), s=14, color=colors[method], alpha=0.35, zorder=2)
            ax.errorbar(summary.loc[method, metric], yi, xerr=summary.loc[method, f"{metric}_std"], fmt="o",
                        color=colors[method], capsize=3, markersize=6, zorder=3)
        ax.set_title(_label(metric), fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    for ax in axes[::ncols]:
        ax.set_yticks(y, methods)
    if title:
        fig.suptitle(title)
    return fig


def plot_frac_sensitivity(res_sens, metrics=None, title="Sensitivity to the masking fraction"):
    """Metric as a function of the masked fraction `frac`, one line per model kind (gpr / dense).

    `res_sens` is the raw table of the sensitivity analysis (columns `frac`, `kind`, `train_seed` and metrics).
    Bands = standard deviation between training seeds.
    """
    metrics = _metrics_present(res_sens, metrics or ["ARI_state4_all", "ARI_within", "patient_mixing",
                                                      "knn_purity_other_patients", "NMI_cycling"])
    mean, std = _across_seed_stats(res_sens, ["kind", "frac"], metrics)
    fig, axes = _grid(len(metrics), ncols=3)
    colors = _colors(["gpr", "dense"])
    for ax, metric in zip(axes, metrics):
        for kind in mean.index.get_level_values("kind").unique():
            m, s = mean.loc[kind][metric].sort_index(), std.loc[kind][metric].sort_index()
            ax.plot(m.index, m.values, marker="o", color=colors.get(kind), label=kind)
            ax.fill_between(m.index, (m - s).values, (m + s).values, color=colors.get(kind), alpha=0.18)
        ax.set_title(_label(metric), fontsize=10)
        ax.set_xlabel("masked fraction of reaction groups")
        ax.grid(alpha=0.3)
    axes[0].legend(title="model")
    fig.suptitle(title)
    return fig


def plot_dimension_sensitivity(summary, metrics=None, title="Sensitivity to the embedding dimension"):
    """Metric as a function of the embedding dimension, one line per model kind.

    `summary` is the `seed_summary` table of the dimension analysis; only the rows named `AE_<kind>_<d>` are used.
    """
    rows = []
    for name in summary.index:
        m = re.fullmatch(r"AE_(gpr|dense)_(\d+)", str(name))
        if m:
            rows.append((name, m.group(1), int(m.group(2))))
    parsed = pd.DataFrame(rows, columns=["method", "kind", "dim"])
    metrics = _metrics_present(summary, metrics, need_std=True)
    fig, axes = _grid(len(metrics), ncols=3)
    colors = _colors(["gpr", "dense"])
    dims = sorted(parsed["dim"].unique())
    for ax, metric in zip(axes, metrics):
        for kind, sub in parsed.groupby("kind"):
            sub = sub.sort_values("dim")
            ax.errorbar(sub["dim"].map({d: i for i, d in enumerate(dims)}),
                        summary.loc[sub["method"], metric], yerr=summary.loc[sub["method"], f"{metric}_std"],
                        marker="o", capsize=3, color=colors[kind], label=kind)
        ax.set_xticks(range(len(dims)), dims)
        ax.set_xlabel("embedding dimension")
        ax.set_title(_label(metric), fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(title="model")
    fig.suptitle(title)
    return fig


def plot_control_differences(per_seed, real="AE_gpr_16", controls=None, metrics=None,
                             title="Real model minus control, per training seed"):
    """Difference `real - control` for each training seed (points) and its mean (diamond); the dashed line is 0.

    `per_seed` is indexed by (method, train_seed) with metric columns. Points clearly right of 0 mean that the
    real model beats the control; points scattered on both sides of 0 mean no distinguishable difference.
    """
    methods = list(dict.fromkeys(per_seed.index.get_level_values(0)))
    controls = controls or [m for m in methods if m != real]
    metrics = _metrics_present(per_seed, metrics or ["ARI_state4_all", "ARI_within", "patient_mixing",
                                                      "knn_purity_other_patients", "NMI_cycling"])
    colors = _colors(controls)
    y = np.arange(len(controls))[::-1]
    fig, axes = _grid(len(metrics), ncols=3, width=4.4, height=0.6 * len(controls) + 1.8, sharey=True)
    for ax, metric in zip(axes, metrics):
        for yi, control in zip(y, controls):
            diff = (per_seed.loc[real][metric] - per_seed.loc[control][metric]).dropna()
            jitter = (np.arange(len(diff)) - (len(diff) - 1) / 2) * 0.08
            ax.scatter(diff.values, yi + jitter, s=22, color=colors[control], alpha=0.6, zorder=2)
            ax.scatter(diff.mean(), yi, marker="D", s=50, color=colors[control], edgecolor="black", zorder=3)
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(_label(metric), fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    for ax in axes[::3]:
        ax.set_yticks(y, controls)
    fig.suptitle(f"{title} ({real} - control)")
    return fig


# ---------------------------------------------------------------------------------------------- comparison
def _legend_outside(fig, ax):
    """Single legend on the right of the figure (falls back to the axes legend on old matplotlib versions)."""
    handles, labels = ax.get_legend_handles_labels()
    try:
        fig.legend(handles, labels, loc="outside right center", fontsize=8)
    except ValueError:
        ax.legend(fontsize=8)


def _dot_rows(ax, stats, rows, series, colors, offsets=0.18):
    """Dots with error bars; `stats` has columns row, series, mean, std. One horizontal line per row."""
    y = {r: len(rows) - 1 - i for i, r in enumerate(rows)}
    shift = (np.arange(len(series)) - (len(series) - 1) / 2) * offsets
    for s, dy in zip(series, shift):
        sub = stats[stats["series"] == s]
        ax.errorbar(sub["mean"], sub["row"].map(y) + dy, xerr=sub["std"], fmt="o", markersize=4.5, capsize=2,
                    color=colors[s], label=s)
    ax.set_yticks(list(y.values()), list(y.keys()), fontsize=8)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="x", alpha=0.3)


def _long_stats(df, value, row_cols, series_col):
    """Mean and std (over rows = seeds) of `value` per (row, series)."""
    g = df.groupby(row_cols + [series_col], dropna=False)[value].agg(["mean", "std"]).fillna(0.0).reset_index()
    g["row"] = g[row_cols].astype(str).agg(" | ".join, axis=1) if len(row_cols) > 1 else g[row_cols[0]].astype(str)
    g["series"] = g[series_col]
    return g


def plot_comparison_metrics(comparison_metrics, subset="pure", metrics=("ARI", "NMI"),
                            algorithms=("kmeans", "leiden", "dbscan"), embeddings=None, datasets=None,
                            title=None):
    """Agreement with the published states for every embedding (baseline and autoencoders).

    `comparison_metrics` is the raw long table of the comparison (columns dataset, embedding, algorithm,
    target_clusters, oracle, subset, ARI, NMI, ...). For k-means and Leiden only the matching pairs are kept
    (k=4 against state4, k=6 against state6); DBSCAN has no k and keeps both oracles. One panel per
    (algorithm, metric); dots = mean over seeds, bars = standard deviation (absent for the single-seed baselines).
    """
    df = comparison_metrics[comparison_metrics["subset"] == subset].copy()
    if datasets is not None:
        df = df[df["dataset"].isin(datasets)]
    if embeddings is not None:
        df = df[df["embedding"].isin(embeddings)]
    df["series"] = np.where(df["algorithm"].eq("dbscan"), df["oracle"],
                            df["oracle"] + " (k=" + df["target_clusters"].fillna(0).astype(int).astype(str) + ")")
    keep = df["algorithm"].eq("dbscan") | ((df["oracle"].eq("state4")) & (df["target_clusters"] == 4)) | \
           ((df["oracle"].eq("state6")) & (df["target_clusters"] == 6))
    df = df[keep]
    algorithms = [a for a in algorithms if a in set(df["algorithm"])]
    rows = list(dict.fromkeys(df.sort_values(["dataset", "embedding"])["embedding"]))
    series_colors = {"state4 (k=4)": "tab:blue", "state6 (k=6)": "tab:orange", "state4": "tab:blue", "state6": "tab:orange"}
    fig, axes = plt.subplots(len(algorithms), len(metrics), squeeze=False, sharey=True, constrained_layout=True,
                             figsize=(4.8 * len(metrics), (0.26 * len(rows) + 1.4) * len(algorithms)))
    for r, algo in enumerate(algorithms):
        sub = df[df["algorithm"] == algo]
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            stats = _long_stats(sub, metric, ["embedding"], "series")
            _dot_rows(ax, stats, rows, sorted(stats["series"].unique()), series_colors)
            ax.set_title(f"{algo} - {_label(metric)}", fontsize=10)
    _legend_outside(fig, axes[0, 0])
    fig.suptitle(title or f"Agreement with the published states ({subset} cells)")
    return fig


def plot_internal_metrics(comparison_metrics, metrics=("silhouette", "knn_purity"),
                          algorithms=("kmeans", "leiden"), embeddings=None, datasets=None, title=None):
    """Label-free quality (silhouette, kNN purity) of the clusterings, per embedding and target k.

    Same raw table as `plot_comparison_metrics`; the oracle columns are ignored, the repeated rows are dropped.
    """
    key = ["dataset", "embedding", "train_seed", "algorithm", "target_clusters"]
    df = comparison_metrics.drop_duplicates([c for c in key if c in comparison_metrics]).copy()
    df = df[df["algorithm"].isin(algorithms) & df["target_clusters"].isin([4, 6])]
    if datasets is not None:
        df = df[df["dataset"].isin(datasets)]
    if embeddings is not None:
        df = df[df["embedding"].isin(embeddings)]
    df["series"] = "k=" + df["target_clusters"].astype(int).astype(str)
    present = [a for a in algorithms if a in set(df["algorithm"])]
    rows = list(dict.fromkeys(df.sort_values(["dataset", "embedding"])["embedding"]))
    fig, axes = plt.subplots(len(present), len(metrics), squeeze=False, sharey=True, constrained_layout=True,
                             figsize=(4.8 * len(metrics), (0.26 * len(rows) + 1.4) * len(present)))
    for r, algo in enumerate(present):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            stats = _long_stats(df[df["algorithm"] == algo], metric, ["embedding"], "series")
            _dot_rows(ax, stats, rows, sorted(stats["series"].unique()), {"k=4": "tab:blue", "k=6": "tab:orange"})
            ax.set_title(f"{algo} - {_label(metric)}", fontsize=10)
    _legend_outside(fig, axes[0, 0])
    fig.suptitle(title or "Label-free quality of the clusterings")
    return fig


# ---------------------------------------------------------------------------------------------- signatures
def plot_group_points(df, group_col, value_cols, title=None, ncols=3):
    """One dot per row of `df` (e.g. per seed) and the mean +- std per group, one panel per value column.

    Used for the cluster-signature comparison table (`res_F`): `group_col='comparison'`,
    `value_cols=['matched_fraction', 'signature_corr_mean', 'signature_corr_min']`.
    """
    df = _english(df)
    group_col = FRENCH_TO_ENGLISH.get(group_col, group_col)
    value_cols = [FRENCH_TO_ENGLISH.get(c, c) for c in value_cols]
    groups = list(dict.fromkeys(df[group_col]))
    y = np.arange(len(groups))[::-1]
    colors = _colors(groups, families=False)
    fig, axes = _grid(len(value_cols), ncols=ncols, width=4.8, height=0.55 * len(groups) + 1.6, sharey=True)
    for ax, col in zip(axes, value_cols):
        for yi, g in zip(y, groups):
            vals = df.loc[df[group_col] == g, col].dropna().to_numpy()
            jitter = (np.arange(len(vals)) - (len(vals) - 1) / 2) * 0.06
            ax.scatter(vals, yi + jitter, s=18, color=colors[g], alpha=0.45, zorder=2)
            ax.errorbar(vals.mean(), yi, xerr=vals.std(ddof=1) if len(vals) > 1 else 0, fmt="D",
                        color=colors[g], markeredgecolor="black", capsize=3, zorder=3)
        ax.set_title(_label(col), fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    for ax in axes[::ncols]:
        ax.set_yticks(y, groups)
    if title:
        fig.suptitle(title)
    return fig


def plot_cycle_link(res_cyc, title="Link between each cluster and the cell-cycle signature"):
    """One point per cluster (and seed): correlation of its signature with the cycling signature (y) against
    the share of cycling cells it contains (x); marker size = cluster size. Clusters in the upper right are
    cell-cycle clusters.
    """
    res_cyc = _english(res_cyc)
    embeddings = list(dict.fromkeys(res_cyc["embedding"]))
    colors = _colors(embeddings)
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    for e in embeddings:
        sub = res_cyc[res_cyc["embedding"] == e]
        ax.scatter(sub["cycling_share"], sub["cycle_corr"], s=40 + 600 * sub["size"], color=colors[e],
                   alpha=0.5, edgecolor="black", linewidth=0.4, label=e)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("share of cycling cells in the cluster")
    ax.set_ylabel("Spearman correlation with the cycling signature")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, title="embedding\n(size = cluster size)", loc="center left",
              bbox_to_anchor=(1.02, 0.5), markerscale=0.5)
    ax.set_title(title)
    return fig


# ---------------------------------------------------------------------------------------------- overlaps
def plot_overlap_vs_chance(permutation_summary, title="Cluster overlap against chance"):
    """Matched-cell share of each comparison (bar) against the share expected after shuffling one clustering
    globally and within patients. A star marks Bonferroni-corrected p < 0.05 against the within-patient shuffle.

    `permutation_summary` is the table of the overlap randomisation (columns comparison, seed,
    matched_fraction, expected_matched_global, expected_matched_within_patient, p-values).
    """
    df = _english(permutation_summary).reset_index(drop=True)
    x = np.arange(len(df))
    width = 0.27
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(df)), 4.8), constrained_layout=True)
    ax.bar(x - width, df["matched_fraction"], width, label="observed", color="tab:blue")
    ax.bar(x, df["expected_matched_global"], width, label="chance (global shuffle)", color="lightgray")
    ax.bar(x + width, df["expected_matched_within_patient"], width, label="chance (shuffle within patient)",
           color="darkgray")
    pcol = next((c for c in ("p_within_patient_bonferroni", "p_within_patient") if c in df), None)
    if pcol:
        for xi, v, p in zip(x, df["matched_fraction"], df[pcol]):
            if p < 0.05:
                ax.text(xi - width, v + 0.01, "*", ha="center", fontsize=14)
    ax.set_xticks(x, [f"{c}\nseed {s}" for c, s in zip(df["comparison"], df["seed"])], rotation=45, ha="right",
                  fontsize=8)
    ax.set_ylabel("share of matched cells")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(title)
    return fig


def plot_shared_profiles(shared_profiles, title="Profile of the cell sets shared by two clusterings"):
    """Each point is a pair of matched clusters. Left: is the shared set dominated by one state (x) or by one
    patient (y)? Points in the upper left are patient-driven. Right: share of pure and cycling cells.
    """
    shared_profiles = _english(shared_profiles)
    comparisons = list(dict.fromkeys(shared_profiles["comparison"]))
    colors = _colors(comparisons, families=False)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True,
                                  gridspec_kw={"width_ratios": [1.3, 1]})
    for c in comparisons:
        sub = shared_profiles[shared_profiles["comparison"] == c]
        ax.scatter(sub["dominant_state4_share"], sub["dominant_patient_share"],
                   s=10 + 4 * np.sqrt(sub["shared_cells"]), color=colors[c], alpha=0.5,
                   edgecolor="black", linewidth=0.4, label=c)
    ax.set_xlabel("share of the dominant state4")
    ax.set_ylabel("share of the dominant patient")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, title="size = shared cells")
    ax.set_title("State-driven or patient-driven?", fontsize=10)
    positions, ticks = [], []
    for i, c in enumerate(comparisons):
        sub = shared_profiles[shared_profiles["comparison"] == c]
        for j, (col, shade) in enumerate((("pure_share", 0.9), ("cycling_share", 0.45))):
            pos = i * 3 + j
            bp = ax2.boxplot(sub[col].dropna(), positions=[pos], widths=0.8, patch_artist=True, showfliers=False)
            bp["boxes"][0].set(facecolor=colors[c], alpha=shade)
            bp["medians"][0].set(color="black")
        positions.append(i * 3 + 0.5)
        ticks.append(c)
    ax2.set_xticks(positions, ticks, rotation=20, ha="right", fontsize=8)
    ax2.set_title("Pure cells (dark) and cycling cells (light)", fontsize=10)
    ax2.set_ylabel("share of the shared set")
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(title)
    return fig
