"""Clustering, oracle comparison and embedding plots shared by notebooks 02 and 03.

Nothing here reads AnnData feature flags or uses oracle labels while clustering:
every function receives the embedding it must work on. Oracle labels (Neftel
states) are used only to *evaluate* a partition, never to build it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil, log
from typing import Any, Callable, NamedTuple
import warnings

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


DEFAULT_CLUSTER_COUNTS = (4, 6)
DEFAULT_SILHOUETTE_SAMPLE_SIZE = 300
ALL_ALGORITHMS = ("kmeans", "dbscan", "leiden")


def _as_embedding(embedding: Any) -> np.ndarray:
    """Convert an embedding to a finite, two-dimensional dense array."""
    if sparse.issparse(embedding):
        values = embedding.toarray()
    elif isinstance(embedding, (pd.DataFrame, pd.Series)):
        values = embedding.to_numpy()
    else:
        values = np.asarray(embedding)

    if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] < 1:
        raise ValueError("embedding must have at least three rows and one column")
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("embedding must contain only finite values")
    return values


def _as_label_mapping(labels: Any, default_key: str) -> dict[str, np.ndarray]:
    """Normalize one label vector or a mapping of label vectors."""
    mapping = labels if isinstance(labels, Mapping) else {default_key: labels}
    if not mapping:
        raise ValueError("at least one label vector is required")

    normalized = {}
    for key, values in mapping.items():
        array = np.asarray(values)
        if array.ndim != 1:
            raise ValueError(f"labels for {key!r} must be one-dimensional")
        normalized[str(key)] = array
    return normalized


def _cluster_quality(
    embedding: np.ndarray,
    labels: np.ndarray,
    model: Any = None,
    sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    seed: int = 0,
    knn_neighbors: int = 15,
    knn_indices: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Calculate geometric and local cluster-quality diagnostics.

    Silhouette, Calinski-Harabasz, and Davies-Bouldin are global geometric scores.
    ``knn_purity`` measures the share of each assigned observation's nearest
    neighbors that share its cluster, making it a useful local-cohesion complement
    for overlapping or non-convex clusters. Higher is better for silhouette,
    Calinski-Harabasz, and kNN purity; lower is better for Davies-Bouldin.
    """
    assigned = labels != -1
    assigned_labels = labels[assigned]
    cluster_count = int(np.unique(assigned_labels).size)
    quality: dict[str, float | int] = {
        "n_pred_clusters": cluster_count,
        "noise_fraction": float((~assigned).mean()),
        "silhouette": np.nan,
        "calinski_harabasz": np.nan,
        "davies_bouldin": np.nan,
        "knn_purity": np.nan,
        "core_fraction": np.nan,
    }

    if model is not None and hasattr(model, "core_sample_indices_"):
        core = np.zeros(len(labels), dtype=bool)
        core[model.core_sample_indices_] = True
        quality["core_fraction"] = float(core.mean())

    assigned_indices = np.flatnonzero(assigned)
    if cluster_count < 2 or len(assigned_indices) <= cluster_count:
        return quality

    assigned_embedding = embedding[assigned_indices]
    assigned_labels = labels[assigned_indices]
    quality["calinski_harabasz"] = float(
        calinski_harabasz_score(assigned_embedding, assigned_labels)
    )
    quality["davies_bouldin"] = float(
        davies_bouldin_score(assigned_embedding, assigned_labels)
    )

    if knn_indices is not None and assigned.all():
        neighbor_indices = knn_indices
    else:
        neighbor_count = min(knn_neighbors, len(assigned_indices) - 1)
        neighbors = NearestNeighbors(n_neighbors=neighbor_count).fit(assigned_embedding)
        neighbor_indices = neighbors.kneighbors(return_distance=False)
    quality["knn_purity"] = float(
        (assigned_labels[neighbor_indices] == assigned_labels[:, None]).mean()
    )

    rng = np.random.default_rng(seed)
    if len(assigned_indices) > sample_size:
        assigned_indices = rng.choice(assigned_indices, size=sample_size, replace=False)
    sample_labels = labels[assigned_indices]
    if 1 < np.unique(sample_labels).size < len(sample_labels):
        quality["silhouette"] = float(
            silhouette_score(embedding[assigned_indices], sample_labels)
        )
    return quality


def _one_cluster_dbscan_fallback(
    embedding: np.ndarray, min_samples: int
) -> tuple[DBSCAN, np.ndarray]:
    """Construct a connected one-cluster DBSCAN result when tuning cannot split data."""
    max_distance = float(pairwise_distances(embedding).max())
    eps = max(float(np.nextafter(2 * max_distance, np.inf)), np.finfo(float).eps)
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(embedding)
    warnings.warn(
        f"Automatic DBSCAN could not find two clusters; falling back to one cluster with eps={eps:.4g}.",
        RuntimeWarning,
        stacklevel=2,
    )
    return model, labels


def _auto_dbscan(
    embedding: np.ndarray,
    min_samples: int | None,
    max_noise_fraction: float,
) -> tuple[DBSCAN, np.ndarray]:
    """Choose a DBSCAN epsilon that prefers multiple clusters and limited noise."""
    n_samples = len(embedding)
    if min_samples is None:
        min_samples = min(n_samples - 1, max(5, int(ceil(log(n_samples)))))
    if (
        not isinstance(min_samples, (int, np.integer))
        or isinstance(min_samples, (bool, np.bool_))
        or not 2 <= min_samples < n_samples
    ):
        raise ValueError("dbscan_min_samples must be an integer from 2 to n_samples - 1")
    if not np.isfinite(max_noise_fraction) or not 0 <= max_noise_fraction < 1:
        raise ValueError("dbscan_max_noise_fraction must be in [0, 1)")

    distances = NearestNeighbors(n_neighbors=min_samples).fit(embedding).kneighbors(embedding)[0][:, -1]
    sorted_distances = np.sort(distances)
    distance_range = sorted_distances[-1] - sorted_distances[0]
    if not np.isfinite(distance_range):
        raise ValueError("cannot estimate DBSCAN eps from non-finite distances")
    if distance_range <= 0:
        return _one_cluster_dbscan_fallback(embedding, min_samples)

    x_scaled = np.linspace(0, 1, n_samples)
    y_scaled = (sorted_distances - sorted_distances[0]) / distance_range
    elbow_index = int(np.argmax(np.abs(y_scaled - x_scaled)))
    elbow_eps = float(sorted_distances[elbow_index])
    if not np.isfinite(elbow_eps) or elbow_eps <= 0:
        raise ValueError("estimated DBSCAN eps must be finite and positive")

    candidates = {elbow_eps}
    quantiles = np.quantile(sorted_distances, [0.98, 0.95, 0.9, 0.85, 0.75, 0.6, 0.45, 0.3, 0.15, 0.05])
    candidates.update(float(value) for value in quantiles if 0 < value < elbow_eps)
    candidates.update(elbow_eps * factor for factor in (0.9, 0.75, 0.5, 0.25, 0.1))

    best_multi_cluster = None
    first_single_cluster = None
    for eps in sorted(candidates, reverse=True):
        model = DBSCAN(eps=float(eps), min_samples=min_samples)
        labels = model.fit_predict(embedding)
        cluster_count = np.unique(labels[labels != -1]).size
        noise_fraction = float(np.mean(labels == -1))
        if cluster_count == 1:
            if first_single_cluster is None:
                first_single_cluster = (model, labels)
            continue
        if cluster_count < 2:
            continue
        if best_multi_cluster is None:
            best_multi_cluster = (model, labels, noise_fraction)
        if noise_fraction <= max_noise_fraction:
            return model, labels

    if best_multi_cluster is not None:
        model, labels, noise_fraction = best_multi_cluster
        warnings.warn(
            f"No DBSCAN solution met the noise limit; using eps={model.eps:.4g} "
            f"with {noise_fraction:.1%} noise.",
            RuntimeWarning,
            stacklevel=2,
        )
        return model, labels
    if first_single_cluster is not None:
        model, labels = first_single_cluster
        warnings.warn(
            f"Automatic DBSCAN found only one cluster at eps={model.eps:.4g}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return model, labels
    return _one_cluster_dbscan_fallback(embedding, min_samples)


def _leiden_labels(
    embedding: np.ndarray, n_neighbors: int, resolution: float, seed: int
) -> np.ndarray:
    """Build a Scanpy neighbor graph and run Leiden on the supplied embedding."""
    import scanpy as sc

    adata = sc.AnnData(X=embedding)
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep="X", random_state=seed)
    sc.tl.leiden(
        adata,
        resolution=float(resolution),
        random_state=seed,
        flavor="igraph",
        directed=False,
    )
    return adata.obs["leiden"].astype(str).to_numpy()


def cluster_embedding(
    embedding: Any,
    *,
    target_clusters: Sequence[int] = DEFAULT_CLUSTER_COUNTS,
    seed: int = 2026,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    dbscan_min_samples: int | None = None,
    dbscan_max_noise_fraction: float = 0.5,
    leiden_n_neighbors: int = 15,
    leiden_resolutions: Sequence[float] | None = None,
    metric_n_neighbors: int = 15,
    label_suffix: str | None = None,
    algorithms: Sequence[str] = ALL_ALGORITHMS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Cluster any observation-by-dimension embedding without using oracle labels.

    Runs KMeans and Leiden for each requested cluster count, plus automatically tuned
    DBSCAN. Returns (cluster_metrics, hyperparameter_metadata, labels_by_method).
    Metadata rows align by index with the metric rows; ``label_key`` connects each
    row to its array in ``labels_by_method``.

    Parameters
    ----------
    embedding:
        Any dense or sparse array with observations in rows and embedding dimensions
        in columns. Feature selection and representation construction happen outside
        this function.
    target_clusters:
        Cluster counts to try with KMeans and Leiden.
    seed:
        Reproducibility seed for KMeans, Leiden, and silhouette sampling.
    silhouette_sample_size:
        Maximum number of non-noise observations used for silhouette.
    dbscan_min_samples, dbscan_max_noise_fraction:
        Controls for automatic DBSCAN parameter selection.
    leiden_n_neighbors, leiden_resolutions:
        Leiden builds one neighbor graph and selects the resolution whose cluster
        count is closest to each requested target. This selection uses no oracle.
    metric_n_neighbors:
        Number of neighbors used for local kNN cluster purity. The value is capped
        automatically for small datasets.
    label_suffix:
        Optional text appended to generated label keys, useful for distinguishing
        clusterings from different embedding dimensions.
    algorithms:
        Subset of ``("kmeans", "dbscan", "leiden")`` to run. The default runs all
        three. Skipping DBSCAN (automatic eps search) and Leiden (resolution sweep)
        is the main speed-up when only KMeans is needed; the rows of the algorithms
        that do run are identical to a full run.
    """
    algorithms = tuple(algorithms)
    unknown = set(algorithms) - set(ALL_ALGORITHMS)
    if not algorithms or unknown:
        raise ValueError(f"algorithms must be a non-empty subset of {ALL_ALGORITHMS}; got {algorithms}")
    X = _as_embedding(embedding)
    targets = tuple(target_clusters)
    if not targets or any(
        not isinstance(count, (int, np.integer))
        or isinstance(count, (bool, np.bool_))
        or count < 2
        for count in targets
    ):
        raise ValueError("target_clusters must contain integers of at least 2")
    if len(set(targets)) != len(targets):
        raise ValueError("target_clusters must be unique")
    if any(count >= len(X) for count in targets):
        raise ValueError("target cluster counts must be smaller than the number of observations")
    if silhouette_sample_size < 3:
        raise ValueError("silhouette_sample_size must be at least 3")
    if not isinstance(leiden_n_neighbors, (int, np.integer)) or leiden_n_neighbors < 2:
        raise ValueError("leiden_n_neighbors must be an integer of at least 2")
    if (
        not isinstance(metric_n_neighbors, (int, np.integer))
        or isinstance(metric_n_neighbors, (bool, np.bool_))
        or metric_n_neighbors < 1
    ):
        raise ValueError("metric_n_neighbors must be a positive integer")
    if label_suffix is not None and (
        not isinstance(label_suffix, str) or not label_suffix.strip()
    ):
        raise ValueError("label_suffix must be a non-empty string or None")
    key_suffix = f"_{label_suffix.strip()}" if label_suffix is not None else ""
    n_neighbors = min(int(leiden_n_neighbors), len(X) - 1)
    metric_neighbor_count = min(int(metric_n_neighbors), len(X) - 1)
    metric_neighbor_indices = NearestNeighbors(
        n_neighbors=metric_neighbor_count
    ).fit(X).kneighbors(return_distance=False)

    if leiden_resolutions is None:
        resolutions = np.round(np.arange(0.1, 2.01, 0.1), 2).tolist()
    else:
        resolutions = list(leiden_resolutions)
    if not resolutions or any(
        not np.isscalar(value)
        or isinstance(value, (bool, np.bool_))
        or not np.isfinite(value)
        or value <= 0
        for value in resolutions
    ):
        raise ValueError("leiden_resolutions must contain positive finite numbers")
    resolutions = sorted(set(float(value) for value in resolutions))

    result_rows = []
    metadata_rows = []
    labels_by_method: dict[str, np.ndarray] = {}

    for count in (targets if "kmeans" in algorithms else ()):
        method_key = f"kmeans_{count}{key_suffix}"
        model = KMeans(n_clusters=int(count), n_init=10, random_state=seed)
        labels = model.fit_predict(X)
        result_rows.append(
            {
                "algorithm": "kmeans",
                "target_clusters": int(count),
                **_cluster_quality(
                    X,
                    labels,
                    model,
                    silhouette_sample_size,
                    seed,
                    metric_n_neighbors,
                    metric_neighbor_indices,
                ),
            }
        )
        metadata_rows.append(
            {
                "label_key": method_key,
                "algorithm": "kmeans",
                "target_clusters": int(count),
                "n_observations": len(X),
                "n_embedding_dimensions": X.shape[1],
                "estimator_params": model.get_params(deep=False),
            }
        )
        labels_by_method[method_key] = labels.copy()

    if "dbscan" in algorithms:
        dbscan_model, dbscan_labels = _auto_dbscan(
            X, dbscan_min_samples, dbscan_max_noise_fraction
        )
        result_rows.append(
            {
                "algorithm": "dbscan",
                "target_clusters": np.nan,
                **_cluster_quality(
                    X,
                    dbscan_labels,
                    dbscan_model,
                    silhouette_sample_size,
                    seed,
                    metric_n_neighbors,
                    metric_neighbor_indices,
                ),
            }
        )
        metadata_rows.append(
            {
                "label_key": f"dbscan{key_suffix}",
                "algorithm": "dbscan",
                "target_clusters": np.nan,
                "n_observations": len(X),
                "n_embedding_dimensions": X.shape[1],
                "estimator_params": dbscan_model.get_params(deep=False),
            }
        )
        labels_by_method[f"dbscan{key_suffix}"] = dbscan_labels.copy()

    best_leiden = {}
    for resolution in (resolutions if "leiden" in algorithms else ()):
        labels = _leiden_labels(X, n_neighbors, resolution, seed)
        count = int(np.unique(labels).size)
        knn_purity = float(
            (labels[metric_neighbor_indices] == labels[:, None]).mean()
        )
        for target in targets:
            score = (
                count == target,
                -abs(count - target),
                knn_purity,
            )
            if target not in best_leiden or score > best_leiden[target][0]:
                best_leiden[target] = (score, resolution, labels.copy())

    for target in (targets if "leiden" in algorithms else ()):
        _, resolution, labels = best_leiden[target]
        quality = _cluster_quality(
            X,
            labels,
            sample_size=silhouette_sample_size,
            seed=seed,
            knn_neighbors=metric_n_neighbors,
            knn_indices=metric_neighbor_indices,
        )
        method_key = f"leiden_{target}{key_suffix}"
        result_rows.append(
            {
                "algorithm": "leiden",
                "target_clusters": int(target),
                **quality,
            }
        )
        metadata_rows.append(
            {
                "label_key": method_key,
                "algorithm": "leiden",
                "target_clusters": int(target),
                "n_observations": len(X),
                "n_embedding_dimensions": X.shape[1],
                "estimator_params": {
                    "n_neighbors": n_neighbors,
                    "resolution": resolution,
                    "seed": seed,
                },
            }
        )
        labels_by_method[method_key] = labels

    results = pd.DataFrame(result_rows)
    metadata = pd.DataFrame(metadata_rows)
    return results, metadata, labels_by_method


def compare_with_oracle(
    cluster_labels: Any,
    oracle_labels: Any,
    *,
    masks: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Compare generated partitions with oracle labels using ARI and NMI.

    ``cluster_labels`` and ``oracle_labels`` can each be a single vector or a mapping
    of names to vectors. Oracle entries with missing labels are excluded. Optional
    masks add named subsets such as ``all`` and ``pure``. DBSCAN's noise label (-1)
    is treated as a predicted cluster in these partition-comparison metrics.
    """
    predictions = _as_label_mapping(cluster_labels, "prediction")
    references = _as_label_mapping(oracle_labels, "oracle")
    if masks is None:
        subsets = {"all": np.ones(len(next(iter(references.values()))), dtype=bool)}
    else:
        subsets = {
            str(name): np.asarray(mask, dtype=bool)
            for name, mask in masks.items()
        }
        if not subsets:
            raise ValueError("masks must contain at least one named mask")

    rows = []
    for label_key, predicted in predictions.items():
        for reference_name, reference in references.items():
            if len(predicted) != len(reference):
                raise ValueError("predicted and oracle label arrays must have matching lengths")
            for subset_name, subset_mask in subsets.items():
                if len(subset_mask) != len(reference):
                    raise ValueError(f"mask {subset_name!r} must match the label-array length")
                valid = subset_mask & ~pd.isna(predicted) & ~pd.isna(reference)
                count = int(valid.sum())
                rows.append(
                    {
                        "label_key": label_key,
                        "oracle": reference_name,
                        "subset": subset_name,
                        "n_observations": count,
                        "ARI": adjusted_rand_score(reference[valid], predicted[valid])
                        if count >= 2
                        else np.nan,
                        "NMI": normalized_mutual_info_score(reference[valid], predicted[valid])
                        if count >= 2
                        else np.nan,
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["subset", "label_key"], kind="mergesort"
    ).reset_index(drop=True)


def select_best_clustering(
    results_by_feature_set: Mapping[str, Mapping[Any, pd.DataFrame]],
    metadata_by_feature_set: Mapping[str, Mapping[Any, pd.DataFrame]],
    labels_by_feature_set: Mapping[str, Mapping[Any, Mapping[str, Any]]],
    oracle_metrics_by_feature_set: Mapping[str, Mapping[Any, pd.DataFrame]],
    embeddings_by_feature_set: Mapping[str, Mapping[Any, Any]],
    *,
    feature_set: str,
    state: str,
    subset: str = "all",
    metric: str = "NMI",
) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Return the clustering and labels with the best requested oracle score.

    ``feature_set`` chooses the outer dictionary key (``"all"`` or
    ``"highly_variable"``). ``state`` selects the oracle label column
    (``"state4"`` or ``"state6"``), while ``subset`` selects the evaluation
    population recorded by :func:`compare_with_oracle` (``"all"`` or ``"pure"``).
    ``metric`` is either ``"NMI"`` or ``"ARI"``. Ties are resolved by the order
    the embedding keys and labels appear in the input mappings. Each input mapping
    uses feature sets as outer keys and embedding identifiers as inner keys, for
    example component counts for PCA/ICA or run names for autoencoder embeddings.

    Returns ``(best_embedding, best_labels, best_score)``. ``best_labels`` is a one-entry
    mapping keyed by the selected label key, so it can be passed directly to
    :func:`plot_embedding_umap`.
    """
    if feature_set not in ("all", "highly_variable"):
        raise ValueError("feature_set must be 'all' or 'highly_variable'")
    if state not in ("state4", "state6"):
        raise ValueError("state must be 'state4' or 'state6'")
    if subset not in ("all", "pure"):
        raise ValueError("subset must be 'all' or 'pure'")
    metric = metric.upper()
    if metric not in ("NMI", "ARI"):
        raise ValueError("metric must be 'NMI' or 'ARI'")

    collections = {
        "results": results_by_feature_set,
        "metadata": metadata_by_feature_set,
        "labels": labels_by_feature_set,
        "oracle metrics": oracle_metrics_by_feature_set,
        "embeddings": embeddings_by_feature_set,
    }
    for name, collection in collections.items():
        if not isinstance(collection, Mapping) or feature_set not in collection:
            raise ValueError(f"{name} must contain feature_set={feature_set!r}")

    component_maps = {
        name: collection[feature_set] for name, collection in collections.items()
    }
    embedding_keys = list(component_maps["oracle metrics"])
    if not embedding_keys:
        raise ValueError(f"no oracle metrics found for feature_set={feature_set!r}")

    best_score = -np.inf
    best_embedding = None
    best_labels = None

    for embedding_key in embedding_keys:
        missing = [
            name for name, values in component_maps.items()
            if embedding_key not in values
        ]
        if missing:
            raise ValueError(
                f"embedding key {embedding_key!r} is missing from: {', '.join(missing)}"
            )

        results = component_maps["results"][embedding_key]
        metadata = component_maps["metadata"][embedding_key]
        labels_for_count = component_maps["labels"][embedding_key]
        oracle_metrics = component_maps["oracle metrics"][embedding_key]
        embedding = _as_embedding(component_maps["embeddings"][embedding_key])
        required_metric_columns = {"label_key", "oracle", "subset", metric}
        if not isinstance(oracle_metrics, pd.DataFrame) or not required_metric_columns.issubset(
            oracle_metrics.columns
        ):
            raise ValueError(
                f"oracle metrics for embedding key {embedding_key!r} "
                f"must contain {sorted(required_metric_columns)}"
            )
        if not isinstance(results, pd.DataFrame) or not {
            "algorithm", "target_clusters"
        }.issubset(results.columns):
            raise ValueError(
                f"results for embedding key {embedding_key!r} must contain "
                "algorithm and target_clusters"
            )
        if not isinstance(metadata, pd.DataFrame) or not {
            "label_key", "algorithm", "target_clusters"
        }.issubset(metadata.columns):
            raise ValueError(
                f"metadata for embedding key {embedding_key!r} must contain "
                "label_key, algorithm, and target_clusters"
            )
        if not isinstance(labels_for_count, Mapping):
            raise TypeError(
                f"labels for embedding key {embedding_key!r} must be a mapping"
            )

        candidates = oracle_metrics.loc[
            (oracle_metrics["oracle"] == state)
            & (oracle_metrics["subset"] == subset)
            & oracle_metrics[metric].notna()
        ]
        for candidate in candidates.itertuples(index=False):
            label_key = str(candidate.label_key)
            if label_key not in labels_for_count:
                raise KeyError(
                    f"labels for embedding key {embedding_key!r} "
                    f"do not contain {label_key!r}"
                )
            matching_metadata = metadata.loc[metadata["label_key"] == label_key]
            if len(matching_metadata) != 1:
                raise ValueError(
                    f"metadata must contain exactly one entry for label_key={label_key!r}"
                )
            config = matching_metadata.iloc[0]
            target_matches = results["target_clusters"].isna() if pd.isna(
                config["target_clusters"]
            ) else results["target_clusters"].eq(config["target_clusters"])
            matching_result = results.loc[
                (results["algorithm"] == config["algorithm"]) & target_matches
            ]
            if len(matching_result) != 1:
                raise ValueError(
                    f"results must contain exactly one row for label_key={label_key!r}"
                )

            prediction = np.asarray(labels_for_count[label_key])
            if prediction.ndim != 1 or len(prediction) != len(embedding):
                raise ValueError(
                    f"labels for {label_key!r} must match the embedding observations"
                )
            score = float(getattr(candidate, metric))
            if score > best_score:
                best_score = score
                best_embedding = embedding
                best_labels = {label_key: prediction.copy()}

    if best_embedding is None or best_labels is None:
        raise ValueError(
            f"no valid {metric} scores found for state={state!r}, subset={subset!r}, "
            f"feature_set={feature_set!r}"
        )

    return best_embedding, best_labels, best_score


def plot_embedding_umap(
    embedding: Any,
    cluster_labels: Any,
    oracle_labels: Any,
    *,
    reference_name: str = "oracle",
    mask: Any = None,
    seed: int = 2026,
    n_neighbors: int = 15,
    n_columns: int = 3,
) -> tuple[Any, np.ndarray]:
    """Plot an oracle partition and generated clusterings in shared UMAP coordinates.

    The input embedding is used directly to calculate one UMAP coordinate set. Pass
    any feature-selected, PCA/ICA, or autoencoder embedding; this function does not
    inspect feature metadata or refit clustering.
    """
    import scanpy as sc

    X = _as_embedding(embedding)
    predictions = _as_label_mapping(cluster_labels, "prediction")
    if isinstance(oracle_labels, Mapping):
        if reference_name not in oracle_labels:
            raise ValueError(f"oracle_labels has no entry named {reference_name!r}")
        reference = np.asarray(oracle_labels[reference_name])
    else:
        reference = np.asarray(oracle_labels)
    if reference.ndim != 1 or len(reference) != len(X):
        raise ValueError("oracle labels must be one-dimensional and match embedding rows")
    if any(len(labels) != len(X) for labels in predictions.values()):
        raise ValueError("each predicted label vector must match embedding rows")
    if n_neighbors < 2 or n_columns < 1:
        raise ValueError("n_neighbors must be at least 2 and n_columns must be positive")

    valid = ~pd.isna(reference)
    if mask is not None:
        mask_array = np.asarray(mask, dtype=bool)
        if mask_array.ndim != 1 or len(mask_array) != len(X):
            raise ValueError("mask must be one-dimensional and match embedding rows")
        valid &= mask_array
    if valid.sum() < 3:
        raise ValueError("at least three observations need valid oracle labels for UMAP")

    X_labeled = X[valid]
    adata = sc.AnnData(X=X_labeled)
    sc.pp.neighbors(
        adata,
        n_neighbors=min(int(n_neighbors), len(X_labeled) - 1),
        use_rep="X",
        random_state=seed,
    )
    sc.tl.umap(adata, random_state=seed)
    coordinates = adata.obsm["X_umap"]

    plot_specs = [(reference_name, reference[valid])]
    plot_specs.extend((key, labels[valid]) for key, labels in predictions.items())
    n_rows = ceil(len(plot_specs) / n_columns)
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(5 * n_columns, 4 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )
    for index, ax in enumerate(axes.flat):
        if index >= len(plot_specs):
            ax.set_axis_off()
            continue
        title, labels = plot_specs[index]
        codes, categories = pd.factorize(pd.Series(labels, dtype="object"), sort=False)
        cmap = plt.get_cmap("tab20", max(1, len(categories)))
        ax.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=codes,
            cmap=cmap,
            vmin=-0.5,
            vmax=max(0.5, len(categories) - 0.5),
            s=8,
            alpha=0.8,
            linewidths=0,
        )
        handles = [
            Line2D([], [], marker="o", linestyle="", color=cmap(i), label=str(category), markersize=5)
            for i, category in enumerate(categories)
        ]
        ax.legend(handles=handles, title="Cluster", loc="best", fontsize=7, title_fontsize=8)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Oracle and predicted clusters | reference={reference_name}")
    plt.show()
    return fig, axes


def plot_pca_explained_variance(
    data: Any,
    *,
    max_components: int = 100,
    seed: int = 0,
    variance_threshold: float = 0.9,
) -> tuple[PCA, pd.DataFrame]:
    """Plot PCA variance diagnostics for a supplied feature matrix.

    The matrix is standardized before fitting so the Kaiser eigenvalue > 1 rule is
    interpretable. Feature selection should be performed by the caller.
    """
    X = _as_embedding(data)
    if not 3 <= max_components <= min(X.shape):
        raise ValueError(f"max_components must be between 3 and {min(X.shape)}")
    if not 0 < variance_threshold <= 1:
        raise ValueError("variance_threshold must be in (0, 1]")

    X = StandardScaler().fit_transform(X)
    pca = PCA(n_components=max_components, svd_solver="randomized", random_state=seed).fit(X)
    components = np.arange(1, max_components + 1)
    eigenvalues = pca.explained_variance_
    cumulative = np.cumsum(pca.explained_variance_ratio_)

    cumulative_hits = np.flatnonzero(cumulative >= variance_threshold)
    cumulative_count = int(cumulative_hits[0] + 1) if len(cumulative_hits) else None
    if np.isclose(eigenvalues[0], eigenvalues[-1]):
        elbow_count = None
    else:
        x_scaled = np.linspace(0, 1, max_components)
        y_scaled = (eigenvalues - eigenvalues[-1]) / (eigenvalues[0] - eigenvalues[-1])
        elbow_count = int(np.argmax(np.abs(y_scaled - (1 - x_scaled))) + 1)

    kaiser_count = int(np.count_nonzero(eigenvalues > 1))
    kaiser_at_limit = kaiser_count == max_components and eigenvalues[-1] > 1
    suggestions = pd.DataFrame(
        [
            {
                "method": "cumulative_variance",
                "n_components": cumulative_count,
                "explained_variance": float(cumulative[cumulative_count - 1])
                if cumulative_count
                else float(cumulative[-1]),
                "criterion_met": cumulative_count is not None,
                "at_limit": cumulative_count is None or cumulative_count == max_components,
            },
            {
                "method": "scree_elbow",
                "n_components": elbow_count,
                "explained_variance": float(cumulative[elbow_count - 1])
                if elbow_count
                else np.nan,
                "criterion_met": elbow_count is not None,
                "at_limit": elbow_count is None or elbow_count == max_components,
            },
            {
                "method": "kaiser_eigenvalue_gt_1",
                "n_components": None if kaiser_at_limit else kaiser_count,
                "explained_variance": float(cumulative[kaiser_count - 1])
                if kaiser_count and not kaiser_at_limit
                else np.nan,
                "criterion_met": not kaiser_at_limit,
                "at_limit": kaiser_at_limit,
            },
        ]
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(components, eigenvalues, marker=".")
    axes[0].axhline(1, color="gray", linestyle="--", linewidth=1, label="Kaiser λ=1")
    axes[0].set(title="PCA scree plot", xlabel="Component", ylabel="Eigenvalue")
    axes[1].plot(components, cumulative, marker=".")
    axes[1].axhline(
        variance_threshold,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"Threshold {variance_threshold:.0%}",
    )
    for suggestion in suggestions.itertuples():
        if suggestion.n_components is not None and not pd.isna(suggestion.n_components):
            count = int(suggestion.n_components)
            if count > 0:
                axes[0].axvline(count, linestyle=":", alpha=0.4, label=suggestion.method)
                axes[1].scatter(count, cumulative[count - 1], label=suggestion.method, marker="+", s=300)
    axes[1].set(
        title="Cumulative explained variance",
        xlabel="Number of components",
        ylabel="Cumulative ratio",
        ylim=(0, 1.05),
    )
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    plt.show()
    return pca, suggestions


# ---------------------------------------------------------------------------
# Oracle labels and masks
# ---------------------------------------------------------------------------
def get_oracle(adata: Any) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return ``(oracle_labels, oracle_masks)`` built from ``adata.obs``.

    ``oracle_labels`` holds ``state4`` and ``state6``. ``oracle_masks`` holds ``all``
    (cells that have a state label) and ``pure`` (labelled cells with a clear-cut
    state, ``is_pure``). This is the single place where these are defined.
    """
    obs = adata.obs
    missing = {"state4", "state6", "has_state_label", "is_pure"} - set(obs.columns)
    if missing:
        raise KeyError(f"adata.obs is missing columns: {sorted(missing)}")
    oracle_labels = {
        "state4": obs["state4"].to_numpy(),
        "state6": obs["state6"].to_numpy(),
    }
    labelled = obs["has_state_label"].fillna(False).to_numpy(dtype=bool)
    oracle_masks = {
        "all": labelled,
        "pure": labelled & obs["is_pure"].fillna(False).to_numpy(dtype=bool),
    }
    return oracle_labels, oracle_masks


# ---------------------------------------------------------------------------
# Embedding sweeps (one clustering + oracle evaluation per embedding)
# ---------------------------------------------------------------------------
class SweepResult(NamedTuple):
    """Outputs of :func:`sweep_embeddings`, in the argument order of
    :func:`select_best_clustering` so that ``select_best_clustering(*sweep, ...)`` works.

    Every field is ``{feature_set: {key: value}}`` where ``key`` is the number of
    components (or ``None`` for a raw, unreduced embedding).
    """

    results: dict
    metadata: dict
    labels: dict
    oracle_metrics: dict
    embeddings: dict


def sweep_embeddings(
    embed_fn: Callable[[str, int | None], Any],
    components: Mapping[str, Sequence[int | None]],
    oracle_labels: Mapping[str, np.ndarray],
    oracle_masks: Mapping[str, np.ndarray],
    *,
    seed: int,
) -> SweepResult:
    """Cluster and evaluate one embedding per ``(feature_set, n_components)``.

    ``embed_fn(feature_set, n_components)`` builds the embedding (``n_components`` is
    ``None`` for raw features). Clustering never sees the oracle; ``compare_with_oracle``
    only scores the resulting partitions. Label keys end in ``_n_components_<n>``
    (no suffix for raw features).
    """
    sweep = SweepResult({}, {}, {}, {}, {})
    for feature_set, counts in components.items():
        for field in sweep:
            field[feature_set] = {}
        for n in counts:
            embedding = embed_fn(feature_set, n)
            suffix = None if n is None else f"n_components_{n}"
            results, metadata, labels = cluster_embedding(embedding, seed=seed, label_suffix=suffix)
            comparisons = compare_with_oracle(labels, oracle_labels, masks=oracle_masks)
            if n is not None:
                comparisons["n_components"] = n
                metadata["n_components"] = n
            sweep.results[feature_set][n] = results
            sweep.metadata[feature_set][n] = metadata
            sweep.labels[feature_set][n] = labels
            sweep.oracle_metrics[feature_set][n] = comparisons
            sweep.embeddings[feature_set][n] = embedding
    return sweep


def _stack(tables: Mapping[Any, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(list(tables.values()), ignore_index=True)


def display_sweep_report(
    sweep: SweepResult,
    feature_set: str,
    oracle_labels: Mapping[str, np.ndarray],
    oracle_masks: Mapping[str, np.ndarray],
    *,
    family: str,
    state: str,
    subset: str,
    metric: str,
    seed: int,
    select_best: bool = True,
) -> None:
    """Display the metric tables of one feature set and plot its UMAP.

    With ``select_best`` the clustering with the highest oracle ``metric`` is plotted.
    Because that choice uses the oracle, its score is an optimistic upper bound and
    must not be read as an unbiased estimate. Without ``select_best`` (single
    embedding, e.g. raw features) every clustering is drawn.
    """
    from IPython.display import display

    print(f"{family} | features={feature_set} | reference state={state}, subset={subset}")
    display(_stack(sweep.metadata[feature_set]))
    display(_stack(sweep.results[feature_set]).round(3))
    display(
        _stack(sweep.oracle_metrics[feature_set])
        .sort_values(["subset", "label_key"], kind="mergesort")
        .reset_index(drop=True)
        .round(3)
    )
    if select_best:
        embedding, labels, score = select_best_clustering(
            *sweep, feature_set=feature_set, state=state, subset=subset, metric=metric
        )
        print(f"Best clustering (oracle-selected, optimistic) on {metric}: {score:.3f}")
    else:
        (key,) = sweep.embeddings[feature_set]
        embedding, labels = sweep.embeddings[feature_set][key], sweep.labels[feature_set][key]
    plot_embedding_umap(
        embedding, labels, oracle_labels[state],
        reference_name=state, mask=oracle_masks[subset], seed=seed,
    )


# ---------------------------------------------------------------------------
# Evaluation tables shared by the baseline export and the autoencoder notebook
# ---------------------------------------------------------------------------
def evaluation_table(
    results: pd.DataFrame,
    metadata: pd.DataFrame,
    oracle_metrics: pd.DataFrame,
    **columns: Any,
) -> pd.DataFrame:
    """One row per (clustering, oracle, subset): cluster metrics joined with ARI/NMI.

    ``results`` and ``metadata`` come from :func:`cluster_embedding` (same row order),
    ``oracle_metrics`` from :func:`compare_with_oracle`. Extra keyword arguments are
    inserted as constant leading columns (e.g. ``dataset="baseline"``).
    """
    if len(results) != len(metadata):
        raise ValueError("results and metadata must have the same number of rows")
    table = results.assign(label_key=metadata["label_key"].to_numpy()).merge(
        oracle_metrics, on="label_key", validate="one_to_many"
    )
    for position, (name, value) in enumerate(columns.items()):
        table.insert(position, name, value)
    return table


def baseline_evaluation_table(sweeps: Mapping[str, SweepResult]) -> pd.DataFrame:
    """Stack the evaluation tables of every baseline embedding.

    ``sweeps`` maps a family name (``"raw"``, ``"PCA"``, ``"ICA"``) to its
    :class:`SweepResult`. The ``embedding`` column is ``raw_<features>`` or
    ``<family>_<features>_<n_components>``, the identifier used by notebook 03.
    """
    tables = []
    for family, sweep in sweeps.items():
        for feature_set, by_key in sweep.results.items():
            for key in by_key:
                name = f"{family}_{feature_set}" if key is None else f"{family}_{feature_set}_{key}"
                tables.append(
                    evaluation_table(
                        sweep.results[feature_set][key],
                        sweep.metadata[feature_set][key],
                        sweep.oracle_metrics[feature_set][key],
                        dataset="baseline",
                        embedding=name,
                    )
                )
    if not tables:
        raise ValueError("no baseline sweep to export")
    return pd.concat(tables, ignore_index=True)


def display_embedding_report(
    adata: Any,
    embedding: Any,
    emb_dim: int,
    state: str = "state6",
    subset: str = "pure",
    seed: int = 2026,
) -> None:
    """Cluster any embedding, compare it with the oracle, display tables and plot the UMAP."""
    from IPython.display import display

    oracle_labels, oracle_masks = get_oracle(adata)
    results, metadata, labels = cluster_embedding(
        embedding, seed=seed, label_suffix=f"emb_dim_{emb_dim}"
    )
    oracle_results = compare_with_oracle(labels, oracle_labels, masks=oracle_masks)

    display(metadata)
    display(results.round(3))
    display(oracle_results.sort_values(["subset", "label_key"], kind="mergesort").reset_index(drop=True).round(3))
    plot_embedding_umap(
        embedding, labels, oracle_labels[state],
        reference_name=state, mask=oracle_masks[subset], seed=seed,
    )
