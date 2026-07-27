from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, TypeVar, cast

import joblib
import numpy as np
import pandas as pd
from safetensors.torch import save_file
from scipy import sparse
from tqdm.auto import tqdm

from logan.answer import answers_for_trajectory
from logan.config import ExperimentConfig, SegmenterCandidate
from logan.data import (
    AtomicEncoder,
    data_quality_payload,
    discover_messages,
    load_incidents,
    make_splits,
)
from logan.domain import Incident, SegmentationResult, SegmenterIncident, StateSequence
from logan.forecasting.baselines import ForecastBaselines, baseline_predictions
from logan.forecasting.dataset import (
    WindowedForecastDataset,
    build_forecast_trajectories,
    trajectory_diagnostics,
)
from logan.forecasting.finite import NonFiniteError
from logan.forecasting.metrics import forecasting_metrics as balanced_forecasting_metrics
from logan.forecasting.transformer import train_transformer, transformer_predictions
from logan.identity import exact_event_signature
from logan.rca import (
    DECISIVE_METRIC,
    QUALITY_METRICS,
    CosineKNNRCA,
    evaluate_rca,
    paired_bootstrap_quality,
)
from logan.representations import (
    ALL_REPRESENTATIONS,
    ALTERNATIVE_REPRESENTATIONS,
    BASELINE_REPRESENTATION,
    RepresentationMatrices,
    StateRepresentation,
    WholeLogTfidf,
    build_representation_bundle,
)
from logan.segmentation.base import Segmenter
from logan.segmentation.gaps import SigmaTimeGapSegmenter, TimeGapSegmenter
from logan.segmentation.metrics import (
    boundary_f1,
    event_type_set,
    structural_metrics,
)
from logan.segmentation.pseudo import (
    complete_linkage_clusters,
    jaccard_silhouette,
)
from logan.segmentation.voting_experts import VotingExpertsSegmenter
from logan.states import StateCatalog
from logan.storage import RunStore

LOGGER = logging.getLogger("logan")
METHOD_COMPLEXITY = {"time_gap": 0, "sigma_time_gap": 1, "voting_experts": 2}


def configure_logging(path: Path | None) -> logging.Logger:
    logger = logging.getLogger("logan")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%dT%H:%M:%S%z"
    )
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if path is not None:
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


@contextmanager
def logged_stage(
    logger: logging.Logger,
    name: str,
    statuses: dict[str, dict[str, object]],
) -> Iterator[None]:
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()  # noqa: UP017 - Python 3.10 support
    statuses[name] = {"status": "START", "started_at": started_at}
    logger.info("stage=%s status=START started_at=%s", name, started_at)
    try:
        yield
    except BaseException as error:
        status = "MODEL_FAILED_NONFINITE" if isinstance(error, NonFiniteError) else "FAILED"
        statuses[name] = {
            "status": status,
            "started_at": started_at,
            "runtime_seconds": time.perf_counter() - started,
            "reason": type(error).__name__,
        }
        logger.error("stage=%s status=%s error_type=%s", name, status, type(error).__name__)
        raise
    statuses[name] = {
        "status": "DONE",
        "started_at": started_at,
        "runtime_seconds": time.perf_counter() - started,
    }
    logger.info("stage=%s status=DONE duration_seconds=%.3f", name, time.perf_counter() - started)


def make_segmenter(candidate: SegmenterCandidate) -> Segmenter:
    if candidate.name == "time_gap":
        return TimeGapSegmenter(float(candidate.parameters["threshold_seconds"]))
    if candidate.name == "sigma_time_gap":
        return SigmaTimeGapSegmenter()
    if candidate.name == "voting_experts":
        return VotingExpertsSegmenter(
            int(candidate.parameters["window_size"]), int(candidate.parameters["minimum_votes"])
        )
    raise ValueError(f"unsupported segmenter family: {candidate.name}")


T = TypeVar("T")


def _subsample(values: Sequence[T], share: float, seed: int) -> tuple[T, ...]:
    size = max(1, min(len(values), int(round(len(values) * share))))
    indices = np.sort(np.random.default_rng(seed).choice(len(values), size, replace=False))
    return tuple(values[int(index)] for index in indices)


def _fit_results(
    candidate: SegmenterCandidate,
    views: Sequence[SegmenterIncident],
    *,
    context: str,
    logger: logging.Logger | None = None,
) -> tuple[Segmenter, tuple[SegmentationResult, ...]]:
    started = time.perf_counter()
    if logger is not None:
        logger.info(
            "segmentation phase=fit_transform context=%s candidate=%s incidents=%d status=START",
            context,
            candidate.candidate_id,
            len(views),
        )
    model = make_segmenter(candidate)
    results = model.fit_transform(views)
    if logger is not None:
        logger.info(
            "segmentation phase=fit_transform context=%s candidate=%s incidents=%d events=%d "
            "status=DONE duration_seconds=%.3f",
            context,
            candidate.candidate_id,
            len(views),
            sum(len(result.occurrences) for result in results),
            time.perf_counter() - started,
        )
    return model, results


def _ve_stability(
    candidate: SegmenterCandidate,
    views: Sequence[SegmenterIncident],
    config: ExperimentConfig,
    logger: logging.Logger | None = None,
) -> float:
    repeated: list[tuple[SegmentationResult, ...]] = []
    stability = config.segmentation.stability
    seeds = tqdm(
        stability.seeds,
        desc=f"VE repeats {candidate.candidate_id}",
        unit="fit",
        leave=False,
        disable=not config.progress.enabled,
        mininterval=config.progress.mininterval,
    )
    for repeat_index, seed in enumerate(seeds, start=1):
        started = time.perf_counter()
        if logger is not None:
            logger.info(
                "segmentation phase=ve_stability candidate=%s repeat=%d/%d seed=%d status=START",
                candidate.candidate_id,
                repeat_index,
                len(stability.seeds),
                seed,
            )
        model = make_segmenter(candidate).fit(_subsample(views, stability.subsample_share, seed))
        repeated.append(model.transform_many(views))
        if logger is not None:
            logger.info(
                "segmentation phase=ve_stability candidate=%s repeat=%d/%d seed=%d "
                "status=DONE duration_seconds=%.3f",
                candidate.candidate_id,
                repeat_index,
                len(stability.seeds),
                seed,
                time.perf_counter() - started,
            )
    incident_scores = []
    for incident_index in range(len(views)):
        fits = [
            tuple(boundary.position for boundary in result[incident_index].boundaries[1:-1])
            for result in repeated
        ]
        incident_scores.append(
            float(np.mean([boundary_f1(left, right) for left, right in combinations(fits, 2)]))
        )
    return float(np.mean(incident_scores))


@dataclass(frozen=True)
class UniquePseudoEvents:
    signatures: tuple[str, ...]
    token_sets: tuple[frozenset[str], ...]
    occurrence_counts: tuple[int, ...]
    incident_support: tuple[int, ...]


def _unique_pseudo_events(
    incidents: Sequence[Incident],
    results: Sequence[SegmentationResult],
    progress_callback: Callable[[int, int], None] | None = None,
) -> UniquePseudoEvents:
    tokens: dict[str, frozenset[str]] = {}
    counts: dict[str, int] = {}
    supports: dict[str, set[str]] = {}
    total = len(incidents)
    for incident_index, (incident, result) in enumerate(
        zip(incidents, results, strict=True), start=1
    ):
        for occurrence in result.occurrences:
            signature = exact_event_signature(incident, occurrence.start_idx, occurrence.end_idx)
            if signature not in tokens:
                tokens[signature] = event_type_set(
                    incident.messages[occurrence.start_idx : occurrence.end_idx]
                )
            counts[signature] = counts.get(signature, 0) + 1
            supports.setdefault(signature, set()).add(incident.key.serialized)
        if progress_callback is not None:
            progress_callback(incident_index, total)
    signatures = tuple(sorted(tokens))
    return UniquePseudoEvents(
        signatures,
        tuple(tokens[signature] for signature in signatures),
        tuple(counts[signature] for signature in signatures),
        tuple(len(supports[signature]) for signature in signatures),
    )


def _pseudo_partition(
    incidents: Sequence[Incident],
    results: Sequence[SegmentationResult],
    config: ExperimentConfig,
    *,
    context: str,
    logger: logging.Logger | None = None,
) -> tuple[float, int]:
    started = time.perf_counter()
    if logger is not None:
        logger.info(
            "segmentation phase=pseudo_cluster context=%s operation=exact_event_collection "
            "incidents=%d status=START",
            context,
            len(incidents),
        )
    collection_progress = tqdm(
        total=len(incidents),
        desc=f"Collect exact events {context}",
        unit="incident",
        leave=False,
        disable=not config.progress.enabled,
        mininterval=config.progress.mininterval,
    )
    previous_incident = 0

    def report_collection(completed: int, total: int) -> None:
        nonlocal previous_incident
        collection_progress.update(max(0, completed - previous_incident))
        previous_incident = completed
        log_interval = max(1, total // 10)
        if logger is not None and (
            completed == 1 or completed == total or completed % log_interval == 0
        ):
            logger.info(
                "segmentation phase=pseudo_cluster context=%s operation=exact_event_collection "
                "progress=%d/%d",
                context,
                completed,
                total,
            )

    collection_started = time.perf_counter()
    try:
        unique = _unique_pseudo_events(incidents, results, report_collection)
    finally:
        collection_progress.close()
    if logger is not None:
        logger.info(
            "segmentation phase=pseudo_cluster context=%s operation=exact_event_collection "
            "unique_exact_events=%d status=DONE duration_seconds=%.3f",
            context,
            len(unique.signatures),
            time.perf_counter() - collection_started,
        )
        logger.info(
            "segmentation phase=pseudo_cluster context=%s unique_exact_events=%d status=START",
            context,
            len(unique.signatures),
        )
    block_axis = max(
        1,
        math.ceil(len(unique.signatures) / config.segmentation.pseudo_clusters.block_size),
    )
    block_total = block_axis * (block_axis + 1) // 2
    block_progress = tqdm(
        total=block_total,
        desc=f"Jaccard blocks {context}",
        unit="block",
        leave=False,
        disable=not config.progress.enabled,
        mininterval=config.progress.mininterval,
    )
    merge_progress = tqdm(
        total=max(0, len(unique.signatures) - 1),
        desc=f"Complete linkage {context}",
        unit="merge",
        leave=False,
        disable=not config.progress.enabled,
        mininterval=config.progress.mininterval,
    )
    previous_block = 0
    previous_merge = 0

    def report_progress(phase: str, completed: int, total: int) -> None:
        nonlocal previous_block, previous_merge
        if phase == "pairwise_blocks":
            block_progress.update(max(0, completed - previous_block))
            previous_block = completed
            log_interval = max(1, total // 10)
            if logger is not None and (
                completed == 1 or completed == total or completed % log_interval == 0
            ):
                logger.info(
                    "segmentation phase=pseudo_cluster context=%s operation=pairwise_jaccard "
                    "progress=%d/%d",
                    context,
                    completed,
                    total,
                )
        elif phase == "agglomeration_merges":
            merge_progress.update(max(0, completed - previous_merge))
            previous_merge = completed
            log_interval = max(1, total // 10) if total else 1
            if logger is not None and (completed <= 1 or completed % log_interval == 0):
                logger.info(
                    "segmentation phase=pseudo_cluster context=%s "
                    "operation=complete_linkage progress=%d maximum_merges=%d",
                    context,
                    completed,
                    total,
                )

    try:
        pseudo = complete_linkage_clusters(
            unique.token_sets,
            unique.signatures,
            threshold=config.segmentation.pseudo_clusters.jaccard_threshold,
            block_size=config.segmentation.pseudo_clusters.block_size,
            progress_callback=report_progress,
        )
    finally:
        block_progress.close()
        merge_progress.close()
    if logger is not None:
        logger.info(
            "segmentation phase=pseudo_cluster context=%s operation=complete_linkage "
            "merges=%d pseudo_clusters=%d status=DONE",
            context,
            len(unique.signatures) - len(pseudo.clusters),
            len(pseudo.clusters),
        )
    silhouette = jaccard_silhouette(unique.token_sets, pseudo.labels)
    if logger is not None:
        logger.info(
            "segmentation phase=pseudo_cluster context=%s pseudo_clusters=%d "
            "silhouette=%.6f status=DONE duration_seconds=%.3f",
            context,
            len(pseudo.clusters),
            silhouette,
            time.perf_counter() - started,
        )
    return silhouette, len(pseudo.clusters)


@dataclass(frozen=True)
class SegmenterSelection:
    candidate: SegmenterCandidate
    model: Segmenter
    results: tuple[SegmentationResult, ...]
    candidate_frame: pd.DataFrame
    comparison_frame: pd.DataFrame


def _select_segmenter_finalist(
    rows: Sequence[Mapping[str, Any]], silhouette_epsilon: float
) -> Mapping[str, Any]:
    best_silhouette = max(float(row["jaccard_silhouette"]) for row in rows)
    near_silhouette = [
        row
        for row in rows
        if float(row["jaccard_silhouette"]) >= best_silhouette - silhouette_epsilon
    ]
    return min(
        near_silhouette,
        key=lambda row: (
            int(row["pseudo_cluster_count"]),
            int(row["method_complexity"]),
            float(row["runtime_seconds"]),
            str(row["family"]),
        ),
    )


def _select_family_candidate(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    rankable = [
        row for row in rows if bool(row["valid"]) and math.isfinite(float(row["family_objective"]))
    ]
    if not rankable:
        raise ValueError("no valid candidate has a finite family objective")
    return min(
        rankable,
        key=lambda row: (-float(row["family_objective"]), str(row["candidate_id"])),
    )


def _segmentation_validity(
    config: ExperimentConfig, metrics: Mapping[str, float]
) -> tuple[bool, str | None]:
    """The four degeneracy guards of the concept note, applied before ranking."""
    validity = config.segmentation.validity
    failures = []
    if metrics["single_event_incident_share"] > validity.maximum_single_event_incident_share:
        failures.append("single_event_incident_share")
    if metrics["boundary_density"] > validity.maximum_boundary_density:
        failures.append("boundary_density")
    if metrics["singleton_share"] > validity.maximum_singleton_share:
        failures.append("singleton_share")
    if metrics["multi_event_fraction"] < validity.minimum_multi_event_fraction:
        failures.append("multi_event_fraction")
    return not failures, ",".join(failures) or None


def select_segmenter(
    incidents: Sequence[Incident],
    views: Sequence[SegmenterIncident],
    config: ExperimentConfig,
    logger: logging.Logger | None = None,
) -> SegmenterSelection:
    family_rows: list[dict[str, Any]] = []
    finalists: dict[str, SegmenterCandidate] = {}
    for family in config.segmentation.candidate_methods:
        rows: list[dict[str, Any]] = []
        family_candidates = [
            value for value in config.segmentation.candidates if value.name == family
        ]
        if logger is not None:
            logger.info(
                "segmentation phase=family_tuning family=%s candidates=%d status=START",
                family,
                len(family_candidates),
            )
        candidates_progress = tqdm(
            family_candidates,
            desc=f"Tune {family}",
            unit="candidate",
            leave=False,
            disable=not config.progress.enabled,
            mininterval=config.progress.mininterval,
        )
        for candidate in candidates_progress:
            started = time.perf_counter()
            if logger is not None:
                logger.info(
                    "segmentation phase=candidate_fit family=%s candidate=%s status=START",
                    family,
                    candidate.candidate_id,
                )
            _model, results = _fit_results(
                candidate,
                views,
                context=f"family_tuning:{family}",
                logger=logger,
            )
            metrics = structural_metrics(views, results)
            boundary_stability = (
                _ve_stability(candidate, views, config, logger)
                if family == "voting_experts"
                else None
            )
            valid, rejection_reason = _segmentation_validity(config, metrics)
            row = {
                "candidate_id": candidate.candidate_id,
                "family": family,
                "valid": valid,
                "rejection_reason": rejection_reason,
                # Time-threshold families follow D_adj from the concept note.
                # Voting Experts is ranked by repeated-fit boundary stability.
                "family_objective": (
                    boundary_stability
                    if family == "voting_experts"
                    else metrics["adjacent_jaccard_distance"]
                ),
                "boundary_stability_f1": boundary_stability,
                "runtime_seconds": time.perf_counter() - started,
                **metrics,
            }
            rows.append(row)
            family_rows.append(row)
            if logger is not None:
                objective = float(row["family_objective"])
                objective_text = f"{objective:.6f}" if math.isfinite(objective) else "undefined"
                logger.info(
                    "segmentation phase=candidate_fit family=%s candidate=%s valid=%s "
                    "rejection_reason=%s events=%d "
                    "event_occurrences=%d "
                    "boundary_density=%.8f multi_event_fraction=%.6f singleton_share=%.6f "
                    "objective=%s status=DONE duration_seconds=%.3f",
                    family,
                    candidate.candidate_id,
                    valid,
                    rejection_reason or "none",
                    int(metrics["number_of_events"]),
                    int(metrics["event_occurrence_count"]),
                    float(metrics["boundary_density"]),
                    float(metrics["multi_event_fraction"]),
                    float(metrics["singleton_share"]),
                    objective_text,
                    float(row["runtime_seconds"]),
                )
        try:
            family_selected_row = _select_family_candidate(rows)
        except ValueError as error:
            raise ValueError(
                f"every {family} candidate was rejected by the degeneracy guards"
            ) from error
        finalists[family] = next(
            candidate
            for candidate in config.segmentation.candidates
            if candidate.candidate_id == family_selected_row["candidate_id"]
        )
        if logger is not None:
            logger.info(
                "segmentation phase=family_tuning family=%s finalist=%s status=DONE",
                family,
                finalists[family].candidate_id,
            )
    comparison_rows: list[dict[str, Any]] = []
    final_models: dict[str, tuple[Segmenter, tuple[SegmentationResult, ...]]] = {}
    stability_config = config.segmentation.stability
    finalists_progress = tqdm(
        finalists.items(),
        total=len(finalists),
        desc="Compare finalists",
        unit="family",
        leave=False,
        disable=not config.progress.enabled,
        mininterval=config.progress.mininterval,
    )
    for family, candidate in finalists_progress:
        started = time.perf_counter()
        if logger is not None:
            logger.info(
                "segmentation phase=finalist_comparison family=%s candidate=%s status=START",
                family,
                candidate.candidate_id,
            )
        model, results = _fit_results(
            candidate,
            views,
            context=f"finalist_comparison:{family}",
            logger=logger,
        )
        silhouette, cluster_count = _pseudo_partition(
            incidents,
            results,
            config,
            context=f"{family}:full",
            logger=logger,
        )
        comparison_rows.append(
            {
                "family": family,
                "candidate_id": candidate.candidate_id,
                "jaccard_silhouette": silhouette,
                "pseudo_cluster_count": cluster_count,
                "method_complexity": METHOD_COMPLEXITY[family],
                "runtime_seconds": time.perf_counter() - started,
            }
        )
        final_models[family] = (model, results)
        if logger is not None:
            logger.info(
                "segmentation phase=finalist_comparison family=%s silhouette=%.6f "
                "pseudo_clusters=%d status=DONE duration_seconds=%.3f",
                family,
                silhouette,
                cluster_count,
                time.perf_counter() - started,
            )
    selected_row = _select_segmenter_finalist(
        comparison_rows,
        stability_config.silhouette_epsilon,
    )
    selected_family = str(selected_row["family"])
    if logger is not None:
        logger.info(
            "segmentation phase=selection winner=%s candidate=%s status=DONE",
            selected_family,
            finalists[selected_family].candidate_id,
        )
    selected_model, selected_results = final_models[selected_family]
    candidates = pd.DataFrame(family_rows)
    candidates["family_finalist"] = candidates["candidate_id"].isin(
        [candidate.candidate_id for candidate in finalists.values()]
    )
    candidates["selected"] = candidates["candidate_id"].eq(finalists[selected_family].candidate_id)
    comparison = pd.DataFrame(comparison_rows)
    comparison["selected"] = comparison["family"].eq(selected_family)
    return SegmenterSelection(
        finalists[selected_family], selected_model, selected_results, candidates, comparison
    )


def _labeled_indices(incidents: Sequence[Incident]) -> tuple[list[int], tuple[str, ...]]:
    indices = [index for index, incident in enumerate(incidents) if incident.root_cause is not None]
    return indices, tuple(str(incidents[index].root_cause) for index in indices)


def _subset(matrix: sparse.spmatrix, indices: Sequence[int]) -> sparse.csr_matrix:
    return sparse.csr_matrix(matrix)[list(indices)]


def _label_space(*groups: Sequence[Incident]) -> tuple[str, ...]:
    """The fixed set of root-cause classes used by every quality computation."""
    return tuple(
        sorted(
            {
                str(incident.root_cause)
                for group in groups
                for incident in group
                if incident.root_cause is not None
            }
        )
    )


def _evaluate_representation(
    reference: sparse.spmatrix,
    query: sparse.spmatrix,
    reference_incidents: Sequence[Incident],
    query_incidents: Sequence[Incident],
    retrieval_depth: int,
    vote_k: int,
    label_space: Sequence[str],
) -> tuple[list[dict[str, object]], dict[str, object], CosineKNNRCA]:
    reference_indices, reference_labels = _labeled_indices(reference_incidents)
    query_indices, query_labels = _labeled_indices(query_incidents)
    if not reference_indices or not query_indices:
        raise ValueError("RCA evaluation requires labeled reference and query incidents")
    model = CosineKNNRCA(retrieval_depth, vote_k).fit(
        _subset(reference, reference_indices),
        [reference_incidents[index].key for index in reference_indices],
        reference_labels,
    )
    predictions = model.infer_many(
        _subset(query, query_indices), [query_incidents[index].key for index in query_indices]
    )
    rows, metrics = evaluate_rca(predictions, query_labels, label_space)
    return rows, metrics, model


def _bundles(
    train_incidents: Sequence[Incident],
    validation_incidents: Sequence[Incident],
    train_segmentations: Sequence[SegmentationResult],
    validation_segmentations: Sequence[SegmentationResult],
    train_sequences: Sequence[StateSequence],
    validation_sequences: Sequence[StateSequence],
    catalog: StateCatalog,
) -> tuple[
    WholeLogTfidf,
    StateRepresentation,
    RepresentationMatrices,
    RepresentationMatrices,
]:
    whole = WholeLogTfidf(catalog.config.tfidf_ngram_max).fit(train_incidents)
    state = StateRepresentation(catalog.state_count_with_unknown).fit(train_sequences)
    train_bundle = build_representation_bundle(
        train_incidents, train_segmentations, train_sequences, whole, state, catalog
    )
    validation_bundle = build_representation_bundle(
        validation_incidents,
        validation_segmentations,
        validation_sequences,
        whole,
        state,
        catalog,
    )
    return whole, state, train_bundle, validation_bundle


def _rca_split(
    config: ExperimentConfig,
    split_name: str,
    train: RepresentationMatrices,
    query: RepresentationMatrices,
    train_incidents: Sequence[Incident],
    query_incidents: Sequence[Incident],
    vote_k: int,
    label_space: Sequence[str],
) -> tuple[list[dict[str, object]], dict[str, object], dict[str, CosineKNNRCA]]:
    all_rows: list[dict[str, object]] = []
    metrics: dict[str, object] = {}
    models: dict[str, CosineKNNRCA] = {}
    for representation in ALL_REPRESENTATIONS:
        rows, result, model = _evaluate_representation(
            train.by_name(representation),
            query.by_name(representation),
            train_incidents,
            query_incidents,
            config.rca.retrieval_depth,
            vote_k,
            label_space,
        )
        for row in rows:
            row.update({"split": split_name, "representation": representation})
        all_rows.extend(rows)
        metrics[representation] = result
        models[representation] = model
    return all_rows, metrics, models


def _criterion(
    rows: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    config: ExperimentConfig,
    label_space: Sequence[str],
) -> dict[str, object]:
    """The protocol claim ``max_{r in R1} Q(r) > Q(r0)``.

    ``Q`` is the configured classification metric (macro F1); accuracy is reported next
    to it.  Each alternative is additionally compared with the baseline by a paired
    bootstrap that recomputes ``Q`` on every resample.
    """
    metric = config.rca.primary_metric
    if metric != DECISIVE_METRIC:
        raise ValueError(f"the protocol claim is stated for {DECISIVE_METRIC}")
    by_representation: dict[str, list[Mapping[str, Any]]] = {
        name: [row for row in rows if row["representation"] == name] for name in ALL_REPRESENTATIONS
    }
    quality = {
        name: {key: float(cast(Any, metrics[name])["macro"][key]) for key in QUALITY_METRICS}
        for name in ALL_REPRESENTATIONS
    }
    baseline = quality[BASELINE_REPRESENTATION][metric]
    best_alternative = max(
        ALTERNATIVE_REPRESENTATIONS, key=lambda name: (quality[name][metric], name)
    )
    comparisons = {
        f"H_{name}": paired_bootstrap_quality(
            by_representation[name],
            by_representation[BASELINE_REPRESENTATION],
            label_space,
            metric=metric,
            samples=config.rca.bootstrap_samples,
            seed=config.rca.bootstrap_seed,
            confidence_level=config.rca.confidence_level,
        )
        for name in ALTERNATIVE_REPRESENTATIONS
    }
    return {
        "statement": "max_{r in R1} Q(r) > Q(r0)",
        "decisive_metric": metric,
        "reported_metrics": list(QUALITY_METRICS),
        "baseline_representation": BASELINE_REPRESENTATION,
        "alternative_representations": list(ALTERNATIVE_REPRESENTATIONS),
        "quality": quality,
        "baseline_quality": baseline,
        "best_alternative": best_alternative,
        "best_alternative_quality": quality[best_alternative][metric],
        "satisfied": bool(quality[best_alternative][metric] > baseline),
        "paired_bootstrap": comparisons,
    }


def _compact_forecast_rows(
    rows: Sequence[Mapping[str, Any]], top_k: int
) -> list[dict[str, object]]:
    compact = []
    for row in rows:
        probabilities = np.asarray(row["probabilities"], dtype=np.float64)
        ranked = np.argsort(-probabilities)[:top_k]
        value = {key: item for key, item in row.items() if key != "probabilities"}
        value["true_state_probability"] = float(probabilities[int(row["true_next_state"])])
        value["top_k_state_ids"] = ranked.tolist()
        value["top_k_probabilities"] = probabilities[ranked].tolist()
        compact.append(value)
    return compact


def _save_sparse_bundles(path: Path, bundles: Mapping[str, RepresentationMatrices]) -> None:
    payload: dict[str, np.ndarray] = {}
    for split_name, bundle in bundles.items():
        payload[f"{split_name}_keys"] = np.asarray([key.serialized for key in bundle.keys])
        for representation in ALL_REPRESENTATIONS:
            matrix = bundle.by_name(representation).tocsr()
            prefix = f"{split_name}_{representation}"
            payload[f"{prefix}_data"] = matrix.data
            payload[f"{prefix}_indices"] = matrix.indices
            payload[f"{prefix}_indptr"] = matrix.indptr
            payload[f"{prefix}_shape"] = np.asarray(matrix.shape)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **payload)


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_stage(relative: str) -> str:
    if relative.startswith(
        ("segmentation_", "selected_pipeline", "models/atomic", "models/segmenter")
    ):
        return "segmenter_selection"
    if relative.startswith(("state_catalog", "models/state_catalog")):
        return "state_catalog"
    if relative.startswith(
        (
            "forecast_training",
            "forecasting_data_diagnostics",
            "models/forecasting_baselines",
            "models/transformer",
            "models/next_state_transformer",
            "nonfinite_",
        )
    ):
        return "forecasting_training"
    if relative.startswith(
        (
            "event_occurrences",
            "incident_representations",
            "models/state_representation",
            "models/whole_log",
            "rca_",
            "forecasting_",
            "answers",
        )
    ):
        return "validation_evaluation"
    return "run"


def _write_manifest(
    store: RunStore,
    config: ExperimentConfig,
    split_hash: str | None,
    statuses: Mapping[str, Mapping[str, object]],
) -> None:
    split_payload = json.loads(store.path("split.json").read_text(encoding="utf-8"))
    split_sizes = {name: len(split_payload[name]) for name in ("train", "validation")}
    event_count = (
        len(pd.read_parquet(store.path("event_occurrences.parquet"), columns=["state_id"]))
        if store.path("event_occurrences.parquet").is_file()
        else None
    )
    state_count = (
        int(
            pd.read_parquet(store.path("state_catalog.parquet"), columns=["state_id"])[
                "state_id"
            ].nunique()
        )
        + 1
        if store.path("state_catalog.parquet").is_file()
        else None
    )
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(store.run_dir.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            relative = str(path.relative_to(store.run_dir))
            stage = _artifact_stage(relative)
            stage_payload = statuses.get(stage, {})
            files[relative] = {
                "bytes": path.stat().st_size,
                "sha256": _file_hash(path),
                "config_hash": config.config_hash,
                "split_hash": split_hash,
                "schema_version": config.artifacts.schema_version,
                "seed": config.run.seed,
                "code_version": None,
                "stage": stage,
                "stage_status": stage_payload.get("status", "UNKNOWN"),
                "stage_runtime_seconds": stage_payload.get("runtime_seconds"),
                "failure_reason": stage_payload.get("reason"),
                "split_sizes": split_sizes,
                "event_occurrence_count": event_count,
                "state_count_with_unknown": state_count,
                "upstream_dependency_hashes": {
                    "config": config.config_hash,
                    "split": split_hash,
                },
                "sensitive_content": relative.endswith("event_occurrences.parquet"),
            }
    store.write_json(
        "artifact_manifest.json",
        {
            "schema_version": config.artifacts.schema_version,
            "config_hash": config.config_hash,
            "split_hash": split_hash,
            "split_sizes": split_sizes,
            "event_occurrence_count": event_count,
            "state_count_with_unknown": state_count,
            "stage_statuses": statuses,
            "artifact_count": len(files) + 1,
            "total_bytes": sum(int(value["bytes"]) for value in files.values()),
            "files": files,
            "legacy_compatible": False,
        },
    )


def run_experiment(config: ExperimentConfig, *, overwrite: bool = False) -> Path:
    discovery = discover_messages(config.data)
    split = make_splits(config, discovery)
    store = RunStore(config)
    store.prepare(overwrite)
    logger = configure_logging(store.path("run.log"))
    statuses: dict[str, dict[str, object]] = {}
    split_hash: str | None = str(split["split_hash"])
    by_key = {source.key.serialized: source for source in discovery.selected}
    try:
        with logged_stage(logger, "run", statuses):
            logger.info(
                "data eligible_incidents=%d excluded_root_cause_incidents=%d "
                "train=%d validation=%d",
                len(discovery.selected),
                discovery.excluded_root_cause_incidents,
                len(split["train"]),
                len(split["validation"]),
            )
            store.write_yaml("config.yaml", config.serializable())
            store.write_json("data_quality.json", data_quality_payload(discovery, config))
            store.write_json("split.json", split)
            with logged_stage(logger, "segmenter_selection", statuses):
                preparation_started = time.perf_counter()
                logger.info(
                    "segmentation phase=incident_loading split=train incidents=%d status=START",
                    len(split["train"]),
                )
                train_incidents = load_incidents(
                    [by_key[key] for key in split["train"]],
                    progress_enabled=config.progress.enabled,
                    mininterval=config.progress.mininterval,
                    description="load train incidents",
                )
                logger.info(
                    "segmentation phase=incident_loading split=train incidents=%d messages=%d "
                    "status=DONE duration_seconds=%.3f",
                    len(train_incidents),
                    sum(incident.n_messages for incident in train_incidents),
                    time.perf_counter() - preparation_started,
                )
                encoding_started = time.perf_counter()
                logger.info(
                    "segmentation phase=atomic_encoding split=train incidents=%d status=START",
                    len(train_incidents),
                )
                encoder = AtomicEncoder().fit(train_incidents)
                encoded_train = encoder.transform_many(train_incidents)
                train_views = tuple(incident.segmenter_view() for incident in encoded_train)
                logger.info(
                    "segmentation phase=atomic_encoding split=train incidents=%d messages=%d "
                    "vocabulary_size=%d status=DONE duration_seconds=%.3f",
                    len(encoded_train),
                    sum(incident.n_messages for incident in encoded_train),
                    len(encoder.token_to_id),
                    time.perf_counter() - encoding_started,
                )
                selection = select_segmenter(encoded_train, train_views, config, logger)
                store.write_parquet("segmentation_candidates.parquet", selection.candidate_frame)
                store.write_parquet("segmentation_finalists.parquet", selection.comparison_frame)
                store.write_yaml(
                    "selected_pipeline.yaml",
                    {
                        "segmenter_name": selection.candidate.name,
                        "parameters": selection.candidate.parameters,
                        "candidate_id": selection.candidate.candidate_id,
                        "frozen": True,
                    },
                )
                store.write_json("models/atomic_encoder.json", encoder.state())
                store.write_json("models/segmenter.json", selection.model.state())
            with logged_stage(logger, "state_catalog", statuses):
                catalog = StateCatalog(config.states).fit(encoded_train, selection.results)
                catalog.save(store.path("models/state_catalog"))
                store.write_parquet("state_catalog.parquet", catalog.catalog_frame())
                store.write_json("state_catalog_selection.json", catalog.fit_diagnostics)
                train_sequences, train_occurrences = catalog.transform_many(
                    encoded_train, selection.results
                )
                train_occurrences["split"] = "train"
            with logged_stage(logger, "validation", statuses):
                validation_incidents = load_incidents(
                    [by_key[key] for key in split["validation"]],
                    progress_enabled=config.progress.enabled,
                    mininterval=config.progress.mininterval,
                    description="load validation incidents",
                )
                encoded_validation = encoder.transform_many(validation_incidents)
                validation_views = tuple(
                    incident.segmenter_view() for incident in encoded_validation
                )
                validation_segmentations = selection.model.transform_many(validation_views)
                validation_sequences, validation_occurrences = catalog.transform_many(
                    encoded_validation, validation_segmentations
                )
                validation_occurrences["split"] = "validation"
                whole, state, train_bundle, validation_bundle = _bundles(
                    encoded_train,
                    encoded_validation,
                    selection.results,
                    validation_segmentations,
                    train_sequences,
                    validation_sequences,
                    catalog,
                )
                validation_label_space = _label_space(encoded_train, encoded_validation)
                validation_rca_rows, validation_rca_metrics, rca_models = _rca_split(
                    config,
                    "validation",
                    train_bundle,
                    validation_bundle,
                    encoded_train,
                    encoded_validation,
                    config.rca.vote_k,
                    validation_label_space,
                )
            with logged_stage(logger, "forecasting_training", statuses):
                train_forecast_trajectories = build_forecast_trajectories(
                    train_sequences, catalog.unknown_state_id
                )
                validation_forecast_trajectories = build_forecast_trajectories(
                    validation_sequences, catalog.unknown_state_id
                )
                train_forecast_dataset = WindowedForecastDataset(
                    train_forecast_trajectories,
                    config.forecasting.maximum_context_length,
                    config.forecasting.window_stride,
                )
                validation_forecast_dataset = WindowedForecastDataset(
                    validation_forecast_trajectories,
                    config.forecasting.maximum_context_length,
                    config.forecasting.window_stride,
                )
                forecast_data_diagnostics = {
                    "schema_version": 1,
                    "time_target": (
                        "next_known_distinct_event_start - current_run_last_event_finish"
                    ),
                    "unknown_state_id": catalog.unknown_state_id,
                    "known_state_class_count": catalog.n_known_states,
                    "maximum_context_length": (config.forecasting.maximum_context_length),
                    "window_stride": config.forecasting.window_stride,
                    "train": trajectory_diagnostics(
                        train_forecast_trajectories,
                        train_forecast_dataset,
                        catalog.unknown_state_id,
                    ),
                    "validation": trajectory_diagnostics(
                        validation_forecast_trajectories,
                        validation_forecast_dataset,
                        catalog.unknown_state_id,
                    ),
                }
                store.write_json(
                    "forecasting_data_diagnostics.json",
                    forecast_data_diagnostics,
                )
                logger.info(
                    "forecasting diagnostics train_raw_max=%s "
                    "train_compressed_max=%s train_chunks=%d validation_chunks=%d "
                    "train_coverage=%.6f validation_coverage=%.6f",
                    cast(
                        dict[str, object],
                        cast(dict[str, object], forecast_data_diagnostics["train"])[
                            "raw_trajectory_lengths"
                        ],
                    )["maximum"],
                    cast(
                        dict[str, object],
                        cast(dict[str, object], forecast_data_diagnostics["train"])[
                            "compressed_trajectory_lengths"
                        ],
                    )["maximum"],
                    len(train_forecast_dataset),
                    len(validation_forecast_dataset),
                    float(
                        cast(
                            Any,
                            cast(
                                dict[str, object],
                                forecast_data_diagnostics["train"],
                            )["coverage"],
                        )
                    ),
                    float(
                        cast(
                            Any,
                            cast(
                                dict[str, object],
                                forecast_data_diagnostics["validation"],
                            )["coverage"],
                        )
                    ),
                )
                baselines = ForecastBaselines(
                    catalog.state_count_with_unknown,
                    config.forecasting.state_ngram_order,
                    catalog.unknown_state_id,
                ).fit(train_forecast_trajectories)
                store.write_json("models/forecasting_baselines.json", baselines.artifact())
                transformer = train_transformer(
                    train_forecast_trajectories,
                    config.forecasting,
                    catalog.state_count_with_unknown,
                    config.forecasting.maximum_epochs,
                    config.run.seed,
                    validation_trajectories=validation_forecast_trajectories,
                )
                transformer_path = store.path("models/transformer.safetensors")
                save_file(
                    {
                        key: value.detach().cpu().contiguous()
                        for key, value in transformer.model.state_dict().items()
                    },
                    transformer_path,
                )
                train_target_count = sum(
                    value.target_count for value in train_forecast_trajectories
                )
                validation_target_count = sum(
                    value.target_count for value in validation_forecast_trajectories
                )
                store.write_json(
                    "models/next_state_transformer.json",
                    {
                        "schema_version": 4,
                        "artifact_type": "joint_next_state_and_time_checkpoint",
                        "task": (
                            "predict_next_known_distinct_state_and_event_gap"
                            "_from_compressed_state_prefix"
                        ),
                        "inputs": ["state_ids", "causal_position"],
                        "temporal_inputs_used": False,
                        "state_count": catalog.state_count_with_unknown,
                        "unknown_state_id": catalog.unknown_state_id,
                        "target_state_ids": list(range(1, catalog.state_count_with_unknown)),
                        "padding_state_id": transformer.model.padding_state,
                        "architecture": {
                            "attention_backend": config.forecasting.attention_backend,
                            "d_model": config.forecasting.d_model,
                            "n_heads": config.forecasting.n_heads,
                            "n_layers": config.forecasting.n_layers,
                            "feedforward_multiplier": (config.forecasting.feedforward_multiplier),
                            "dropout": config.forecasting.dropout,
                            "attention_epsilon": config.forecasting.attention_epsilon,
                            "position_frequency_base": (config.forecasting.position_frequency_base),
                        },
                        "training": {
                            "seed": config.run.seed,
                            "device": transformer.device,
                            "best_epoch": transformer.best_epoch,
                            "stopped_epoch": transformer.stopped_epoch,
                            "epochs_ran": transformer.epochs_ran,
                            "validation_joint_loss": transformer.validation_loss,
                            "optimizer_steps": transformer.optimizer_steps,
                            "skipped_amp_steps": transformer.skipped_amp_steps,
                            "processed_targets_cumulative": transformer.processed_targets,
                            "train_incidents": len(train_sequences),
                            "validation_incidents": len(validation_sequences),
                            "train_targets_per_epoch": train_target_count,
                            "validation_targets": validation_target_count,
                            "mixed_precision": transformer.mixed_precision,
                            "incident_balancing": ("uniform incident, then uniform chunk"),
                            "maximum_context_length": (transformer.maximum_context_length),
                            "window_stride": transformer.window_stride,
                            "batch_size": transformer.batch_size,
                            "maximum_tokens_per_batch": (transformer.maximum_tokens_per_batch),
                        },
                        "objective": {
                            "formula": (
                                "-log p(next_known_distinct_state | H_j) "
                                "+ lambda (z_j - log(1 + dt_j))^2"
                            ),
                            "lambda": transformer.time_weight,
                            "time_target": (
                                "log1p(target_event_start - current_run_last_event_finish)"
                            ),
                            "inverse_transform": (
                                "expm1(z) added to current_run_last_event_finish"
                                " when that finish is known"
                            ),
                            "heads_trained": "jointly, in one optimiser step",
                        },
                        "state_layout_fingerprint": catalog.state_layout_fingerprint,
                        "config_hash": config.config_hash,
                        "split_hash": split_hash,
                        "weights": {
                            "path": "models/transformer.safetensors",
                            "format": "safetensors",
                            "sha256": _file_hash(transformer_path),
                        },
                    },
                )
                training_history = [dict(row) for row in transformer.history]
                store.write_parquet(
                    "forecast_training_history.parquet", pd.DataFrame(training_history)
                )
                store.write_json("forecast_training_history.json", training_history)
                validation_baseline_rows = baseline_predictions(
                    baselines, validation_forecast_trajectories
                )
                validation_transformer_rows = transformer_predictions(
                    transformer, validation_forecast_trajectories
                )
                validation_forecast_rows = [
                    *validation_baseline_rows,
                    *validation_transformer_rows,
                ]
                for row in validation_forecast_rows:
                    row["split"] = "validation"
                validation_forecast_metrics = {
                    model_name: balanced_forecasting_metrics(
                        [row for row in validation_forecast_rows if row["model"] == model_name],
                        catalog.state_count_with_unknown,
                        top_k_cutoffs=config.forecasting.state_top_k,
                        probability_floor=config.forecasting.probability_floor,
                        probability_sum_tolerance=(config.forecasting.probability_sum_tolerance),
                    )
                    for model_name in (*baselines.model_names, "transformer")
                }
            with logged_stage(logger, "validation_evaluation", statuses):
                store.write_parquet("rca_predictions.parquet", pd.DataFrame(validation_rca_rows))
                store.write_json(
                    "rca_metrics.json",
                    {
                        "protocol": "train_validation",
                        "vote_k": config.rca.vote_k,
                        "validation": validation_rca_metrics,
                        "criterion": _criterion(
                            validation_rca_rows,
                            validation_rca_metrics,
                            config,
                            validation_label_space,
                        ),
                    },
                )
                all_occurrences = pd.concat(
                    [train_occurrences, validation_occurrences],
                    ignore_index=True,
                )
                store.write_parquet("event_occurrences.parquet", all_occurrences)
                _save_sparse_bundles(
                    store.path("incident_representations.npz"),
                    {
                        "train": train_bundle,
                        "validation": validation_bundle,
                    },
                )
                state.save_layout(store.path("models/state_representation.json"))
                joblib.dump(whole, store.path("models/whole_log_tfidf.joblib"))
                forecasting_protocol = (
                    "retrospective_event_prefix"
                    if selection.candidate.name == "voting_experts"
                    else "strict-online"
                )
                forecasting_metrics: dict[str, object] = {
                    "protocol": forecasting_protocol,
                    "evaluation_split": "validation",
                    "target": "next_known_distinct_state",
                    "time_target": (
                        "next_known_distinct_event_start - current_run_last_event_finish"
                    ),
                    "validation": validation_forecast_metrics,
                }
                compact_forecast_rows = _compact_forecast_rows(
                    validation_forecast_rows, config.forecasting.prediction_top_k
                )
                store.write_parquet(
                    "forecasting_predictions.parquet", pd.DataFrame(compact_forecast_rows)
                )
                store.write_json("forecasting_metrics.json", forecasting_metrics)

                # A(I, H_j): the answer the engineer receives for every observed prefix.
                # The online alert reuses the state TF-IDF neighbours, because that is the
                # representation that can be recomputed from a partial state history.
                answer_model = rca_models["state_tfidf"]
                probabilities_by_incident: dict[str, dict[int, np.ndarray]] = {}
                log_delays_by_incident: dict[str, dict[int, float]] = {}
                for row in validation_transformer_rows:
                    serialized = f"{row['dataset_id']}::{row['incident_id']}"
                    position = int(cast(Any, row["compressed_position"]))
                    probabilities_by_incident.setdefault(serialized, {})[position] = np.asarray(
                        row["probabilities"], dtype=np.float64
                    )
                    log_delays_by_incident.setdefault(serialized, {})[position] = float(
                        cast(Any, row["predicted_log_delay"])
                    )
                answer_rows: list[dict[str, object]] = []
                raw_sequence_by_key = {
                    sequence.key.serialized: sequence for sequence in validation_sequences
                }
                for trajectory in validation_forecast_trajectories:
                    serialized = trajectory.key
                    if serialized not in probabilities_by_incident:
                        continue
                    answer_rows.extend(
                        value.payload()
                        for value in answers_for_trajectory(
                            trajectory,
                            raw_sequence_by_key[serialized],
                            probabilities_by_incident[serialized],
                            log_delays_by_incident[serialized],
                            answer_model,
                            state,
                        )
                    )
                store.write_json(
                    "answers.json",
                    {
                        "schema_version": 5,
                        "formula": "A(I, H_j) = (y_hat, N_k(I), c_hat_{j+1}, p_c, t^st_{j+1})",
                        "time_contract": (
                            "delta is available at state entry; absolute timestamp "
                            "is materialized when current run finish is known"
                        ),
                        "split": "validation",
                        "representation": "state_tfidf",
                        "vote_k": config.rca.vote_k,
                        "answers": answer_rows,
                    },
                )
            statuses["mvp"] = {"status": "DONE"}
    except BaseException as error:
        if isinstance(error, NonFiniteError):
            store.write_json(
                "nonfinite_diagnostic.json",
                {"status": error.status, "location": error.location, "sensitive_content": False},
            )
        statuses.setdefault("validation_evaluation", {"status": "BLOCKED_UPSTREAM"})
        statuses.setdefault("mvp", {"status": "BLOCKED_UPSTREAM"})
        store.write_json("run_status.json", statuses)
        _write_manifest(store, config, split_hash, statuses)
        raise
    store.write_json("run_status.json", statuses)
    _write_manifest(store, config, split_hash, statuses)
    return store.run_dir
