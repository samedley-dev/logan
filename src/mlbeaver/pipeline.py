from __future__ import annotations

import hashlib
import json
import logging
import math
import re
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
import yaml
from safetensors.torch import save_file
from scipy import sparse
from sklearn.metrics import f1_score
from tqdm.auto import tqdm

from mlbeaver.config import ExperimentConfig, SegmenterCandidate
from mlbeaver.data import (
    AtomicEncoder,
    data_quality_payload,
    discover_messages,
    load_incidents,
    make_splits,
)
from mlbeaver.domain import Incident, SegmentationResult, SegmenterIncident, StateSequence
from mlbeaver.forecasting.baselines import (
    MarkovForecaster,
    StateForecaster,
    StateNGramForecaster,
    UnigramForecaster,
    baseline_predictions,
)
from mlbeaver.forecasting.finite import NonFiniteError
from mlbeaver.forecasting.time_model import time_predictions, train_time_head
from mlbeaver.forecasting.transformer import train_transformer, transformer_predictions
from mlbeaver.identity import exact_event_signature
from mlbeaver.projected_rca import run_projected_rca
from mlbeaver.rca import (
    CosineKNNRCA,
    evaluate_rca,
    paired_bootstrap_difference,
)
from mlbeaver.representations import (
    RepresentationMatrices,
    StateRepresentation,
    WholeLogTfidf,
    build_representation_bundle,
)
from mlbeaver.segmentation.base import Segmenter
from mlbeaver.segmentation.gaps import SigmaTimeGapSegmenter, TimeGapSegmenter
from mlbeaver.segmentation.metrics import (
    boundary_f1,
    normalized_tokens,
    structural_metrics,
)
from mlbeaver.segmentation.pseudo import (
    complete_linkage_clusters,
    jaccard_silhouette,
)
from mlbeaver.segmentation.voting_experts import VotingExpertsSegmenter
from mlbeaver.states import StateCatalog
from mlbeaver.storage import RunStore

LOGGER = logging.getLogger("mlbeaver")
METHOD_COMPLEXITY = {"time_gap": 0, "sigma_time_gap": 1, "voting_experts": 2}


def configure_logging(path: Path | None) -> logging.Logger:
    logger = logging.getLogger("mlbeaver")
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
    started_at = datetime.now(timezone.utc).isoformat()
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
        return SigmaTimeGapSegmenter(float(candidate.parameters["epsilon"]))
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
                tokens[signature] = normalized_tokens(
                    incident.drain_messages[occurrence.start_idx : occurrence.end_idx]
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
    validity = config.segmentation.validity
    failures = []
    if metrics["singleton_share"] > validity.maximum_singleton_share:
        failures.append("singleton_share")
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
                "family_objective": (
                    boundary_stability
                    if family == "voting_experts"
                    else metrics["mean_adjacent_jaccard_distance_macro"]
                    if family == "time_gap"
                    else 0.0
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
                    "boundary_density=%.8f multi_event_fraction=%.6f singleton_share=%.6f "
                    "objective=%s status=DONE duration_seconds=%.3f",
                    family,
                    candidate.candidate_id,
                    valid,
                    rejection_reason or "none",
                    int(metrics["number_of_events"]),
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
                f"no {family} candidate satisfies singleton_share <= "
                f"{config.segmentation.validity.maximum_singleton_share}"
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


def _evaluate_representation(
    reference: sparse.spmatrix,
    query: sparse.spmatrix,
    reference_incidents: Sequence[Incident],
    query_incidents: Sequence[Incident],
    retrieval_depth: int,
    vote_k: int,
    metric_cutoffs: Sequence[int],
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
    rows, metrics = evaluate_rca(
        predictions,
        query_labels,
        reference_labels,
        [reference_incidents[index].key for index in reference_indices],
        metric_cutoffs,
    )
    return rows, metrics, model


def _bundles(
    train_incidents: Sequence[Incident],
    validation_incidents: Sequence[Incident],
    holdout_incidents: Sequence[Incident] | None,
    train_segmentations: Sequence[SegmentationResult],
    validation_segmentations: Sequence[SegmentationResult],
    holdout_segmentations: Sequence[SegmentationResult] | None,
    train_sequences: Sequence[StateSequence],
    validation_sequences: Sequence[StateSequence],
    holdout_sequences: Sequence[StateSequence] | None,
    catalog: StateCatalog,
    transition_weight: float,
    seed: int,
) -> tuple[
    WholeLogTfidf,
    StateRepresentation,
    RepresentationMatrices,
    RepresentationMatrices,
    RepresentationMatrices | None,
]:
    whole = WholeLogTfidf(catalog.config.tfidf_ngram_max).fit(train_incidents)
    state = StateRepresentation(catalog.state_count_with_unknown).fit(train_sequences)
    train_bundle = build_representation_bundle(
        train_incidents,
        train_segmentations,
        train_sequences,
        whole,
        state,
        catalog,
        transition_weight,
        seed,
    )
    validation_bundle = build_representation_bundle(
        validation_incidents,
        validation_segmentations,
        validation_sequences,
        whole,
        state,
        catalog,
        transition_weight,
        seed,
    )
    holdout_bundle = None
    if (
        holdout_incidents is not None
        and holdout_segmentations is not None
        and holdout_sequences is not None
    ):
        holdout_bundle = build_representation_bundle(
            holdout_incidents,
            holdout_segmentations,
            holdout_sequences,
            whole,
            state,
            catalog,
            transition_weight,
            seed,
        )
    return whole, state, train_bundle, validation_bundle, holdout_bundle


def _tune_retrieval(
    config: ExperimentConfig,
    train_incidents: Sequence[Incident],
    validation_incidents: Sequence[Incident],
    train_segmentations: Sequence[SegmentationResult],
    validation_segmentations: Sequence[SegmentationResult],
    train_sequences: Sequence[StateSequence],
    validation_sequences: Sequence[StateSequence],
    catalog: StateCatalog,
) -> tuple[float, dict[str, int], dict[str, object]]:
    candidates: list[dict[str, Any]] = []
    for weight in config.rca.transition_weights:
        _whole, _state, train, validation, _holdout = _bundles(
            train_incidents,
            validation_incidents,
            None,
            train_segmentations,
            validation_segmentations,
            None,
            train_sequences,
            validation_sequences,
            None,
            catalog,
            weight,
            config.run.seed,
        )
        for representation in (
            "whole_log_tfidf",
            "event_pooling",
            "state_histogram",
            "state_tfidf",
            "state_tfidf_transitions",
        ):
            if (
                representation != "state_tfidf_transitions"
                and weight != config.rca.transition_weights[0]
            ):
                continue
            for vote_k in config.rca.vote_k:
                _rows, metrics, _model = _evaluate_representation(
                    train.by_name(representation),
                    validation.by_name(representation),
                    train_incidents,
                    validation_incidents,
                    config.rca.retrieval_depth,
                    vote_k,
                    config.rca.metric_cutoffs,
                )
                candidates.append(
                    {
                        "representation": representation,
                        "transition_weight": weight,
                        "vote_k": vote_k,
                        "nDCG@5": float(cast(Any, metrics["macro"])["nDCG@5"]),
                    }
                )
    selected_k: dict[str, int] = {}
    selected_weight = config.rca.transition_weights[0]
    for representation in {str(row["representation"]) for row in candidates}:
        selected = min(
            [row for row in candidates if row["representation"] == representation],
            key=lambda row: (
                -float(row["nDCG@5"]),
                float(row["transition_weight"]),
                int(row["vote_k"]),
            ),
        )
        selected_k[representation] = int(selected["vote_k"])
        if representation == "state_tfidf_transitions":
            selected_weight = float(selected["transition_weight"])
    selected_k["shuffle_control"] = selected_k["state_tfidf_transitions"]
    return selected_weight, selected_k, {"candidates": candidates}


def _rca_split(
    config: ExperimentConfig,
    split_name: str,
    train: RepresentationMatrices,
    query: RepresentationMatrices,
    train_incidents: Sequence[Incident],
    query_incidents: Sequence[Incident],
    selected_k: Mapping[str, int],
) -> tuple[list[dict[str, object]], dict[str, object], dict[str, CosineKNNRCA]]:
    all_rows: list[dict[str, object]] = []
    metrics: dict[str, object] = {}
    models: dict[str, CosineKNNRCA] = {}
    for representation in (
        "whole_log_tfidf",
        "event_pooling",
        "state_histogram",
        "state_tfidf",
        "state_tfidf_transitions",
        "shuffle_control",
    ):
        rows, result, model = _evaluate_representation(
            train.by_name(representation),
            query.by_name(representation),
            train_incidents,
            query_incidents,
            config.rca.retrieval_depth,
            selected_k[representation],
            config.rca.metric_cutoffs,
        )
        for row in rows:
            row.update({"split": split_name, "representation": representation})
        all_rows.extend(rows)
        metrics[representation] = result
        models[representation] = model
    return all_rows, metrics, models


def _hypotheses(rows: Sequence[Mapping[str, Any]], config: ExperimentConfig) -> dict[str, object]:
    by_representation: dict[str, dict[str, float]] = {}
    for row in rows:
        by_representation.setdefault(str(row["representation"]), {})[
            f"{row['dataset_id']}::{row['incident_id']}"
        ] = float(row["nDCG@5"])
    pairs = {
        "H_event": ("event_pooling", "whole_log_tfidf"),
        "H_state": ("state_tfidf", "whole_log_tfidf"),
        "H_order": ("state_tfidf_transitions", "state_tfidf"),
        "shuffle_control": ("state_tfidf_transitions", "shuffle_control"),
    }
    return {
        name: paired_bootstrap_difference(
            by_representation[left],
            by_representation[right],
            samples=config.rca.bootstrap_samples,
            seed=config.rca.bootstrap_seed,
            confidence_level=config.rca.confidence_level,
        )
        for name, (left, right) in pairs.items()
    }


def _forecast_state_metrics(
    rows: Sequence[Mapping[str, Any]],
    state_count: int,
    *,
    probability_floor: float,
    probability_sum_tolerance: float,
    top_k_cutoffs: Sequence[int],
    rare_state_max_support: int,
) -> dict[str, object]:
    true = np.asarray([int(row["true_next_state"]) for row in rows])
    predicted = np.asarray([int(row["predicted_next_state"]) for row in rows])
    probabilities = np.asarray([row["probabilities"] for row in rows], dtype=np.float64)
    if probabilities.shape != (len(rows), state_count) or not np.isfinite(probabilities).all():
        raise ValueError("invalid forecasting probabilities")
    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=probability_sum_tolerance,
        rtol=probability_sum_tolerance,
    ):
        raise ValueError("forecast probabilities do not sum to one")
    selected = np.clip(probabilities[np.arange(len(true)), true], probability_floor, 1.0)
    nll = float(-np.log(selected).mean())
    result: dict[str, object] = {
        "accuracy": float(np.mean(true == predicted)),
        "macro_f1": float(
            f1_score(
                true, predicted, labels=np.arange(state_count), average="macro", zero_division=0
            )
        ),
        "nll": nll,
        "perplexity": math.exp(nll),
        "target_count": len(true),
    }
    ranking = np.argsort(-probabilities, axis=1)
    for cutoff in top_k_cutoffs:
        result[f"top_{cutoff}_accuracy"] = float(
            np.mean(
                [
                    target in options[: min(cutoff, state_count)]
                    for target, options in zip(true, ranking, strict=True)
                ]
            )
        )
    support = np.bincount(true, minlength=state_count)
    for name, mask in (
        ("unknown", true == 0),
        (
            "rare",
            np.isin(
                true,
                np.flatnonzero((support > 0) & (support <= rare_state_max_support)),
            ),
        ),
    ):
        result[name] = {
            "target_count": int(mask.sum()),
            "accuracy": float(np.mean(true[mask] == predicted[mask])) if mask.any() else None,
        }
    return result


def _time_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    target = np.asarray([float(row["true_delta_seconds"]) for row in rows])
    result: dict[str, object] = {
        "target_count": len(target),
        "invalid_timestamps": 0,
        "zero_gap_share": float(np.mean(target == 0.0)),
    }
    for mode in ("oracle", "hard", "mixture"):
        predicted = np.asarray([float(row[f"{mode}_delta_mean"]) for row in rows])
        error = target - predicted
        log_error = np.log1p(target) - np.log1p(predicted)
        lower = np.asarray([float(row[f"{mode}_interval_low"]) for row in rows])
        upper = np.asarray([float(row[f"{mode}_interval_high"]) for row in rows])
        result[mode] = {
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(np.square(error)))),
            "log_mae": float(np.mean(np.abs(log_error))),
            "log_rmse": float(np.sqrt(np.mean(np.square(log_error)))),
            "nll": float(np.mean([float(row[f"{mode}_nll"]) for row in rows])),
            "interval_coverage": float(np.mean((target >= lower) & (target <= upper))),
            "interval_width": float(np.mean(upper - lower)),
        }
    return result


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
        for representation in (
            "whole_log_tfidf",
            "event_pooling",
            "state_histogram",
            "state_tfidf",
            "state_tfidf_transitions",
            "shuffle_control",
        ):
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
    if relative.startswith("projected_rca"):
        return "projected_rca"
    if relative.startswith(
        ("segmentation_", "selected_pipeline", "models/atomic", "models/segmenter")
    ):
        return "segmenter_selection"
    if relative.startswith(("state_catalog", "models/state_catalog")):
        return "state_catalog"
    if relative == "rca_selection.json":
        return "validation"
    if relative.startswith(
        (
            "forecast_training",
            "next_state_training",
            "models/transformer",
            "models/next_state_transformer",
            "models/time_model",
            "models/time_checkpoint",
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
            "models/forecast_baselines",
            "rca_",
            "forecasting_",
            "next_state_metrics",
            "next_state_predictions",
            "time_predictions",
        )
    ):
        return "holdout_evaluation"
    return "run"


def _write_manifest(
    store: RunStore,
    config: ExperimentConfig,
    split_hash: str | None,
    statuses: Mapping[str, Mapping[str, object]],
) -> None:
    split_payload = json.loads(store.path("split.json").read_text(encoding="utf-8"))
    split_sizes = {name: len(split_payload[name]) for name in ("train", "validation", "holdout")}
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


def _resume_compatible_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    normalized = json.loads(json.dumps(payload))
    segmentation = normalized.get("segmentation", {})
    if isinstance(segmentation, dict):
        segmentation.setdefault(
            "candidate_methods", ["time_gap", "sigma_time_gap", "voting_experts"]
        )
        stability = segmentation.get("stability", {})
        if isinstance(stability, dict):
            stability.pop("nvi_epsilon", None)
    states = normalized.get("states", {})
    if isinstance(states, dict):
        states.pop("nvi_epsilon", None)
    return normalized


def _validate_segmenter_resume(
    store: RunStore,
    config: ExperimentConfig,
    split: Mapping[str, Any],
) -> tuple[dict[str, Any], str, str]:
    source_config = yaml.safe_load(store.path("config.yaml").read_text(encoding="utf-8"))
    if not isinstance(source_config, dict):
        raise ValueError("resume config.yaml must contain a mapping")
    source_compatible = _resume_compatible_config(source_config)
    current = config.serializable()
    checkpoint_sections = ("run", "data", "split", "segmentation")
    if any(source_compatible.get(name) != current.get(name) for name in checkpoint_sections):
        raise ValueError(
            "resume config changes checkpoint-defining run, data, split, or segmentation settings"
        )
    source_split = json.loads(store.path("split.json").read_text(encoding="utf-8"))
    if source_split.get("split_hash") != split.get("split_hash") or any(
        source_split.get(name) != split.get(name)
        for name in ("train", "validation", "holdout", "holdout_status")
    ):
        raise ValueError("resume split does not match the current deterministic split")
    log_path = store.path("run.log")
    return source_config, log_path.read_text(encoding="utf-8"), _file_hash(log_path)


def _recover_segmenter_selection(
    log_text: str,
    source_log_sha256: str,
    incidents: Sequence[Incident],
    views: Sequence[SegmenterIncident],
    config: ExperimentConfig,
    split_hash: str,
    logger: logging.Logger,
) -> tuple[SegmenterSelection, dict[str, Any]]:
    families = tuple(config.segmentation.candidate_methods)
    candidate_by_id = {
        candidate.candidate_id: candidate for candidate in config.segmentation.candidates
    }
    family_finalists: dict[str, str] = {}
    finalist_pattern = re.compile(
        r"segmentation phase=family_tuning family=(?P<family>\S+) "
        r"finalist=(?P<candidate>\S+) status=DONE"
    )
    for match in finalist_pattern.finditer(log_text):
        family_finalists[match.group("family")] = match.group("candidate")

    candidate_rows: list[dict[str, Any]] = []
    candidate_pattern = re.compile(
        r"segmentation phase=candidate_fit family=(?P<family>\S+) "
        r"candidate=(?P<candidate>\S+) valid=(?P<valid>True|False) "
        r"rejection_reason=(?P<reason>\S+) events=(?P<events>\d+) "
        r"boundary_density=(?P<density>[-+0-9.eE]+) "
        r"multi_event_fraction=(?P<multi>[-+0-9.eE]+) "
        r"singleton_share=(?P<singleton>[-+0-9.eE]+) "
        r"objective=(?P<objective>\S+) status=DONE "
        r"duration_seconds=(?P<duration>[-+0-9.eE]+)"
    )
    for match in candidate_pattern.finditer(log_text):
        objective_text = match.group("objective")
        objective = float(objective_text) if objective_text != "undefined" else math.nan
        family = match.group("family")
        candidate_rows.append(
            {
                "candidate_id": match.group("candidate"),
                "family": family,
                "valid": match.group("valid") == "True",
                "rejection_reason": (
                    None if match.group("reason") == "none" else match.group("reason")
                ),
                "family_objective": objective,
                "boundary_stability_f1": (objective if family == "voting_experts" else None),
                "runtime_seconds": float(match.group("duration")),
                "number_of_events": float(match.group("events")),
                "boundary_density": float(match.group("density")),
                "multi_event_fraction": float(match.group("multi")),
                "singleton_share": float(match.group("singleton")),
            }
        )

    full_results: dict[str, tuple[float, int, float]] = {}
    full_pattern = re.compile(
        r"segmentation phase=pseudo_cluster context=(?P<family>\S+):full "
        r"pseudo_clusters=(?P<clusters>\d+) silhouette=(?P<silhouette>[-+0-9.eE]+) "
        r"status=DONE duration_seconds=(?P<duration>[-+0-9.eE]+)"
    )
    for match in full_pattern.finditer(log_text):
        full_results[match.group("family")] = (
            float(match.group("silhouette")),
            int(match.group("clusters")),
            float(match.group("duration")),
        )

    fit_durations: dict[str, float] = {}
    fit_pattern = re.compile(
        r"segmentation phase=fit_transform context=finalist_comparison:(?P<family>\S+) "
        r"[^\n]* status=DONE duration_seconds=(?P<duration>[-+0-9.eE]+)"
    )
    for match in fit_pattern.finditer(log_text):
        fit_durations[match.group("family")] = float(match.group("duration"))

    expected = set(families)
    if set(family_finalists) != expected or set(full_results) != expected:
        raise ValueError(
            "run.log is not a complete segmenter-selection checkpoint: "
            f"finalists={sorted(family_finalists)}, full_results={sorted(full_results)}"
        )
    if not candidate_rows:
        raise ValueError("run.log contains no completed segmenter candidates")
    missing_candidates = sorted(set(family_finalists.values()) - set(candidate_by_id))
    if missing_candidates:
        raise ValueError(
            f"resume finalists are absent from the current config: {missing_candidates}"
        )

    comparison_rows = []
    for family in families:
        silhouette, cluster_count, pseudo_runtime = full_results[family]
        comparison_rows.append(
            {
                "family": family,
                "candidate_id": family_finalists[family],
                "jaccard_silhouette": silhouette,
                "pseudo_cluster_count": cluster_count,
                "method_complexity": METHOD_COMPLEXITY[family],
                "runtime_seconds": pseudo_runtime + fit_durations.get(family, 0.0),
            }
        )
    selected_row = _select_segmenter_finalist(
        comparison_rows, config.segmentation.stability.silhouette_epsilon
    )
    selected_family = str(selected_row["family"])
    selected_candidate = candidate_by_id[family_finalists[selected_family]]
    logger.info(
        "segmentation phase=resume_checkpoint source=run.log source_sha256=%s "
        "winner=%s candidate=%s status=RECOVERED",
        source_log_sha256,
        selected_family,
        selected_candidate.candidate_id,
    )
    model, results = _fit_results(
        selected_candidate,
        views,
        context="resume_frozen_segmenter",
        logger=logger,
    )
    candidates = pd.DataFrame(candidate_rows)
    candidates["family_finalist"] = candidates["candidate_id"].isin(family_finalists.values())
    candidates["selected"] = candidates["candidate_id"].eq(selected_candidate.candidate_id)
    comparison = pd.DataFrame(comparison_rows)
    comparison["selected"] = comparison["family"].eq(selected_family)
    checkpoint = {
        "schema_version": 3,
        "status": "RECOVERED",
        "source": "run.log",
        "source_log_sha256": source_log_sha256,
        "config_hash": config.config_hash,
        "split_hash": split_hash,
        "selection_method": "jaccard_silhouette_with_deterministic_ties",
        "family_finalists": family_finalists,
        "full_comparison": comparison_rows,
        "winner": selected_family,
        "candidate_id": selected_candidate.candidate_id,
    }
    return (
        SegmenterSelection(
            selected_candidate,
            model,
            results,
            candidates,
            comparison,
        ),
        checkpoint,
    )


def run_experiment(
    config: ExperimentConfig,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
    resume_from: str | None = None,
) -> Path | None:
    if resume_from not in (None, "segmenter_selection"):
        raise ValueError("--resume-from accepts only 'segmenter_selection'")
    if resume_from is not None and overwrite:
        raise ValueError("--resume-from cannot be combined with --overwrite")
    if resume_from is not None and dry_run:
        raise ValueError("--resume-from cannot be combined with --dry-run")
    discovery = discover_messages(config.data)
    split = make_splits(config, discovery)
    if dry_run:
        print(
            json.dumps(
                {
                    "status": "VALID",
                    "schema_version": 3,
                    "incidents": len(discovery.selected),
                    "excluded_root_cause_incidents": discovery.excluded_root_cause_incidents,
                    "split_sizes": {
                        "train": len(split["train"]),
                        "validation": len(split["validation"]),
                        "holdout": len(split["holdout"]),
                    },
                    "segmenter_families": config.segmentation.candidate_methods,
                    "holdout_status": split["holdout_status"],
                },
                sort_keys=True,
            )
        )
        return None
    store = RunStore(config)
    resume_source_config: dict[str, Any] | None = None
    resume_log_text: str | None = None
    resume_log_hash: str | None = None
    if resume_from == "segmenter_selection":
        store.prepare_resume({"config.yaml", "split.json", "run.log"})
        resume_source_config, resume_log_text, resume_log_hash = _validate_segmenter_resume(
            store, config, split
        )
    else:
        store.prepare(overwrite)
    logger = configure_logging(store.path("run.log"))
    statuses: dict[str, dict[str, object]] = {}
    split_hash: str | None = str(split["split_hash"])
    by_key = {source.key.serialized: source for source in discovery.selected}
    try:
        with logged_stage(logger, "run", statuses):
            logger.info(
                "data eligible_incidents=%d excluded_root_cause_incidents=%d "
                "train=%d validation=%d holdout=%d",
                len(discovery.selected),
                discovery.excluded_root_cause_incidents,
                len(split["train"]),
                len(split["validation"]),
                len(split["holdout"]),
            )
            if (
                resume_source_config is not None
                and not store.path("resume_source_config.yaml").exists()
            ):
                store.write_yaml("resume_source_config.yaml", resume_source_config)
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
                if resume_from == "segmenter_selection":
                    assert resume_log_text is not None and resume_log_hash is not None
                    selection, checkpoint = _recover_segmenter_selection(
                        resume_log_text,
                        resume_log_hash,
                        encoded_train,
                        train_views,
                        config,
                        str(split["split_hash"]),
                        logger,
                    )
                    store.write_json("segmentation_resume_checkpoint.json", checkpoint)
                else:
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
                transition_weight, selected_k, tuning = _tune_retrieval(
                    config,
                    encoded_train,
                    encoded_validation,
                    selection.results,
                    validation_segmentations,
                    train_sequences,
                    validation_sequences,
                    catalog,
                )
                store.write_json(
                    "rca_selection.json",
                    {
                        **tuning,
                        "selected_transition_weight": transition_weight,
                        "selected_vote_k": selected_k,
                    },
                )
                whole, state, train_bundle, validation_bundle, _ = _bundles(
                    encoded_train,
                    encoded_validation,
                    None,
                    selection.results,
                    validation_segmentations,
                    None,
                    train_sequences,
                    validation_sequences,
                    None,
                    catalog,
                    transition_weight,
                    config.run.seed,
                )
                validation_rca_rows, validation_rca_metrics, _ = _rca_split(
                    config,
                    "validation",
                    train_bundle,
                    validation_bundle,
                    encoded_train,
                    encoded_validation,
                    selected_k,
                )
            with logged_stage(logger, "forecasting_training", statuses):
                transformer = train_transformer(
                    train_sequences,
                    config.forecasting,
                    catalog.state_count_with_unknown,
                    config.forecasting.maximum_epochs,
                    config.run.seed,
                    validation_sequences=validation_sequences,
                )
                transformer_path = store.path("models/transformer.safetensors")
                save_file(
                    {
                        key: value.detach().cpu().contiguous()
                        for key, value in transformer.model.state_dict().items()
                    },
                    transformer_path,
                )
                train_target_count = sum(max(0, len(value.states) - 1) for value in train_sequences)
                validation_target_count = sum(
                    max(0, len(value.states) - 1) for value in validation_sequences
                )
                store.write_json(
                    "models/next_state_transformer.json",
                    {
                        "schema_version": 3,
                        "artifact_type": "next_state_transformer_checkpoint",
                        "task": "predict_next_state_from_state_prefix",
                        "inputs": ["state_ids", "causal_position"],
                        "temporal_inputs_used": False,
                        "state_count": catalog.state_count_with_unknown,
                        "unknown_state_id": catalog.unknown_state_id,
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
                            "validation_micro_nll": transformer.validation_nll,
                            "optimizer_steps": transformer.optimizer_steps,
                            "processed_targets_cumulative": transformer.processed_targets,
                            "train_incidents": len(train_sequences),
                            "validation_incidents": len(validation_sequences),
                            "train_targets_per_epoch": train_target_count,
                            "validation_targets": validation_target_count,
                        },
                        "numeric_scaler": {
                            **transformer.scaler.state(),
                            "used_by_transformer": False,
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
                time_fit = train_time_head(
                    transformer,
                    train_sequences,
                    config.forecasting,
                    config.forecasting.time_maximum_epochs,
                    config.forecasting.time_seed,
                    validation_sequences=validation_sequences,
                )
                time_model_path = store.path("models/time_model.safetensors")
                save_file(
                    {
                        key: value.detach().cpu().contiguous()
                        for key, value in time_fit.model.state_dict().items()
                    },
                    time_model_path,
                )
                store.write_json(
                    "models/time_checkpoint.json",
                    {
                        "schema_version": 3,
                        "artifact_type": "conditional_time_checkpoint",
                        "task": "predict_seconds_until_next_state",
                        "target": "log1p(delta_seconds)",
                        "conditioned_on": ["history_hidden", "next_state_embedding"],
                        "distribution": "lower_truncated_normal",
                        "architecture": {
                            "transformer_d_model": config.forecasting.d_model,
                            "hidden_size": config.forecasting.time_hidden_size,
                            "sigma_min": config.forecasting.sigma_min,
                        },
                        "training": {
                            "seed": config.forecasting.time_seed,
                            "device": time_fit.device,
                            "best_epoch": time_fit.best_epoch,
                            "stopped_epoch": time_fit.stopped_epoch,
                            "epochs_ran": time_fit.epochs_ran,
                            "validation_time_nll": time_fit.validation_nll,
                            "train_targets_per_epoch": train_target_count,
                            "validation_targets": validation_target_count,
                        },
                        "config_hash": config.config_hash,
                        "split_hash": split_hash,
                        "weights": {
                            "path": "models/time_model.safetensors",
                            "format": "safetensors",
                            "sha256": _file_hash(time_model_path),
                        },
                        "transformer_dependency_sha256": _file_hash(transformer_path),
                    },
                )
                next_state_history = [dict(row) for row in transformer.history]
                history = [{"model": "transformer", **row} for row in next_state_history] + [
                    {"model": "time", **row} for row in time_fit.history
                ]
                store.write_parquet(
                    "next_state_training_history.parquet", pd.DataFrame(next_state_history)
                )
                store.write_json("next_state_training_history.json", next_state_history)
                store.write_parquet("forecast_training_history.parquet", pd.DataFrame(history))
                store.write_json("forecast_training_history.json", history)
            with logged_stage(logger, "holdout_evaluation", statuses):
                holdout_incidents = load_incidents(
                    [by_key[key] for key in split["holdout"]],
                    progress_enabled=config.progress.enabled,
                    mininterval=config.progress.mininterval,
                    description="load holdout incidents",
                )
                encoded_holdout = encoder.transform_many(holdout_incidents)
                holdout_views = tuple(incident.segmenter_view() for incident in encoded_holdout)
                holdout_segmentations = selection.model.transform_many(holdout_views)
                holdout_sequences, holdout_occurrences = catalog.transform_many(
                    encoded_holdout, holdout_segmentations
                )
                holdout_occurrences["split"] = "holdout"
                _, _, train_bundle, validation_bundle, holdout_bundle = _bundles(
                    encoded_train,
                    encoded_validation,
                    encoded_holdout,
                    selection.results,
                    validation_segmentations,
                    holdout_segmentations,
                    train_sequences,
                    validation_sequences,
                    holdout_sequences,
                    catalog,
                    transition_weight,
                    config.run.seed,
                )
                assert holdout_bundle is not None
                holdout_rca_rows, holdout_rca_metrics, _rca_models = _rca_split(
                    config,
                    "holdout",
                    train_bundle,
                    holdout_bundle,
                    encoded_train,
                    encoded_holdout,
                    selected_k,
                )
                all_rca_rows = [*validation_rca_rows, *holdout_rca_rows]
                store.write_parquet("rca_predictions.parquet", pd.DataFrame(all_rca_rows))
                store.write_json(
                    "rca_metrics.json",
                    {
                        "validation": validation_rca_metrics,
                        "holdout": holdout_rca_metrics,
                        "hypotheses": _hypotheses(holdout_rca_rows, config),
                        "holdout_status": config.split.holdout_status,
                        "final_claims_allowed": config.split.holdout_status == "untouched_holdout",
                    },
                )
                all_occurrences = pd.concat(
                    [train_occurrences, validation_occurrences, holdout_occurrences],
                    ignore_index=True,
                )
                store.write_parquet("event_occurrences.parquet", all_occurrences)
                _save_sparse_bundles(
                    store.path("incident_representations.npz"),
                    {
                        "train": train_bundle,
                        "validation": validation_bundle,
                        "holdout": holdout_bundle,
                    },
                )
                state.save_layout(store.path("models/state_representation.json"))
                joblib.dump(whole, store.path("models/whole_log_tfidf.joblib"))
                forecast_rows: list[dict[str, object]] = []
                forecasting_protocol = (
                    "retrospective_event_prefix"
                    if selection.candidate.name == "voting_experts"
                    else "strict-online"
                )
                forecasting_metrics: dict[str, object] = {
                    "protocol": forecasting_protocol,
                }
                baseline_models: dict[str, StateForecaster] = {
                    "unigram": UnigramForecaster(
                        catalog.state_count_with_unknown, config.forecasting.smoothing_alpha
                    ).fit(train_sequences),
                    "markov": MarkovForecaster(
                        catalog.state_count_with_unknown, config.forecasting.smoothing_alpha
                    ).fit(train_sequences),
                    "state_ngram": StateNGramForecaster(
                        catalog.state_count_with_unknown,
                        config.forecasting.ngram_order,
                        config.forecasting.smoothing_alpha,
                    ).fit(train_sequences),
                }
                store.write_json(
                    "models/forecast_baselines.json",
                    {
                        "schema_version": 3,
                        "artifact_type": "next_state_baselines",
                        "task": "predict_next_state_from_state_prefix",
                        "state_layout_fingerprint": catalog.state_layout_fingerprint,
                        "models": {
                            name: cast(Any, model).state()
                            for name, model in baseline_models.items()
                        },
                    },
                )
                for name, model in baseline_models.items():
                    rows = baseline_predictions(
                        model, holdout_sequences, name, config.forecasting.chunk_size
                    )
                    forecast_rows.extend(rows)
                    forecasting_metrics[name] = _forecast_state_metrics(
                        rows,
                        catalog.state_count_with_unknown,
                        probability_floor=config.forecasting.probability_floor,
                        probability_sum_tolerance=config.forecasting.probability_sum_tolerance,
                        top_k_cutoffs=config.forecasting.state_top_k,
                        rare_state_max_support=config.forecasting.rare_state_max_support,
                    )
                transformer_rows, _hidden = transformer_predictions(
                    transformer, holdout_sequences, config.forecasting.chunk_size
                )
                forecast_rows.extend(transformer_rows)
                forecasting_metrics["transformer"] = _forecast_state_metrics(
                    transformer_rows,
                    catalog.state_count_with_unknown,
                    probability_floor=config.forecasting.probability_floor,
                    probability_sum_tolerance=config.forecasting.probability_sum_tolerance,
                    top_k_cutoffs=config.forecasting.state_top_k,
                    rare_state_max_support=config.forecasting.rare_state_max_support,
                )
                time_rows = time_predictions(
                    transformer, time_fit, holdout_sequences, config.forecasting
                )
                forecasting_metrics["time"] = _time_metrics(time_rows)
                forecasting_metrics["holdout_status"] = config.split.holdout_status
                compact_forecast_rows = _compact_forecast_rows(
                    forecast_rows, config.forecasting.prediction_top_k
                )
                next_state_predictions = pd.DataFrame(compact_forecast_rows)
                store.write_parquet("forecasting_predictions.parquet", next_state_predictions)
                store.write_parquet("next_state_predictions.parquet", next_state_predictions)
                store.write_parquet("time_predictions.parquet", pd.DataFrame(time_rows))
                store.write_json("forecasting_metrics.json", forecasting_metrics)
                store.write_json(
                    "next_state_metrics.json",
                    {
                        "schema_version": 3,
                        "task": "predict_next_state_from_state_prefix",
                        "protocol": forecasting_protocol,
                        "state_count": catalog.state_count_with_unknown,
                        "holdout_status": config.split.holdout_status,
                        "models": {
                            name: forecasting_metrics[name]
                            for name in ("unigram", "markov", "state_ngram", "transformer")
                        },
                    },
                )
                if config.projected_rca.enabled:
                    probability_map = {
                        (
                            f"{row['dataset_id']}::{row['incident_id']}",
                            int(cast(Any, row["prefix_length"])),
                        ): np.asarray(row["probabilities"], dtype=np.float64)
                        for row in transformer_rows
                    }
                    projected_rows, projected_metrics = run_projected_rca(
                        state,
                        _rca_models["state_tfidf_transitions"],
                        holdout_sequences,
                        {
                            incident.key: str(incident.root_cause)
                            for incident in encoded_holdout
                            if incident.root_cause is not None
                        },
                        probability_map,
                        transition_weight,
                        hard_ablation=config.projected_rca.hard_argmax_ablation,
                    )
                    projected_metrics["protocol"] = forecasting_protocol
                    store.write_parquet("projected_rca.parquet", pd.DataFrame(projected_rows))
                    store.write_json("projected_rca_metrics.json", projected_metrics)
            statuses["projected_rca"] = {
                "status": "DONE" if config.projected_rca.enabled else "SKIPPED_OPTIONAL"
            }
            statuses["mvp"] = {"status": "DONE"}
    except BaseException as error:
        if isinstance(error, NonFiniteError):
            store.write_json(
                "nonfinite_diagnostic.json",
                {"status": error.status, "location": error.location, "sensitive_content": False},
            )
        statuses.setdefault("holdout_evaluation", {"status": "BLOCKED_UPSTREAM"})
        statuses.setdefault(
            "projected_rca",
            {
                "status": (
                    "BLOCKED_UPSTREAM" if config.projected_rca.enabled else "SKIPPED_OPTIONAL"
                )
            },
        )
        statuses.setdefault("mvp", {"status": "BLOCKED_UPSTREAM"})
        store.write_json("run_status.json", statuses)
        _write_manifest(store, config, split_hash, statuses)
        raise
    store.write_json("run_status.json", statuses)
    _write_manifest(store, config, split_hash, statuses)
    return store.run_dir
