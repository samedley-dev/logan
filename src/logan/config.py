from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

SegmenterName = Literal["time_gap", "sigma_time_gap", "voting_experts"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunConfig(StrictModel):
    run_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    output_root: Path
    seed: int = 42


class ProgressConfig(StrictModel):
    enabled: bool = True
    mininterval: float = Field(default=1.0, ge=0.05)


class DataConfig(StrictModel):
    logs_dir: Path
    incident_parquet_basename: str = "tatlin-health.parquet"
    include_datasets: list[str] = Field(min_length=1)
    layout_priority: list[str] = Field(min_length=1)
    incident_dir_regex: str
    null_root_cause_tokens: list[str]
    excluded_root_causes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_incident_parquet_basename(self) -> DataConfig:
        basename = Path(self.incident_parquet_basename)
        if basename.name != self.incident_parquet_basename:
            raise ValueError("incident_parquet_basename must be a basename, not a path")
        if basename.suffix.casefold() != ".parquet":
            raise ValueError("incident_parquet_basename must name a .parquet file")
        return self


class SplitConfig(StrictModel):
    validation_share: float = Field(gt=0.0, lt=1.0)


class SegmenterCandidate(StrictModel):
    name: SegmenterName
    threshold_seconds: float | None = Field(default=None, gt=0.0)
    window_size: int | None = Field(default=None, ge=2)
    minimum_votes: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_parameters(self) -> SegmenterCandidate:
        # the adaptive rule is fully specified by the two-sigma law and has no knobs
        required: set[str] = {
            "time_gap": {"threshold_seconds"},
            "sigma_time_gap": set(),
            "voting_experts": {"window_size", "minimum_votes"},
        }[self.name]
        values = self.model_dump(exclude={"name"})
        present = {key for key, value in values.items() if value is not None}
        if present != required:
            raise ValueError(
                f"{self.name} requires exactly {sorted(required)}; got {sorted(present)}"
            )
        return self

    @property
    def parameters(self) -> dict[str, float | int]:
        return {
            key: value
            for key, value in self.model_dump(exclude={"name"}).items()
            if value is not None
        }

    @property
    def candidate_id(self) -> str:
        suffix = ",".join(f"{key}={self.parameters[key]}" for key in sorted(self.parameters))
        return f"{self.name}[{suffix}]"


class StabilityConfig(StrictModel):
    repeated_fits: int = Field(default=5, ge=2)
    subsample_share: float = Field(default=0.8, gt=0.0, le=1.0)
    seeds: list[int] = Field(default_factory=lambda: [101, 211, 307, 401, 503], min_length=2)
    silhouette_epsilon: float = Field(default=0.01, ge=0.0)

    @model_validator(mode="after")
    def validate_seeds(self) -> StabilityConfig:
        if len(self.seeds) != self.repeated_fits:
            raise ValueError("stability seeds must match repeated_fits")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("stability seeds must be unique")
        return self


class PseudoClusterConfig(StrictModel):
    jaccard_threshold: float = 0.6
    strict_threshold: Literal[True] = True
    block_size: int = Field(default=512, ge=16)


class SegmentationValidityConfig(StrictModel):
    """The four degeneracy guards applied before a threshold candidate is ranked.

    A candidate is discarded when almost every log stays a single event, when almost
    every message becomes its own event, when the share of one-message events is too
    large, or when too few logs contain several events.
    """

    maximum_single_event_incident_share: float = Field(default=0.9, ge=0.0, le=1.0)
    maximum_boundary_density: float = Field(default=0.9, ge=0.0, le=1.0)
    maximum_singleton_share: float = Field(default=0.1, ge=0.0, le=1.0)
    minimum_multi_event_fraction: float = Field(default=0.1, ge=0.0, le=1.0)


class SegmentationConfig(StrictModel):
    validity: SegmentationValidityConfig = Field(default_factory=SegmentationValidityConfig)
    stability: StabilityConfig = Field(default_factory=StabilityConfig)
    pseudo_clusters: PseudoClusterConfig = Field(default_factory=PseudoClusterConfig)
    sigma_multiplier: float = 2.0
    sigma_ddof: int = 1
    candidate_methods: list[SegmenterName] = Field(
        default_factory=lambda: ["time_gap", "sigma_time_gap", "voting_experts"],
        min_length=1,
    )
    candidates: list[SegmenterCandidate] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_candidates(self) -> SegmentationConfig:
        if self.sigma_multiplier != 2.0 or self.sigma_ddof != 1:
            raise ValueError("the concept fixes sigma multiplier=2 and ddof=1")
        if len(self.candidate_methods) != len(set(self.candidate_methods)):
            raise ValueError("candidate_methods must be unique")
        counts = Counter(candidate.name for candidate in self.candidates)
        expected = set(self.candidate_methods)
        if set(counts) != expected:
            raise ValueError(
                "configured candidates must match candidate_methods exactly; "
                f"expected {sorted(expected)}, got {sorted(counts)}"
            )
        if "sigma_time_gap" in expected and counts["sigma_time_gap"] != 1:
            raise ValueError("sigma_time_gap has one normative configuration")
        ids = [candidate.candidate_id for candidate in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate segmenter candidate")
        return self


class StateConfig(StrictModel):
    min_cluster_sizes: list[int] = Field(min_length=1)
    min_samples: list[int] = Field(min_length=1)
    tfidf_ngram_max: int = Field(ge=1, le=3)
    membership_strengths: list[float] = Field(
        default_factory=lambda: [0.0, 0.1, 0.25, 0.5], min_length=1
    )
    minimum_unique_coverage: float = Field(default=0.5, ge=0.0, le=1.0)
    minimum_occurrence_coverage: float = Field(default=0.5, ge=0.0, le=1.0)
    maximum_noise_share: float = Field(default=0.5, ge=0.0, le=1.0)
    maximum_dominant_state_share: float = Field(default=0.8, ge=0.0, le=1.0)
    minimum_incident_support: int = Field(default=2, ge=1)
    silhouette_epsilon: float = Field(default=0.01, ge=0.0)
    maximum_dense_bytes: int = Field(default=1_073_741_824, ge=1)

    @model_validator(mode="after")
    def validate_grid(self) -> StateConfig:
        if any(value < 2 for value in self.min_cluster_sizes):
            raise ValueError("HDBSCAN min_cluster_size must be at least two")
        if any(value < 1 for value in self.min_samples):
            raise ValueError("HDBSCAN min_samples must be positive")
        if any(not 0.0 <= value <= 1.0 for value in self.membership_strengths):
            raise ValueError("membership strengths must lie in [0, 1]")
        return self


class RCAConfig(StrictModel):
    retrieval_depth: int = Field(default=5, ge=1)
    vote_k: int = Field(default=1, ge=1)
    bootstrap_samples: int = Field(ge=10)
    bootstrap_seed: int = 42
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    # Q in the claim max_r Q(r) > Q(r0); accuracy is reported next to it
    primary_metric: Literal["macro_f1"] = "macro_f1"

    @model_validator(mode="after")
    def validate_retrieval(self) -> RCAConfig:
        if self.vote_k > self.retrieval_depth:
            raise ValueError("retrieval_depth must cover vote_k")
        return self


class ForecastConfig(StrictModel):
    device: Literal["auto", "cpu", "cuda"]
    attention_backend: Literal["causal_linear"] = "causal_linear"
    attention_epsilon: float = Field(default=1e-6, gt=0.0)
    maximum_context_length: int = Field(default=256, ge=2)
    window_stride: int = Field(default=128, ge=1)
    maximum_tokens_per_batch: int = Field(default=2048, ge=2)
    mixed_precision: bool = True
    state_ngram_order: int = Field(default=3, ge=1)
    d_model: int = Field(ge=4)
    n_heads: int = Field(ge=1)
    n_layers: int = Field(ge=1)
    feedforward_multiplier: int = Field(default=4, ge=1)
    position_frequency_base: float = Field(default=10000.0, gt=1.0)
    dropout: float = Field(ge=0.0, lt=1.0)
    batch_size: int = Field(ge=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    learning_rate: float = Field(gt=0.0)
    maximum_epochs: int = Field(ge=1)
    early_stopping_patience: int = Field(ge=1)
    gradient_clip: float = Field(gt=0.0)
    # lambda in L = -log p(c_{j+1} | H_j) + lambda (z_j - log(1 + dt_j))^2
    time_loss_weight: float = Field(default=1.0, ge=0.0)
    state_top_k: list[int] = Field(default_factory=lambda: [1, 3, 5], min_length=1)
    prediction_top_k: int = Field(default=5, ge=1)
    probability_floor: float = Field(default=1e-12, gt=0.0, lt=1.0)
    probability_sum_tolerance: float = Field(default=1e-6, gt=0.0)
    rare_state_max_support: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def validate_forecasting(self) -> ForecastConfig:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.window_stride > self.maximum_context_length:
            raise ValueError("window_stride cannot exceed maximum_context_length")
        if self.maximum_tokens_per_batch < self.maximum_context_length:
            raise ValueError("maximum_tokens_per_batch must fit at least one maximum-length window")
        if any(value < 1 for value in self.state_top_k):
            raise ValueError("state top-k cutoffs must be positive")
        return self


class ArtifactConfig(StrictModel):
    schema_version: Literal[4] = 4
    maximum_file_count: int = Field(default=80, ge=1)
    maximum_total_bytes: int = Field(default=1_073_741_824, ge=1)
    maximum_prediction_bytes: int = Field(default=268_435_456, ge=1)


class ExperimentConfig(StrictModel):
    run: RunConfig
    progress: ProgressConfig
    data: DataConfig
    split: SplitConfig
    segmentation: SegmentationConfig
    states: StateConfig
    rca: RCAConfig
    forecasting: ForecastConfig
    artifacts: ArtifactConfig = Field(default_factory=ArtifactConfig)
    source_path: Path = Field(exclude=True)

    @property
    def run_dir(self) -> Path:
        return self.run.output_root / self.run.run_id

    def serializable(self) -> dict[str, object]:
        return self.model_dump(exclude={"source_path"}, mode="json")

    @property
    def config_hash(self) -> str:
        encoded = json.dumps(self.serializable(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def load_config(path: str | Path) -> ExperimentConfig:
    source = Path(path).resolve()
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("configuration root must be a mapping")
    config = ExperimentConfig.model_validate({**payload, "source_path": source})
    config.run.output_root = (source.parent / config.run.output_root).resolve()
    config.data.logs_dir = (source.parent / config.data.logs_dir).resolve()
    return config
