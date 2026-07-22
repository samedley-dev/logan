# ML Beaver protocol v3

ML Beaver is a reproducible research pipeline for unsupervised log-event segmentation,
HDBSCAN state discovery, cosine incident retrieval/RCA, next-state forecasting, and
time-to-next-event forecasting.

The mandatory order is:

$$
\text{family tuning} \rightarrow \text{finalist comparison} \rightarrow
\text{frozen segmenter} \rightarrow \text{TF-IDF + HDBSCAN} \rightarrow
\text{frozen state catalog} \rightarrow \text{retrieval/RCA} \rightarrow
\text{state and time forecasting}.
$$

`Normal` is explicitly excluded from the eligible corpus before splitting because the study
targets anomalous incidents. This configured cohort rule is the only upstream root-cause use;
all remaining root-cause labels are joined only for retrieval/RCA validation and evaluation.
The configured holdout has already been observed by
historical experiments, so every result is marked `observed_pilot_holdout` and
`final_claims_allowed=false`.

## Install

```bash
python3.10 -m venv .venv_protocol_v3
.venv_protocol_v3/bin/pip install -e .
```

The package supports Python 3.10. Dependencies are pinned in `pyproject.toml`.

## Run

Configuration and data preflight does not fit a model:

```bash
.venv_protocol_v3/bin/mlb run --config configs/mvp.yaml --dry-run
```

The synthetic end-to-end run trains both neural models:

```bash
.venv_protocol_v3/bin/mlb run --config configs/synthetic.yaml --overwrite
.venv_protocol_v3/bin/mlb report --run-dir runs/synthetic_protocol_v3
```

Full real-data reproduction, intentionally not run as part of software verification:

```bash
.venv_protocol_v3/bin/mlb run --config configs/mvp.yaml
.venv_protocol_v3/bin/mlb report --run-dir runs/archive48_protocol_v3
```

An interrupted run that completed finalist scoring can continue with
`--resume-from segmenter_selection`. Resume verifies the current config and deterministic split,
recovers the completed finalist scores from `run.log`, and refits only the frozen winner.
Legacy artifacts have a different schema and are rejected.

## Scientific Protocol

Only `time_gap`, `sigma_time_gap`, and `voting_experts` are registered. The non-empty
`segmentation.candidate_methods` list can enable a subset of those registered methods. Family
tuning is train-only. Candidates must satisfy the configured occurrence-weighted singleton-share limit;
eligible candidates are then ranked by their finite family objective. `multi_event_fraction` is
reported only as a diagnostic. The enabled family finalists are compared by complete-linkage Jaccard
pseudo-clusters and macro silhouette, followed by deterministic complexity tie-breakers. The winner is the only downstream
segmenter. Segmentation reports tqdm
progress and structured `run.log` timings for train loading, atomic encoding, candidate fits,
VE stability fits, finalist fits, exact-event collection, blockwise Jaccard distances,
and complete-linkage merges.

State TF-IDF is fitted on unique exact train events. HDBSCAN is fitted once with
`prediction_data=True`. `UNKNOWN_STATE=0`; known state IDs are stable positive IDs. Unseen
events are assigned only through `hdbscan.approximate_predict` and membership strength.

Retrieval reports whole-log, event pooling, state histogram, state TF-IDF,
state-plus-transitions, and shuffle control. The three hypotheses use paired incident-level
bootstrap confidence intervals for `nDCG@5`.

Forecasting targets every adjacent event occurrence, including UNKNOWN, repeats, and
self-transitions. The causal Transformer uses incident-isolated batch rows and padding masks.
The neural time head is a truncated Normal on $z=\log(1+\delta)$ and reports oracle-state,
hard predicted-state, and mixture paths. Projected RCA is optional and disabled by default.
Forecasts are labeled `strict-online` only for segmenters that need no right context; otherwise
the protocol name is `retrospective_event_prefix`, while prediction itself remains causal.

Next-state artifacts are separate from time-to-event artifacts. Transformer weights and
reconstruction metadata live in `models/transformer.safetensors` and
`models/next_state_transformer.json`; next-state training curves, holdout metrics, and compact
predictions use the `next_state_*` files. Baseline counts are stored in
`models/forecast_baselines.json`. Conditional-time weights, metadata, and predictions use
`models/time_model.safetensors`, `models/time_checkpoint.json`, and `time_predictions.parquet`.

Any non-finite neural value produces `MODEL_FAILED_NONFINITE`; no valid checkpoint or `DONE`
status is emitted. Empty subset metrics use JSON `null`, never `NaN`.

See `MATHEMATICAL_SPEC.md`, `MODEL_CARD.md`, and `DATA_CARD.md` for definitions, limitations,
and fit/transform boundaries.
