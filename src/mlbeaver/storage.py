from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from scipy import sparse

from mlbeaver.config import ExperimentConfig
from mlbeaver.domain import IncidentKey
from mlbeaver.representations import RepresentationMatrices


def _atomic_replace(path: Path, writer: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class RunStore:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.root = config.run.output_root.resolve()
        self.run_dir = config.run_dir.resolve()
        if self.run_dir.parent != self.root:
            raise ValueError("run directory must be a direct child of output_root")

    def prepare(self, overwrite: bool) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise ValueError("output_root cannot be a symlink")
        if self.run_dir.exists() and any(self.run_dir.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"run directory is non-empty: {self.run_dir}; use --overwrite"
                )
            if self.run_dir.is_symlink() or self.run_dir.parent.resolve() != self.root:
                raise ValueError("refusing unsafe run deletion")
            shutil.rmtree(self.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "models").mkdir()
        (self.run_dir / "figures").mkdir()

    def prepare_resume(self, required: set[str]) -> None:
        if not self.run_dir.is_dir() or self.run_dir.is_symlink():
            raise FileNotFoundError(f"resume run directory does not exist safely: {self.run_dir}")
        if self.run_dir.parent.resolve() != self.root:
            raise ValueError("refusing unsafe resume directory")
        missing = sorted(name for name in required if not self.path(name).is_file())
        if missing:
            raise FileNotFoundError(f"resume checkpoint is missing artifacts: {missing}")
        self.path("models").mkdir(exist_ok=True)
        self.path("figures").mkdir(exist_ok=True)

    def path(self, relative: str) -> Path:
        result = (self.run_dir / relative).resolve()
        if not result.is_relative_to(self.run_dir):
            raise ValueError(f"artifact escapes run directory: {relative}")
        return result

    def write_json(self, relative: str, payload: object) -> None:
        path = self.path(relative)
        _atomic_replace(
            path,
            lambda temporary: temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
                encoding="utf-8",
            ),
        )

    def write_yaml(self, relative: str, payload: object) -> None:
        path = self.path(relative)
        _atomic_replace(
            path,
            lambda temporary: temporary.write_text(
                yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
            ),
        )

    def write_parquet(self, relative: str, frame: pd.DataFrame) -> None:
        _atomic_replace(self.path(relative), lambda temporary: frame.to_parquet(temporary))

    def write_arrow_batches(
        self,
        relative: str,
        batches: Any,
        schema: pa.Schema,
    ) -> int:
        path = self.path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        row_count = 0
        writer: pq.ParquetWriter | None = None
        try:
            writer = pq.ParquetWriter(temporary, schema, compression="zstd")
            for batch in batches:
                table = pa.Table.from_batches([batch], schema=schema)
                writer.write_table(table)
                row_count += batch.num_rows
            writer.close()
            writer = None
            os.replace(temporary, path)
        finally:
            if writer is not None:
                writer.close()
            temporary.unlink(missing_ok=True)
        return row_count


def _sparse_payload(prefix: str, matrix: sparse.spmatrix) -> dict[str, np.ndarray]:
    csr = sparse.csr_matrix(matrix)
    return {
        f"{prefix}_data": csr.data,
        f"{prefix}_indices": csr.indices,
        f"{prefix}_indptr": csr.indptr,
        f"{prefix}_shape": np.asarray(csr.shape, dtype=np.int64),
    }


def save_representation_file(
    path: Path,
    development: RepresentationMatrices,
    holdout: RepresentationMatrices,
) -> None:
    payload: dict[str, np.ndarray] = {
        "development_keys": np.asarray([key.serialized for key in development.keys], dtype=np.str_),
        "holdout_keys": np.asarray([key.serialized for key in holdout.keys], dtype=np.str_),
    }
    for split_name, bundle in (("development", development), ("holdout", holdout)):
        for representation in (
            "whole_log_tfidf",
            "state_tfidf",
            "state_tfidf_transitions",
        ):
            payload.update(
                _sparse_payload(
                    f"{split_name}_{representation}",
                    bundle.by_name(representation),
                )
            )
    _atomic_replace(
        path,
        lambda temporary: _write_npz(temporary, payload),
    )


def save_reference_file(
    path: Path,
    matrix: sparse.spmatrix,
    keys: tuple[IncidentKey, ...],
    labels: tuple[str, ...],
) -> None:
    payload = _sparse_payload("reference", matrix)
    payload["keys"] = np.asarray([key.serialized for key in keys], dtype=np.str_)
    payload["labels"] = np.asarray(labels, dtype=np.str_)
    _atomic_replace(path, lambda temporary: _write_npz(temporary, payload))


def _write_npz(path: Path, payload: dict[str, np.ndarray]) -> None:
    with path.open("wb") as stream:
        np.savez_compressed(stream, **payload)


def execute_reports(run_dir: Path) -> list[Path]:
    resolved_run = run_dir.expanduser().resolve()
    required = {
        "segmentation_candidates.parquet",
        "segmentation_finalists.parquet",
        "state_catalog.parquet",
        "rca_metrics.json",
        "forecasting_metrics.json",
        "forecast_training_history.parquet",
    }
    missing = sorted(name for name in required if not (resolved_run / name).is_file())
    if missing:
        raise FileNotFoundError(f"run is missing report artifacts: {missing}")
    run_project_root = resolved_run.parent.parent
    package_project_root = Path(__file__).resolve().parents[2]
    project_root = (
        run_project_root if (run_project_root / "notebooks").is_dir() else package_project_root
    )
    notebook_names = (
        "01_segmentation_states_rca.ipynb",
        "02_forecasting_projected_rca.ipynb",
    )
    figures = resolved_run / "figures"
    figures.mkdir(exist_ok=True)
    previous = os.environ.get("MLB_RUN_DIR")
    os.environ["MLB_RUN_DIR"] = str(resolved_run)
    outputs: list[Path] = []
    try:
        for name in notebook_names:
            source = project_root / "notebooks" / name
            notebook = nbformat.read(source, as_version=4)
            shell = InteractiveShell.instance()
            shell.reset(new_session=False)
            execution_count = 0
            for cell in notebook.cells:
                if cell.cell_type != "code":
                    continue
                execution_count += 1
                with capture_output() as captured:
                    result = shell.run_cell(cell.source, store_history=False)
                error = result.error_before_exec or result.error_in_exec
                if error is not None:
                    detail = str(error) or repr(error)
                    raise RuntimeError(
                        f"notebook {name} failed in code cell {execution_count}: "
                        f"{type(error).__name__}: {detail}"
                    ) from error
                cell_outputs = []
                if captured.stdout:
                    cell_outputs.append(
                        nbformat.v4.new_output("stream", name="stdout", text=captured.stdout)
                    )
                if captured.stderr:
                    cell_outputs.append(
                        nbformat.v4.new_output("stream", name="stderr", text=captured.stderr)
                    )
                cell_outputs.extend(
                    nbformat.v4.new_output(
                        "display_data", data=output.data, metadata=output.metadata
                    )
                    for output in captured.outputs
                )
                cell.execution_count = execution_count
                cell.outputs = cell_outputs
            destination = figures / name.replace(".ipynb", ".executed.ipynb")
            _atomic_replace(
                destination,
                lambda temporary, value=notebook: nbformat.write(value, temporary),
            )
            outputs.append(destination)
    finally:
        if previous is None:
            os.environ.pop("MLB_RUN_DIR", None)
        else:
            os.environ["MLB_RUN_DIR"] = previous
    saved_config = yaml.safe_load((resolved_run / "config.yaml").read_text(encoding="utf-8"))
    budget = saved_config["artifacts"]
    manifest_path = resolved_run / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_files: dict[str, dict[str, Any]] = manifest.get("files", {})
    import hashlib

    files: dict[str, dict[str, Any]] = {}
    for path in sorted(resolved_run.rglob("*")):
        if not path.is_file() or path == manifest_path:
            continue
        relative = str(path.relative_to(resolved_run))
        previous_metadata = existing_files.get(relative, {})
        stage = str(previous_metadata.get("stage", "report"))
        stage_payload = manifest.get("stage_statuses", {}).get(stage, {})
        files[relative] = {
            "config_hash": manifest["config_hash"],
            "split_hash": manifest["split_hash"],
            "schema_version": manifest["schema_version"],
            "seed": saved_config["run"]["seed"],
            "code_version": previous_metadata.get("code_version"),
            "stage": stage,
            "stage_status": previous_metadata.get(
                "stage_status", stage_payload.get("status", "DONE")
            ),
            "stage_runtime_seconds": previous_metadata.get("stage_runtime_seconds"),
            "failure_reason": previous_metadata.get("failure_reason"),
            "split_sizes": manifest["split_sizes"],
            "event_occurrence_count": manifest["event_occurrence_count"],
            "state_count_with_unknown": manifest["state_count_with_unknown"],
            "upstream_dependency_hashes": {
                "config": manifest["config_hash"],
                "split": manifest["split_hash"],
            },
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sensitive_content": relative.endswith("event_occurrences.parquet"),
        }
    manifest["files"] = files
    manifest["artifact_count"] = len(files) + 1
    manifest["total_bytes"] = sum(int(value["bytes"]) for value in files.values())
    prediction_bytes = (resolved_run / "forecasting_predictions.parquet").stat().st_size
    violations: list[str] = []
    if int(manifest["artifact_count"]) > int(budget["maximum_file_count"]):
        violations.append("file_count")
    if int(manifest["total_bytes"]) > int(budget["maximum_total_bytes"]):
        violations.append("total_bytes")
    if prediction_bytes > int(budget["maximum_prediction_bytes"]):
        violations.append("forecasting_predictions_bytes")
    manifest["budget"] = budget
    manifest["budget_compliant"] = not violations
    manifest["budget_violations"] = violations
    _atomic_replace(
        manifest_path,
        lambda temporary: temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
        ),
    )
    if violations:
        raise ValueError(f"artifact size/count budget exceeded after reports: {violations}")
    return outputs
