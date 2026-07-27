from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from logan.config import ExperimentConfig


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
