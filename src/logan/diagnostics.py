from __future__ import annotations

from pathlib import Path


def artifact_manifest(run_dir: Path, peak_rss_mb: float | None = None) -> dict[str, object]:
    files = {
        str(path.relative_to(run_dir)): path.stat().st_size
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
    }
    return {
        "artifact_count": len(files),
        "total_bytes": sum(files.values()),
        "files": files,
        "peak_rss_mb": peak_rss_mb,
    }
