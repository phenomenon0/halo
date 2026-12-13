#!/usr/bin/env python3
"""Zero-token local data staging for TAINTPROOF-RL v2 clean-checkout training & evaluation.

Downloads the public decontaminated TAINTPROOF-RL v2 training and evaluation JSONLs anonymously
from Hugging Face Hub (`jethrovic/taintproof-rl-v2-dataset`) with ZERO API tokens required.

Usage:
  python3 runners/prepare_taintproof_local.py --out-dir /tmp/taintproof_data
"""
from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

DEFAULT_DATASET_REPO = "jethrovic/taintproof-rl-v2-dataset"

FILES: list[tuple[str, str]] = [
    ("data_v2/sft_coldstart.jsonl", "sft_coldstart.jsonl"),
    ("data_v2/offline_grpo_scored.jsonl", "offline_grpo_scored.jsonl"),
    ("data_v2/test_unseen_scenarios.jsonl", "test_unseen_scenarios.jsonl"),
    ("data_v2/live_mined/test_live_nov_dec_2026.jsonl", "live_mined/test_live_nov_dec_2026.jsonl"),
    ("data_v2/dataset_manifest_v2.json", "dataset_manifest_v2.json"),
]


def _download_public_file(repo_id: str, remote_path: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=repo_id,
            filename=remote_path,
            repo_type="dataset",
            token=False,
        )
        shutil.copy2(cached, dst)
        return
    except Exception:
        pass
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "taintproof-prepare-local/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dst.open("wb") as fh:
        shutil.copyfileobj(resp, fh)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage public TAINTPROOF-RL v2 JSONLs with zero tokens.")
    ap.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/taintproof_data"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, int | str]] = {}
    for remote_path, local_rel in FILES:
        dst = args.out_dir / local_rel
        _download_public_file(args.dataset_repo, remote_path, dst)
        if not dst.exists() or dst.stat().st_size == 0:
            raise SystemExit(f"ERROR: Downloaded empty file for {remote_path} -> {dst}")
        if dst.suffix == ".jsonl":
            rows = sum(1 for ln in dst.read_text(encoding="utf-8").splitlines() if ln.strip())
            if rows == 0:
                raise SystemExit(f"ERROR: Zero rows in {dst}")
            summary[local_rel] = {"path": str(dst), "rows": rows, "bytes": dst.stat().st_size}
        else:
            summary[local_rel] = {"path": str(dst), "bytes": dst.stat().st_size}

    print(json.dumps({"dataset_repo": args.dataset_repo, "out_dir": str(args.out_dir), "files": summary}, indent=2))


if __name__ == "__main__":
    main()
