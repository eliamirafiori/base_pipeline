"""Download annotations and videos into the layout ``source.datasets`` expects.

Run as a module: ``python -m source.download --dataset vsi``.
``--dry-run`` prints the exact paths without downloading anything.
"""

import argparse
import os
from pathlib import Path

from source.datasets import VSI_CONFIGS

VSI_REPO = "nyu-visionx/VSI-Bench"
VSI_ARCHIVES = ("arkitscenes.zip", "scannet.zip", "scannetpp.zip")


def _hf_home():
    """Directory Hugging Face uses for cache; HF_HOME overrides it."""
    return os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")


def download_vsi(config="debiased", videos=False, dry_run=False):
    """Download the VSI annotation file and, optionally, its video archives."""
    filename = VSI_CONFIGS.get(config)
    if filename is None:
        raise ValueError(f"Unknown VSI config '{config}'. Choose {list(VSI_CONFIGS)}")

    cache_root = Path(os.environ.get("VSI_CACHE_DIR", "./vsi_videos"))
    print(f"[download] HF_HOME: {_hf_home()}")
    print(f"[download] VSI cache dir: {cache_root.resolve()}")
    print(f"[download] VSI annotation: {VSI_REPO}/{filename}")
    if dry_run:
        return None

    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        raise RuntimeError(
            "huggingface_hub is required for VSI download. "
            "Install dependencies with pip (requirements.txt) first."
        ) from exc

    annotation = hf_hub_download(
        repo_id=VSI_REPO, repo_type="dataset", filename=filename
    )
    print(f"[download] VSI annotation written to: {annotation}")
    cache_root.mkdir(parents=True, exist_ok=True)
    if videos:
        local_dir = cache_root / "zips"
        local_dir.mkdir(parents=True, exist_ok=True)
        for archive in VSI_ARCHIVES:
            path = hf_hub_download(
                repo_id=VSI_REPO,
                repo_type="dataset",
                filename=archive,
                local_dir=str(local_dir),
            )
            print(f"[download] VSI archive written to: {path}")
    else:
        print("[download] Pass --videos to download the three video archives.")
    return annotation


def download_openeqa(dry_run=False):
    """Report expected local OpenEQA paths (data ships from the official site)."""
    annotation = Path(os.environ.get("OPENEQA_JSON", "./data/open-eqa-v0.json"))
    frames = Path(os.environ.get("OPENEQA_FRAMES_DIR", "./data/frames"))
    print(f"[download] OpenEQA annotations: {annotation.resolve()}")
    print(f"[download] OpenEQA frames dir: {frames.resolve()}")
    if not dry_run:
        frames.mkdir(parents=True, exist_ok=True)
    return annotation


def download_ego4d(dry_run=False):
    """Report expected local Ego4D NLQ paths."""
    annotation = Path(os.environ.get("EGO4D_NLQ_JSON", "./data/nlq_val_v2.json"))
    clips = Path(os.environ.get("EGO4D_CLIPS_DIR", "./data/ego4d_clips"))
    print(f"[download] Ego4D NLQ annotations: {annotation.resolve()}")
    print(f"[download] Ego4D clips dir: {clips.resolve()}")
    if not dry_run:
        clips.mkdir(parents=True, exist_ok=True)
    return annotation


def download_generic(name, dry_run=False):
    """Report expected local paths for generic datasets (HD-EPIC, Castle)."""
    root = Path(os.environ.get("DATA_ROOT", "./data")) / name
    print(f"[download] {name} annotations and videos: {root.resolve()}")
    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download dataset files")
    parser.add_argument("--dataset", default="vsi")
    parser.add_argument("--config", default="debiased", help="VSI split config")
    parser.add_argument("--videos", action="store_true", help="download VSI archives")
    parser.add_argument("--dry-run", action="store_true", help="print paths only")
    args = parser.parse_args(argv)

    name = args.dataset.lower().strip()
    if name in ("vsi", "vsi_bench", "vsibench"):
        download_vsi(args.config, args.videos, args.dry_run)
    elif name in ("openeqa", "open-eqa"):
        download_openeqa(args.dry_run)
    elif name in ("ego4d", "ego4d_nlq", "nlq"):
        download_ego4d(args.dry_run)
    else:
        download_generic(name, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())