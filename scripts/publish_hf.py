#!/usr/bin/env python3
"""Stage and upload NC-TTS model assets and the interactive Gradio Space to HuggingFace Hub."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, get_token

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_CARD_PATH = Path(__file__).resolve().parent / "hf_model_card.md"
DEFAULT_DB_ROOT = Path(os.environ.get("NC_TTS_DB_ROOT", "databases"))
DEFAULT_SPEAKERS_DIR = Path(os.environ.get("NC_TTS_SPEAKERS_DIR", "speakers"))
DEFAULT_VOCOS_FP16 = Path(
    os.environ.get("NC_TTS_VOCOS_FP16", "checkpoints/vocos_base_v2/vocos_latest_fp16.pt")
)


def _copy_speakers(stage_dir: Path, speakers_dir: Path) -> int:
    if not speakers_dir.is_dir():
        return 0
    npzs = sorted(speakers_dir.glob("*.npz"))
    if not npzs:
        return 0
    dst_dir = stage_dir / "speakers"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in npzs:
        shutil.copy2(src, dst_dir / src.name)
    return len(npzs)


def stage_model_repo(
    stage_dir: Path,
    db_root: Path,
    vocos_fp16: Path,
    speakers_dir: Path,
) -> dict[str, Path]:
    """Copy compact databases, Vocos FP16 checkpoint, speaker pools, and Model Card."""
    mapping = {
        "slt_pq64": db_root / "slt_opq_pq64",
        "lj_24h_pq64": db_root / "lj_24h_opq_pq64",
        "lj_24h_pq128": db_root / "lj_24h_opq_pq128",
    }
    staged: dict[str, Path] = {}
    for dst_name, src_dir in mapping.items():
        if not (src_dir / "meta.json").is_file():
            raise FileNotFoundError(f"Missing database directory: {src_dir}")
        dst_dir = stage_dir / dst_name
        shutil.copytree(src_dir, dst_dir)
        staged[dst_name] = dst_dir

    if not vocos_fp16.is_file():
        raise FileNotFoundError(f"Missing Vocos FP16 checkpoint: {vocos_fp16}")
    voc_dir = stage_dir / "vocoders"
    voc_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vocos_fp16, voc_dir / "vocos_base_v2_fp16.pt")
    staged["vocoders/vocos_base_v2_fp16.pt"] = voc_dir / "vocos_base_v2_fp16.pt"

    _copy_speakers(stage_dir, speakers_dir)

    shutil.copy2(MODEL_CARD_PATH, stage_dir / "README.md")
    third_party = REPO_ROOT / "THIRD_PARTY_LICENSES.md"
    if third_party.is_file():
        shutil.copy2(third_party, stage_dir / "THIRD_PARTY_LICENSES.md")
    gif_src = REPO_ROOT / "assets" / "nc_tts_pipeline.gif"
    if gif_src.is_file():
        shutil.copy2(gif_src, stage_dir / "nc_tts_pipeline.gif")
    return staged


def stage_space_repo(stage_dir: Path) -> None:
    """Assemble self-contained HF Space directory."""
    space_src = REPO_ROOT / "space"
    shutil.copy2(space_src / "app.py", stage_dir / "app.py")
    shutil.copy2(space_src / "README.md", stage_dir / "README.md")
    shutil.copy2(space_src / "requirements.txt", stage_dir / "requirements.txt")
    shutil.copytree(space_src / "examples", stage_dir / "examples")
    shutil.copy2(REPO_ROOT / "LICENSE", stage_dir / "LICENSE")
    third_party = REPO_ROOT / "THIRD_PARTY_LICENSES.md"
    if third_party.is_file():
        shutil.copy2(third_party, stage_dir / "THIRD_PARTY_LICENSES.md")
    shutil.copytree(
        REPO_ROOT / "src" / "neural_concat_tts",
        stage_dir / "neural_concat_tts",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload NC-TTS model & Space to HuggingFace Hub.")
    parser.add_argument("--repo-id", default="karlhajal/neural-concat-tts")
    parser.add_argument("--db-root", type=Path, default=DEFAULT_DB_ROOT)
    parser.add_argument("--speakers-dir", type=Path, default=DEFAULT_SPEAKERS_DIR)
    parser.add_argument("--vocos-fp16", type=Path, default=DEFAULT_VOCOS_FP16)
    parser.add_argument(
        "--public", action="store_true", help="Create public repos (default private)."
    )
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument(
        "--card-only",
        action="store_true",
        help="Upload README.md, licenses, GIF, and speaker pools (skipping databases/vocoders).",
    )
    parser.add_argument("--skip-space", action="store_true")
    parser.add_argument(
        "--set-space-token",
        action="store_true",
        help="Store active HF token as HF_TOKEN Space secret for private model access.",
    )
    parser.add_argument(
        "--squash",
        action="store_true",
        help="Squash Hub repo git history into a single commit after uploading.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Create repos and upload (default is a local staging dry-run).",
    )
    args = parser.parse_args()

    private = not args.public
    api = HfApi()

    with tempfile.TemporaryDirectory(prefix="nc_tts_hf_stage_") as tmp:
        tmp_path = Path(tmp)
        model_stage = tmp_path / "model"
        space_stage = tmp_path / "space"
        model_stage.mkdir()
        space_stage.mkdir()

        if not args.skip_model:
            if args.card_only:
                shutil.copy2(MODEL_CARD_PATH, model_stage / "README.md")
                third_party = REPO_ROOT / "THIRD_PARTY_LICENSES.md"
                if third_party.is_file():
                    shutil.copy2(third_party, model_stage / "THIRD_PARTY_LICENSES.md")
                gif_src = REPO_ROOT / "assets" / "nc_tts_pipeline.gif"
                if gif_src.is_file():
                    shutil.copy2(gif_src, model_stage / "nc_tts_pipeline.gif")
                n_spks = _copy_speakers(model_stage, args.speakers_dir)
                if n_spks:
                    print(f"[model] Included {n_spks} speaker pool(s) from {args.speakers_dir}")
                else:
                    print(
                        f"[model] Warning: no speaker .npz files found in {args.speakers_dir}. "
                        "Pass --speakers-dir to upload target speaker pools."
                    )
            else:
                stage_model_repo(model_stage, args.db_root, args.vocos_fp16, args.speakers_dir)
            total_mb = sum(
                p.stat().st_size for p in model_stage.rglob("*") if p.is_file()
            ) / (1024 * 1024)
            print(f"[model] Staged {total_mb:.2f} MB for {args.repo_id} (private={private})")

        if not args.skip_space:
            stage_space_repo(space_stage)
            space_mb = sum(
                p.stat().st_size for p in space_stage.rglob("*") if p.is_file()
            ) / (1024 * 1024)
            print(f"[space] Staged {space_mb:.2f} MB for {args.repo_id} (private={private})")

        if not args.execute:
            print("Dry-run complete. Pass --execute to create/upload to HuggingFace Hub.")
            return

        if not args.skip_model:
            api.create_repo(
                repo_id=args.repo_id,
                repo_type="model",
                private=private,
                exist_ok=True,
            )
            api.upload_folder(
                folder_path=str(model_stage),
                repo_id=args.repo_id,
                repo_type="model",
                commit_message="Upload NC-TTS model assets, speaker pools, and model card",
            )
            if args.squash:
                api.super_squash_history(
                    repo_id=args.repo_id,
                    repo_type="model",
                    commit_message="Initial release of NC-TTS model assets",
                )
                print("[model] Squashed model repo history.")
            print(f"[model] Uploaded https://huggingface.co/{args.repo_id}")

        if not args.skip_space:
            api.create_repo(
                repo_id=args.repo_id,
                repo_type="space",
                space_sdk="gradio",
                private=private,
                exist_ok=True,
            )
            if args.set_space_token:
                tok = get_token()
                if tok:
                    api.add_space_secret(repo_id=args.repo_id, key="HF_TOKEN", value=tok)
                    print("[space] Set HF_TOKEN secret on Space for private model repo access.")
            api.upload_folder(
                folder_path=str(space_stage),
                repo_id=args.repo_id,
                repo_type="space",
                delete_patterns=["src/**", "pyproject.toml"],
                commit_message="Deploy NC-TTS interactive Gradio Space",
            )
            if args.squash:
                api.super_squash_history(
                    repo_id=args.repo_id,
                    repo_type="space",
                    commit_message="Deploy NC-TTS interactive Gradio Space",
                )
                print("[space] Squashed Space repo history.")
            print(f"[space] Uploaded https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
