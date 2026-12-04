#!/usr/bin/env python3
"""Generate coarse Stage-I human and object motion for HOSI tasks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def _existing_file(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file not found: {path}")
    return path


def _existing_dir(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"directory not found: {path}")
    return path


def _hydra_value(value: object) -> str:
    return json.dumps(str(value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=_existing_file)
    parser.add_argument("--dataset-root", required=True, type=_existing_dir)
    parser.add_argument("--task-root", required=True, type=_existing_dir)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--object-root", required=True, type=_existing_dir)
    parser.add_argument("--smplx-root", required=True, type=_existing_dir)
    parser.add_argument("--normalization", type=_existing_file)
    parser.add_argument("--checkpoint-provenance", type=_existing_file)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-existing-output", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.ddim_steps <= 500:
        raise ValueError("--ddim-steps must be in [1, 500]")

    dataset_root = args.dataset_root
    normalization = args.normalization or dataset_root / "norm.npy"
    if not normalization.is_file():
        raise FileNotFoundError(f"Missing normalization: {normalization}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    code_root = Path(__file__).resolve().parent
    runtime_root = code_root.parent
    os.environ["COARSE_STAGE_SAMPLE_CONFIG"] = "sample_stage1"
    os.environ["INTERWEAVE_DATASET_ROOT"] = str(dataset_root)
    os.environ["SMPLX_MODEL_ROOT"] = str(args.smplx_root)
    os.environ["INTERWEAVE_RUNTIME_ROOT"] = str(runtime_root)
    os.environ["ROOT_DIR"] = str(runtime_root)
    os.environ.setdefault("HYDRA_FULL_ERROR", "1")

    overrides = [
        f"ckpt_path={_hydra_value(args.checkpoint)}",
        f"dataset_norm_path={_hydra_value(normalization)}",
        f"test_data_dir={_hydra_value(args.task_root)}",
        f"output_dir={_hydra_value(output_dir)}",
        f"object_root={_hydra_value(args.object_root)}",
        "dataset.omomo_text_policy=unified_metadata",
        f"device={args.device}",
        f"random_seed={args.seed}",
        "generation_only=true",
        "save_motion_params=true",
        "save_vis_npz=false",
        "sample_type=ddim",
        "sampling_ablation_mode=true",
        f"comparison_timesteps={args.ddim_steps}",
        f"sampler.pelvis.ddim_timesteps={args.ddim_steps}",
        "checkpoint_objective=diffusion",
        f"allow_existing_output={str(args.allow_existing_output).lower()}",
        f"hydra.run.dir={_hydra_value(str(output_dir) + '.hydra')}",
    ]
    if args.checkpoint_provenance is not None:
        overrides.append(
            "checkpoint_provenance_path="
            f"{_hydra_value(args.checkpoint_provenance)}"
        )

    sys.argv = [sys.argv[0], *overrides]
    os.chdir(code_root)

    from omegaconf import OmegaConf

    if not OmegaConf.has_resolver("times"):
        OmegaConf.register_new_resolver("times", lambda x, y: int(x) * int(y))
    from test_hosi_unified import main as hydra_main

    hydra_main()


if __name__ == "__main__":
    main()
