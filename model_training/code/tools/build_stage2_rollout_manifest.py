"""Validate paired rollout records and freeze them into a hashed manifest."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from typing import Optional

import torch


CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from datasets.stage2_rollout import (  # noqa: E402
    GEOMETRY_SCHEMA,
    MANIFEST_SCHEMA,
    ROLLOUT_SCHEMAS,
    STATE_SPACE,
    sha256_file,
)


def _read_ids(path: str) -> list[str]:
    if not path:
        return []
    with open(path, "r", encoding="utf-8") as handle:
        if path.endswith(".json"):
            value = json.load(handle)
            if not isinstance(value, list):
                raise ValueError(f"Expected a JSON list in {path}")
            return sorted({str(item) for item in value if str(item)})
        return sorted(
            {
                line.strip()
                for line in handle
                if line.strip() and not line.lstrip().startswith("#")
            }
        )


def _load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _selection_contract(root: str) -> tuple:
    directory = os.path.realpath(os.path.expanduser(root))
    paths = sorted(
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if name.startswith("selection_shard_") and name.endswith(".json")
    )
    if not paths:
        raise FileNotFoundError("No selection_shard_*.json in " + directory)
    holdouts = set()
    entries = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        holdouts.update(str(item) for item in value.get("holdout_scene_ids", []))
        entries.append(
            {
                "path": path,
                "sha256": sha256_file(path),
                "shard_id": int(value["shard_id"]),
                "num_shards": int(value["num_shards"]),
                "records": len(value.get("records", [])),
            }
        )
    return sorted(holdouts), {
        "root": directory,
        "selection_files": entries,
        "records": sum(item["records"] for item in entries),
    }


def _validate_record(
    path: str,
    record: dict,
    geometry: Optional[dict],
    expected_checkpoint_sha256: str,
) -> dict:
    if not isinstance(record, dict) or record.get("schema") not in ROLLOUT_SCHEMAS:
        raise ValueError(f"Unsupported rollout schema: {path}")
    if record.get("state_space") != STATE_SPACE:
        raise ValueError(f"Record is not metric_native229: {path}")
    stage1 = torch.as_tensor(record.get("stage1_state"))
    target = torch.as_tensor(record.get("target_state"))
    if stage1.ndim != 2 or stage1.shape[-1] != 229 or target.shape != stage1.shape:
        raise ValueError(f"Invalid paired state tensors: {path}")
    if not torch.isfinite(stage1).all() or not torch.isfinite(target).all():
        raise ValueError(f"Non-finite state tensor: {path}")
    if int(record.get("preserve_prefix_frames", -1)) != 2:
        raise ValueError(f"Record must preserve exactly two prefix frames: {path}")
    if not torch.allclose(stage1[:2], target[:2], atol=1e-5, rtol=1e-5):
        raise ValueError(f"Stage1/GT prefix mismatch: {path}")
    provenance = record.get("stage1_provenance")
    if provenance is not None and str(provenance.get("checkpoint_sha256", "")) != str(
        expected_checkpoint_sha256
    ):
        raise ValueError(f"Rollout Stage1 checkpoint hash mismatch: {path}")
    split = str(record.get("split", ""))
    if split not in {"train", "val"}:
        raise ValueError(f"Record split must be train or val: {path}")
    sample_id = str(record.get("sample_id", ""))
    scene_name = str(record.get("scene_name", ""))
    if not sample_id or not scene_name:
        raise ValueError(f"Record requires sample_id and scene_name: {path}")
    object_name = str(record.get("object_name", ""))
    if record.get("object_rest_points") is None or record.get("object_rest_normals") is None:
        raise ValueError(f"Record is missing object point geometry: {path}")
    embedded = all(
        record.get(name) is not None
        for name in (
            "scene_points",
            "scene_sdf",
            "scene_sdf_centroid",
            "scene_sdf_extents",
            "object_sdf",
            "object_sdf_centroid",
            "object_sdf_extents",
        )
    )
    geometry_mode = "embedded"
    if not embedded:
        if geometry is None:
            raise ValueError(f"Record requires a shared geometry manifest: {path}")
        if scene_name not in geometry.get("scenes", {}):
            raise ValueError(f"Shared geometry has no scene {scene_name}: {path}")
        if not object_name or object_name not in geometry.get("objects", {}):
            raise ValueError(f"Shared geometry has no object {object_name}: {path}")
        transform = torch.as_tensor(record.get("canonical_to_world"))
        if transform.shape != (4, 4) or not torch.isfinite(transform).all():
            raise ValueError(f"Shared scene geometry requires canonical_to_world [4,4]: {path}")
        geometry_mode = "shared"
    return {
        "sample_id": sample_id,
        "scene_name": scene_name,
        "object_name": object_name,
        "split": split,
        "num_frames": int(stage1.shape[0]),
        "geometry_mode": geometry_mode,
    }


def build(args: argparse.Namespace) -> dict:
    root = os.path.realpath(os.path.expanduser(args.records_root))
    output = os.path.realpath(os.path.expanduser(args.output))
    checkpoint = os.path.realpath(os.path.expanduser(args.stage1_checkpoint))
    if not os.path.isdir(root):
        raise FileNotFoundError(root)
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(checkpoint)
    if os.path.exists(output) and not args.allow_overwrite:
        raise FileExistsError(output)
    checkpoint_sha256 = sha256_file(checkpoint)
    geometry_path = str(getattr(args, "geometry_manifest", "") or "")
    geometry = None
    geometry_contract = None
    if geometry_path:
        geometry_path = os.path.realpath(os.path.expanduser(geometry_path))
        if not os.path.isfile(geometry_path):
            raise FileNotFoundError(geometry_path)
        with open(geometry_path, "r", encoding="utf-8") as handle:
            geometry = json.load(handle)
        if geometry.get("schema") != GEOMETRY_SCHEMA:
            raise ValueError("Unsupported shared geometry manifest schema")
        if geometry.get("sdf_value_space") != "metric_meters":
            raise ValueError("Shared geometry SDF values must be metric_meters")
        geometry_contract = {
            "manifest_path": os.path.relpath(geometry_path, os.path.dirname(output)),
            "sha256": sha256_file(geometry_path),
            "schema": GEOMETRY_SCHEMA,
        }
    excluded_scenes = _read_ids(args.excluded_scenes_file)
    excluded_samples = _read_ids(args.excluded_samples_file)
    selection = None
    selection_root = str(getattr(args, "selection_root", "") or "")
    if selection_root:
        selection_holdouts, selection = _selection_contract(selection_root)
        excluded_scenes = sorted(set(excluded_scenes) | set(selection_holdouts))
    if not excluded_scenes and not excluded_samples:
        raise ValueError("Formal manifests require held-out scene or sample IDs")

    paths = []
    for directory, _, names in os.walk(root):
        paths.extend(os.path.join(directory, name) for name in names if name.endswith(".pt"))
    records, seen = [], set()
    output_dir = os.path.dirname(output)
    paths = sorted(paths)
    for index, path in enumerate(paths, start=1):
        metadata = _validate_record(path, _load(path), geometry, checkpoint_sha256)
        if metadata["sample_id"] in seen:
            raise ValueError("Duplicate sample_id: " + metadata["sample_id"])
        seen.add(metadata["sample_id"])
        if metadata["scene_name"] in excluded_scenes or metadata["sample_id"] in excluded_samples:
            raise ValueError("Held-out evaluation item found in rollout records: " + path)
        metadata.update(path=os.path.relpath(path, output_dir), sha256=sha256_file(path))
        records.append(metadata)
        if index % 1000 == 0 or index == len(paths):
            print(f"validated {index}/{len(paths)} rollout records", flush=True)
    if not records:
        raise ValueError("No .pt rollout records found")
    if not any(item["split"] == "train" for item in records):
        raise ValueError("Manifest has no training records")
    result = {
        "schema": MANIFEST_SCHEMA,
        "state_space": STATE_SPACE,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "records_root": root,
        "excluded_scene_ids": excluded_scenes,
        "excluded_sample_ids": excluded_samples,
        "stage1": {
            "checkpoint_path": checkpoint,
            "checkpoint_sha256": checkpoint_sha256,
            "sampler": {"type": args.sampler_type.lower(), "steps": int(args.sampler_steps)},
            "free_running_after_prefix": True,
            "preserve_prefix_frames": int(args.preserve_prefix_frames),
        },
        "records": records,
    }
    if geometry_contract is not None:
        result["geometry"] = geometry_contract
    if selection is not None:
        result["selection"] = selection
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage1-checkpoint", required=True)
    parser.add_argument("--geometry-manifest", default="")
    parser.add_argument("--selection-root", default="")
    parser.add_argument("--sampler-type", default="ddim", choices=("ddim",))
    parser.add_argument("--sampler-steps", type=int, default=50, choices=(50,))
    parser.add_argument("--preserve-prefix-frames", type=int, default=2, choices=(2,))
    parser.add_argument("--excluded-scenes-file", default="")
    parser.add_argument("--excluded-samples-file", default="")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()
    manifest = build(args)
    os.makedirs(os.path.dirname(os.path.realpath(args.output)), exist_ok=True)
    temporary = os.path.realpath(args.output) + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, os.path.realpath(args.output))
    print(
        f"Wrote {len(manifest['records'])} records to {os.path.realpath(args.output)}; "
        f"Stage1 SHA256={manifest['stage1']['checkpoint_sha256']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
