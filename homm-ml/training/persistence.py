"""Power-loss atomic checkpointing (`fsync` + multi-slot fallback auto-resume)."""

from __future__ import annotations

import glob
import json
import os
import shutil
import time
from typing import Any

import torch


def _fsync_dir(dir_path: str) -> None:
    fd = os.open(dir_path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    _fsync_dir(os.path.dirname(path))


def atomic_write_json(path: str, obj: Any) -> None:
    payload = (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode("utf-8")
    atomic_write_bytes(path, payload)


def atomic_torch_save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    _fsync_dir(os.path.dirname(path))


def save_checkpoint_bundle(
    run_dir: str,
    tag: str,
    raw_model: torch.nn.Module,
    optimizers: dict[str, torch.optim.Optimizer],
    schedulers: dict[str, Any],
    train_state: dict[str, Any],
    config: dict[str, Any],
    is_best: bool = False,
    max_milestones: int = 12,
) -> dict[str, str]:
    """Atomically save a complete checkpoint bundle + standalone weights for ONNX export."""
    ckpt_root = os.path.join(run_dir, "checkpoints")
    tag_dir = os.path.join(ckpt_root, tag)
    os.makedirs(tag_dir, exist_ok=True)

    model_sd = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
    opt_sds = {name: opt.state_dict() for name, opt in optimizers.items()}
    sched_sds = {name: sch.state_dict() for name, sch in schedulers.items() if sch is not None}

    bundle = {
        "tag": tag,
        "saved_at": time.time(),
        "saved_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_state_dict": model_sd,
        "optimizers": opt_sds,
        "schedulers": sched_sds,
        "train_state": train_state,
        "config": config,
    }

    bundle_path = os.path.join(tag_dir, "checkpoint.pt")
    weights_path = os.path.join(tag_dir, "model_weights.pt")
    cfg_path = os.path.join(tag_dir, "config.json")
    meta_path = os.path.join(tag_dir, "meta.json")

    # 1. Write standalone model weights & config (directly usable by export_onnx.py / rl.v15.export)
    atomic_torch_save(model_sd, weights_path)
    atomic_write_json(cfg_path, config)
    # 2. Write full training bundle (model + optimizers + schedulers + state)
    atomic_torch_save(bundle, bundle_path)
    # 3. Write meta commit marker LAST so its presence guarantees all files in tag_dir are fsynced
    meta = {
        "tag": tag,
        "saved_at": bundle["saved_at"],
        "saved_iso": bundle["saved_iso"],
        "global_rollout": train_state.get("global_rollout", 0),
        "global_timestep": train_state.get("global_timestep", 0),
        "global_episode": train_state.get("global_episode", 0),
        "global_second": train_state.get("global_second", 0.0),
        "best_eval_winrate": train_state.get("best_eval_winrate"),
        "best_eval_net_value": train_state.get("best_eval_net_value"),
        "bundle_path": bundle_path,
        "weights_path": weights_path,
        "config_path": cfg_path,
    }
    atomic_write_json(meta_path, meta)

    # Update top-level `latest.json` pointer atomically
    atomic_write_json(os.path.join(run_dir, "latest_checkpoint.json"), meta)
    atomic_write_json(os.path.join(run_dir, "config.json"), config)

    if is_best:
        best_dir = os.path.join(ckpt_root, "best")
        os.makedirs(best_dir, exist_ok=True)
        atomic_torch_save(model_sd, os.path.join(best_dir, "model_weights.pt"))
        atomic_write_json(os.path.join(best_dir, "config.json"), config)
        atomic_torch_save(bundle, os.path.join(best_dir, "checkpoint.pt"))
        best_meta = dict(
            meta,
            tag="best",
            bundle_path=os.path.join(best_dir, "checkpoint.pt"),
            weights_path=os.path.join(best_dir, "model_weights.pt"),
            config_path=os.path.join(best_dir, "config.json"),
        )
        atomic_write_json(os.path.join(best_dir, "meta.json"), best_meta)
        atomic_write_json(os.path.join(run_dir, "best_checkpoint.json"), best_meta)

    # Prune old milestone_* directories if above max_milestones
    if tag.startswith("milestone_"):
        milestone_dirs = []
        for d in glob.glob(os.path.join(ckpt_root, "milestone_*")):
            mp_file = os.path.join(d, "meta.json")
            if os.path.isfile(mp_file):
                try:
                    with open(mp_file, "r", encoding="utf-8") as f:
                        m = json.load(f)
                    milestone_dirs.append((float(m.get("saved_at", 0.0)), d))
                except Exception:
                    pass
        milestone_dirs.sort(key=lambda x: x[0])
        while len(milestone_dirs) > max_milestones:
            _, oldest_dir = milestone_dirs.pop(0)
            shutil.rmtree(oldest_dir, ignore_errors=True)

    return meta


def list_candidate_checkpoints(run_dir: str) -> list[str]:
    """Return candidate checkpoint.pt paths ordered from newest to oldest."""
    ckpt_root = os.path.join(run_dir, "checkpoints")
    if not os.path.isdir(ckpt_root):
        return []

    candidates: list[tuple[float, str]] = []
    for meta_file in glob.glob(os.path.join(ckpt_root, "*", "meta.json")):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            bpath = os.path.join(os.path.dirname(meta_file), "checkpoint.pt")
            if os.path.isfile(bpath):
                candidates.append((float(meta.get("saved_at", os.path.getmtime(bpath))), bpath))
        except Exception:
            continue

    # Also include any checkpoint.pt whose meta.json might have been missed
    known = {p for _, p in candidates}
    for bpath in glob.glob(os.path.join(ckpt_root, "*", "checkpoint.pt")):
        if bpath not in known:
            candidates.append((os.path.getmtime(bpath), bpath))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in candidates]


def load_latest_valid_checkpoint(
    run_dir: str,
    map_location: str | torch.device = "cpu",
    log_fn=print,
) -> dict[str, Any] | None:
    """Try loading checkpoints from newest to oldest, automatically skipping any corrupted file."""
    candidates = list_candidate_checkpoints(run_dir)
    if not candidates:
        return None

    for path in candidates:
        try:
            bundle = torch.load(path, map_location=map_location, weights_only=False)
            if not isinstance(bundle, dict) or "model_state_dict" not in bundle:
                raise ValueError("Invalid checkpoint bundle keys")
            log_fn(
                f"[Checkpoint] Loaded intact checkpoint from {path} "
                f"(tag={bundle.get('tag')}, rollout={bundle.get('train_state', {}).get('global_rollout')}, "
                f"timesteps={bundle.get('train_state', {}).get('global_timestep')})"
            )
            return bundle
        except Exception as exc:
            log_fn(f"[Checkpoint] WARNING: Failed to load {path} ({exc}); falling back to previous slot...")

    raise RuntimeError(f"Found {len(candidates)} checkpoint candidates in {run_dir}, but all failed integrity checks!")
