"""Isolated C++ VCMI worker process (ZERO PyTorch / CUDA imports).

Keeping this module completely free of `torch` ensures spawned VCMI worker
processes have minimal RSS (~180 MB unique PSS instead of ~970 MB) and never
initialize CUDA contexts or touch GPU VRAM.
"""

from __future__ import annotations

import os
import sys
import traceback
from multiprocessing.connection import Connection
from multiprocessing.shared_memory import SharedMemory
import numpy as np


def _align8(offset: int) -> int:
    return (offset + 7) & ~7


def pack_obs_to_buffer(
    buf: np.ndarray,
    obs: dict,
    node_names: tuple[str, ...],
    edge_keys: tuple[tuple[str, str, str], ...],
    edge_dims: tuple[int, ...],
) -> tuple[bool, list[int], list[int], int, bytes | None]:
    """Pack irregular VCMI v15 graph observation into a flat 8-byte-aligned buffer.

    Returns:
        (used_shm, node_counts, edge_counts, num_active, fallback_bytes)
    """
    node_arrays = []
    node_counts = []
    total_bytes = 0

    for name in node_names:
        arr = np.ascontiguousarray(obs["nodes"][name], dtype=np.float32)
        node_arrays.append(arr)
        node_counts.append(int(arr.shape[0]))
        total_bytes = _align8(total_bytes) + arr.nbytes

    edge_idx_arrays = []
    edge_attr_arrays = []
    edge_counts = []

    for key, edim in zip(edge_keys, edge_dims):
        eobj = obs["edges"][key]
        idx = np.ascontiguousarray(eobj["index"], dtype=np.int64)
        e_cnt = int(idx.shape[1])
        edge_idx_arrays.append(idx)
        edge_counts.append(e_cnt)
        total_bytes = _align8(total_bytes) + idx.nbytes

        if edim > 0:
            attrs = np.ascontiguousarray(eobj["attrs"], dtype=np.float32)
            edge_attr_arrays.append(attrs)
            total_bytes = _align8(total_bytes) + attrs.nbytes
        else:
            edge_attr_arrays.append(None)

    active_ids = np.ascontiguousarray(obs["active_action_ids"], dtype=np.int64)
    num_active = int(active_ids.shape[0])
    total_bytes = _align8(total_bytes) + active_ids.nbytes

    if total_bytes <= buf.nbytes:
        target = buf
        used_shm = True
    else:
        target = np.empty((total_bytes,), dtype=np.uint8)
        used_shm = False

    offset = 0
    for arr in node_arrays:
        offset = _align8(offset)
        nbytes = arr.nbytes
        if nbytes > 0:
            target[offset : offset + nbytes] = arr.view(np.uint8).ravel()
            offset += nbytes

    for idx, attrs in zip(edge_idx_arrays, edge_attr_arrays):
        offset = _align8(offset)
        nbytes = idx.nbytes
        if nbytes > 0:
            target[offset : offset + nbytes] = idx.view(np.uint8).ravel()
            offset += nbytes
        if attrs is not None:
            offset = _align8(offset)
            abytes = attrs.nbytes
            if abytes > 0:
                target[offset : offset + abytes] = attrs.view(np.uint8).ravel()
                offset += abytes

    offset = _align8(offset)
    if active_ids.nbytes > 0:
        target[offset : offset + active_ids.nbytes] = active_ids.view(np.uint8).ravel()
        offset += active_ids.nbytes

    fallback_bytes = None if used_shm else target.tobytes()
    return used_shm, node_counts, edge_counts, num_active, fallback_bytes


def worker_main(
    conn: Connection,
    shm_name: str,
    shm_size: int,
    vcmi_gym_root: str,
    env_kwargs: dict,
    node_names: tuple[str, ...],
    edge_keys: tuple[tuple[str, str, str], ...],
    edge_dims: tuple[int, ...],
    cpu_affinity: list[int] | None = None,
) -> None:
    """Entry point for isolated VCMI environment worker process."""
    # Restrict intra-process threading so N workers don't oversubscribe CPU cores
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    if cpu_affinity:
        try:
            os.sched_setaffinity(0, set(cpu_affinity))
        except OSError:
            pass

    os.chdir(vcmi_gym_root)
    if vcmi_gym_root not in sys.path:
        sys.path.insert(0, vcmi_gym_root)

    shm = None
    try:
        shm = SharedMemory(name=shm_name)
        shm_buf = np.ndarray((shm_size,), dtype=np.uint8, buffer=shm.buf)

        from vcmi_gym.envs.v15.vcmi_env import VcmiEnv

        kwargs = dict(env_kwargs)
        opponent = kwargs.pop("opponent", "BattleAI")
        env = VcmiEnv(opponent=opponent, **kwargs)
        # Note: VcmiEnv.__init__ already calls self.reset() internally; env.obs is ready.
        obs = env.filter_obs(env.obs)

        ep_return = 0.0
        ep_len = 0

        used_shm, n_cnts, e_cnts, n_act, fb = pack_obs_to_buffer(
            shm_buf, obs, node_names, edge_keys, edge_dims
        )
        conn.send({
            "ok": True,
            "used_shm": used_shm,
            "node_counts": n_cnts,
            "edge_counts": e_cnts,
            "num_active": n_act,
            "fallback_bytes": fb,
            "side": int(env.side),
        })

        while True:
            cmd, payload = conn.recv()

            if cmd == "step":
                action = int(payload)
                obs, rew, term, trunc, info = env.step(action)
                ep_return += float(rew)
                ep_len += 1
                done = bool(term or trunc)
                ep_info = None

                if done:
                    ep_info = {
                        "r": float(ep_return),
                        "l": int(ep_len),
                        "net_value": float(info.get("net_value", 0.0)),
                        "round": int(info.get("round", 0)),
                        "is_success": float(info.get("is_success", 0.0)),
                        "side": int(info.get("side", env.side)),
                        "truncated": bool(trunc),
                        "reward_step_fixed": float(info.get("reward_step_fixed", 0.0)),
                        "reward_prog": float(info.get("reward_prog", 0.0)),
                        "reward_dmg_mult": float(info.get("reward_dmg_mult", 0.0)),
                        "reward_term_mult": float(info.get("reward_term_mult", 0.0)),
                        "reward_relval_mult": float(info.get("reward_relval_mult", 0.0)),
                    }
                    raw_obs, _ = env.reset()
                    obs = env.filter_obs(raw_obs)
                    ep_return = 0.0
                    ep_len = 0

                used_shm, n_cnts, e_cnts, n_act, fb = pack_obs_to_buffer(
                    shm_buf, obs, node_names, edge_keys, edge_dims
                )
                conn.send({
                    "ok": True,
                    "rew": float(rew),
                    "done": done,
                    "term": bool(term),
                    "trunc": bool(trunc),
                    "ep_info": ep_info,
                    "used_shm": used_shm,
                    "node_counts": n_cnts,
                    "edge_counts": e_cnts,
                    "num_active": n_act,
                    "fallback_bytes": fb,
                    "side": int(env.side),
                })

            elif cmd == "reset":
                raw_obs, _ = env.reset(seed=payload)
                obs = env.filter_obs(raw_obs)
                ep_return = 0.0
                ep_len = 0
                used_shm, n_cnts, e_cnts, n_act, fb = pack_obs_to_buffer(
                    shm_buf, obs, node_names, edge_keys, edge_dims
                )
                conn.send({
                    "ok": True,
                    "used_shm": used_shm,
                    "node_counts": n_cnts,
                    "edge_counts": e_cnts,
                    "num_active": n_act,
                    "fallback_bytes": fb,
                    "side": int(env.side),
                })

            elif cmd == "render":
                ansi = env.render()
                conn.send({"ok": True, "ansi": ansi})

            elif cmd == "random_action":
                conn.send({"ok": True, "action": int(env.random_action())})

            elif cmd == "shutdown":
                if shm is not None:
                    shm.close()
                conn.send({"ok": True})
                conn.close()
                # Exit directly via _exit(0) to bypass known VCMI ThreadConnector
                # C++ destructor SIGSEGV on teardown (see SETUP_AND_HANDOFF.md §5.2).
                os._exit(0)

            else:
                conn.send({"ok": False, "error": f"Unknown command: {cmd}"})

    except BaseException as exc:
        tb = traceback.format_exc()
        try:
            conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}\n{tb}"})
        except Exception:
            pass
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
        os._exit(1)
