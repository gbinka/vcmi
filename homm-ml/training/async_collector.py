"""Asynchronous VCMI Actor Collector Server with Zero-Pickle SharedMemory Segment Ring.

Eliminates BOTH bottlenecks of synchronous lockstep RL:
1. Zero Lockstep Barrier across C++ Workers:
   Polls ready `worker_proc` pipes with `mp_wait` (`~2.5 ms` dynamic microbatching window).
   Fast opponents (`StupidAI`, `MMAI_MODEL` EHGT) step immediately at 15-20 SPS without ever
   waiting on slow straggler turns (`HARBot`, `BattleAI` resets).
2. Zero Pause During GPU Learner Backprop:
   Runs in its own isolated OS process on `actor_device` (e.g. `cuda:2`), continuously stepping
   all C++ arenas while `cuda:0` and `cuda:1` run multi-epoch PPO + Replay + PPG updates.
3. Zero File-Descriptor Leaks / Zero `torch.Storage` IPC:
   Packs completed `T=64` per-worker trajectory segments (raw observation byte slabs + actions,
   behavior logprobs, behavior values, rewards, dones, exact GAE advantages & returns) into a
   pre-allocated ring of POSIX `SharedMemory` segment buffers (`K=48` slots), and receives updated
   FP32 model weights from the parent Learner via a single pre-allocated `SharedMemory` weight slab.
"""

from __future__ import annotations

from collections import deque
import contextlib
import multiprocessing as mp
from multiprocessing.connection import Connection, wait as mp_wait
from multiprocessing.shared_memory import SharedMemory
import os
import signal
import sys
import time
import traceback
from typing import Any

import numpy as np

from training.worker_proc import _align8, worker_main


WORKER_SHM_BYTES = 8 * 1024 * 1024       # 8 MB per C++ VCMI worker
SEGMENT_RING_SLOTS = 48                  # Up to 48 ready 64-step segments buffered per collector
SEGMENT_SLOT_BYTES = 28 * 1024 * 1024    # 28 MB per 64-step segment (~350 KB * 64 = ~22 MB typical)


def compute_obs_byte_length(
    node_dims: tuple[int, ...],
    edge_dims: tuple[int, ...],
    node_counts: list[int],
    edge_counts: list[int],
    num_active: int,
) -> int:
    """Exact byte length written by `worker_proc.pack_obs_to_buffer`."""
    offset = 0
    for ndim, ncnt in zip(node_dims, node_counts):
        offset = _align8(offset) + ncnt * ndim * 4
    for edim, ecnt in zip(edge_dims, edge_counts):
        offset = _align8(offset) + 2 * ecnt * 8
        if edim > 0:
            offset = _align8(offset) + ecnt * edim * 4
    offset = _align8(offset) + num_active * 8
    return offset


def compute_single_worker_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_done: float,
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact GAE(lambda) advantages and returns on a single worker's contiguous `T`-step trace.

    Note: matches `train_ddp.py` convention where `dones[t]` is the `done` flag attached to observation `t`
    (i.e. `1.0` if step `t-1` terminated an episode and reset into observation `t`).
    """
    t_len = len(rewards)
    adv = np.zeros((t_len,), dtype=np.float32)
    lastgaelam = 0.0
    for t in reversed(range(t_len)):
        if t == t_len - 1:
            nextnonterminal = 1.0 - float(next_done)
            nextval = float(next_value)
        else:
            nextnonterminal = 1.0 - float(dones[t + 1])
            nextval = float(values[t + 1])
        delta = float(rewards[t]) + gamma * nextval * nextnonterminal - float(values[t])
        lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
        adv[t] = lastgaelam
    ret = adv + values
    return adv, ret


def pack_segment_to_slot(
    slot_arr: np.ndarray,
    step_blobs: list[bytes],
    step_metas: list[tuple[list[int], list[int], int, bool]],
    actions: np.ndarray,
    logprobs: np.ndarray,
    values: np.ndarray,
    rewards: np.ndarray,
    advantages: np.ndarray,
    returns: np.ndarray,
    policy_version: int,
    ep_infos: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pack `T` observation byte blobs into `slot_arr` (or `fallback_bytes` if >28 MB) and return tiny metadata."""
    total_bytes = sum(_align8(len(b)) for b in step_blobs)
    if total_bytes <= slot_arr.nbytes:
        dst = slot_arr
        used_shm = True
    else:
        dst = np.empty((total_bytes,), dtype=np.uint8)
        used_shm = False

    offsets: list[tuple[int, int]] = []
    cur = 0
    for blob in step_blobs:
        cur = _align8(cur)
        blen = len(blob)
        if blen > 0:
            dst[cur : cur + blen] = np.frombuffer(blob, dtype=np.uint8)
        offsets.append((cur, blen))
        cur += blen

    return {
        "used_shm": used_shm,
        "fallback_bytes": None if used_shm else dst[:cur].tobytes(),
        "offsets": offsets,
        "step_metas": step_metas,
        "actions": actions.astype(np.int64).tolist(),
        "logprobs": logprobs.astype(np.float32).tolist(),
        "values": values.astype(np.float32).tolist(),
        "rewards": rewards.astype(np.float32).tolist(),
        "advantages": advantages.astype(np.float32).tolist(),
        "returns": returns.astype(np.float32).tolist(),
        "policy_version": int(policy_version),
        "ep_infos": ep_infos,
    }


def unpack_segment_from_slot(
    slot_arr: np.ndarray,
    seg_meta: dict[str, Any],
    node_names: tuple[str, ...],
    node_dims: tuple[int, ...],
    edge_keys: tuple[tuple[str, str, str], ...],
    edge_dims: tuple[int, ...],
):
    """Unpack a 64-step trajectory segment in the Learner process into `list[HeteroData]`."""
    import torch
    from training.worker_venv import unpack_hdata_from_buffer

    src_buf = slot_arr if seg_meta["used_shm"] else np.frombuffer(seg_meta["fallback_bytes"], dtype=np.uint8)
    graphs = []
    offsets = seg_meta["offsets"]
    metas = seg_meta["step_metas"]
    actions = seg_meta["actions"]
    logprobs = seg_meta["logprobs"]
    values = seg_meta["values"]
    rewards = seg_meta["rewards"]
    advantages = seg_meta["advantages"]
    returns = seg_meta["returns"]

    for t, ((off, blen), (n_cnts, e_cnts, n_act, done_flag)) in enumerate(zip(offsets, metas)):
        sub = src_buf[off : off + blen]
        g = unpack_hdata_from_buffer(
            buf=sub,
            node_names=node_names,
            node_dims=node_dims,
            edge_keys=edge_keys,
            edge_dims=edge_dims,
            node_counts=n_cnts,
            edge_counts=e_cnts,
            num_active=n_act,
            done_flag=done_flag,
        )
        g.action = torch.tensor(int(actions[t]), dtype=torch.int64)
        g.logprob = torch.tensor(float(logprobs[t]), dtype=torch.float32)
        g.value = torch.tensor(float(values[t]), dtype=torch.float32)
        g.reward = torch.tensor(float(rewards[t]), dtype=torch.float32)
        g.advantage = torch.tensor(float(advantages[t]), dtype=torch.float32)
        g.ep_return = torch.tensor(float(returns[t]), dtype=torch.float32)
        graphs.append(g)

    return graphs, seg_meta["ep_infos"], int(seg_meta["policy_version"])


def actor_collector_main(
    ctrl_conn: Connection,
    weight_shm_name: str,
    weight_numel: int,
    slot_shm_names: list[str],
    slot_bytes: int,
    cfg: dict[str, Any],
    collector_id: int,
    base_seed: int,
    cpu_cores: list[int] | None,
    vcmi_gym_root: str,
) -> None:
    """Dedicated Actor Inference + Async C++ VCMI Arena Pool process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    homm_root = (os.environ.get("HOMM_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for p in (homm_root, vcmi_gym_root):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    from torch._utils import _unflatten_dense_tensors
    from torch_geometric.data import Batch
    from rl.v15.gnn_model import GNNModel, add_action_active_local_ids
    from training.ehgt_model import DNAEHGTModel, PPOEHGTModel
    from training.worker_venv import unpack_hdata_from_buffer
    from vcmi_gym.envs.v15.vcmi_env import VcmiEnv

    train_cfg = cfg["train"]
    algo = cfg["algo"]
    arch = str(cfg["model"].get("arch", "ehgt")).lower()
    actor_dev_str = str(train_cfg.get("actor_device", "cpu"))
    use_cuda = torch.cuda.is_available() and actor_dev_str.startswith("cuda")
    if use_cuda:
        dev_idx = int(actor_dev_str.split(":")[1]) if ":" in actor_dev_str else 0
        if dev_idx >= torch.cuda.device_count():
            dev_idx = torch.cuda.device_count() - 1
        torch.cuda.set_device(dev_idx)
        device = torch.device(f"cuda:{dev_idx}")
        if train_cfg.get("use_tf32", True):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    torch.set_num_threads(2)
    use_bf16 = bool(use_cuda and train_cfg.get("use_bfloat16", True) and torch.cuda.is_bf16_supported())
    autocast_ctx = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True))
        if use_bf16
        else contextlib.nullcontext
    )

    env_specs = [dict(s) for s in train_cfg["env_specs_per_rank"]]
    league_bindings = {int(w_idx): int(slot_idx) for w_idx, slot_idx in train_cfg.get("league_worker_bindings", [])}
    num_envs = len(env_specs)
    num_vsteps = int(train_cfg["num_vsteps"])
    gamma = float(train_cfg["gamma"])
    gae_lambda = float(train_cfg["gae_lambda"])
    min_batch = max(1, int(train_cfg.get("actor_min_batch", 8)))
    max_wait_s = float(train_cfg.get("actor_max_wait_ms", 2.5)) / 1000.0
    step_timeout_s = 90.0
    boot_timeout_s = 90.0

    ignored_edges = env_specs[0].get("ignored_edges", [])
    node_types = VcmiEnv.node_types()
    edge_types = VcmiEnv.filtered_edge_types(ignored_edges)
    node_names = tuple(node_types.keys())
    node_dims = tuple(int(node_types[k]["size"]) for k in node_names)
    edge_keys = tuple(edge_types.keys())
    edge_dims = tuple(int(edge_types[k]["size"]) for k in edge_keys)

    # Build Actor inference model matching Learner parameter layout 1:1
    if arch == "ehgt":
        if algo == "dna":
            actor_container = DNAEHGTModel(node_types, edge_types, cfg["model"], device)
            policy_net = actor_container.model_policy
            value_net = actor_container.model_value
        else:
            actor_container = PPOEHGTModel(node_types, edge_types, cfg["model"], device)
            policy_net = actor_container.model
            value_net = actor_container.model
    else:
        from training.train_ddp import DNAModel, PPOModel
        if algo == "dna":
            actor_container = DNAModel(node_types, edge_types, cfg["model"], device)
            policy_net = actor_container.model_policy
            value_net = actor_container.model_value
        else:
            actor_container = PPOModel(node_types, edge_types, cfg["model"], device)
            policy_net = actor_container.model
            value_net = actor_container.model

    actor_container.eval()
    param_list = list(actor_container.parameters())
    shared_backbone = policy_net is value_net

    weight_shm = SharedMemory(name=weight_shm_name)
    weight_np = np.ndarray((weight_numel,), dtype=np.float32, buffer=weight_shm.buf)
    slot_shms = [SharedMemory(name=nm) for nm in slot_shm_names]
    slot_arrs = [np.ndarray((slot_bytes,), dtype=np.uint8, buffer=s.buf) for s in slot_shms]
    free_slots: deque[int] = deque(range(len(slot_shms)))
    pending_out_segments: deque[tuple[list[bytes], list[tuple], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, list[dict]]] = deque()

    def load_weights_from_shm() -> None:
        flat_t = torch.from_numpy(weight_np).to(device=device, non_blocking=True)
        for p, src_t in zip(param_list, _unflatten_dense_tensors(flat_t, param_list)):
            p.data.copy_(src_t)

    load_weights_from_shm()
    policy_version = 0

    ctx = mp.get_context("spawn")
    worker_shms = [SharedMemory(create=True, size=WORKER_SHM_BYTES) for _ in range(num_envs)]
    worker_bufs = [np.ndarray((WORKER_SHM_BYTES,), dtype=np.uint8, buffer=s.buf) for s in worker_shms]
    procs: list[mp.Process | None] = [None] * num_envs
    conns: list[Connection | None] = [None] * num_envs
    restart_counts = [0] * num_envs
    total_restarts = 0
    pending_league_refresh = [False] * num_envs
    in_flight_since: dict[int, float] = {}

    # Per-worker state & partial trajectory buffers
    cur_hdata = [None] * num_envs
    cur_blob: list[bytes] = [b""] * num_envs
    cur_meta: list[tuple[list[int], list[int], int, bool]] = [([], [], 0, False)] * num_envs

    w_blobs: list[list[bytes]] = [[] for _ in range(num_envs)]
    w_metas: list[list[tuple[list[int], list[int], int, bool]]] = [[] for _ in range(num_envs)]
    w_actions: list[list[int]] = [[] for _ in range(num_envs)]
    w_logprobs: list[list[float]] = [[] for _ in range(num_envs)]
    w_values: list[list[float]] = [[] for _ in range(num_envs)]
    w_rewards: list[list[float]] = [[] for _ in range(num_envs)]
    w_dones: list[list[float]] = [[] for _ in range(num_envs)]
    w_ep_infos: list[list[dict[str, Any]]] = [[] for _ in range(num_envs)]
    pending_step_act: dict[int, tuple[int, float, float]] = {}
    need_bootstrap_workers: set[int] = set()
    ready_for_inference: deque[int] = deque()
    ready_set: set[int] = set()

    def start_one_worker(idx: int) -> tuple[mp.Process, Connection]:
        p_conn, c_conn = ctx.Pipe(duplex=True)
        kw = dict(env_specs[idx])
        kw["seed"] = (base_seed + collector_id * 50_000 + idx * 997 + restart_counts[idx] * 104_729) % (2**30)
        kw.setdefault("vcmienv_logtag", f"c{collector_id}.w{idx}.r{restart_counts[idx]}")
        proc = ctx.Process(
            target=worker_main,
            args=(
                c_conn,
                worker_shms[idx].name,
                WORKER_SHM_BYTES,
                vcmi_gym_root,
                kw,
                node_names,
                edge_keys,
                edge_dims,
                cpu_cores,
            ),
            name=f"vcmi_c{collector_id}_w{idx}",
            daemon=True,
        )
        proc.start()
        c_conn.close()
        return proc, p_conn

    def extract_msg_state(idx: int, msg: dict, done_flag: bool):
        n_cnts = msg["node_counts"]
        e_cnts = msg["edge_counts"]
        n_act = int(msg["num_active"])
        blen = compute_obs_byte_length(node_dims, edge_dims, n_cnts, e_cnts, n_act)
        if msg["used_shm"]:
            src = worker_bufs[idx]
            blob = bytes(memoryview(src)[:blen])
        else:
            blob = msg["fallback_bytes"][:blen]
            src = np.frombuffer(blob, dtype=np.uint8)
        g = unpack_hdata_from_buffer(
            buf=src,
            node_names=node_names,
            node_dims=node_dims,
            edge_keys=edge_keys,
            edge_dims=edge_dims,
            node_counts=n_cnts,
            edge_counts=e_cnts,
            num_active=n_act,
            done_flag=done_flag,
        )
        cur_hdata[idx] = g
        cur_blob[idx] = blob
        cur_meta[idx] = (n_cnts, e_cnts, n_act, bool(done_flag))

    def kill_and_respawn(idx: int, reason: str, count_as_crash: bool = True) -> None:
        nonlocal total_restarts
        restart_counts[idx] += 1
        if count_as_crash:
            total_restarts += 1
        old_p = procs[idx]
        old_c = conns[idx]
        in_flight_since.pop(idx, None)
        pending_step_act.pop(idx, None)

        if old_c is not None:
            try:
                if not count_as_crash:
                    old_c.send(("shutdown", None))
                    if old_c.poll(timeout=0.5):
                        old_c.recv()
            except Exception:
                pass
            try:
                old_c.close()
            except Exception:
                pass
        if old_p is not None:
            try:
                if not count_as_crash:
                    old_p.join(timeout=0.8)
                if old_p.is_alive() and old_p.pid:
                    os.kill(old_p.pid, signal.SIGKILL)
                old_p.join(timeout=1.5)
            except Exception:
                pass

        for _attempt in range(3):
            p, c = start_one_worker(idx)
            procs[idx] = p
            conns[idx] = c
            if c.poll(timeout=boot_timeout_s):
                try:
                    msg = c.recv()
                    if msg.get("ok", False):
                        extract_msg_state(idx, msg, done_flag=True)
                        if idx not in ready_set and idx not in need_bootstrap_workers:
                            ready_for_inference.append(idx)
                            ready_set.add(idx)
                        return
                except Exception:
                    pass
            try:
                c.close()
                if p.is_alive() and p.pid:
                    os.kill(p.pid, signal.SIGKILL)
                p.join(timeout=1.0)
            except Exception:
                pass
            restart_counts[idx] += 1
        raise RuntimeError(f"[ActorCollector {collector_id}] Worker {idx} failed to respawn ({reason})")

    def shutdown_all() -> None:
        for c in conns:
            if c is not None:
                try:
                    c.send(("shutdown", None))
                except Exception:
                    pass
        for i, p in enumerate(procs):
            c = conns[i]
            if c is not None:
                try:
                    if c.poll(timeout=1.0):
                        c.recv()
                except Exception:
                    pass
                try:
                    c.close()
                except Exception:
                    pass
            if p is not None:
                try:
                    p.join(timeout=1.0)
                    if p.is_alive() and p.pid:
                        os.kill(p.pid, signal.SIGKILL)
                        p.join(timeout=1.0)
                except Exception:
                    pass
        for s in worker_shms:
            try:
                s.close()
                s.unlink()
            except Exception:
                pass
        for s in slot_shms:
            try:
                s.close()
            except Exception:
                pass
        try:
            weight_shm.close()
        except Exception:
            pass

    def flush_pending_segments() -> None:
        while pending_out_segments and free_slots:
            slot_id = free_slots.popleft()
            (
                blobs,
                metas,
                acts_np,
                logps_np,
                vals_np,
                rews_np,
                adv_np,
                ret_np,
                p_ver,
                ep_inf,
            ) = pending_out_segments.popleft()
            seg_meta = pack_segment_to_slot(
                slot_arr=slot_arrs[slot_id],
                step_blobs=blobs,
                step_metas=metas,
                actions=acts_np,
                logprobs=logps_np,
                values=vals_np,
                rewards=rews_np,
                advantages=adv_np,
                returns=ret_np,
                policy_version=p_ver,
                ep_infos=ep_inf,
            )
            ctrl_conn.send(("segment", {"slot_id": slot_id, "seg_meta": seg_meta, "restarts": total_restarts}))

    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG: auto-SIGTERM if parent Learner dies
    except Exception:
        pass

    def _on_collector_sig(_signum, _frame):
        shutdown_all()
        os._exit(0)

    signal.signal(signal.SIGTERM, _on_collector_sig)
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    try:
        # Boot all workers in parallel
        for i in range(num_envs):
            p, c = start_one_worker(i)
            procs[i] = p
            conns[i] = c

        deadline = time.monotonic() + boot_timeout_s
        boot_pending = set(range(num_envs))
        while boot_pending:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Collector {collector_id} timed out booting workers: {sorted(boot_pending)}")
            cmap = {conns[i]: i for i in boot_pending if conns[i] is not None}
            for c in mp_wait(list(cmap.keys()), timeout=min(rem, 1.0)):
                i = cmap[c]
                boot_pending.remove(i)
                try:
                    msg = c.recv()
                    if not msg.get("ok", False):
                        raise RuntimeError(msg.get("error"))
                    extract_msg_state(i, msg, done_flag=False)
                    ready_for_inference.append(i)
                    ready_set.add(i)
                except Exception as exc:
                    kill_and_respawn(i, reason=f"boot error: {exc}")

        ctrl_conn.send(("ready", {"num_envs": num_envs, "device": str(device)}))

        paused = False
        last_infer_t = time.monotonic()

        with torch.inference_mode():
            while True:
                # 1. Process all pending control commands from Learner Rank
                while ctrl_conn.poll(0.0):
                    cmd, payload = ctrl_conn.recv()
                    if cmd == "release_slot":
                        free_slots.append(int(payload))
                    elif cmd == "update_weights":
                        load_weights_from_shm()
                        policy_version = int(payload)
                    elif cmd == "refresh_league_slot":
                        target_slot = int(payload)
                        for w_i, b_slot in league_bindings.items():
                            if b_slot == target_slot:
                                pending_league_refresh[w_i] = True
                    elif cmd == "set_paused":
                        paused = bool(payload)
                        ctrl_conn.send(("paused_ack", paused))
                    elif cmd == "shutdown":
                        shutdown_all()
                        ctrl_conn.send(("shutdown_ack", None))
                        ctrl_conn.close()
                        os._exit(0)

                flush_pending_segments()

                if paused:
                    time.sleep(0.01)
                    continue

                # Backpressure: if Learner hasn't consumed segments and buffer has >=16 queued above ring, yield briefly
                if len(pending_out_segments) >= 16 and not free_slots:
                    time.sleep(0.002)
                    continue

                # 2. Poll any in-flight C++ workers that have completed their step
                if in_flight_since:
                    cmap = {conns[i]: i for i in list(in_flight_since.keys()) if conns[i] is not None}
                    wait_to = 0.0 if (len(ready_for_inference) >= min_batch or need_bootstrap_workers) else 0.0015
                    ready_pipes = mp_wait(list(cmap.keys()), timeout=wait_to)

                    for c in ready_pipes:
                        i = cmap[c]
                        in_flight_since.pop(i, None)
                        act_chosen, logp_chosen, val_chosen = pending_step_act.pop(i)
                        prev_blob = cur_blob[i]
                        prev_meta = cur_meta[i]

                        try:
                            msg = c.recv()
                            if not msg.get("ok", False):
                                raise RuntimeError(msg.get("error"))
                        except Exception as exc:
                            kill_and_respawn(i, reason=f"step recv failed: {exc}")
                            continue

                        done = bool(msg["done"])
                        rew = float(msg["rew"])
                        if msg["ep_info"] is not None:
                            w_ep_infos[i].append(msg["ep_info"])

                        # Record completed transition `t`
                        w_blobs[i].append(prev_blob)
                        w_metas[i].append(prev_meta)
                        w_actions[i].append(act_chosen)
                        w_logprobs[i].append(logp_chosen)
                        w_values[i].append(val_chosen)
                        w_rewards[i].append(rew)
                        w_dones[i].append(1.0 if prev_meta[3] else 0.0)

                        # Update `cur_hdata[i]` to new observation `s_{t+1}`
                        extract_msg_state(i, msg, done_flag=done)

                        # If league refresh was requested and episode just finished (and not mid-bootstrap), respawn cleanly
                        if done and pending_league_refresh[i] and len(w_blobs[i]) < num_vsteps:
                            pending_league_refresh[i] = False
                            kill_and_respawn(i, reason="scheduled self-play league refresh", count_as_crash=False)
                            continue

                        if len(w_blobs[i]) >= num_vsteps:
                            need_bootstrap_workers.add(i)
                        else:
                            ready_for_inference.append(i)
                            ready_set.add(i)

                    # Watchdog check for hung/crashed workers
                    now_m = time.monotonic()
                    for i, t_sent in list(in_flight_since.items()):
                        p = procs[i]
                        if p is None or not p.is_alive():
                            kill_and_respawn(i, reason=f"worker died mid-step (exit={p.exitcode if p else None})")
                        elif (now_m - t_sent) > step_timeout_s:
                            kill_and_respawn(i, reason=f"step timeout >{step_timeout_s}s")

                # 3. Finalize any workers that hit `T = num_vsteps` + simultaneously step ready workers!
                now_m = time.monotonic()
                should_infer = (
                    len(need_bootstrap_workers) > 0
                    or len(ready_for_inference) >= min_batch
                    or (len(ready_for_inference) > 0 and (now_m - last_infer_t) >= max_wait_s)
                    or (len(ready_for_inference) > 0 and len(in_flight_since) == 0)
                )

                if should_infer:
                    last_infer_t = now_m
                    boot_list = sorted(need_bootstrap_workers)
                    need_bootstrap_workers.clear()

                    step_list: list[int] = []
                    while ready_for_inference:
                        wi = ready_for_inference.popleft()
                        ready_set.discard(wi)
                        step_list.append(wi)

                    # Note: every `boot_list` worker ALSO needs its next action right after bootstrap!
                    combined_workers = boot_list + step_list
                    hlist = [cur_hdata[wi] for wi in combined_workers]
                    batch = Batch.from_data_list(hlist).to(device, non_blocking=True)
                    add_action_active_local_ids(batch)

                    with autocast_ctx():
                        if shared_backbone:
                            b_val, b_act, b_logp, _ = policy_net(batch, deterministic=False)
                            b_val = b_val.view(-1)
                        else:
                            b_act, b_logp, _ = policy_net.forward_policy(batch, deterministic=False)
                            b_val = value_net.forward_value(batch).view(-1)

                    acts_cpu = b_act.detach().cpu().tolist()
                    logps_cpu = b_logp.detach().float().cpu().tolist()
                    vals_cpu = b_val.detach().float().cpu().tolist()

                    # 3a. Emit completed 64-step trajectory segments for `boot_list`
                    for pos_b, wi in enumerate(boot_list):
                        next_val = float(vals_cpu[pos_b])
                        next_done = 1.0 if cur_meta[wi][3] else 0.0
                        rews_np = np.asarray(w_rewards[wi], dtype=np.float32)
                        vals_np = np.asarray(w_values[wi], dtype=np.float32)
                        dones_np = np.asarray(w_dones[wi], dtype=np.float32)
                        adv_np, ret_np = compute_single_worker_gae(
                            rewards=rews_np,
                            values=vals_np,
                            dones=dones_np,
                            next_done=next_done,
                            next_value=next_val,
                            gamma=gamma,
                            gae_lambda=gae_lambda,
                        )
                        pending_out_segments.append((
                            list(w_blobs[wi]),
                            list(w_metas[wi]),
                            np.asarray(w_actions[wi], dtype=np.int64),
                            np.asarray(w_logprobs[wi], dtype=np.float32),
                            vals_np,
                            rews_np,
                            adv_np,
                            ret_np,
                            policy_version,
                            list(w_ep_infos[wi]),
                        ))
                        w_blobs[wi].clear()
                        w_metas[wi].clear()
                        w_actions[wi].clear()
                        w_logprobs[wi].clear()
                        w_values[wi].clear()
                        w_rewards[wi].clear()
                        w_dones[wi].clear()
                        w_ep_infos[wi].clear()

                    flush_pending_segments()

                    # 3b. Dispatch next `step` action immediately to ALL `combined_workers`!
                    t_dispatch = time.monotonic()
                    for pos_all, wi in enumerate(combined_workers):
                        if pending_league_refresh[wi] and cur_meta[wi][3]:
                            pending_league_refresh[wi] = False
                            kill_and_respawn(wi, reason="scheduled self-play league refresh", count_as_crash=False)
                            continue
                        c = conns[wi]
                        p = procs[wi]
                        if c is None or p is None or not p.is_alive():
                            kill_and_respawn(wi, reason="dead before dispatch")
                            continue
                        act_i = int(acts_cpu[pos_all])
                        logp_i = float(logps_cpu[pos_all])
                        val_i = float(vals_cpu[pos_all])
                        try:
                            c.send(("step", act_i))
                            pending_step_act[wi] = (act_i, logp_i, val_i)
                            in_flight_since[wi] = t_dispatch
                        except Exception as exc:
                            kill_and_respawn(wi, reason=f"dispatch send failed: {exc}")

    except BaseException as exc:
        tb = traceback.format_exc()
        try:
            ctrl_conn.send(("fatal", f"{type(exc).__name__}: {exc}\n{tb}"))
        except Exception:
            pass
        shutdown_all()
        os._exit(1)


class AsyncCollectorClient:
    """Learner-side handle to a dedicated child `actor_collector_main` server process."""

    def __init__(
        self,
        raw_model,
        cfg: dict[str, Any],
        collector_id: int,
        base_seed: int,
        cpu_cores: list[int] | None,
        vcmi_gym_root: str = os.environ.get("VCMI_GYM_ROOT") or os.path.join((os.environ.get("HOMM_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "vcmi-gym"),
        log_fn=print,
    ):
        from torch._utils import _flatten_dense_tensors
        from vcmi_gym.envs.v15.vcmi_env import VcmiEnv

        self.cfg = cfg
        self.collector_id = int(collector_id)
        self.log_fn = log_fn
        self._closed = False

        ignored_edges = cfg["train"]["env_specs_per_rank"][0].get("ignored_edges", [])
        nt = VcmiEnv.node_types()
        et = VcmiEnv.filtered_edge_types(ignored_edges)
        self.node_types = nt
        self.edge_types = et
        self.node_names = tuple(nt.keys())
        self.node_dims = tuple(int(nt[k]["size"]) for k in self.node_names)
        self.edge_keys = tuple(et.keys())
        self.edge_dims = tuple(int(et[k]["size"]) for k in self.edge_keys)

        flat_w = _flatten_dense_tensors([p.detach().float().cpu() for p in raw_model.parameters()])
        self.weight_numel = int(flat_w.numel())
        self.weight_shm = SharedMemory(create=True, size=max(4096, self.weight_numel * 4))
        self.weight_np = np.ndarray((self.weight_numel,), dtype=np.float32, buffer=self.weight_shm.buf)
        self.weight_np[:] = flat_w.numpy()

        self.slot_shms = [SharedMemory(create=True, size=SEGMENT_SLOT_BYTES) for _ in range(SEGMENT_RING_SLOTS)]
        self.slot_arrs = [np.ndarray((SEGMENT_SLOT_BYTES,), dtype=np.uint8, buffer=s.buf) for s in self.slot_shms]

        ctx = mp.get_context("spawn")
        p_conn, c_conn = ctx.Pipe(duplex=True)
        self.conn = p_conn
        self.proc = ctx.Process(
            target=actor_collector_main,
            args=(
                c_conn,
                self.weight_shm.name,
                self.weight_numel,
                [s.name for s in self.slot_shms],
                SEGMENT_SLOT_BYTES,
                cfg,
                collector_id,
                base_seed,
                cpu_cores,
                vcmi_gym_root,
            ),
            name=f"actor_collector_{collector_id}",
            daemon=False,
        )
        self.proc.start()
        c_conn.close()

        self._ready_queue: deque[tuple[list, list[dict[str, Any]], int]] = deque()
        self.total_restarts = 0
        self.policy_version = 0

        if not self.conn.poll(timeout=120.0):
            self.close()
            raise TimeoutError(f"Timed out waiting for ActorCollector {collector_id} to boot")
        kind, info = self.conn.recv()
        if kind != "ready":
            self.close()
            raise RuntimeError(f"ActorCollector {collector_id} failed on boot: {info}")
        self.log_fn(f"[ActorCollector {collector_id}] Ready: {info}")

    def push_weights(self, raw_model) -> int:
        from torch._utils import _flatten_dense_tensors

        self.policy_version += 1
        flat_w = _flatten_dense_tensors([p.detach().float().cpu() for p in raw_model.parameters()])
        self.weight_np[:] = flat_w.numpy()
        self.conn.send(("update_weights", self.policy_version))
        return self.policy_version

    def refresh_league_slot(self, slot_idx: int) -> None:
        self.conn.send(("refresh_league_slot", int(slot_idx)))

    def set_paused(self, paused: bool) -> None:
        self.conn.send(("set_paused", bool(paused)))
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if self.conn.poll(timeout=0.5):
                kind, payload = self.conn.recv()
                if kind == "paused_ack":
                    return
                self._handle_msg(kind, payload)

    def _handle_msg(self, kind: str, payload: Any) -> None:
        if kind == "segment":
            slot_id = int(payload["slot_id"])
            seg_meta = payload["seg_meta"]
            self.total_restarts = int(payload.get("restarts", self.total_restarts))
            try:
                graphs, ep_infos, p_ver = unpack_segment_from_slot(
                    slot_arr=self.slot_arrs[slot_id],
                    seg_meta=seg_meta,
                    node_names=self.node_names,
                    node_dims=self.node_dims,
                    edge_keys=self.edge_keys,
                    edge_dims=self.edge_dims,
                )
            finally:
                self.conn.send(("release_slot", slot_id))
            self._ready_queue.append((graphs, ep_infos, p_ver))
        elif kind == "fatal":
            raise RuntimeError(f"ActorCollector {self.collector_id} fatal error:\n{payload}")

    def drain_available(self) -> int:
        added = 0
        while self.conn.poll(0.0):
            kind, payload = self.conn.recv()
            self._handle_msg(kind, payload)
            if kind == "segment":
                added += 1
        return added

    def ready_segment_count(self) -> int:
        return len(self._ready_queue)

    def collect_segments(self, num_segments: int, timeout_s: float = 180.0):
        """Block until `num_segments` 64-step trajectories are ready, returning `(graphs, ep_infos, max_lag)`."""
        deadline = time.monotonic() + timeout_s
        while len(self._ready_queue) < num_segments:
            self.drain_available()
            if len(self._ready_queue) >= num_segments:
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(
                    f"ActorCollector {self.collector_id} timed out collecting {num_segments} segments "
                    f"(have {len(self._ready_queue)})"
                )
            if not self.proc.is_alive():
                raise RuntimeError(f"ActorCollector {self.collector_id} died (exitcode={self.proc.exitcode})")
            if self.conn.poll(timeout=min(0.25, rem)):
                kind, payload = self.conn.recv()
                self._handle_msg(kind, payload)

        all_graphs = []
        all_eps = []
        lags = []
        for _ in range(num_segments):
            graphs, ep_infos, p_ver = self._ready_queue.popleft()
            all_graphs.extend(graphs)
            all_eps.extend(ep_infos)
            lags.append(max(0, self.policy_version - p_ver))

        mean_lag = float(np.mean(lags)) if lags else 0.0
        return all_graphs, all_eps, mean_lag

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.is_alive():
                self.conn.send(("shutdown", None))
                if self.conn.poll(timeout=3.0):
                    self.conn.recv()
        except Exception:
            pass
        try:
            self.conn.close()
        except Exception:
            pass
        try:
            self.proc.join(timeout=2.0)
            if self.proc.is_alive() and self.proc.pid:
                os.kill(self.proc.pid, signal.SIGKILL)
                self.proc.join(timeout=1.0)
        except Exception:
            pass
        for s in self.slot_shms:
            try:
                s.close()
            except Exception:
                pass
            try:
                s.unlink()
            except Exception:
                pass
        try:
            self.weight_shm.close()
        except Exception:
            pass
        try:
            self.weight_shm.unlink()
        except Exception:
            pass
