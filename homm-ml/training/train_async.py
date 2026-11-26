"""High-Throughput Asynchronous Actor-Learner + Elastic RAM Replay Trainer (`EHGT` v15).

Hardware layout for 3x RTX 3090 (@ 190 W) + Threadripper PRO 3945WX (24T) + 123 GiB RAM:
- `cuda:2`: 2 Asynchronous Actor Collector Servers (`30 + 30 = 60` isolated C++ VCMI workers,
  zero lockstep barrier, dynamic microbatched `BF16` inference, zero-FD SharedMemory segment rings,
  and live Self-Play League opponent rotation).
- `cuda:0` + `cuda:1`: 2-GPU DDP Continuous Learner (`torchrun --nproc_per_node=2`):
  1. Dual-Clip PPO (`c=3.0`) on fresh 4,096-step rollouts (`policy_version` lag <= 1).
  2. Clipped Value PPO on fresh rollouts.
  3. Elastic Off-Policy Value Replay from a 49,152-state RAM Ring Buffer whenever Learner GPUs
     finish ahead of CPU arenas (keeps GPUs productively learning with zero idle wait).
  4. Periodic PPG KL-Protected Policy Distillation (`model_value -> model_policy`).
  5. Power-failure-safe atomic checkpoints + live ONNX export & Self-Play League promotion.
"""

from __future__ import annotations

import argparse
import atexit
from collections import deque
import contextlib
import copy
import json
import math
import os
import random
import signal
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

HOMM_ROOT = os.environ.get("HOMM_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VCMI_GYM_ROOT = os.environ.get("VCMI_GYM_ROOT") or os.path.join(HOMM_ROOT, "vcmi-gym")
for _p in (HOMM_ROOT, VCMI_GYM_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch_geometric.data import Batch, HeteroData  # noqa: E402
from torch_geometric.utils import softmax as gnn_softmax  # noqa: E402
from torch_scatter import scatter_sum  # noqa: E402

from training.async_collector import AsyncCollectorClient  # noqa: E402
from training.config import make_base_env_kwargs, make_profile_config  # noqa: E402
from training.ehgt_model import DNAEHGTModel, PPOEHGTModel  # noqa: E402
from training.export_onnx import export_policy_to_onnx_bytes, save_and_install_onnx  # noqa: E402
from training.persistence import (  # noqa: E402
    atomic_write_json,
    load_latest_valid_checkpoint,
    save_checkpoint_bundle,
)
from training.replay_buffer import GraphReplayBuffer  # noqa: E402
from training.train_ddp import (  # noqa: E402
    DNAModel,
    PPOModel,
    all_reduce_mean_scalar,
    build_edge_budgeted_microbatches,
    get_system_mem_stats,
    partition_into_logical_minibatches,
    run_distributed_evaluation,
    sync_gradients_coalesced,
)
from training.worker_venv import FaultTolerantVcmiVecEnv  # noqa: E402


class PolicyForwardWrapper(nn.Module):
    """Unified forward wrapper for both `EHGTModel` and `GNNModel`."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.is_ehgt = hasattr(net, "encode_backbone")

    def forward(self, mb: Batch, b_action: torch.Tensor | None = None, mode: str = "ppo"):
        if self.is_ehgt:
            z_out = self.net.encode_backbone(mb)
            val = self.net._forward_value(z_out)
            if mode == "distill":
                logits, b_idx, local_ids, bsize = self.net._get_active_logits(z_out, mb)
                return val, logits, b_idx, local_ids, bsize
            act, logprob, entropy = self.net._forward_policy(z_out, mb, b_action=b_action, deterministic=False)
            return val, act, logprob, entropy
        else:
            gnn_out = self.net.gnn(mb)
            val = self.net._forward_value(gnn_out)
            if mode == "distill":
                logits, b_idx, local_ids, bsize = self.net._get_active_logits(gnn_out, mb)
                return val, logits, b_idx, local_ids, bsize
            act, logprob, entropy = self.net._forward_policy(gnn_out, mb, b_action=b_action, deterministic=False)
            return val, act, logprob, entropy


def build_adamw(module: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params = []
    nodecay_params = []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name and "norm" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, eps=1e-5)


def normalize_advantages_globally(
    graphs: list[HeteroData],
    device: torch.device,
    is_ddp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    vals = np.array([float(g.value.item()) for g in graphs], dtype=np.float32)
    rets = np.array([float(g.ep_return.item()) for g in graphs], dtype=np.float32)
    advs = np.array([float(g.advantage.item()) for g in graphs], dtype=np.float64)

    if is_ddp:
        stats = torch.tensor(
            [float(advs.sum()), float((advs * advs).sum()), float(advs.size)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        mean = float((stats[0] / stats[2]).item())
        var = max(0.0, float((stats[1] / stats[2]).item()) - mean * mean)
        std = math.sqrt(var + 1e-8)
    else:
        mean = float(advs.mean())
        std = float(advs.std() + 1e-8)

    normed = ((advs - mean) / std).astype(np.float32)
    for i, g in enumerate(graphs):
        g.advantage = torch.tensor(float(normed[i]), dtype=torch.float32)
    return vals, rets


def update_fresh_dna(
    raw_model: Any,
    policy_wrap: PolicyForwardWrapper,
    opt_policy: torch.optim.Optimizer,
    opt_value: torch.optim.Optimizer,
    microbatches: list[Batch],
    train_cfg: dict[str, Any],
    cur_ent_coef: float,
    device: torch.device,
    autocast_ctx,
    is_ddp: bool,
    world_size: int,
    rng: random.Random,
) -> dict[str, float]:
    """Run Dual-Clip PPO Policy update + Clipped Value PPO update on fresh trajectories."""
    num_mb = int(train_cfg["num_minibatches"])
    epochs = int(train_cfg["update_epochs"])
    clip_coef = float(train_cfg["clip_coef"])
    dual_clip_c = float(train_cfg.get("dual_clip_c", 3.0))
    max_grad_norm = float(train_cfg["max_grad_norm"])
    clip_vloss = bool(train_cfg["clip_vloss"])
    target_kl = train_cfg.get("target_kl")

    policy_losses, entropy_losses, value_losses = [], [], []
    approx_kls, clipfracs = [], []

    def move_mb(mb: Batch) -> Batch:
        return mb if mb["Global"].x.device == device else mb.to(device, non_blocking=True)

    # 1. Dual-Clip PPO Policy Phase
    raw_model.model_policy.train()
    for _epoch in range(epochs):
        shuffled = list(microbatches)
        rng.shuffle(shuffled)
        groups = partition_into_logical_minibatches(shuffled, num_mb)
        kl_stop = False

        for grp in groups:
            opt_policy.zero_grad(set_to_none=True)
            tot_graphs = sum(mb.num_graphs for mb in grp)
            grp_kl_sum = 0.0

            for raw_mb in grp:
                mb = move_mb(raw_mb)
                w = mb.num_graphs / float(tot_graphs)
                with autocast_ctx():
                    _v_unused, _act, newlogprob, newentropy = policy_wrap(mb, b_action=mb.action, mode="ppo")

                oldlogprob = mb.logprob.float()
                newlogprob = newlogprob.float()
                logratio = torch.clamp(newlogprob - oldlogprob, -15.0, 15.0)
                ratio = logratio.exp()

                with torch.no_grad():
                    mb_kl = float(((ratio - 1.0) - logratio).mean().item())
                    grp_kl_sum += mb_kl * w
                    clipfracs.append(float(((ratio - 1.0).abs() > clip_coef).float().mean().item()))

                adv = mb.advantage.float()
                pg1 = adv * ratio
                pg2 = adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                clip_obj = torch.min(pg1, pg2)
                if dual_clip_c > 1.0:
                    dual_obj = torch.max(clip_obj, dual_clip_c * adv)
                    surr_obj = torch.where(adv < 0.0, dual_obj, clip_obj)
                else:
                    surr_obj = clip_obj

                p_loss = -surr_obj.mean()
                e_loss = newentropy.float().mean()
                loss = (p_loss - cur_ent_coef * e_loss) * w
                loss.backward()

                policy_losses.append(float(p_loss.detach().item()))
                entropy_losses.append(float(e_loss.detach().item()))

            sync_gradients_coalesced(raw_model.model_policy.parameters(), is_ddp, world_size)
            nn.utils.clip_grad_norm_(raw_model.model_policy.parameters(), max_grad_norm)
            opt_policy.step()
            opt_policy.zero_grad(set_to_none=True)

            global_kl = all_reduce_mean_scalar(grp_kl_sum, device, is_ddp, world_size)
            approx_kls.append(global_kl)
            if target_kl is not None and global_kl > float(target_kl):
                kl_stop = True
                break

        if kl_stop:
            break

    # 2. Fresh Value Phase
    raw_model.model_value.train()
    for _epoch in range(epochs):
        shuffled = list(microbatches)
        rng.shuffle(shuffled)
        groups = partition_into_logical_minibatches(shuffled, num_mb)

        for grp in groups:
            opt_value.zero_grad(set_to_none=True)
            tot_graphs = sum(mb.num_graphs for mb in grp)

            for raw_mb in grp:
                mb = move_mb(raw_mb)
                w = mb.num_graphs / float(tot_graphs)
                with autocast_ctx():
                    newvalue = raw_model.model_value.forward_value(mb).view(-1).float()

                oldvalue = mb.value.float()
                returns = mb.ep_return.float()

                if clip_vloss:
                    v_unclipped = (newvalue - returns) ** 2
                    v_clipped = oldvalue + torch.clamp(newvalue - oldvalue, -clip_coef, clip_coef)
                    v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - returns) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - returns) ** 2).mean()

                (v_loss * w).backward()
                value_losses.append(float(v_loss.detach().item()))

            sync_gradients_coalesced(raw_model.model_value.parameters(), is_ddp, world_size)
            nn.utils.clip_grad_norm_(raw_model.model_value.parameters(), max_grad_norm)
            opt_value.step()
            opt_value.zero_grad(set_to_none=True)

    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
        "entropy": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
        "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
        "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
    }


def run_value_replay_step(
    raw_model: Any,
    opt_value: torch.optim.Optimizer,
    replay_buf: GraphReplayBuffer,
    train_cfg: dict[str, Any],
    device: torch.device,
    autocast_ctx,
    is_ddp: bool,
    world_size: int,
    rng: random.Random,
) -> float:
    """One lockstep off-policy Value Replay optimizer step sampled from RAM Replay Buffer."""
    mbs = replay_buf.sample_microbatches(
        num_graphs=int(train_cfg["replay_batch_graphs_per_rank"]),
        max_microbatch_graphs=int(train_cfg["max_microbatch_graphs"]),
        max_microbatch_edges=int(train_cfg["max_microbatch_edges"]),
        rng=rng,
    )
    if not mbs:
        return 0.0

    raw_model.model_value.train()
    opt_value.zero_grad(set_to_none=True)
    tot_graphs = sum(mb.num_graphs for mb in mbs)
    losses = []

    for raw_mb in mbs:
        mb = raw_mb.to(device, non_blocking=True)
        w = mb.num_graphs / float(tot_graphs)
        with autocast_ctx():
            newvalue = raw_model.model_value.forward_value(mb).view(-1).float()
        returns = mb.ep_return.float()
        # Unclipped MSE on replay states preserves unbiased E[G_t | s_t] across historical checkpoints
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
        (v_loss * w).backward()
        losses.append(float(v_loss.detach().item()))

    sync_gradients_coalesced(raw_model.model_value.parameters(), is_ddp, world_size)
    nn.utils.clip_grad_norm_(raw_model.model_value.parameters(), float(train_cfg["max_grad_norm"]))
    opt_value.step()
    opt_value.zero_grad(set_to_none=True)
    return float(np.mean(losses)) if losses else 0.0


def run_ppg_distillation(
    raw_model: Any,
    policy_wrap: PolicyForwardWrapper,
    old_policy_wrap: PolicyForwardWrapper,
    old_policy_snapshot: nn.Module,
    opt_distill: torch.optim.Optimizer,
    microbatches: list[Batch],
    train_cfg: dict[str, Any],
    device: torch.device,
    autocast_ctx,
    is_ddp: bool,
    world_size: int,
    rng: random.Random,
) -> float:
    """PPG KL-protected Value -> Policy representation distillation."""
    old_policy_snapshot.load_state_dict(raw_model.model_policy.state_dict(), strict=True)
    old_policy_snapshot.eval()
    raw_model.model_value.eval()
    raw_model.model_policy.train()

    num_mb = min(len(microbatches), int(train_cfg["num_minibatches"]))
    distill_epochs = int(train_cfg.get("distill_epochs", 1))
    distill_beta = float(train_cfg["distill_beta"])
    max_grad_norm = float(train_cfg["max_grad_norm"])
    d_losses = []

    for _ep in range(distill_epochs):
        shuffled = list(microbatches)
        rng.shuffle(shuffled)
        groups = partition_into_logical_minibatches(shuffled, max(1, num_mb))

        for grp in groups:
            opt_distill.zero_grad(set_to_none=True)
            tot_graphs = sum(mb.num_graphs for mb in grp)

            for raw_mb in grp:
                mb = raw_mb if raw_mb["Global"].x.device == device else raw_mb.to(device, non_blocking=True)
                w = mb.num_graphs / float(tot_graphs)
                bsize = mb.num_graphs

                with torch.no_grad(), autocast_ctx():
                    _, old_logits, old_b_idx, _, _ = old_policy_wrap(mb, mode="distill")
                    val_target = raw_model.model_value.forward_value(mb).view(-1).float()

                with autocast_ctx():
                    new_val_raw, new_logits, new_b_idx, _, _ = policy_wrap(mb, mode="distill")
                    new_val = new_val_raw.view(-1).float()

                old_lp = torch.log(gnn_softmax(old_logits.float(), old_b_idx).clamp_min(1e-12))
                new_lp = torch.log(gnn_softmax(new_logits.float(), new_b_idx).clamp_min(1e-12))
                per_act_kl = old_lp.exp() * (old_lp - new_lp)
                b_kl = scatter_sum(per_act_kl, old_b_idx, dim=0, dim_size=bsize)
                d_loss = 0.5 * (new_val - val_target).square().mean() + distill_beta * b_kl.mean()

                (d_loss * w).backward()
                d_losses.append(float(d_loss.detach().item()))

            sync_gradients_coalesced(raw_model.model_policy.parameters(), is_ddp, world_size)
            nn.utils.clip_grad_norm_(raw_model.model_policy.parameters(), max_grad_norm)
            opt_distill.step()
            opt_distill.zero_grad(set_to_none=True)

    raw_model.model_value.train()
    return float(np.mean(d_losses)) if d_losses else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Async Actor-Learner + Elastic Replay Trainer for HoMM3 Battle AI")
    parser.add_argument("--run-dir", default=os.path.join(HOMM_ROOT, "checkpoints", "target_ehgt_v15_12h"))
    parser.add_argument("--profile", default="3gpu_target_12h", choices=["3gpu_target_12h", "cpu_ehgt_smoke"])
    parser.add_argument("--algo", default="dna", choices=["dna"])
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--actor-device", default="", help="Override actor inference device (e.g. cuda:2 or cpu)")
    parser.add_argument("--max-rollouts", type=int, default=0)
    parser.add_argument("--max-seconds", type=int, default=0)
    parser.add_argument("--envs-per-rank", type=int, default=0)
    parser.add_argument("--segments-per-rollout", type=int, default=0)
    parser.add_argument("--eval-at-start", action="store_true")
    parser.add_argument("--skip-final-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    use_cuda = torch.cuda.is_available() and not args.cpu
    if is_ddp:
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend=backend, device_id=torch.device(f"cuda:{local_rank}"))
        else:
            dist.init_process_group(backend=backend)

    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    torch.set_num_threads(2)

    all_cpus = sorted(os.sched_getaffinity(0))
    cpus_per_rank = max(1, len(all_cpus) // world_size)
    rank_cpus = all_cpus[rank * cpus_per_rank : (rank + 1) * cpus_per_rank] or all_cpus

    run_dir = os.path.abspath(args.run_dir)
    if rank == 0:
        os.makedirs(run_dir, exist_ok=True)
    if is_ddp:
        dist.barrier()

    metrics_file = os.path.join(run_dir, "metrics.jsonl")
    train_log_file = os.path.join(run_dir, "train.log")

    def log(msg: str | dict) -> None:
        if rank != 0:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        text = json.dumps(msg) if isinstance(msg, dict) else str(msg)
        line = f"[{ts} UTC] [rank0] {text}"
        print(line, flush=True)
        with open(train_log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def append_metrics(record: dict[str, Any]) -> None:
        if rank != 0:
            return
        with open(metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    resumed_bundle = None
    if args.auto_resume:
        resumed_bundle = load_latest_valid_checkpoint(
            run_dir, map_location="cpu", log_fn=log if rank == 0 else lambda *_: None
        )

    if resumed_bundle is not None:
        cfg = resumed_bundle["config"]
    else:
        cfg = make_profile_config(profile=args.profile, algo=args.algo)

    if args.cpu:
        cfg["train"]["actor_device"] = "cpu"
        cfg["train"]["use_bfloat16"] = False
    if args.actor_device:
        cfg["train"]["actor_device"] = args.actor_device
    if args.envs_per_rank > 0:
        from training.config import build_target_league_env_specs
        l_names = cfg["checkpoint"].get("league_slot_names", ["homm_target_v15_league_0.onnx", "homm_target_v15_league_1.onnx"])
        l_keys = tuple(f"SAVES/ai_models/{n}" for n in l_names)
        specs, binds = build_target_league_env_specs(args.envs_per_rank, l_keys)  # type: ignore[arg-type]
        cfg["train"]["envs_per_rank"] = args.envs_per_rank
        cfg["train"]["env_specs_per_rank"] = specs
        cfg["train"]["league_worker_bindings"] = binds
    if args.segments_per_rollout > 0:
        cfg["train"]["segments_per_rollout_per_rank"] = args.segments_per_rollout
    if args.max_seconds > 0:
        cfg["train"]["max_seconds"] = args.max_seconds

    train_cfg = cfg["train"]
    ckpt_cfg = cfg["checkpoint"]
    eval_cfg = cfg["eval"]
    arch = str(cfg["model"].get("arch", "ehgt")).lower()

    if use_cuda and train_cfg.get("use_tf32", True):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    use_bf16 = bool(use_cuda and train_cfg.get("use_bfloat16", True) and torch.cuda.is_bf16_supported())
    autocast_ctx = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True))
        if use_bf16
        else contextlib.nullcontext
    )

    rank_seed = args.seed + rank * 100_003
    random.seed(rank_seed)
    np.random.seed(rank_seed % (2**31 - 1))
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
    py_rng = random.Random(rank_seed)

    from vcmi_gym.envs.v15.vcmi_env import VcmiEnv
    ignored_edges = train_cfg["env_specs_per_rank"][0].get("ignored_edges", [])
    node_types = VcmiEnv.node_types()
    edge_types = VcmiEnv.filtered_edge_types(ignored_edges)

    lr = float(train_cfg["learning_rate"])
    wd = float(train_cfg.get("weight_decay", 1e-4))
    if arch == "ehgt":
        raw_model: Any = DNAEHGTModel(node_types, edge_types, cfg["model"], device)
    else:
        raw_model = DNAModel(node_types, edge_types, cfg["model"], device)

    old_policy_snapshot = copy.deepcopy(raw_model.model_policy).to(device).eval()
    for p in old_policy_snapshot.parameters():
        p.requires_grad = False

    opt_policy = build_adamw(raw_model.model_policy, lr=lr, weight_decay=wd)
    opt_value = build_adamw(raw_model.model_value, lr=lr, weight_decay=wd)
    opt_distill = build_adamw(raw_model.model_policy, lr=lr, weight_decay=wd)
    optimizers = {"policy": opt_policy, "value": opt_value, "distill": opt_distill}

    policy_net = raw_model.model_policy
    policy_wrap = PolicyForwardWrapper(raw_model.model_policy)
    old_policy_wrap = PolicyForwardWrapper(old_policy_snapshot)

    num_params = sum(p.numel() for p in raw_model.parameters())
    log(
        f"Starting Async HoMM3 Trainer | arch={arch.upper()} | learner_gpus={world_size} (device={device}) "
        f"| actor_device={train_cfg.get('actor_device')} | bf16={use_bf16} | params={num_params:,}"
    )

    train_state: dict[str, Any] = {
        "resumes": 0,
        "global_rollout": 0,
        "global_timestep": 0,
        "global_episode": 0,
        "global_second": 0.0,
        "rolling_slot_counter": 0,
        "best_eval_winrate": -1.0,
        "best_eval_net_value": -1e9,
        "recent_winrates": [],
        "recent_net_values": [],
        "recent_rewards": [],
        "total_replay_steps": 0,
    }

    if resumed_bundle is not None:
        raw_model.load_state_dict(resumed_bundle["model_state_dict"], strict=True)
        for name, opt in optimizers.items():
            if name in resumed_bundle.get("optimizers", {}):
                opt.load_state_dict(resumed_bundle["optimizers"][name])
        train_state.update(resumed_bundle.get("train_state", {}))
        train_state["resumes"] = int(train_state.get("resumes", 0)) + 1
        log(
            f"Resumed session #{train_state['resumes']} from global_rollout={train_state['global_rollout']}, "
            f"global_timestep={train_state['global_timestep']:,}, global_second={train_state['global_second']:.1f}s"
        )

    if is_ddp:
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)

    # Rank 0 grabs one sample battle graph once & initializes League ONNX slots before collectors boot!
    sample_hdata_rank0: HeteroData | None = None
    league_slot_names = ckpt_cfg.get("league_slot_names", ["homm_target_v15_league_0.onnx", "homm_target_v15_league_1.onnx"])
    onnx_latest_name = ckpt_cfg.get("onnx_latest_name", "homm_target_v15_latest.onnx")
    onnx_best_name = ckpt_cfg.get("onnx_best_name", "homm_target_v15_best.onnx")

    if rank == 0:
        sample_spec = dict(
            make_base_env_kwargs(mapname="gym/A1.vmap", role="attacker", swap_sides=1, ignored_edges=ignored_edges),
            opponent="BattleAI",
        )
        sample_venv = FaultTolerantVcmiVecEnv([sample_spec], base_seed=777, log_fn=log)
        try:
            sample_hdata_rank0 = sample_venv.current_hdata_list[0].clone().cpu()
        finally:
            sample_venv.close()

        init_onnx_bytes = export_policy_to_onnx_bytes(policy_net, cfg, sample_hdata_rank0)
        raw_model.to(device)
        for s_idx, s_name in enumerate(league_slot_names):
            saves_path = os.path.join(VCMI_GYM_ROOT, "vcmi", "data", "Saves", "ai_models", s_name)
            if resumed_bundle is None or not os.path.isfile(saves_path):
                save_and_install_onnx(
                    init_onnx_bytes,
                    output_path=os.path.join(run_dir, s_name),
                    install_to_vcmi_mods=True,
                    vcmi_model_name=s_name,
                )
                log(f"[League Init] Initialized self-play slot #{s_idx}: SAVES/ai_models/{s_name}")

        if resumed_bundle is None:
            atomic_write_json(os.path.join(run_dir, "config.json"), cfg)

    if is_ddp:
        dist.barrier()

    # Boot asynchronous Actor Collector Server for this Learner rank
    t_boot0 = time.perf_counter()
    collector = AsyncCollectorClient(
        raw_model=raw_model,
        cfg=cfg,
        collector_id=rank,
        base_seed=(args.seed + rank * 60_000 + int(train_state["resumes"]) * 9973) % (2**30),
        cpu_cores=rank_cpus,
        log_fn=log if rank == 0 else lambda *_: None,
    )
    atexit.register(collector.close)
    log(
        f"Booted {train_cfg['envs_per_rank']} async C++ VCMI arenas/rank "
        f"({int(train_cfg['envs_per_rank']) * world_size} total) in {time.perf_counter() - t_boot0:.2f}s"
    )

    replay_buf = GraphReplayBuffer(capacity=int(train_cfg["replay_capacity_per_rank"]))

    stop_requested = False

    def _handle_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        log(f"Received signal {signum} -- will save atomic checkpoint at rollout boundary and exit cleanly.")

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGHUP, _handle_sig)

    recent_wr = deque(train_state.get("recent_winrates", []), maxlen=300)
    recent_nv = deque(train_state.get("recent_net_values", []), maxlen=300)
    recent_rw = deque(train_state.get("recent_rewards", []), maxlen=300)

    def do_save_checkpoint(
        tag: str,
        is_best: bool = False,
        update_league_slot: int | None = None,
        export_onnx: bool = True,
    ) -> None:
        if rank != 0:
            return
        train_state["recent_winrates"] = list(recent_wr)
        train_state["recent_net_values"] = list(recent_nv)
        train_state["recent_rewards"] = list(recent_rw)

        meta = save_checkpoint_bundle(
            run_dir=run_dir,
            tag=tag,
            raw_model=raw_model,
            optimizers=optimizers,
            schedulers={},
            train_state=train_state,
            config=cfg,
            is_best=is_best,
            max_milestones=int(ckpt_cfg.get("max_milestones", 20)),
        )
        log(f"[Checkpoint Saved] tag={tag} is_best={is_best} step={train_state['global_timestep']:,} -> {meta['bundle_path']}")

        if export_onnx and ckpt_cfg.get("auto_export_onnx", True) and sample_hdata_rank0 is not None:
            try:
                onnx_bytes = export_policy_to_onnx_bytes(policy_net, cfg, sample_hdata_rank0)
                raw_model.to(device)
                save_and_install_onnx(
                    onnx_bytes,
                    output_path=os.path.join(run_dir, "latest_model.onnx"),
                    install_to_vcmi_mods=True,
                    vcmi_model_name=onnx_latest_name,
                )
                if is_best:
                    save_and_install_onnx(
                        onnx_bytes,
                        output_path=os.path.join(run_dir, "best_model.onnx"),
                        install_to_vcmi_mods=True,
                        vcmi_model_name=onnx_best_name,
                        update_mmai_settings=True,
                    )
                    log(f"[ONNX Exported] Updated best_model.onnx & Mods/mmai/models/{onnx_best_name}")
                if update_league_slot is not None and 0 <= update_league_slot < len(league_slot_names):
                    l_name = league_slot_names[update_league_slot]
                    save_and_install_onnx(
                        onnx_bytes,
                        output_path=os.path.join(run_dir, l_name),
                        install_to_vcmi_mods=True,
                        vcmi_model_name=l_name,
                    )
                    log(f"[League Updated] Promoted current policy -> SAVES/ai_models/{l_name}")
            except Exception as exc:
                raw_model.to(device)
                log(f"[ONNX Export Warning] Non-fatal error during live ONNX export: {exc}")

    session_start = time.monotonic()
    base_global_second = float(train_state["global_second"])
    last_rolling_ckpt_t = time.monotonic()
    last_milestone_ckpt_t = time.monotonic()
    last_eval_t = time.monotonic()
    session_rollouts = 0
    max_seconds = float(train_cfg["max_seconds"])
    segs_per_rollout = int(train_cfg["segments_per_rollout_per_rank"])
    num_vsteps = int(train_cfg["num_vsteps"])

    try:
        if args.eval_at_start:
            collector.set_paused(True)
            t_ev0 = time.perf_counter()
            ev = run_distributed_evaluation(
                policy_net=policy_net,
                eval_cfg=eval_cfg,
                device=device,
                autocast_ctx=autocast_ctx,
                rank=rank,
                world_size=world_size,
                is_ddp=is_ddp,
                cpu_cores=rank_cpus,
                seed_offset=args.seed,
                log_fn=log,
            )
            collector.set_paused(False)
            log({"event": "initial_eval", "eval_sec": round(time.perf_counter() - t_ev0, 2), **ev})
            append_metrics({"event": "eval", "global_rollout": train_state["global_rollout"], "global_timestep": train_state["global_timestep"], **ev})

        while True:
            progress = min(1.0, float(train_state["global_second"]) / max(1.0, max_seconds))
            cosine_mult = 0.5 * (1.0 + math.cos(math.pi * progress))
            cur_lr = float(train_cfg["min_learning_rate"]) + (
                float(train_cfg["learning_rate"]) - float(train_cfg["min_learning_rate"])
            ) * cosine_mult
            cur_ent = float(train_cfg.get("min_ent_coef", 0.006)) + (
                float(train_cfg["ent_coef"]) - float(train_cfg.get("min_ent_coef", 0.006))
            ) * cosine_mult

            for opt in optimizers.values():
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

            t_r0 = time.perf_counter()

            # 1. Pull `segs_per_rollout` asynchronous 64-step trajectories from our child ActorCollector
            t_wait0 = time.perf_counter()
            rollout_graphs, ep_infos, mean_lag = collector.collect_segments(segs_per_rollout)
            t_wait = time.perf_counter() - t_wait0

            for e in ep_infos:
                recent_wr.append(float(e["is_success"]))
                recent_nv.append(float(e["net_value"]))
                recent_rw.append(float(e["r"]))

            ep_vec = torch.tensor(
                [
                    float(len(ep_infos)),
                    float(sum(e["is_success"] for e in ep_infos)),
                    float(sum(e["net_value"] for e in ep_infos)),
                    float(sum(e["r"] for e in ep_infos)),
                    float(sum(e["round"] for e in ep_infos)),
                    float(sum(getattr(g, "total_edges", 0) for g in rollout_graphs)),
                    float(collector.total_restarts),
                    float(mean_lag),
                ],
                dtype=torch.float64,
                device=device,
            )
            if is_ddp:
                dist.all_reduce(ep_vec, op=dist.ReduceOp.SUM)

            g_eps = int(ep_vec[0].item())
            g_wins = float(ep_vec[1].item())
            g_nv = float(ep_vec[2].item())
            g_rw = float(ep_vec[3].item())
            g_rnd = float(ep_vec[4].item())
            mean_edges = float(ep_vec[5].item()) / max(1, len(rollout_graphs) * world_size)
            total_worker_restarts = int(ep_vec[6].item())
            global_mean_lag = float(ep_vec[7].item()) / world_size

            # 2. Global advantage normalization across DDP ranks
            y_pred, y_true = normalize_advantages_globally(rollout_graphs, device=device, is_ddp=is_ddp)

            # 3. Stage fresh microbatches in RTX 3090 VRAM
            stage_dev = None
            if use_cuda and train_cfg.get("vram_stage_rollout", True):
                free_b, _ = torch.cuda.mem_get_info(device)
                reusable_b = free_b + max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
                if (reusable_b / (1024.0**3)) >= float(train_cfg.get("vram_min_free_gb_for_staging", 5.0)):
                    stage_dev = device

            t_up0 = time.perf_counter()
            microbatches = build_edge_budgeted_microbatches(
                rollout_graphs=rollout_graphs,
                max_graphs=int(train_cfg["max_microbatch_graphs"]),
                max_edges=int(train_cfg["max_microbatch_edges"]),
                rng=py_rng,
                stage_device=stage_dev,
            )

            up_stats = update_fresh_dna(
                raw_model=raw_model,
                policy_wrap=policy_wrap,
                opt_policy=optimizers["policy"],
                opt_value=optimizers["value"],
                microbatches=microbatches,
                train_cfg=train_cfg,
                cur_ent_coef=cur_ent,
                device=device,
                autocast_ctx=autocast_ctx,
                is_ddp=is_ddp,
                world_size=world_size,
                rng=py_rng,
            )

            # Immediately push updated policy + value weights to ActorCollector (~12 ms in SharedMemory)!
            # Doing this BEFORE replay/distill minimizes policy lag for in-flight workers!
            collector.push_weights(raw_model)
            weights_dirty = False

            # Transfer ownership of fresh CPU graphs directly into RAM Ring Buffer (O(1), zero `.clone()`!)
            replay_buf.add_batch(rollout_graphs, take_ownership=True)
            del rollout_graphs

            # 4. Periodic PPG KL-protected Value -> Policy Distillation
            distill_loss = 0.0
            distill_every = int(train_cfg.get("distill_every_rollouts", 4))
            next_rollout_idx = int(train_state["global_rollout"]) + 1
            if distill_every > 0 and (next_rollout_idx % distill_every == 0):
                distill_loss = run_ppg_distillation(
                    raw_model=raw_model,
                    policy_wrap=policy_wrap,
                    old_policy_wrap=old_policy_wrap,
                    old_policy_snapshot=old_policy_snapshot,
                    opt_distill=optimizers["distill"],
                    microbatches=microbatches,
                    train_cfg=train_cfg,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    is_ddp=is_ddp,
                    world_size=world_size,
                    rng=py_rng,
                )
                weights_dirty = True

            num_mbs_built = len(microbatches)
            del microbatches

            # 5. Elastic Off-Policy Value Replay from RAM while next fresh CPU trajectories finish!
            elastic_iters = 0
            replay_vlosses = []
            max_elastic = int(train_cfg.get("max_elastic_replay_iters", 4))
            warmup_graphs = int(train_cfg.get("replay_warmup_graphs", 2048))

            while elastic_iters < max_elastic and len(replay_buf) >= warmup_graphs:
                collector.drain_available()
                local_ready = int(collector.ready_segment_count() >= segs_per_rollout)
                if is_ddp:
                    ready_t = torch.tensor([local_ready], dtype=torch.int32, device=device)
                    dist.all_reduce(ready_t, op=dist.ReduceOp.MIN)
                    both_ready = bool(ready_t[0].item() == 1)
                else:
                    both_ready = bool(local_ready == 1)
                if both_ready:
                    break

                rv = run_value_replay_step(
                    raw_model=raw_model,
                    opt_value=optimizers["value"],
                    replay_buf=replay_buf,
                    train_cfg=train_cfg,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    is_ddp=is_ddp,
                    world_size=world_size,
                    rng=py_rng,
                )
                replay_vlosses.append(rv)
                elastic_iters += 1
                weights_dirty = True

            if weights_dirty:
                collector.push_weights(raw_model)
            if elastic_iters > 0:
                train_state["total_replay_steps"] = int(train_state.get("total_replay_steps", 0)) + (
                    elastic_iters * int(train_cfg["replay_batch_graphs_per_rank"]) * world_size
                )

            t_update = time.perf_counter() - t_up0
            t_rollout_total = time.perf_counter() - t_r0

            steps_this_rollout = segs_per_rollout * num_vsteps * world_size
            session_rollouts += 1
            train_state["global_rollout"] += 1
            train_state["global_timestep"] += steps_this_rollout
            train_state["global_episode"] += g_eps
            train_state["global_second"] = base_global_second + (time.monotonic() - session_start)

            var_y = float(np.var(y_true))
            explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(y_true - y_pred) / var_y)

            mem_stats = get_system_mem_stats(device)
            rollout_rec = {
                "event": "rollout",
                "global_rollout": train_state["global_rollout"],
                "global_timestep": train_state["global_timestep"],
                "global_episode": train_state["global_episode"],
                "global_second": round(train_state["global_second"], 1),
                "steps_per_sec": round(steps_this_rollout / max(1e-6, t_rollout_total), 1),
                "wait_collect_sec": round(t_wait, 2),
                "update_sec": round(t_update, 2),
                "elastic_replay_iters": elastic_iters,
                "replay_buf_size": len(replay_buf) * world_size,
                "policy_lag": round(global_mean_lag, 2),
                "microbatches_rank0": num_mbs_built,
                "vram_staged": stage_dev is not None,
                "mean_edges_per_graph": round(mean_edges, 0),
                "lr": round(cur_lr, 7),
                "ent_coef": round(cur_ent, 5),
                "rollout_episodes": g_eps,
                "rollout_winrate": round(g_wins / max(1, g_eps), 4) if g_eps > 0 else None,
                "rollout_net_value": round(g_nv / max(1, g_eps), 2) if g_eps > 0 else None,
                "rollout_rew_mean": round(g_rw / max(1, g_eps), 3) if g_eps > 0 else None,
                "rollout_rounds_mean": round(g_rnd / max(1, g_eps), 2) if g_eps > 0 else None,
                "smooth_winrate_300": round(float(np.mean(recent_wr)), 4) if recent_wr else None,
                "smooth_net_value_300": round(float(np.mean(recent_nv)), 2) if recent_wr else None,
                "explained_var": round(explained_var, 4),
                "worker_restarts": total_worker_restarts,
                "distill_loss": round(distill_loss, 5),
                "replay_value_loss": round(float(np.mean(replay_vlosses)), 5) if replay_vlosses else 0.0,
                **{k: round(v, 5) for k, v in up_stats.items()},
                **mem_stats,
            }
            log(rollout_rec)
            append_metrics(rollout_rec)

            # Lockstep control flags broadcast from Rank 0
            now_mono = time.monotonic()
            if rank == 0:
                do_eval_flag = int((now_mono - last_eval_t) >= float(eval_cfg["interval_s"]))
                need_milestone_flag = int((now_mono - last_milestone_ckpt_t) >= float(ckpt_cfg["milestone_interval_s"]))
                need_rolling_flag = int(
                    not need_milestone_flag
                    and (
                        session_rollouts % int(ckpt_cfg["rolling_every_rollouts"]) == 0
                        or (now_mono - last_rolling_ckpt_t) >= float(ckpt_cfg["rolling_interval_s"])
                    )
                )
            else:
                do_eval_flag = 0
                need_milestone_flag = 0
                need_rolling_flag = 0

            local_stop = int(
                stop_requested
                or (args.max_rollouts > 0 and session_rollouts >= args.max_rollouts)
                or (float(train_state["global_second"]) >= max_seconds)
            )

            if is_ddp:
                stop_t = torch.tensor([local_stop], dtype=torch.int32, device=device)
                dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
                ctrl_flags = torch.tensor(
                    [do_eval_flag, need_milestone_flag, need_rolling_flag, int(stop_t[0].item())],
                    dtype=torch.int32,
                    device=device,
                )
                dist.broadcast(ctrl_flags, src=0)
                do_eval = bool(ctrl_flags[0].item())
                need_milestone = bool(ctrl_flags[1].item())
                need_rolling = bool(ctrl_flags[2].item())
                should_stop = bool(ctrl_flags[3].item())
            else:
                do_eval = bool(do_eval_flag)
                need_milestone = bool(need_milestone_flag)
                need_rolling = bool(need_rolling_flag)
                should_stop = bool(local_stop)

            if do_eval:
                last_eval_t = time.monotonic()
                collector.set_paused(True)
                t_ev0 = time.perf_counter()
                ev = run_distributed_evaluation(
                    policy_net=policy_net,
                    eval_cfg=eval_cfg,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    rank=rank,
                    world_size=world_size,
                    is_ddp=is_ddp,
                    cpu_cores=rank_cpus,
                    seed_offset=args.seed + train_state["global_rollout"] * 31,
                    log_fn=log,
                )
                collector.set_paused(False)

                ov = ev["overall"]
                is_new_best = (
                    ov["winrate"] > float(train_state["best_eval_winrate"])
                    or (
                        abs(ov["winrate"] - float(train_state["best_eval_winrate"])) < 1e-6
                        and ov["net_value_mean"] > float(train_state["best_eval_net_value"])
                    )
                )
                if is_new_best:
                    train_state["best_eval_winrate"] = ov["winrate"]
                    train_state["best_eval_net_value"] = ov["net_value_mean"]

                ev_rec = {
                    "event": "eval",
                    "global_rollout": train_state["global_rollout"],
                    "global_timestep": train_state["global_timestep"],
                    "global_second": round(train_state["global_second"], 1),
                    "eval_sec": round(time.perf_counter() - t_ev0, 2),
                    "is_new_best": is_new_best,
                    **ev,
                }
                log(ev_rec)
                append_metrics(ev_rec)

                if is_new_best:
                    do_save_checkpoint(
                        tag=f"eval_best_r{train_state['global_rollout']}",
                        is_best=True,
                        update_league_slot=0,
                        export_onnx=True,
                    )
                if is_ddp:
                    dist.barrier()
                if is_new_best:
                    collector.refresh_league_slot(0)

            if need_milestone:
                last_milestone_ckpt_t = time.monotonic()
                last_rolling_ckpt_t = time.monotonic()
                do_save_checkpoint(
                    tag=f"milestone_step_{train_state['global_timestep']:09d}",
                    is_best=False,
                    update_league_slot=1,
                    export_onnx=True,
                )
                if is_ddp:
                    dist.barrier()
                collector.refresh_league_slot(1)
            elif need_rolling:
                last_rolling_ckpt_t = time.monotonic()
                slot = int(train_state["rolling_slot_counter"]) % int(ckpt_cfg.get("num_rolling_slots", 2))
                train_state["rolling_slot_counter"] = int(train_state["rolling_slot_counter"]) + 1
                do_save_checkpoint(tag=f"rolling_{slot}", is_best=False, export_onnx=True)
                if is_ddp:
                    dist.barrier()

            if should_stop:
                log(
                    f"Stopping condition reached cleanly (session_rollouts={session_rollouts}, "
                    f"global_second={train_state['global_second']:.1f}s / {max_seconds:.0f}s, signal_stop={stop_requested})"
                )
                break

        if not args.skip_final_eval and not stop_requested:
            collector.set_paused(True)
            t_ev0 = time.perf_counter()
            ev = run_distributed_evaluation(
                policy_net=policy_net,
                eval_cfg=eval_cfg,
                device=device,
                autocast_ctx=autocast_ctx,
                rank=rank,
                world_size=world_size,
                is_ddp=is_ddp,
                cpu_cores=rank_cpus,
                seed_offset=args.seed + 999_999,
                log_fn=log,
            )
            ov = ev["overall"]
            is_new_best = ov["winrate"] >= float(train_state["best_eval_winrate"])
            if is_new_best:
                train_state["best_eval_winrate"] = ov["winrate"]
                train_state["best_eval_net_value"] = max(float(train_state["best_eval_net_value"]), ov["net_value_mean"])
            ev_rec = {
                "event": "final_eval",
                "global_rollout": train_state["global_rollout"],
                "global_timestep": train_state["global_timestep"],
                "global_second": round(train_state["global_second"], 1),
                "eval_sec": round(time.perf_counter() - t_ev0, 2),
                "is_new_best": is_new_best,
                **ev,
            }
            log(ev_rec)
            append_metrics(ev_rec)
            do_save_checkpoint(tag="final", is_best=is_new_best, export_onnx=True)
        else:
            do_save_checkpoint(tag="final_interrupt" if stop_requested else "final", is_best=False, export_onnx=True)

        if is_ddp:
            dist.barrier()

    finally:
        collector.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()
        log("Async training session shut down cleanly.")


if __name__ == "__main__":
    main()
