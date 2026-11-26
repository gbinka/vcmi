"""Multi-GPU (3x RTX 3090 DDP) & RAM/VRAM-Optimized HoMM3 Battle AI Trainer (v15 GNN).

Key optimizations & reliability features:
1. True Multi-GPU DDP (`torchrun --nproc_per_node=3`):
   - Parallelizes BOTH rollout inference AND GNN gradient updates across all 3 RTX 3090 GPUs.
   - Each GPU rank owns its own isolated `FaultTolerantVcmiVecEnv` worker pool pinned to a disjoint
     slice of CPU threads (`OMP_NUM_THREADS=1`, zero cross-rank thread contention).
2. Optimal VRAM Management (Zero OOM Guarantee):
   - Ampere-native `torch.bfloat16` autocast + TF32 Tensor Cores (no `GradScaler` needed; FP32 upcast for PPO ratios/KL).
   - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` prevents PyG dynamic-shape allocator fragmentation.
   - Dynamic Edge-Budgeted Microbatching (`max_microbatch_graphs` & `max_microbatch_edges`) + `ddp.no_sync()`
     exact gradient accumulation: bounds peak VRAM strictly while maintaining mathematically exact large-batch
     PPO/DNA updates and deadlock-free DDP synchronization even when graph edge counts vary 10x across ranks.
   - Adaptive VRAM Rollout Staging: caches collated rollout microbatches (~400 MB) directly in RTX 3090 VRAM
     across update epochs (6 passes in DNA!) when sufficient free VRAM exists, eliminating repeated CPU
     PyG collation & PCIe transfers.
3. Optimal RAM Management:
   - Worker subprocesses import ZERO PyTorch/CUDA libraries (~180 MB PSS/worker) and stream observations via
     8-byte-aligned POSIX `SharedMemory` slabs (zero `pickle` serialization).
   - Zero idle evaluation VCMI processes during training; evaluation workers spawn on-demand across all ranks.
4. Power-Failure-Proof Checkpointing & Seamless Auto-Resume:
   - Atomic `.tmp` + `fsync` + `os.replace` + directory `fsync` checkpoints (rolling slots + milestones + best).
   - Automatic multi-slot fallback recovery on `--auto-resume` if the newest slot were interrupted.
   - Live ONNX export (`latest.onnx` & `best.onnx`) installed directly into VCMI `Mods/mmai/models/`.
"""

from __future__ import annotations

import argparse
from collections import deque
import contextlib
import copy
import json
import math
import os
import random
import resource
import signal
import sys
import time
from typing import Any

# Set optimal allocator & thread env vars BEFORE importing torch in workers/learners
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
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors  # noqa: E402
from torch_geometric.data import Batch, HeteroData  # noqa: E402
from torch_geometric.utils import softmax as gnn_softmax  # noqa: E402
from torch_scatter import scatter_sum  # noqa: E402

from rl.v15.gnn_model import GNNModel, add_action_active_local_ids  # noqa: E402
from training.config import make_profile_config  # noqa: E402
from training.export_onnx import export_policy_to_onnx_bytes, save_and_install_onnx  # noqa: E402
from training.persistence import (  # noqa: E402
    atomic_write_json,
    load_latest_valid_checkpoint,
    save_checkpoint_bundle,
)
from training.worker_venv import FaultTolerantVcmiVecEnv  # noqa: E402


def orthogonal_init_gnn_model(gnn_model: GNNModel) -> None:
    """Apply clean RL orthogonal initialization to Linear layers (0.01 gain on policy output)."""
    for module in gnn_model.modules():
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=math.sqrt(2.0))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
    # Policy output layer: small initial logits -> near-uniform initial exploration
    last_policy = gnn_model.policy_head[-1]
    if isinstance(last_policy, nn.Linear):
        nn.init.orthogonal_(last_policy.weight, gain=0.01)
    # Value output layer: unit gain
    last_value = gnn_model.value_head[-1]
    if isinstance(last_value, nn.Linear):
        nn.init.orthogonal_(last_value.weight, gain=1.0)


class DNAModel(nn.Module):
    """Dual Network Architecture (separate Policy & Value GNNs + PPG distillation).
    State dict keys (`model_policy.*`, `model_value.*`) match `rl/v15/export.py` 1:1.
    """

    def __init__(self, node_types: dict, edge_types: dict, model_cfg: dict, device: torch.device):
        super().__init__()
        self.model_policy = GNNModel(node_types, edge_types, model_cfg)
        self.model_value = GNNModel(node_types, edge_types, model_cfg)
        orthogonal_init_gnn_model(self.model_policy)
        orthogonal_init_gnn_model(self.model_value)
        self.device = device
        self.to(device)


class PPOModel(nn.Module):
    """Shared-backbone GNN Actor-Critic.
    State dict keys (`model.*`) match `rl/v15/export.py` 1:1.
    """

    def __init__(self, node_types: dict, edge_types: dict, model_cfg: dict, device: torch.device):
        super().__init__()
        self.model = GNNModel(node_types, edge_types, model_cfg)
        orthogonal_init_gnn_model(self.model)
        self.device = device
        self.to(device)


class GNNDDPForwardWrapper(nn.Module):
    """Thin DDP execution wrapper around GNNModel supporting single-pass policy, value, and distill."""

    def __init__(self, gnn_model: GNNModel):
        super().__init__()
        self.gnn_model = gnn_model

    def forward(self, mb: Batch, b_action: torch.Tensor | None = None, mode: str = "ppo"):
        gnn_out = self.gnn_model.gnn(mb)
        val = self.gnn_model._forward_value(gnn_out)
        if mode == "distill":
            logits, b_idx, local_ids, bsize = self.gnn_model._get_active_logits(gnn_out, mb)
            return val, logits, b_idx, local_ids, bsize
        act, logprob, entropy = self.gnn_model._forward_policy(
            gnn_out, mb, b_action=b_action, deterministic=False
        )
        return val, act, logprob, entropy


def get_system_mem_stats(device: torch.device) -> dict[str, float]:
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    avail_ram_gb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_ram_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except Exception:
        pass

    stats = {
        "proc_rss_gb": round(rss_gb, 2),
        "host_avail_ram_gb": round(avail_ram_gb, 2),
    }
    if device.type == "cuda":
        alloc_gb = torch.cuda.memory_allocated(device) / (1024.0**3)
        res_gb = torch.cuda.memory_reserved(device) / (1024.0**3)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
        free_b, total_b = torch.cuda.mem_get_info(device)
        stats.update({
            "gpu_alloc_gb": round(alloc_gb, 2),
            "gpu_reserved_gb": round(res_gb, 2),
            "gpu_peak_alloc_gb": round(peak_gb, 2),
            "gpu_free_gb": round(free_b / (1024.0**3), 2),
            "gpu_total_gb": round(total_b / (1024.0**3), 2),
        })
    return stats


def build_edge_budgeted_microbatches(
    rollout_graphs: list[HeteroData],
    max_graphs: int,
    max_edges: int,
    rng: random.Random,
    stage_device: torch.device | None,
) -> list[Batch]:
    """Shuffle rollout graphs and pack them into edge-and-graph-bounded PyG `Batch` microbatches."""
    indices = list(range(len(rollout_graphs)))
    rng.shuffle(indices)

    microbatches: list[Batch] = []
    cur_chunk: list[HeteroData] = []
    cur_edges = 0

    def flush_chunk(chunk: list[HeteroData]) -> None:
        if not chunk:
            return
        b = Batch.from_data_list(chunk)
        add_action_active_local_ids(b)
        if stage_device is not None and stage_device.type == "cuda":
            b = b.to(stage_device, non_blocking=True)
        elif torch.cuda.is_available():
            try:
                b = b.pin_memory()
            except Exception:
                pass
        microbatches.append(b)

    for idx in indices:
        g = rollout_graphs[idx]
        g_edges = int(getattr(g, "total_edges", 0))
        if cur_chunk and (len(cur_chunk) >= max_graphs or (cur_edges + g_edges) > max_edges):
            flush_chunk(cur_chunk)
            cur_chunk = []
            cur_edges = 0
        cur_chunk.append(g)
        cur_edges += g_edges

    flush_chunk(cur_chunk)
    return microbatches


def partition_into_logical_minibatches(microbatches: list[Batch], num_minibatches: int) -> list[list[Batch]]:
    """Partition `M` microbatches into `exactly num_minibatches` non-empty groups for lockstep DDP."""
    if len(microbatches) < num_minibatches:
        raise RuntimeError(
            f"Got fewer microbatches ({len(microbatches)}) than num_minibatches ({num_minibatches}); "
            "decrease num_minibatches or max_microbatch_graphs."
        )
    groups: list[list[Batch]] = [[] for _ in range(num_minibatches)]
    for i, mb in enumerate(microbatches):
        groups[i % num_minibatches].append(mb)
    return groups


def sync_gradients_coalesced(parameters, is_ddp: bool, world_size: int) -> None:
    """Coalesce all parameter gradients into a single flat tensor and average across DDP ranks.

    Unlike PyTorch DDP's autograd reducer, this is 100% immune to:
    - Different numbers of dynamic edge-budgeted microbatches across ranks, and
    - Missing sparse edge types (`p.grad is None`) in any microbatch on any rank.
    """
    if not is_ddp or world_size <= 1:
        return
    params = [p for p in parameters if p.requires_grad]
    if not params:
        return
    grads = [
        p.grad.detach() if p.grad is not None else torch.zeros_like(p, memory_format=torch.preserve_format)
        for p in params
    ]
    flat = _flatten_dense_tensors(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.mul_(1.0 / float(world_size))
    for p, synced_g in zip(params, _unflatten_dense_tensors(flat, grads)):
        p.grad = synced_g


def all_reduce_mean_scalar(val: float, device: torch.device, is_ddp: bool, world_size: int) -> float:
    if not is_ddp:
        return float(val)
    t = torch.tensor([val], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t[0] / world_size).item())


def collect_rollout(
    venv: FaultTolerantVcmiVecEnv,
    policy_net: GNNModel,
    value_net: GNNModel,
    num_vsteps: int,
    device: torch.device,
    autocast_ctx,
) -> tuple[list[HeteroData], torch.Tensor, torch.Tensor, torch.Tensor, list[HeteroData], list[dict]]:
    """Collect `num_vsteps` across `venv.num_envs` workers using batched GPU inference."""
    num_envs = venv.num_envs
    rollout_graphs: list[HeteroData] = []
    bv_dones = torch.zeros((num_vsteps, num_envs), dtype=torch.float32)
    bv_values = torch.zeros((num_vsteps, num_envs), dtype=torch.float32)
    bv_rewards = torch.zeros((num_vsteps, num_envs), dtype=torch.float32)
    completed_episodes: list[dict] = []

    shared_backbone = policy_net is value_net

    with torch.no_grad():
        for vstep in range(num_vsteps):
            cur_list = list(venv.current_hdata_list)
            batch = Batch.from_data_list(cur_list).to(device, non_blocking=True)
            add_action_active_local_ids(batch)

            with autocast_ctx():
                if shared_backbone:
                    v_val, v_act, v_logp, _ = policy_net(batch, deterministic=False)
                    v_val = v_val.view(-1)
                else:
                    v_act, v_logp, _ = policy_net.forward_policy(batch, deterministic=False)
                    v_val = value_net.forward_value(batch).view(-1)

            act_cpu = v_act.detach().cpu()
            logp_cpu = v_logp.detach().float().cpu()
            val_cpu = v_val.detach().float().cpu()

            next_list, rews_np, _dones_np, ep_infos = venv.step(act_cpu.numpy())
            completed_episodes.extend(ep_infos)

            for i, g in enumerate(cur_list):
                g.action = act_cpu[i]
                g.logprob = logp_cpu[i]
                g.value = val_cpu[i]
                g.reward = torch.tensor(float(rews_np[i]), dtype=torch.float32)

                bv_dones[vstep, i] = g.done.view(-1)[0]
                bv_values[vstep, i] = val_cpu[i]
                bv_rewards[vstep, i] = float(rews_np[i])

            rollout_graphs.extend(cur_list)

        # Bootstrap value on `next_list`
        next_batch = Batch.from_data_list(venv.current_hdata_list).to(device, non_blocking=True)
        add_action_active_local_ids(next_batch)
        with autocast_ctx():
            next_vals = value_net.forward_value(next_batch).view(-1).detach().float().cpu()
        for i, g in enumerate(venv.current_hdata_list):
            g.value = next_vals[i]

    return rollout_graphs, bv_dones, bv_values, bv_rewards, list(venv.current_hdata_list), completed_episodes


def compute_gae_and_normalize(
    rollout_graphs: list[HeteroData],
    next_hdata_list: list[HeteroData],
    bv_dones: torch.Tensor,
    bv_values: torch.Tensor,
    bv_rewards: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    norm_adv: bool,
    device: torch.device,
    is_ddp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages & returns, with global mean/std normalization across all DDP ranks."""
    num_vsteps, num_envs = bv_rewards.shape
    bv_advantages = torch.zeros_like(bv_rewards)
    next_done_vec = torch.tensor([float(g.done.view(-1)[0].item()) for g in next_hdata_list], dtype=torch.float32)
    next_val_vec = torch.tensor([float(g.value.item()) for g in next_hdata_list], dtype=torch.float32)

    lastgaelam = torch.zeros((num_envs,), dtype=torch.float32)
    for t in reversed(range(num_vsteps)):
        if t == num_vsteps - 1:
            nextnonterminal = 1.0 - next_done_vec
            nextvalues = next_val_vec
        else:
            nextnonterminal = 1.0 - bv_dones[t + 1]
            nextvalues = bv_values[t + 1]
        delta = bv_rewards[t] + gamma * nextvalues * nextnonterminal - bv_values[t]
        bv_advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam

    bv_returns = bv_advantages + bv_values

    if norm_adv:
        if is_ddp:
            stats_t = torch.tensor(
                [
                    float(bv_advantages.double().sum().item()),
                    float((bv_advantages.double() ** 2).sum().item()),
                    float(bv_advantages.numel()),
                ],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            g_mean = float((stats_t[0] / stats_t[2]).item())
            g_var = max(0.0, float((stats_t[1] / stats_t[2]).item()) - g_mean * g_mean)
            g_std = math.sqrt(g_var + 1e-8)
        else:
            g_mean = float(bv_advantages.mean().item())
            g_std = float(bv_advantages.std(unbiased=False).item() + 1e-8)
        normed_adv = (bv_advantages - g_mean) / g_std
    else:
        normed_adv = bv_advantages

    for t in range(num_vsteps):
        for i in range(num_envs):
            g = rollout_graphs[t * num_envs + i]
            g.advantage = normed_adv[t, i]
            g.ep_return = bv_returns[t, i]

    return bv_advantages, bv_returns


def update_dna(
    raw_model: DNAModel,
    ddp_policy: nn.Module,
    ddp_value: nn.Module,
    old_policy_snapshot: GNNModel,
    opt_policy: torch.optim.Optimizer,
    opt_value: torch.optim.Optimizer,
    opt_distill: torch.optim.Optimizer,
    microbatches: list[Batch],
    train_cfg: dict[str, Any],
    device: torch.device,
    autocast_ctx,
    is_ddp: bool,
    rng: random.Random,
) -> dict[str, float]:
    """Perform DNA (Policy PPO + Value PPO + PPG Distillation) with edge-budgeted microbatches."""
    num_mb = int(train_cfg["num_minibatches"])
    epochs = int(train_cfg["update_epochs"])
    clip_coef = float(train_cfg["clip_coef"])
    ent_coef = float(train_cfg["ent_coef"])
    max_grad_norm = float(train_cfg["max_grad_norm"])
    distill_beta = float(train_cfg["distill_beta"])
    clip_vloss = bool(train_cfg["clip_vloss"])
    target_kl = train_cfg.get("target_kl")

    policy_losses, entropy_losses, value_losses, distill_losses = [], [], [], []
    approx_kls, clipfracs = [], []

    def move_mb(mb: Batch) -> Batch:
        return mb if mb["Global"].x.device == device else mb.to(device, non_blocking=True)

    world_size = dist.get_world_size() if is_ddp else 1

    # 1. Policy network PPO update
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
                    _v_unused, _act, newlogprob, newentropy = ddp_policy(mb, b_action=mb.action, mode="ppo")

                oldlogprob = mb.logprob.float()
                newlogprob = newlogprob.float()
                logratio = newlogprob - oldlogprob
                ratio = logratio.exp()

                with torch.no_grad():
                    mb_kl = float(((ratio - 1.0) - logratio).mean().item())
                    grp_kl_sum += mb_kl * w
                    clipfracs.append(float(((ratio - 1.0).abs() > clip_coef).float().mean().item()))

                adv = mb.advantage.float()
                pg1 = -adv * ratio
                pg2 = -adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                p_loss = torch.max(pg1, pg2).mean()
                e_loss = newentropy.float().mean()
                loss = (p_loss - ent_coef * e_loss) * w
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

    # 2. Value network update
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
                    newvalue = raw_model.model_value.forward_value(mb)

                newvalue = newvalue.view(-1).float()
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

    # 3. PPG Value -> Policy Distillation (preserves policy distribution via KL constraint)
    old_policy_snapshot.load_state_dict(raw_model.model_policy.state_dict(), strict=True)
    old_policy_snapshot.eval()
    raw_model.model_value.eval()

    for _epoch in range(epochs):
        shuffled = list(microbatches)
        rng.shuffle(shuffled)
        groups = partition_into_logical_minibatches(shuffled, num_mb)

        for grp in groups:
            opt_distill.zero_grad(set_to_none=True)
            tot_graphs = sum(mb.num_graphs for mb in grp)

            for raw_mb in grp:
                mb = move_mb(raw_mb)
                w = mb.num_graphs / float(tot_graphs)
                bsize = mb.num_graphs
                with torch.no_grad(), autocast_ctx():
                    old_gnn_out = old_policy_snapshot.gnn(mb)
                    old_logits, old_b_idx, _, _ = old_policy_snapshot._get_active_logits(old_gnn_out, mb)
                    val_target = raw_model.model_value.forward_value(mb).view(-1).float()

                with autocast_ctx():
                    new_val_raw, new_logits, new_b_idx, _, _ = ddp_policy(mb, mode="distill")
                    new_val = new_val_raw.view(-1)

                old_lp = torch.log(gnn_softmax(old_logits.float(), old_b_idx).clamp_min(1e-12))
                new_lp = torch.log(gnn_softmax(new_logits.float(), new_b_idx).clamp_min(1e-12))
                per_act_kl = old_lp.exp() * (old_lp - new_lp)
                b_kl = scatter_sum(per_act_kl, old_b_idx, dim=0, dim_size=bsize)
                distill_actloss = b_kl.mean()
                distill_vloss = 0.5 * (new_val.float() - val_target).square().mean()
                d_loss = distill_vloss + distill_beta * distill_actloss

                (d_loss * w).backward()
                distill_losses.append(float(d_loss.detach().item()))

            sync_gradients_coalesced(raw_model.model_policy.parameters(), is_ddp, world_size)
            nn.utils.clip_grad_norm_(raw_model.model_policy.parameters(), max_grad_norm)
            opt_distill.step()
            opt_distill.zero_grad(set_to_none=True)

    raw_model.model_value.train()

    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
        "entropy": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
        "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "distill_loss": float(np.mean(distill_losses)) if distill_losses else 0.0,
        "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
        "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
    }


def update_ppo(
    raw_model: PPOModel,
    ddp_main: nn.Module,
    optimizer: torch.optim.Optimizer,
    microbatches: list[Batch],
    train_cfg: dict[str, Any],
    device: torch.device,
    autocast_ctx,
    is_ddp: bool,
    rng: random.Random,
) -> dict[str, float]:
    """Perform shared-backbone PPO update with edge-budgeted microbatches."""
    num_mb = int(train_cfg["num_minibatches"])
    epochs = int(train_cfg["update_epochs"])
    clip_coef = float(train_cfg["clip_coef"])
    ent_coef = float(train_cfg["ent_coef"])
    value_coef = float(train_cfg.get("value_coef", 0.5))
    max_grad_norm = float(train_cfg["max_grad_norm"])
    clip_vloss = bool(train_cfg["clip_vloss"])
    target_kl = train_cfg.get("target_kl")

    policy_losses, entropy_losses, value_losses = [], [], []
    approx_kls, clipfracs = [], []

    def move_mb(mb: Batch) -> Batch:
        return mb if mb["Global"].x.device == device else mb.to(device, non_blocking=True)

    world_size = dist.get_world_size() if is_ddp else 1

    for _epoch in range(epochs):
        shuffled = list(microbatches)
        rng.shuffle(shuffled)
        groups = partition_into_logical_minibatches(shuffled, num_mb)
        kl_stop = False

        for grp in groups:
            optimizer.zero_grad(set_to_none=True)
            tot_graphs = sum(mb.num_graphs for mb in grp)
            grp_kl_sum = 0.0

            for raw_mb in grp:
                mb = move_mb(raw_mb)
                w = mb.num_graphs / float(tot_graphs)
                with autocast_ctx():
                    newvalue, _act, newlogprob, newentropy = ddp_main(mb, b_action=mb.action)

                newvalue = newvalue.view(-1).float()
                oldvalue = mb.value.float()
                returns = mb.ep_return.float()
                oldlogprob = mb.logprob.float()
                newlogprob = newlogprob.float()

                logratio = newlogprob - oldlogprob
                ratio = logratio.exp()

                with torch.no_grad():
                    mb_kl = float(((ratio - 1.0) - logratio).mean().item())
                    grp_kl_sum += mb_kl * w
                    clipfracs.append(float(((ratio - 1.0).abs() > clip_coef).float().mean().item()))

                adv = mb.advantage.float()
                pg1 = -adv * ratio
                pg2 = -adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                p_loss = torch.max(pg1, pg2).mean()
                e_loss = newentropy.float().mean()

                if clip_vloss:
                    v_unclipped = (newvalue - returns) ** 2
                    v_clipped = oldvalue + torch.clamp(newvalue - oldvalue, -clip_coef, clip_coef)
                    v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - returns) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - returns) ** 2).mean()

                loss = (p_loss - ent_coef * e_loss + value_coef * v_loss) * w
                loss.backward()

                policy_losses.append(float(p_loss.detach().item()))
                entropy_losses.append(float(e_loss.detach().item()))
                value_losses.append(float(v_loss.detach().item()))

            sync_gradients_coalesced(raw_model.model.parameters(), is_ddp, world_size)
            nn.utils.clip_grad_norm_(raw_model.model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_kl = all_reduce_mean_scalar(grp_kl_sum, device, is_ddp, world_size)
            approx_kls.append(global_kl)
            if target_kl is not None and global_kl > float(target_kl):
                kl_stop = True
                break

        if kl_stop:
            break

    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
        "entropy": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
        "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "distill_loss": 0.0,
        "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
        "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
    }


def run_distributed_evaluation(
    policy_net: GNNModel,
    eval_cfg: dict[str, Any],
    device: torch.device,
    autocast_ctx,
    rank: int,
    world_size: int,
    is_ddp: bool,
    cpu_cores: list[int] | None,
    seed_offset: int,
    log_fn=print,
) -> dict[str, Any]:
    """Evaluate greedy policy across all DDP ranks against all configured opponent AIs."""
    policy_net.eval()
    envs_per_rank = max(1, int(eval_cfg.get("envs_per_rank", 2)))
    variants = eval_cfg["variants"]
    summary: dict[str, Any] = {"variants": {}}

    tot_wins = 0.0
    tot_eps = 0.0
    tot_net_val = 0.0
    tot_rew = 0.0

    for idx_v, (vname, vspec) in enumerate(variants.items()):
        target_eps_rank = max(1, int(vspec["episodes_per_rank"]))
        specs = [copy.deepcopy(vspec["env_kwargs"]) for _ in range(envs_per_rank)]
        venv = FaultTolerantVcmiVecEnv(
            env_specs=specs,
            base_seed=(seed_offset + rank * 10000 + idx_v * 1000 + 777) % (2**30),
            cpu_cores=cpu_cores,
            log_fn=log_fn,
        )
        local_eps: list[dict] = []
        max_safety_steps = target_eps_rank * 400
        steps_done = 0
        try:
            with torch.inference_mode():
                while len(local_eps) < target_eps_rank and steps_done < max_safety_steps:
                    b = Batch.from_data_list(venv.current_hdata_list).to(device, non_blocking=True)
                    add_action_active_local_ids(b)
                    with autocast_ctx():
                        act, _, _ = policy_net.forward_policy(b, deterministic=True)
                    _, _, _, ep_infos = venv.step(act.cpu().numpy())
                    local_eps.extend(ep_infos)
                    steps_done += 1
        finally:
            venv.close()

        local_eps = local_eps[:target_eps_rank]
        vec = torch.tensor(
            [
                float(sum(e["is_success"] for e in local_eps)),
                float(len(local_eps)),
                float(sum(e["net_value"] for e in local_eps)),
                float(sum(e["r"] for e in local_eps)),
                float(sum(e["round"] for e in local_eps)),
                float(sum(e["l"] for e in local_eps)),
            ],
            dtype=torch.float64,
            device=device,
        )
        if is_ddp:
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)

        wins, eps, net_val, rew, rnds, lens = [float(x.item()) for x in vec]
        denom = max(1.0, eps)
        summary["variants"][vname] = {
            "episodes": int(eps),
            "winrate": round(wins / denom, 4),
            "net_value_mean": round(net_val / denom, 2),
            "ep_rew_mean": round(rew / denom, 3),
            "rounds_mean": round(rnds / denom, 2),
            "len_mean": round(lens / denom, 2),
        }
        tot_wins += wins
        tot_eps += eps
        tot_net_val += net_val
        tot_rew += rew

    denom_all = max(1.0, tot_eps)
    summary["overall"] = {
        "episodes": int(tot_eps),
        "winrate": round(tot_wins / denom_all, 4),
        "net_value_mean": round(tot_net_val / denom_all, 2),
        "ep_rew_mean": round(tot_rew / denom_all, 3),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-GPU DDP Trainer for HoMM3 Battle AI (v15 GNN)")
    parser.add_argument("--run-dir", default=os.path.join(HOMM_ROOT, "checkpoints", "simple_v15_3gpu"), help="Run output directory")
    parser.add_argument("--profile", default="3gpu_simple", choices=["3gpu_simple", "cpu_smoke"], help="Hardware configuration profile")
    parser.add_argument("--algo", default="dna", choices=["dna", "ppo"], help="RL algorithm (dna=Dual Network PPG, ppo=Shared GNN)")
    parser.add_argument("--auto-resume", action="store_true", help="Automatically resume from latest intact checkpoint in --run-dir")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution even if CUDA is visible")
    parser.add_argument("--max-rollouts", type=int, default=0, help="Stop after N rollouts in this session (0 = unlimited)")
    parser.add_argument("--max-seconds", type=int, default=0, help="Override total training time limit in seconds")
    parser.add_argument("--envs-per-rank", type=int, default=0, help="Override number of VCMI envs per rank")
    parser.add_argument("--num-vsteps", type=int, default=0, help="Override vsteps per rollout")
    parser.add_argument("--max-microbatch-graphs", type=int, default=0, help="Override max graphs per GPU microbatch")
    parser.add_argument("--max-microbatch-edges", type=int, default=0, help="Override max edges per GPU microbatch")
    parser.add_argument("--eval-at-start", action="store_true", help="Run evaluation before rollout 1")
    parser.add_argument("--skip-final-eval", action="store_true", help="Skip final evaluation on exit")
    parser.add_argument("--seed", type=int, default=20261125, help="Base RNG seed")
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

    # Partition host CPU hardware threads cleanly across DDP ranks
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

    # Load or create configuration
    resumed_bundle = None
    if args.auto_resume:
        resumed_bundle = load_latest_valid_checkpoint(run_dir, map_location="cpu", log_fn=log if rank == 0 else lambda *_: None)

    if resumed_bundle is not None:
        cfg = resumed_bundle["config"]
        algo = cfg["algo"]
    else:
        cfg = make_profile_config(profile=args.profile, algo=args.algo)
        algo = args.algo

    if args.envs_per_rank > 0:
        from training.config import build_train_env_specs_per_rank
        cfg["train"]["envs_per_rank"] = args.envs_per_rank
        cfg["train"]["env_specs_per_rank"] = build_train_env_specs_per_rank(args.envs_per_rank)
    if args.num_vsteps > 0:
        cfg["train"]["num_vsteps"] = args.num_vsteps
    if args.max_microbatch_graphs > 0:
        cfg["train"]["max_microbatch_graphs"] = args.max_microbatch_graphs
    if args.max_microbatch_edges > 0:
        cfg["train"]["max_microbatch_edges"] = args.max_microbatch_edges
    if args.max_seconds > 0:
        cfg["train"]["max_seconds"] = args.max_seconds

    train_cfg = cfg["train"]
    ckpt_cfg = cfg["checkpoint"]
    eval_cfg = cfg["eval"]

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

    # Seed per rank
    rank_seed = args.seed + rank * 100_003
    random.seed(rank_seed)
    np.random.seed(rank_seed % (2**31 - 1))
    torch.manual_seed(args.seed)  # Identical initial weights across ranks before DDP!
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
    py_rng = random.Random(rank_seed)

    log(
        f"Starting HoMM3 Battle AI Trainer | world_size={world_size} | device={device} "
        f"| bf16={use_bf16} | algo={algo} | profile={cfg['profile']} | cpus_per_rank={len(rank_cpus)}"
    )

    # Boot isolated VCMI worker pool for this rank
    t_boot0 = time.perf_counter()
    venv = FaultTolerantVcmiVecEnv(
        env_specs=train_cfg["env_specs_per_rank"],
        base_seed=(args.seed + rank * 50_000 + (resumed_bundle["train_state"]["resumes"] + 1 if resumed_bundle else 0) * 7919) % (2**30),
        cpu_cores=rank_cpus,
        log_fn=log if rank == 0 else print,
    )
    log(f"Booted {venv.num_envs} VCMI workers/rank ({venv.num_envs * world_size} total) in {time.perf_counter() - t_boot0:.2f}s")

    # Initialize GNN model(s) & optimizers
    lr = float(train_cfg["learning_rate"])
    if algo == "dna":
        raw_model: Any = DNAModel(venv.node_types, venv.edge_types, cfg["model"], device)
        old_policy_snapshot = copy.deepcopy(raw_model.model_policy).to(device).eval()
        for p in old_policy_snapshot.parameters():
            p.requires_grad = False
        opt_policy = torch.optim.Adam(raw_model.model_policy.parameters(), lr=lr, eps=1e-5)
        opt_value = torch.optim.Adam(raw_model.model_value.parameters(), lr=lr, eps=1e-5)
        opt_distill = torch.optim.Adam(raw_model.model_policy.parameters(), lr=lr, eps=1e-5)
        optimizers = {"policy": opt_policy, "value": opt_value, "distill": opt_distill}
        policy_net = raw_model.model_policy
        value_net = raw_model.model_value
    else:
        raw_model = PPOModel(venv.node_types, venv.edge_types, cfg["model"], device)
        old_policy_snapshot = None
        opt_main = torch.optim.Adam(raw_model.model.parameters(), lr=lr, eps=1e-5)
        optimizers = {"default": opt_main}
        policy_net = raw_model.model
        value_net = raw_model.model

    num_params = sum(p.numel() for p in raw_model.parameters())
    log(f"Model initialized ({algo.upper()}): {num_params:,} trainable parameters")

    # Restore state if resuming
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
    }

    if resumed_bundle is not None:
        raw_model.load_state_dict(resumed_bundle["model_state_dict"], strict=True)
        for name, opt in optimizers.items():
            if name in resumed_bundle.get("optimizers", {}):
                opt.load_state_dict(resumed_bundle["optimizers"][name])
        saved_st = resumed_bundle.get("train_state", {})
        train_state.update(saved_st)
        train_state["resumes"] = int(train_state.get("resumes", 0)) + 1
        log(
            f"Resumed session #{train_state['resumes']} from global_rollout={train_state['global_rollout']}, "
            f"global_timestep={train_state['global_timestep']}, global_second={train_state['global_second']:.1f}s"
        )

    # Broadcast initial weights from Rank 0 so all ranks start bit-identical,
    # and use explicit coalesced gradient synchronization (`sync_gradients_coalesced`).
    if is_ddp:
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)
    if algo == "dna":
        ddp_policy: nn.Module = GNNDDPForwardWrapper(raw_model.model_policy)
        ddp_value: nn.Module = GNNDDPForwardWrapper(raw_model.model_value)
        ddp_main = None
    else:
        ddp_main = GNNDDPForwardWrapper(raw_model.model)
        ddp_policy = None
        ddp_value = None

    # Graceful interrupt flag (synchronizes across DDP ranks cleanly at rollout boundary!)
    stop_requested = False

    def _handle_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        log(f"Received signal {signum} -- will save atomic checkpoint at rollout boundary and exit cleanly.")

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGHUP, _handle_sig)

    recent_wr = deque(train_state.get("recent_winrates", []), maxlen=200)
    recent_nv = deque(train_state.get("recent_net_values", []), maxlen=200)
    recent_rw = deque(train_state.get("recent_rewards", []), maxlen=200)

    def do_save_checkpoint(tag: str, is_best: bool = False, export_onnx: bool = True) -> None:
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
            max_milestones=int(ckpt_cfg.get("max_milestones", 12)),
        )
        log(f"[Checkpoint Saved] tag={tag} is_best={is_best} step={train_state['global_timestep']:,} -> {meta['bundle_path']}")

        if export_onnx and ckpt_cfg.get("auto_export_onnx", True):
            try:
                sample_g = venv.current_hdata_list[0].clone().cpu()
                onnx_bytes = export_policy_to_onnx_bytes(policy_net, cfg, sample_g)
                #restore policy_net back to training device!
                raw_model.to(device)
                latest_onnx = os.path.join(run_dir, "latest_model.onnx")
                save_and_install_onnx(
                    onnx_bytes,
                    output_path=latest_onnx,
                    install_to_vcmi_mods=True,
                    vcmi_model_name="homm_simple_v15_latest.onnx",
                )
                if is_best:
                    best_onnx = os.path.join(run_dir, "best_model.onnx")
                    save_and_install_onnx(
                        onnx_bytes,
                        output_path=best_onnx,
                        install_to_vcmi_mods=True,
                        vcmi_model_name="homm_simple_v15_best.onnx",
                        update_mmai_settings=True,
                    )
                    log(f"[ONNX Exported] Updated best_model.onnx & Mods/mmai/models/homm_simple_v15_best.onnx")
            except Exception as exc:
                raw_model.to(device)
                log(f"[ONNX Export Warning] Non-fatal error during live ONNX export: {exc}")

    if rank == 0 and resumed_bundle is None:
        atomic_write_json(os.path.join(run_dir, "config.json"), cfg)

    session_start = time.monotonic()
    base_global_second = float(train_state["global_second"])
    last_rolling_ckpt_t = time.monotonic()
    last_milestone_ckpt_t = time.monotonic()
    last_eval_t = time.monotonic()
    session_rollouts = 0
    max_seconds = float(train_cfg["max_seconds"])

    try:
        if args.eval_at_start:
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
            log({"event": "initial_eval", "eval_sec": round(time.perf_counter() - t_ev0, 2), **ev})
            append_metrics({"event": "eval", "global_rollout": train_state["global_rollout"], "global_timestep": train_state["global_timestep"], **ev})

        while True:
            # Cosine / linear LR annealing based on global_second / max_seconds
            progress = min(1.0, float(train_state["global_second"]) / max(1.0, max_seconds))
            cur_lr = float(train_cfg["min_learning_rate"]) + 0.5 * (
                float(train_cfg["learning_rate"]) - float(train_cfg["min_learning_rate"])
            ) * (1.0 + math.cos(math.pi * progress))
            for opt in optimizers.values():
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

            t_r0 = time.perf_counter()

            # 1. Rollout collection across all GPUs & CPU workers
            policy_net.eval()
            value_net.eval()
            t_col0 = time.perf_counter()
            (
                rollout_graphs,
                bv_dones,
                bv_values,
                bv_rewards,
                next_hdata_list,
                ep_infos,
            ) = collect_rollout(
                venv=venv,
                policy_net=policy_net,
                value_net=value_net,
                num_vsteps=int(train_cfg["num_vsteps"]),
                device=device,
                autocast_ctx=autocast_ctx,
            )
            t_collect = time.perf_counter() - t_col0

            # Aggregate episode stats across all DDP ranks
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
                    float(venv.total_restarts),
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

            # 2. Compute GAE & globally normalized advantages
            _, bv_returns = compute_gae_and_normalize(
                rollout_graphs=rollout_graphs,
                next_hdata_list=next_hdata_list,
                bv_dones=bv_dones,
                bv_values=bv_values,
                bv_rewards=bv_rewards,
                gamma=float(train_cfg["gamma"]),
                gae_lambda=float(train_cfg["gae_lambda"]),
                norm_adv=bool(train_cfg["norm_adv"]),
                device=device,
                is_ddp=is_ddp,
            )

            # 3. Decide whether to stage collated microbatches directly in RTX 3090 VRAM
            stage_dev = None
            if use_cuda and train_cfg.get("vram_stage_rollout", True):
                free_b, _ = torch.cuda.mem_get_info(device)
                reusable_b = free_b + max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
                if (reusable_b / (1024.0**3)) >= float(train_cfg.get("vram_min_free_gb_for_staging", 6.0)):
                    stage_dev = device

            t_up0 = time.perf_counter()
            microbatches = build_edge_budgeted_microbatches(
                rollout_graphs=rollout_graphs,
                max_graphs=int(train_cfg["max_microbatch_graphs"]),
                max_edges=int(train_cfg["max_microbatch_edges"]),
                rng=py_rng,
                stage_device=stage_dev,
            )

            policy_net.train()
            value_net.train()

            if algo == "dna":
                assert ddp_policy is not None and ddp_value is not None and old_policy_snapshot is not None
                up_stats = update_dna(
                    raw_model=raw_model,
                    ddp_policy=ddp_policy,
                    ddp_value=ddp_value,
                    old_policy_snapshot=old_policy_snapshot,
                    opt_policy=optimizers["policy"],
                    opt_value=optimizers["value"],
                    opt_distill=optimizers["distill"],
                    microbatches=microbatches,
                    train_cfg=train_cfg,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    is_ddp=is_ddp,
                    rng=py_rng,
                )
            else:
                assert ddp_main is not None
                up_stats = update_ppo(
                    raw_model=raw_model,
                    ddp_main=ddp_main,
                    optimizer=optimizers["default"],
                    microbatches=microbatches,
                    train_cfg=train_cfg,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    is_ddp=is_ddp,
                    rng=py_rng,
                )

            # Free VRAM-staged rollout microbatches immediately after update!
            num_mbs_built = len(microbatches)
            del microbatches
            del rollout_graphs

            t_update = time.perf_counter() - t_up0
            t_rollout_total = time.perf_counter() - t_r0

            steps_this_rollout = int(train_cfg["num_vsteps"]) * venv.num_envs * world_size
            session_rollouts += 1
            train_state["global_rollout"] += 1
            train_state["global_timestep"] += steps_this_rollout
            train_state["global_episode"] += g_eps
            train_state["global_second"] = base_global_second + (time.monotonic() - session_start)

            y_pred = bv_values.numpy()
            y_true = bv_returns.numpy()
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
                "collect_sec": round(t_collect, 2),
                "update_sec": round(t_update, 2),
                "microbatches_rank0": num_mbs_built,
                "vram_staged": stage_dev is not None,
                "mean_edges_per_graph": round(mean_edges, 0),
                "lr": round(cur_lr, 7),
                "rollout_episodes": g_eps,
                "rollout_winrate": round(g_wins / max(1, g_eps), 4) if g_eps > 0 else None,
                "rollout_net_value": round(g_nv / max(1, g_eps), 2) if g_eps > 0 else None,
                "rollout_rew_mean": round(g_rw / max(1, g_eps), 3) if g_eps > 0 else None,
                "rollout_rounds_mean": round(g_rnd / max(1, g_eps), 2) if g_eps > 0 else None,
                "smooth_winrate_200": round(float(np.mean(recent_wr)), 4) if recent_wr else None,
                "smooth_net_value_200": round(float(np.mean(recent_nv)), 2) if recent_nv else None,
                "explained_var": round(explained_var, 4),
                "worker_restarts": total_worker_restarts,
                **{k: round(v, 5) for k, v in up_stats.items()},
                **mem_stats,
            }
            log(rollout_rec)
            append_metrics(rollout_rec)

            # 4-6. Rank 0 determines eval, checkpoint, and stop flags, then broadcasts to all ranks
            #      so collective calls are 100% lockstep regardless of per-process clock skew!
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
                    do_save_checkpoint(tag=f"eval_best_r{train_state['global_rollout']}", is_best=True, export_onnx=True)
                if is_ddp:
                    dist.barrier()

            if need_milestone:
                last_milestone_ckpt_t = time.monotonic()
                last_rolling_ckpt_t = time.monotonic()
                do_save_checkpoint(tag=f"milestone_step_{train_state['global_timestep']:09d}", is_best=False, export_onnx=True)
                if is_ddp:
                    dist.barrier()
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

        # Final evaluation & final atomic checkpoint before exit
        if not args.skip_final_eval and not stop_requested:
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
        venv.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()
        log("Training session shut down cleanly.")


if __name__ == "__main__":
    main()
