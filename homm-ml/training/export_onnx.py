"""Export trained v15 checkpoints (`EHGT` or `GNN`, DNA or PPO) to ONNX for C++ VCMI (`libMMAI.so`).

Supports:
- Both `arch="ehgt"` (`EHGTModel` -> `ExportableEHGTModel`) and `arch="gnn"` (`GNNModel` -> `ExportableGNNModel`).
- Direct in-memory export during training (zero extra VCMI processes needed).
- Standalone CLI export from `model_weights.pt` + `config.json`.
- Dual-side models (`side="2"` == `MMAI::Schema::Side::BOTH`) as well as single-side (`0`/`1`).
- Numerical equivalence check (`atol=1e-4`) between PyTorch and `onnxruntime`.
- Automatic atomic install into VCMI's `Mods/mmai/models/` and `SAVES/ai_models/` directories.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import shutil
import sys
import tempfile
from time import perf_counter_ns
from typing import Any

import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.onnx.symbolic_helper as sym_help
from torch_geometric.data import Batch, HeteroData

HOMM_ROOT = os.environ.get("HOMM_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VCMI_GYM_ROOT = os.environ.get("VCMI_GYM_ROOT") or os.path.join(HOMM_ROOT, "vcmi-gym")
VCMI_MMAI_MODELS_DIR = os.path.join(VCMI_GYM_ROOT, "vcmi", "Mods", "mmai", "models")
VCMI_SAVES_MODELS_DIR = os.path.join(VCMI_GYM_ROOT, "vcmi", "data", "Saves", "ai_models")

for _p in (HOMM_ROOT, VCMI_GYM_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rl.v15.gnn_model import GNNModel, add_action_active_local_ids  # noqa: E402
from training.ehgt_model import EHGTModel, ExportableEHGTModel  # noqa: E402
from training.persistence import atomic_write_bytes  # noqa: E402

_maybe_get_scalar = getattr(sym_help, "_maybe_get_scalar")
_maybe_get_const = getattr(sym_help, "_maybe_get_const")
_register_custom_op_symbolic = getattr(torch.onnx, "register_custom_op_symbolic")


def _get_axis_i(dim):
    axis = _maybe_get_scalar(dim)
    if axis is None:
        raise RuntimeError("scatter: dim must be constant for ONNX export")
    return int(axis)


def _scatter_add_to_scatterelements(g, self, dim, index, src):
    return g.op("ScatterElements", self, index, src, axis_i=_get_axis_i(dim), reduction_s="add")


def _scatter_reduce_to_scatterelements(g, self, dim, index, src, reduce, include_self):
    red = _maybe_get_const(reduce, "s")
    mapping = {"amax": "max", "amin": "min", "sum": "add", "prod": "mul"}
    if red not in mapping:
        raise RuntimeError(f"Unsupported scatter_reduce reduce={red}")
    return g.op("ScatterElements", self, index, src, axis_i=_get_axis_i(dim), reduction_s=mapping[red])


_register_custom_op_symbolic("aten::scatter_add", _scatter_add_to_scatterelements, 18)
_register_custom_op_symbolic("aten::scatter_reduce", _scatter_reduce_to_scatterelements, 18)

MIN_FLOAT32 = -((2 - 2**-23) * 2**127)


def get_model_arch(cfg: dict[str, Any]) -> str:
    return str(cfg.get("model", {}).get("arch", "gnn")).lower()


def _ensure_supported_cfg(cfg: dict[str, Any]) -> None:
    arch = get_model_arch(cfg)
    if arch == "ehgt":
        return
    if arch != "gnn":
        raise NotImplementedError(f"Unsupported model arch={arch!r}")
    model_cfg = cfg["model"]
    conv_cls = model_cfg.get("gnn_conv_cls", "GENConv")
    if conv_cls != "GENConv":
        raise NotImplementedError(f"ONNX export supports gnn_conv_cls='GENConv' only, got {conv_cls!r}")
    conv_kwargs = model_cfg.get("gnn_conv_kwargs", {})
    if conv_kwargs.get("aggr", "softmax") != "softmax":
        raise NotImplementedError("ONNX export expects GENConv aggr='softmax'")
    if conv_kwargs.get("num_layers", 2) != 2:
        raise NotImplementedError("ONNX export expects GENConv num_layers=2")
    if conv_kwargs.get("norm", None) is not None:
        raise NotImplementedError("ONNX export expects GENConv norm=None")


def _edge_softmax_per_dst(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int, t: torch.Tensor, eps: float = 1e-16):
    e, h = scores.shape
    dst = dst.to(torch.int64)
    alpha_scores = scores * t if t.numel() == 1 else scores * t.view(1, h)
    neg_inf = torch.tensor(MIN_FLOAT32, device=scores.device, dtype=scores.dtype)
    max_per_node = neg_inf.expand(num_nodes, h).clone()
    max_per_node.scatter_reduce_(0, dst[:, None].expand(e, h), alpha_scores, reduce="amax", include_self=True)
    exp_scores = (alpha_scores - max_per_node.index_select(0, dst)).exp()
    sum_per_node = torch.zeros((num_nodes, h), device=scores.device, dtype=scores.dtype)
    sum_per_node.scatter_add_(0, dst[:, None].expand(e, h), exp_scores)
    return exp_scores / (sum_per_node.index_select(0, dst) + eps)


def _scatter_sum_per_dst(values: torch.Tensor, dst: torch.Tensor, num_nodes: int):
    e, h = values.shape
    dst = dst.to(torch.int64)
    out = torch.zeros((num_nodes, h), device=values.device, dtype=values.dtype)
    out.scatter_add_(0, dst[:, None].expand(e, h), values)
    return out


class ExportableGENConv(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.eps = conv.eps
        self.lin_src = copy.deepcopy(conv.lin_src) if hasattr(conv, "lin_src") else nn.Identity()
        self.lin_dst = copy.deepcopy(conv.lin_dst) if hasattr(conv, "lin_dst") else nn.Identity()
        self.lin_edge = copy.deepcopy(conv.lin_edge) if hasattr(conv, "lin_edge") else None
        self.mlp = copy.deepcopy(conv.mlp)
        self.register_buffer("softmax_t", conv.aggr_module.t.detach().clone(), persistent=True)

    def forward(self, x_src: torch.Tensor, x_dst: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        num_dst_nodes = x_dst.size(0)
        src_feat = self.lin_src(x_src)
        dst_feat = self.lin_dst(x_dst)
        src = edge_index[0].to(torch.int64)
        dst = edge_index[1].to(torch.int64)
        x_j = src_feat.index_select(0, src)
        msg = (x_j + self.lin_edge(edge_attr)) if self.lin_edge is not None else x_j
        msg = msg.relu() + self.eps
        softmax_t = self._buffers["softmax_t"]
        assert softmax_t is not None
        alpha = _edge_softmax_per_dst(msg, dst, num_dst_nodes, softmax_t)
        out = _scatter_sum_per_dst(msg * alpha, dst, num_dst_nodes) + dst_feat
        return self.mlp(out)


class ExportableGNNBlock(nn.Module):
    def __init__(self, src_block):
        super().__init__()
        self.node_order = list(src_block.node_types.keys())
        self.edge_order = list(src_block.edge_types.keys())
        self.edge_attr_dims = [src_block.edge_types[et]["size"] for et in self.edge_order]
        self.dst_node_indices = [self.node_order.index(et[2]) for et in self.edge_order]
        self.src_node_indices = [self.node_order.index(et[0]) for et in self.edge_order]
        self.node_encoder = copy.deepcopy(src_block.node_encoder)
        self.norms = copy.deepcopy(src_block.norms)
        self.activations = copy.deepcopy(src_block.activations)
        self.convs = nn.ModuleList([
            nn.ModuleList([ExportableGENConv(hc.convs[et]) for et in self.edge_order])
            for hc in src_block.convs
        ])

    def forward(self, x_by_type, edge_index_flat: torch.Tensor, edge_attr_flat: torch.Tensor, edge_lengths: torch.Tensor):
        x_by_type = [self.node_encoder.modules_by_key[nt](x) for nt, x in zip(self.node_order, x_by_type)]
        edge_lengths = edge_lengths.to(torch.int64)
        for convs, norm, activation in zip(self.convs, self.norms, self.activations):
            x_old = x_by_type
            x_new = [None for _ in self.node_order]
            cur_e = 0
            for edge_idx, conv in enumerate(convs):
                e0 = cur_e
                e1 = cur_e + edge_lengths[edge_idx]
                cur_e = e1
                edge_index = edge_index_flat[:, e0:e1]
                edge_attr = edge_attr_flat[e0:e1, : self.edge_attr_dims[edge_idx]]
                src_i = self.src_node_indices[edge_idx]
                dst_i = self.dst_node_indices[edge_idx]
                out = conv(x_old[src_i], x_old[dst_i], edge_index, edge_attr)
                x_new[dst_i] = out if x_new[dst_i] is None else (x_new[dst_i] + out)

            next_x = []
            for nt, old, new in zip(self.node_order, x_old, x_new):
                if hasattr(norm, "norms"):
                    normed = old if new is None else norm.norms[nt](old + new)
                else:
                    normed = old if new is None else new
                act_fn = activation.activation if hasattr(activation, "activation") else activation
                next_x.append(act_fn(normed))
            x_by_type = next_x
        return x_by_type


class ExportableGNNModel(nn.Module):
    def __init__(self, src_model: GNNModel, side_int: int = 2):
        super().__init__()
        self.node_order = list(src_model.gnn.node_types.keys())
        self.edge_order = list(src_model.gnn.edge_types.keys())
        self.gnn = ExportableGNNBlock(src_model.gnn)
        self.edge_attr_dims = list(self.gnn.edge_attr_dims)
        self.policy_head = copy.deepcopy(src_model.policy_head)
        self.value_head = copy.deepcopy(src_model.value_head)
        self.register_buffer("version", torch.tensor([15], dtype=torch.int32), persistent=False)
        self.register_buffer("side", torch.tensor([side_int], dtype=torch.int32), persistent=False)

    def forward(self, *args):
        n_nt = len(self.node_order)
        x_by_type = list(args[:n_nt])
        edge_index_flat = args[n_nt]
        edge_attr_flat = args[n_nt + 1]
        edge_lengths = args[n_nt + 2]
        active_action_ids = args[n_nt + 3].to(torch.int64)

        gnn_out = self.gnn(x_by_type, edge_index_flat, edge_attr_flat, edge_lengths)
        global_emb = gnn_out[self.node_order.index("Global")]
        action_emb = gnn_out[self.node_order.index("Action")]
        value = self.value_head(global_emb)[0]
        active_logits = self.policy_head(action_emb.index_select(0, active_action_ids)).squeeze(-1)
        active_probs = active_logits.softmax(dim=0)
        action = active_action_ids[active_logits.argmax(dim=0)]
        return action, active_probs, value, active_action_ids


def make_exportable_model(src_policy_model: nn.Module, side_int: int = 2) -> nn.Module:
    if isinstance(src_policy_model, EHGTModel):
        return ExportableEHGTModel(src_policy_model, side_int=side_int).eval()
    if isinstance(src_policy_model, GNNModel):
        return ExportableGNNModel(src_policy_model.cpu().eval(), side_int=side_int).eval()
    raise TypeError(f"Unsupported policy model type for ONNX export: {type(src_policy_model)}")


def flatten_edges(hdata, edge_order, edge_attr_dims):
    max_attr_dim = max(edge_attr_dims) if edge_attr_dims else 0
    device = hdata["Global"].x.device
    edge_index_flat = torch.zeros((2, 0), dtype=torch.int64, device=device)
    edge_attr_flat = torch.zeros((0, max_attr_dim), dtype=torch.float32, device=device)
    lengths = []
    for edge_type, edge_attr_dim in zip(edge_order, edge_attr_dims):
        reldata = hdata[edge_type]
        edge_index = reldata.edge_index.to(torch.int64)
        edge_attr = getattr(reldata, "edge_attr", None)
        if edge_attr is None:
            edge_attr = torch.zeros((edge_index.shape[1], 0), dtype=torch.float32, device=device)
        lengths.append(edge_index.shape[1])
        edge_index_flat = torch.cat([edge_index_flat, edge_index], dim=1)
        if edge_attr_dim < max_attr_dim:
            pad = torch.zeros((edge_attr.shape[0], max_attr_dim - edge_attr_dim), dtype=edge_attr.dtype, device=device)
            edge_attr = torch.cat([edge_attr, pad], dim=1)
        edge_attr_flat = torch.cat([edge_attr_flat, edge_attr], dim=0)
    return edge_index_flat, edge_attr_flat, torch.tensor(lengths, dtype=torch.int32, device=device)


def build_inputs(hdata, export_model: nn.Module):
    node_inputs = {f"x_{nt}": hdata[nt].x for nt in export_model.node_order}
    ei_flat, ea_flat, e_lens = flatten_edges(hdata, export_model.edge_order, export_model.edge_attr_dims)
    return {
        **node_inputs,
        "edge_index_flat": ei_flat,
        "edge_attr_flat": ea_flat,
        "edge_lengths": e_lens,
        "active_action_ids": hdata["Action"].active_local_action_ids.to(torch.int64),
    }


def onnx_fwd(sess: ort.InferenceSession, inputs: dict[str, torch.Tensor]):
    return [torch.as_tensor(x) for x in sess.run(None, {k: v.detach().cpu().numpy() for k, v in inputs.items()})]


def resolve_onnx_side(cfg: dict[str, Any]) -> int:
    """Return MMAI::Schema::Side int: 0=LEFT(attacker), 1=RIGHT(defender), 2=BOTH."""
    train_cfg = cfg.get("train", {})
    if train_cfg.get("dual_side", False):
        return 2
    specs = train_cfg.get("env_specs_per_rank") or []
    if specs:
        roles = {s.get("role") for s in specs}
        swaps = any(int(s.get("swap_sides", 0)) > 0 for s in specs)
        if swaps or len(roles) > 1:
            return 2
        role = next(iter(roles))
        return 0 if role == "attacker" else 1
    env_metas = train_cfg.get("env_metas") or []
    if env_metas:
        kw = env_metas[0].get("kwargs", {})
        if int(kw.get("swap_sides", 0)) > 0:
            return 2
        return 0 if kw.get("role", "attacker") == "attacker" else 1
    return 2


def extract_policy_gnn_from_weights(
    cfg: dict[str, Any],
    weights_or_path: str | dict[str, torch.Tensor],
) -> nn.Module:
    """Extract policy network (`EHGTModel` or `GNNModel`) from saved checkpoint weights."""
    _ensure_supported_cfg(cfg)
    from vcmi_gym.envs.v15.vcmi_env import VcmiEnv

    if isinstance(weights_or_path, str):
        sd = torch.load(weights_or_path, map_location="cpu", weights_only=True)
    else:
        sd = {k: v.detach().cpu() for k, v in weights_or_path.items()}

    cleaned = {}
    for k, v in sd.items():
        nk = k.removeprefix("module.").removeprefix("_orig_mod.")
        cleaned[nk] = v

    ignored_edges = (
        cfg.get("train", {})
        .get("env_metas", [{}])[0]
        .get("kwargs", {})
        .get("ignored_edges", [])
    )
    node_types = VcmiEnv.node_types()
    edge_types = VcmiEnv.filtered_edge_types(ignored_edges)

    arch = get_model_arch(cfg)
    if arch == "ehgt":
        policy_net: nn.Module = EHGTModel(node_types, edge_types, cfg["model"]).eval()
    else:
        policy_net = GNNModel(node_types, edge_types, cfg["model"]).eval()

    if any(k.startswith("model_policy.") for k in cleaned):
        sub_sd = {
            k.removeprefix("model_policy.").removeprefix("_orig_mod."): v
            for k, v in cleaned.items()
            if k.startswith("model_policy.")
        }
        policy_net.load_state_dict(sub_sd, strict=True)
    elif any(k.startswith("model.") for k in cleaned):
        sub_sd = {
            k.removeprefix("model.").removeprefix("_orig_mod."): v
            for k, v in cleaned.items()
            if k.startswith("model.")
        }
        policy_net.load_state_dict(sub_sd, strict=True)
    else:
        policy_net.load_state_dict(cleaned, strict=True)

    return policy_net.eval()


def export_policy_to_onnx_bytes(
    src_policy_model: nn.Module,
    cfg: dict[str, Any],
    sample_hdata: HeteroData,
) -> bytes:
    """Export an `EHGTModel` or `GNNModel` policy network to ONNX bytes with v15 VCMI metadata."""
    _ensure_supported_cfg(cfg)
    side_int = resolve_onnx_side(cfg)
    raw_src = getattr(src_policy_model, "_orig_mod", src_policy_model)
    cpu_model = make_exportable_model(raw_src, side_int=side_int)

    hdata_batch = Batch.from_data_list([sample_hdata.clone().cpu()])
    add_action_active_local_ids(hdata_batch)
    inputs = build_inputs(hdata_batch, cpu_model)

    input_names = list(inputs.keys())
    output_names = ["action", "active_probs", "value", "active_action_ids_out"]

    dynamic_axes = {
        **{f"x_{node_type}": {0: f"n_{node_type}"} for node_type in cpu_model.node_order},
        "edge_index_flat": {1: "num_edges"},
        "edge_attr_flat": {0: "num_edges"},
        "active_action_ids": {0: "num_active_actions"},
        "active_probs": {0: "num_active_actions"},
        "active_action_ids_out": {0: "num_active_actions"},
    }

    with torch.inference_mode(), tempfile.NamedTemporaryFile(suffix=".onnx") as tmp:
        torch.onnx.export(
            cpu_model,
            tuple(inputs.values()),
            tmp.name,
            input_names=input_names,
            output_names=output_names,
            opset_version=18,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
        loaded_model = onnx.load(tmp.name)

    metadata = {
        "version": "15",
        "side": str(side_int),
        "node_order": json.dumps(cpu_model.node_order),
        "edge_order": json.dumps([list(edge_type) for edge_type in cpu_model.edge_order]),
        "output_contract": json.dumps(output_names),
    }

    del loaded_model.metadata_props[:]
    for k, v in metadata.items():
        p = loaded_model.metadata_props.add()
        p.key = k
        p.value = v

    buf = io.BytesIO()
    onnx.save(loaded_model, buf)
    return buf.getvalue()


def verify_onnx_bytes_on_env(
    src_policy_model: nn.Module,
    cfg: dict[str, Any],
    onnx_bytes: bytes,
    num_steps: int = 8,
) -> dict[str, Any]:
    """Verify ONNX Runtime output matches PyTorch policy model (`EHGT` or `GNN`) across live VCMI steps."""
    from training.config import make_base_env_kwargs
    from training.worker_venv import FaultTolerantVcmiVecEnv

    sess_opts = ort.SessionOptions()
    sess_opts.enable_mem_pattern = False
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(onnx_bytes, sess_options=sess_opts, providers=["CPUExecutionProvider"])

    md = sess.get_modelmeta().custom_metadata_map
    expected_side = str(resolve_onnx_side(cfg))
    assert md["version"] == "15", f"Bad version metadata: {md.get('version')}"
    assert md["side"] == expected_side, f"Bad side metadata: {md.get('side')} != {expected_side}"

    raw_src = copy.deepcopy(getattr(src_policy_model, "_orig_mod", src_policy_model)).cpu().eval()
    emodel = make_exportable_model(raw_src, side_int=int(expected_side))

    cfg_ignored = (
        cfg.get("train", {})
        .get("env_metas", [{}])[0]
        .get("kwargs", {})
        .get("ignored_edges", None)
    )
    env_spec = dict(
        make_base_env_kwargs(mapname="gym/A1.vmap", role="attacker", swap_sides=1, ignored_edges=cfg_ignored),
        opponent="BattleAI",
    )
    venv = FaultTolerantVcmiVecEnv([env_spec], base_seed=42)
    latencies_ms = []
    try:
        for _ in range(num_steps):
            hdata_single = venv.current_hdata_list[0].clone().cpu()
            hdata = Batch.from_data_list([hdata_single])
            add_action_active_local_ids(hdata)
            inputs = build_inputs(hdata, emodel)

            with torch.inference_mode():
                b_value = raw_src.forward_value(hdata)
                b_action, _, _ = raw_src.forward_policy(hdata, deterministic=True)
                if isinstance(raw_src, EHGTModel):
                    z_out = raw_src.encode_backbone(hdata)
                    active_logits, _, active_local_ids, _ = raw_src._get_active_logits(z_out, hdata)
                else:
                    gnn_out = raw_src.gnn(hdata)
                    active_logits, _, active_local_ids, _ = raw_src._get_active_logits(gnn_out, hdata)
                active_probs = active_logits.softmax(dim=0)

            t0 = perf_counter_ns()
            oaction, oactive_probs, ovalue, oactive_action_ids = onnx_fwd(sess, inputs)
            latencies_ms.append((perf_counter_ns() - t0) / 1e6)

            assert torch.equal(b_action[0].cpu(), oaction.cpu()), f"Action mismatch: {b_action[0]} vs {oaction}"
            assert torch.allclose(active_probs.cpu(), oactive_probs.cpu(), atol=1e-4, rtol=0), (
                f"Probs mismatch: max_diff={(active_probs.cpu() - oactive_probs.cpu()).abs().max().item()}"
            )
            assert torch.allclose(b_value[0].cpu(), ovalue.cpu(), atol=1e-4, rtol=0), (
                f"Value mismatch: {b_value[0]} vs {ovalue}"
            )
            assert torch.equal(active_local_ids.cpu(), oactive_action_ids.cpu()), "Active IDs mismatch"

            venv.step([int(b_action[0].item())])
    finally:
        venv.close()

    return {
        "verified_steps": num_steps,
        "mean_latency_ms": float(sum(latencies_ms) / max(1, len(latencies_ms))),
        "side": md["side"],
        "version": md["version"],
    }


def save_and_install_onnx(
    onnx_bytes: bytes,
    output_path: str,
    install_to_vcmi_mods: bool = True,
    vcmi_model_name: str | None = None,
    update_mmai_settings: bool = False,
) -> dict[str, str]:
    """Atomically write ONNX file and optionally install into VCMI's MMAI/models & SAVES/ai_models folders."""
    output_path = os.path.abspath(output_path)
    atomic_write_bytes(output_path, onnx_bytes)
    result = {"onnx_path": output_path}

    if install_to_vcmi_mods:
        fname = vcmi_model_name or os.path.basename(output_path)
        if not fname.endswith(".onnx"):
            fname += ".onnx"

        os.makedirs(VCMI_MMAI_MODELS_DIR, exist_ok=True)
        mod_dst = os.path.join(VCMI_MMAI_MODELS_DIR, fname)
        if os.path.abspath(mod_dst) != output_path:
            tmp_dst = f"{mod_dst}.tmp.{os.getpid()}"
            shutil.copy2(output_path, tmp_dst)
            os.replace(tmp_dst, mod_dst)

        os.makedirs(VCMI_SAVES_MODELS_DIR, exist_ok=True)
        cfg_dst = os.path.join(VCMI_SAVES_MODELS_DIR, fname)
        if os.path.abspath(cfg_dst) != output_path:
            tmp_cfg = f"{cfg_dst}.tmp.{os.getpid()}"
            shutil.copy2(output_path, tmp_cfg)
            os.replace(tmp_cfg, cfg_dst)

        result["vcmi_mod_path"] = mod_dst
        result["vcmi_cli_resource_key"] = f"SAVES/ai_models/{fname}"

        if update_mmai_settings:
            settings_path = os.path.join(os.path.dirname(VCMI_MMAI_MODELS_DIR), "config", "mmai-settings.json")
            if os.path.isfile(settings_path):
                with open(settings_path, "r", encoding="utf-8") as f:
                    settings = json.load(f)
                settings["models"]["attacker"] = fname
                settings["models"]["defender"] = fname
                atomic_write_bytes(settings_path, (json.dumps(settings, indent=2) + "\n").encode("utf-8"))
                result["updated_mmai_settings"] = settings_path

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export v15 checkpoint (EHGT or GNN) to VCMI-compatible ONNX")
    parser.add_argument("--config", required=True, help="Path to config.json")
    parser.add_argument("--weights", required=True, help="Path to model_weights.pt")
    parser.add_argument("--output", required=True, help="Destination .onnx file path")
    parser.add_argument("--vcmi-name", default=None, help="Optional filename inside Mods/mmai/models/")
    parser.add_argument("--no-install-vcmi", action="store_true", help="Do not copy to Mods/mmai/models/")
    parser.add_argument("--update-mmai-settings", action="store_true", help="Point mmai-settings.json to this model")
    parser.add_argument("--verify-steps", type=int, default=8, help="Number of VCMI steps to verify (0 to skip)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    policy_model = extract_policy_gnn_from_weights(cfg, args.weights)

    from training.config import make_base_env_kwargs
    from training.worker_venv import FaultTolerantVcmiVecEnv

    cfg_ignored = (
        cfg.get("train", {})
        .get("env_metas", [{}])[0]
        .get("kwargs", {})
        .get("ignored_edges", None)
    )
    env_spec = dict(
        make_base_env_kwargs(mapname="gym/A1.vmap", role="attacker", swap_sides=1, ignored_edges=cfg_ignored),
        opponent="BattleAI",
    )
    venv = FaultTolerantVcmiVecEnv([env_spec], base_seed=7)
    try:
        sample_hdata = venv.current_hdata_list[0].clone().cpu()
    finally:
        venv.close()

    onnx_bytes = export_policy_to_onnx_bytes(policy_model, cfg, sample_hdata)
    info = save_and_install_onnx(
        onnx_bytes=onnx_bytes,
        output_path=args.output,
        install_to_vcmi_mods=not args.no_install_vcmi,
        vcmi_model_name=args.vcmi_name,
        update_mmai_settings=args.update_mmai_settings,
    )
    print(f"[ONNX Export] Saved: {info}")

    if args.verify_steps > 0:
        vstats = verify_onnx_bytes_on_env(policy_model, cfg, onnx_bytes, num_steps=args.verify_steps)
        print(f"[ONNX Verify] OK: {vstats}")


if __name__ == "__main__":
    main()
