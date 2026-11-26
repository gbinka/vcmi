"""Entity-Hex Graph Transformer (`EHGT`) for HoMM3 Battle AI (`v15` schema).

Architecture highlights:
1. Tactical Entity-Hex Relational Stem (2 gated scatter-add layers on ~1,100 entity/hex edges ONLY):
   Fuses exact C++ tactical precomputations (`MeleeDmg`, `ShootDmg`, `ActsBefore`, `Blocks`,
   `Occupies`/`OccupiedBy`, `Owns`/`OwnedBy`, and 6-directional `Hex Adjacent Hex`) into
   `Player (2)`, `Hex (165)`, and `Unit (N_u)` representations without touching the ~15k Action edges.
2. Deep Global Entity-Hex Transformer Backbone (`L=6` Pre-LN Multi-Head Attention + GELU FFN layers):
   Operates over `[Global(1), Player(2), Hex(165), Unit(N_u)]` (~185 tokens/battle) using Ampere
   Flash/Memory-Efficient SDPA in `bfloat16`, giving every unit and hex global visibility across the
   entire 11x15 battlefield in every layer.
3. Relational Action Aggregator + Intra-Candidate Self-Attention Policy Head:
   Gathers post-Transformer unit & hex embeddings across all 9 action-entity relations
   (`By`, `EndsAt`, `Blocks`, `IsMeleedBy`, `IsShotBy`, `BecomesMeleeThreatAfter`,
   `BecomesShootThreatAfter`, `BecomesMeleeTargetAfter`, `BecomesShootTargetAfter`), selects ONLY
   legal `active_action_ids` (~40 actions), runs 1 Candidate Self-Attention layer so legal moves
   directly compare relative tactical value against each other, and outputs action logits.
4. Symmetric Dual-Player + Global Critic Head:
   Predicts state value from `[z_Global, z_Player_left, z_Player_right]` (`3 * d_model`).
5. 100% C++ `libMMAI.so` ONNX v15 compatible (`ExportableEHGTModel`, opset 18, `atol < 1e-4`).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch

from rl.v15.gnn_model import GNNModel


ENTITY_HEX_RELATIONS: tuple[tuple[str, str, str], ...] = (
    ("Player", "Owns", "Unit"),
    ("Unit", "OwnedBy", "Player"),
    ("Hex", "Adjacent", "Hex"),
    ("Unit", "ActsBefore", "Unit"),
    ("Unit", "MeleeDmg", "Unit"),
    ("Unit", "ShootDmg", "Unit"),
    ("Unit", "Blocks", "Unit"),
    ("Unit", "Occupies", "Hex"),
    ("Hex", "OccupiedBy", "Unit"),
)

# Relations where Action is edge_index[0] (src=Action, dst=Entity -> gather Entity into Action[src])
ACTION_AS_SRC_RELATIONS: tuple[tuple[str, str, str], ...] = (
    ("Action", "By", "Unit"),
    ("Action", "EndsAt", "Hex"),
    ("Action", "Blocks", "Unit"),
)

# Relations where Action is edge_index[1] (src=Entity, dst=Action -> gather Entity into Action[dst])
ACTION_AS_DST_RELATIONS: tuple[tuple[str, str, str], ...] = (
    ("Unit", "IsMeleedBy", "Action"),
    ("Unit", "IsShotBy", "Action"),
    ("Unit", "BecomesMeleeThreatAfter", "Action"),
    ("Unit", "BecomesShootThreatAfter", "Action"),
    ("Unit", "BecomesMeleeTargetAfter", "Action"),
    ("Unit", "BecomesShootTargetAfter", "Action"),
)


def _edge_key_name(et: tuple[str, str, str]) -> str:
    return f"{et[0]}__{et[1]}__{et[2]}"


class GatedEdgeMessage(nn.Module):
    """Relation-specific gated message passing using pure `index_select` + `scatter_add_` (ONNX-native)."""

    def __init__(self, d_model: int, edge_dim: int):
        super().__init__()
        self.d_model = int(d_model)
        self.edge_dim = int(edge_dim)
        self.lin_msg = nn.Linear(d_model, d_model)
        self.lin_gate_src = nn.Linear(d_model, d_model)
        self.lin_gate_dst = nn.Linear(d_model, d_model)
        if self.edge_dim > 0:
            self.lin_edge_msg = nn.Linear(self.edge_dim, d_model, bias=False)
            self.lin_edge_gate = nn.Linear(self.edge_dim, d_model, bias=False)
        else:
            self.lin_edge_msg = None
            self.lin_edge_gate = None

    def forward(
        self,
        x_neighbor: torch.Tensor,
        x_target: torch.Tensor,
        neighbor_idx: torch.Tensor,
        target_idx: torch.Tensor,
        edge_attr: torch.Tensor | None,
    ) -> torch.Tensor:
        num_target = x_target.size(0)
        n_idx = neighbor_idx.to(torch.int64)
        t_idx = target_idx.to(torch.int64)

        msg = self.lin_msg(x_neighbor).index_select(0, n_idx)
        gate = self.lin_gate_src(x_neighbor).index_select(0, n_idx) + self.lin_gate_dst(x_target).index_select(0, t_idx)

        if self.lin_edge_msg is not None and self.lin_edge_gate is not None and edge_attr is not None:
            ea = edge_attr.to(dtype=x_neighbor.dtype)
            msg = msg + self.lin_edge_msg(ea)
            gate = gate + self.lin_edge_gate(ea)

        weighted = F.gelu(msg) * torch.sigmoid(gate)
        out = torch.zeros((num_target, self.d_model), device=x_target.device, dtype=weighted.dtype)
        out.scatter_add_(0, t_idx[:, None].expand(-1, self.d_model), weighted)
        return out


class EntityHexStemLayer(nn.Module):
    """Single tactical relational fusion pass over `{Player, Unit, Hex}` edges."""

    def __init__(self, d_model: int, active_relations: list[tuple[tuple[str, str, str], int]]):
        super().__init__()
        self.active_relations = list(active_relations)
        self.convs = nn.ModuleDict({
            _edge_key_name(et): GatedEdgeMessage(d_model, edim)
            for et, edim in self.active_relations
        })
        self.norms = nn.ModuleDict({
            nt: nn.LayerNorm(d_model) for nt in ("Player", "Unit", "Hex")
        })
        self.ffns = nn.ModuleDict({
            nt: nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            for nt in ("Player", "Unit", "Hex")
        })
        self.post_norms = nn.ModuleDict({
            nt: nn.LayerNorm(d_model) for nt in ("Player", "Unit", "Hex")
        })

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor | None],
    ) -> dict[str, torch.Tensor]:
        agg: dict[str, torch.Tensor | None] = {"Player": None, "Unit": None, "Hex": None}
        for et, edim in self.active_relations:
            if et not in edge_index_dict:
                continue
            ei = edge_index_dict[et]
            ea = edge_attr_dict.get(et) if edim > 0 else None
            src_nt, _, dst_nt = et
            conv = self.convs[_edge_key_name(et)]
            delta = conv(x_dict[src_nt], x_dict[dst_nt], ei[0], ei[1], ea)
            agg[dst_nt] = delta if agg[dst_nt] is None else (agg[dst_nt] + delta)

        out = {"Global": x_dict["Global"]}
        for nt in ("Player", "Unit", "Hex"):
            h = x_dict[nt]
            if agg[nt] is not None:
                h = self.norms[nt](h + agg[nt])
            else:
                h = self.norms[nt](h)
            out[nt] = self.post_norms[nt](h + self.ffns[nt](h))
        return out


class PreLNTransformerLayer(nn.Module):
    """Pre-LayerNorm Multi-Head Self-Attention + GELU FFN with exact PyTorch SDPA & ONNX parity."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int):
        super().__init__()
        assert d_model % nhead == 0, f"d_model ({d_model}) must be divisible by nhead ({nhead})"
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, S, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        attn_mask = key_valid_mask[:, None, None, :] if key_valid_mask is not None else None
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x

    def forward_onnx_unmasked(self, x: torch.Tensor) -> torch.Tensor:
        """Exact single-graph (`B=1`, all tokens valid) attention using pure ONNX opset 18 primitives."""
        bsz, seqlen, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class TacticalActionDecoder(nn.Module):
    """Fuses post-Transformer Unit/Hex/Global embeddings into legal Actions + 1 Candidate Attention pass."""

    def __init__(
        self,
        action_in_dim: int,
        d_model: int,
        nhead: int,
        src_relations: list[tuple[tuple[str, str, str], int]],
        dst_relations: list[tuple[tuple[str, str, str], int]],
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.src_relations = list(src_relations)
        self.dst_relations = list(dst_relations)

        self.act_base = nn.Linear(action_in_dim, d_model)
        self.global_ctx = nn.Linear(d_model, d_model, bias=False)

        self.src_convs = nn.ModuleDict({
            _edge_key_name(et): GatedEdgeMessage(d_model, edim)
            for et, edim in self.src_relations
        })
        self.dst_convs = nn.ModuleDict({
            _edge_key_name(et): GatedEdgeMessage(d_model, edim)
            for et, edim in self.dst_relations
        })

        self.pre_cand_norm = nn.LayerNorm(d_model)
        self.cand_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.cand_attn = PreLNTransformerLayer(d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model)

    def aggregate_all_actions(
        self,
        x_action_raw: torch.Tensor,
        z_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor | None],
    ) -> torch.Tensor:
        h_act = self.act_base(x_action_raw)
        agg: torch.Tensor | None = None

        # Relations `(Action, rel, Entity)`: neighbor is `ei[1]` (Entity), target is `ei[0]` (Action)
        for et, edim in self.src_relations:
            if et not in edge_index_dict:
                continue
            ei = edge_index_dict[et]
            ea = edge_attr_dict.get(et) if edim > 0 else None
            _, _, ent_nt = et
            delta = self.src_convs[_edge_key_name(et)](z_dict[ent_nt], h_act, ei[1], ei[0], ea)
            agg = delta if agg is None else (agg + delta)

        # Relations `(Entity, rel, Action)`: neighbor is `ei[0]` (Entity), target is `ei[1]` (Action)
        for et, edim in self.dst_relations:
            if et not in edge_index_dict:
                continue
            ei = edge_index_dict[et]
            ea = edge_attr_dict.get(et) if edim > 0 else None
            ent_nt, _, _ = et
            delta = self.dst_convs[_edge_key_name(et)](z_dict[ent_nt], h_act, ei[0], ei[1], ea)
            agg = delta if agg is None else (agg + delta)

        return h_act if agg is None else (h_act + agg)

    def forward_active_batched(
        self,
        h_all_actions: torch.Tensor,
        z_global: torch.Tensor,
        active_global_ids: torch.Tensor,
        active_batch_index: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        h_active = h_all_actions.index_select(0, active_global_ids) + self.global_ctx(z_global).index_select(0, active_batch_index)
        h_active = self.pre_cand_norm(h_active)
        h_active = h_active + self.cand_mlp(h_active)

        n_act = h_active.size(0)
        device = h_active.device
        counts = torch.bincount(active_batch_index, minlength=batch_size)
        max_a = max(1, int(counts.max().item()))
        local_pos = torch.arange(n_act, device=device) - torch.repeat_interleave(
            torch.cumsum(counts, dim=0) - counts, counts
        )

        act_pad = h_active.new_zeros((batch_size, max_a, self.d_model))
        act_mask = torch.zeros((batch_size, max_a), dtype=torch.bool, device=device)
        act_pad[active_batch_index, local_pos] = h_active
        act_mask[active_batch_index, local_pos] = True

        act_pad = self.cand_attn(act_pad, act_mask)
        return act_pad[active_batch_index, local_pos]

    def forward_active_single_onnx(
        self,
        h_all_actions: torch.Tensor,
        z_global_single: torch.Tensor,
        active_action_ids: torch.Tensor,
    ) -> torch.Tensor:
        h_active = h_all_actions.index_select(0, active_action_ids) + self.global_ctx(z_global_single)
        h_active = self.pre_cand_norm(h_active)
        h_active = h_active + self.cand_mlp(h_active)
        return self.cand_attn.forward_onnx_unmasked(h_active.unsqueeze(0)).squeeze(0)


class EHGTModel(nn.Module):
    """Drop-in replacement for `GNNModel` using the Entity-Hex Graph Transformer architecture."""

    NUM_HEXES = 165

    def __init__(self, node_types: dict[str, Any], edge_types: dict[tuple[str, str, str], Any], config: dict[str, Any]):
        super().__init__()
        self.node_types = node_types
        self.edge_types = edge_types

        d_model = int(config.get("d_model", 256))
        nhead = int(config.get("nhead", 8))
        num_stem_layers = int(config.get("stem_layers", 2))
        num_tf_layers = int(config.get("transformer_layers", 6))
        dim_ff = int(config.get("dim_feedforward", 3 * d_model))
        policy_hid = int(config.get("policy_head_hidden_channels", d_model))
        value_hid = int(config.get("value_head_hidden_channels", d_model))

        self.d_model = d_model
        self.node_order = list(node_types.keys())
        self.edge_order = list(edge_types.keys())

        # 1. Per-type initial input encoders + learned token-type & canonical hex embeddings
        self.enc_global = nn.Sequential(
            nn.Linear(int(node_types["Global"]["size"]), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.enc_player = nn.Sequential(
            nn.Linear(int(node_types["Player"]["size"]), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.enc_unit = nn.Sequential(
            nn.Linear(int(node_types["Unit"]["size"]), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.enc_hex = nn.Sequential(
            nn.Linear(int(node_types["Hex"]["size"]), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self.type_emb = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.hex_pos_emb = nn.Parameter(torch.randn(self.NUM_HEXES, d_model) * 0.02)

        # 2. Tactical Entity-Hex Relational Stem
        eh_rels = [(et, int(edge_types[et]["size"])) for et in ENTITY_HEX_RELATIONS if et in edge_types]
        self.stem_layers = nn.ModuleList([
            EntityHexStemLayer(d_model=d_model, active_relations=eh_rels)
            for _ in range(num_stem_layers)
        ])

        # 3. Deep Global Entity-Hex Transformer
        self.tf_layers = nn.ModuleList([
            PreLNTransformerLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_ff)
            for _ in range(num_tf_layers)
        ])
        self.tf_final_norm = nn.LayerNorm(d_model)

        # 4. Action Decoder + Heads
        src_rels = [(et, int(edge_types[et]["size"])) for et in ACTION_AS_SRC_RELATIONS if et in edge_types]
        dst_rels = [(et, int(edge_types[et]["size"])) for et in ACTION_AS_DST_RELATIONS if et in edge_types]
        self.action_decoder = TacticalActionDecoder(
            action_in_dim=int(node_types["Action"]["size"]),
            d_model=d_model,
            nhead=nhead,
            src_relations=src_rels,
            dst_relations=dst_rels,
        )

        self.policy_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, policy_hid),
            nn.GELU(),
            nn.Linear(policy_hid, 1),
        )

        self.value_head = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, value_hid),
            nn.GELU(),
            nn.Linear(value_hid, value_hid),
            nn.GELU(),
            nn.Linear(value_hid, 1),
        )

    def encode_backbone(self, hdata: Batch) -> dict[str, torch.Tensor]:
        """Run Relational Stem + 6-layer Global Entity-Hex Transformer on a PyG `Batch`."""
        bsz = int(hdata.num_graphs)
        d = self.d_model
        device = hdata["Global"].x.device

        h_global = self.enc_global(hdata["Global"].x) + self.type_emb[0]
        h_player = self.enc_player(hdata["Player"].x) + self.type_emb[1]
        h_hex = (
            self.enc_hex(hdata["Hex"].x).view(bsz, self.NUM_HEXES, d)
            + self.hex_pos_emb.unsqueeze(0)
            + self.type_emb[2]
        ).view(bsz * self.NUM_HEXES, d)
        h_unit = self.enc_unit(hdata["Unit"].x) + self.type_emb[3]

        x_dict = {"Global": h_global, "Player": h_player, "Hex": h_hex, "Unit": h_unit}
        ei_dict = hdata.edge_index_dict
        ea_dict = getattr(hdata, "edge_attr_dict", {}) or {}

        for stem in self.stem_layers:
            x_dict = stem(x_dict, ei_dict, ea_dict)

        # Pack `[Global(1), Player(2), Hex(165), Unit_padded(max_u)]` into `(B, 168 + max_u, D)`
        unit_batch = hdata["Unit"].batch
        n_units_total = x_dict["Unit"].size(0)
        counts_u = torch.bincount(unit_batch, minlength=bsz)
        max_u = int(counts_u.max().item()) if n_units_total > 0 else 0

        fixed_tokens = torch.cat(
            [
                x_dict["Global"].view(bsz, 1, d),
                x_dict["Player"].view(bsz, 2, d),
                x_dict["Hex"].view(bsz, self.NUM_HEXES, d),
            ],
            dim=1,
        )  # (B, 168, D)

        if max_u > 0:
            local_u = torch.arange(n_units_total, device=device) - torch.repeat_interleave(
                torch.cumsum(counts_u, dim=0) - counts_u, counts_u
            )
            unit_pad = fixed_tokens.new_zeros((bsz, max_u, d))
            unit_mask = torch.zeros((bsz, max_u), dtype=torch.bool, device=device)
            unit_pad[unit_batch, local_u] = x_dict["Unit"]
            unit_mask[unit_batch, local_u] = True
            tokens = torch.cat([fixed_tokens, unit_pad], dim=1)
            valid_mask = torch.cat(
                [torch.ones((bsz, 1 + 2 + self.NUM_HEXES), dtype=torch.bool, device=device), unit_mask],
                dim=1,
            )
        else:
            local_u = None
            tokens = fixed_tokens
            valid_mask = None

        for tf in self.tf_layers:
            tokens = tf(tokens, valid_mask)
        tokens = self.tf_final_norm(tokens)

        z_global = tokens[:, 0, :]
        z_player = tokens[:, 1:3, :].contiguous().view(bsz * 2, d)
        z_hex = tokens[:, 3 : 3 + self.NUM_HEXES, :].contiguous().view(bsz * self.NUM_HEXES, d)
        if max_u > 0 and local_u is not None:
            z_unit = tokens[:, 3 + self.NUM_HEXES :, :][unit_batch, local_u]
        else:
            z_unit = x_dict["Unit"]

        return {
            "Global": z_global,
            "Player": z_player,
            "Hex": z_hex,
            "Unit": z_unit,
        }

    def _forward_value(self, z_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        bsz = z_dict["Global"].size(0)
        v_in = torch.cat([z_dict["Global"], z_dict["Player"].view(bsz, 2 * self.d_model)], dim=-1)
        return self.value_head(v_in)

    def _get_active_logits(self, z_dict: dict[str, torch.Tensor], hdata: Batch):
        ei_dict = hdata.edge_index_dict
        ea_dict = getattr(hdata, "edge_attr_dict", {}) or {}
        h_all_actions = self.action_decoder.aggregate_all_actions(
            x_action_raw=hdata["Action"].x,
            z_dict=z_dict,
            edge_index_dict=ei_dict,
            edge_attr_dict=ea_dict,
        )
        active_global_ids = hdata["Action"].active_global_ids
        active_batch_index = hdata["Action"].active_batch_index
        active_local_action_ids = hdata["Action"].active_local_action_ids
        batch_size = int(hdata.num_graphs)

        h_active = self.action_decoder.forward_active_batched(
            h_all_actions=h_all_actions,
            z_global=z_dict["Global"],
            active_global_ids=active_global_ids,
            active_batch_index=active_batch_index,
            batch_size=batch_size,
        )
        active_logits = self.policy_head(h_active).squeeze(-1)
        return active_logits, active_batch_index, active_local_action_ids, batch_size

    def _forward_policy(self, z_dict: dict[str, torch.Tensor], hdata: Batch, b_action=None, deterministic: bool = False):
        active_logits, active_batch_index, active_local_action_ids, batch_size = self._get_active_logits(z_dict, hdata)
        return GNNModel.process_flat_logits(
            active_logits=active_logits,
            active_batch_index=active_batch_index,
            active_local_action_ids=active_local_action_ids,
            batch_size=batch_size,
            b_action=b_action,
            deterministic=deterministic,
        )

    def forward(self, hdata: Batch, b_action=None, deterministic: bool = False):
        z_dict = self.encode_backbone(hdata)
        b_value = self._forward_value(z_dict)
        b_action, b_logprob, b_entropy = self._forward_policy(z_dict, hdata, b_action=b_action, deterministic=deterministic)
        return b_value, b_action, b_logprob, b_entropy

    def forward_value(self, hdata: Batch) -> torch.Tensor:
        z_dict = self.encode_backbone(hdata)
        return self._forward_value(z_dict)

    def forward_policy(self, hdata: Batch, b_action=None, deterministic: bool = False):
        z_dict = self.encode_backbone(hdata)
        return self._forward_policy(z_dict, hdata, b_action=b_action, deterministic=deterministic)


def orthogonal_init_ehgt(model: EHGTModel) -> None:
    """Clean RL orthogonal/scaled initialization for stable Transformer + PPO training."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=1.0)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
    # Scale down Transformer residual output projections by 1/sqrt(2*L) (GPT-2 / DeepNorm style)
    num_layers = max(1, len(model.tf_layers))
    res_scale = 1.0 / math.sqrt(2.0 * num_layers)
    for tf in model.tf_layers:
        nn.init.orthogonal_(tf.out_proj.weight, gain=res_scale)
        last_ff = tf.ffn[-1]
        if isinstance(last_ff, nn.Linear):
            nn.init.orthogonal_(last_ff.weight, gain=res_scale)
    # Near-uniform initial policy exploration
    last_pol = model.policy_head[-1]
    if isinstance(last_pol, nn.Linear):
        nn.init.orthogonal_(last_pol.weight, gain=0.01)
    # Unit-gain value head
    last_val = model.value_head[-1]
    if isinstance(last_val, nn.Linear):
        nn.init.orthogonal_(last_val.weight, gain=1.0)


class DNAEHGTModel(nn.Module):
    """Dual Network Architecture (`model_policy` + `model_value`) with `EHGTModel` backbones."""

    def __init__(self, node_types: dict, edge_types: dict, model_cfg: dict, device: torch.device):
        super().__init__()
        self.model_policy = EHGTModel(node_types, edge_types, model_cfg)
        self.model_value = EHGTModel(node_types, edge_types, model_cfg)
        orthogonal_init_ehgt(self.model_policy)
        orthogonal_init_ehgt(self.model_value)
        self.device = device
        self.to(device)


class PPOEHGTModel(nn.Module):
    """Shared-backbone `EHGTModel` Actor-Critic."""

    def __init__(self, node_types: dict, edge_types: dict, model_cfg: dict, device: torch.device):
        super().__init__()
        self.model = EHGTModel(node_types, edge_types, model_cfg)
        orthogonal_init_ehgt(self.model)
        self.device = device
        self.to(device)


class ExportableEHGTModel(nn.Module):
    """ONNX opset 18 wrapper matching C++ `MMAI::BAI::V15::NNModel` input/output contract 1:1."""

    def __init__(self, src_model: EHGTModel, side_int: int = 2):
        super().__init__()
        m = copy.deepcopy(src_model).cpu().eval()
        self.core = m
        self.node_order = list(m.node_order)
        self.edge_order = list(m.edge_order)
        self.edge_attr_dims = [int(m.edge_types[et]["size"]) for et in self.edge_order]

        self.idx_global = self.node_order.index("Global")
        self.idx_player = self.node_order.index("Player")
        self.idx_unit = self.node_order.index("Unit")
        self.idx_hex = self.node_order.index("Hex")
        self.idx_action = self.node_order.index("Action")

        # Precompute flat-edge position indices for the relations actually used by stem & action decoder
        self.edge_pos_map = {et: i for i, et in enumerate(self.edge_order)}
        self.register_buffer("version", torch.tensor([15], dtype=torch.int32), persistent=False)
        self.register_buffer("side", torch.tensor([side_int], dtype=torch.int32), persistent=False)

    def _slice_edges(
        self,
        edge_index_flat: torch.Tensor,
        edge_attr_flat: torch.Tensor,
        edge_lengths: torch.Tensor,
    ) -> tuple[dict[tuple[str, str, str], torch.Tensor], dict[tuple[str, str, str], torch.Tensor | None]]:
        lens = edge_lengths.to(torch.int64)
        ends = torch.cumsum(lens, dim=0)
        starts = ends - lens

        ei_dict: dict[tuple[str, str, str], torch.Tensor] = {}
        ea_dict: dict[tuple[str, str, str], torch.Tensor | None] = {}
        for i, et in enumerate(self.edge_order):
            s = starts[i]
            e = ends[i]
            ei_dict[et] = edge_index_flat[:, s:e]
            edim = self.edge_attr_dims[i]
            ea_dict[et] = edge_attr_flat[s:e, :edim] if edim > 0 else None
        return ei_dict, ea_dict

    def forward(self, *args):
        n_nt = len(self.node_order)
        x_by_type = list(args[:n_nt])
        edge_index_flat = args[n_nt]
        edge_attr_flat = args[n_nt + 1]
        edge_lengths = args[n_nt + 2]
        active_action_ids = args[n_nt + 3].to(torch.int64)

        m = self.core
        d = m.d_model

        x_global = x_by_type[self.idx_global]
        x_player = x_by_type[self.idx_player]
        x_unit = x_by_type[self.idx_unit]
        x_hex = x_by_type[self.idx_hex]
        x_action = x_by_type[self.idx_action]

        h_global = m.enc_global(x_global) + m.type_emb[0]
        h_player = m.enc_player(x_player) + m.type_emb[1]
        h_hex = m.enc_hex(x_hex) + m.hex_pos_emb + m.type_emb[2]
        h_unit = m.enc_unit(x_unit) + m.type_emb[3]

        ei_dict, ea_dict = self._slice_edges(edge_index_flat, edge_attr_flat, edge_lengths)
        x_dict = {"Global": h_global, "Player": h_player, "Hex": h_hex, "Unit": h_unit}
        for stem in m.stem_layers:
            x_dict = stem(x_dict, ei_dict, ea_dict)

        tokens = torch.cat(
            [
                x_dict["Global"].view(1, 1, d),
                x_dict["Player"].view(1, 2, d),
                x_dict["Hex"].view(1, m.NUM_HEXES, d),
                x_dict["Unit"].unsqueeze(0),
            ],
            dim=1,
        )
        for tf in m.tf_layers:
            tokens = tf.forward_onnx_unmasked(tokens)
        tokens = m.tf_final_norm(tokens)

        z_global = tokens[:, 0, :]  # (1, D)
        z_player = tokens[0, 1:3, :]  # (2, D)
        z_hex = tokens[0, 3 : 3 + m.NUM_HEXES, :]  # (165, D)
        z_unit = tokens[0, 3 + m.NUM_HEXES :, :]  # (N_u, D)
        z_dict = {"Global": z_global, "Player": z_player, "Hex": z_hex, "Unit": z_unit}

        v_in = torch.cat([z_global, z_player.reshape(1, 2 * d)], dim=-1)
        value = m.value_head(v_in)[0]

        h_all_actions = m.action_decoder.aggregate_all_actions(
            x_action_raw=x_action,
            z_dict=z_dict,
            edge_index_dict=ei_dict,
            edge_attr_dict=ea_dict,
        )
        h_active = m.action_decoder.forward_active_single_onnx(
            h_all_actions=h_all_actions,
            z_global_single=z_global,
            active_action_ids=active_action_ids,
        )
        active_logits = m.policy_head(h_active).squeeze(-1)
        active_probs = active_logits.softmax(dim=0)
        action = active_action_ids[active_logits.argmax(dim=0)]
        return action, active_probs, value, active_action_ids
