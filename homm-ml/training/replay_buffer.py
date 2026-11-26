"""RAM Experience Replay Ring Buffer for HoMM3 Battle Graphs (`HeteroData`).

Designed for machines with abundant host RAM (123 GiB):
- Stores up to `capacity` pre-unpacked CPU `HeteroData` battle states per Learner rank
  (`24,576` graphs/rank = `49,152` states globally ≈ `15 GB` total RAM, leaving >75 GiB free).
- Enables Elastic Off-Policy Value Replay (Smooth-L1 / MSE against GAE returns) whenever
  the GPU Learners finish their fresh PPO update before the next async CPU rollout batch arrives,
  plus diverse recent-state sampling for PPG KL-protected policy distillation.
"""

from __future__ import annotations

import random
import torch
from torch_geometric.data import Batch, HeteroData

from rl.v15.gnn_model import add_action_active_local_ids


def clone_graph_for_replay(g: HeteroData) -> HeteroData:
    """Create a compact, detached CPU `HeteroData` copy suitable for long-lived RAM ring storage."""
    out = HeteroData()
    out.ep_return = g.ep_return.detach().float().cpu().clone()
    out.value = g.value.detach().float().cpu().clone()
    out.active_action_ids = g.active_action_ids.detach().cpu().clone()
    out.num_active_actions = int(g.num_active_actions)
    out.total_edges = int(getattr(g, "total_edges", 0))

    for nt in g.node_types:
        out[nt].x = g[nt].x.detach().cpu().clone()

    for et in g.edge_types:
        out[et].edge_index = g[et].edge_index.detach().cpu().clone()
        ea = getattr(g[et], "edge_attr", None)
        if ea is not None:
            out[et].edge_attr = ea.detach().cpu().clone()

    return out


class GraphReplayBuffer:
    """Fixed-capacity ring buffer of CPU `HeteroData` battle states."""

    def __init__(self, capacity: int):
        assert capacity > 0
        self.capacity = int(capacity)
        self._storage: list[HeteroData] = []
        self._pos = 0

    def __len__(self) -> int:
        return len(self._storage)

    def add_batch(self, graphs: list[HeteroData], take_ownership: bool = False) -> None:
        for g in graphs:
            item = g if take_ownership else clone_graph_for_replay(g)
            if len(self._storage) < self.capacity:
                self._storage.append(item)
            else:
                self._storage[self._pos] = item
            self._pos = (self._pos + 1) % self.capacity

    def sample_microbatches(
        self,
        num_graphs: int,
        max_microbatch_graphs: int,
        max_microbatch_edges: int,
        rng: random.Random,
        recent_window: int | None = None,
    ) -> list[Batch]:
        """Sample `num_graphs` states and pack them into edge/graph-bounded PyG `Batch`es."""
        size = len(self._storage)
        if size == 0:
            return []

        k = min(size, int(num_graphs))
        if recent_window is not None and 0 < recent_window < size:
            # Sample from the most recently inserted `recent_window` items in the ring
            valid_indices = [(self._pos - 1 - i) % size for i in range(recent_window)]
            chosen = rng.sample(valid_indices, min(k, len(valid_indices)))
        else:
            chosen = rng.sample(range(size), k)

        batches: list[Batch] = []
        cur_chunk: list[HeteroData] = []
        cur_edges = 0

        def flush(chunk: list[HeteroData]) -> None:
            if not chunk:
                return
            b = Batch.from_data_list(chunk)
            add_action_active_local_ids(b)
            if torch.cuda.is_available():
                try:
                    b = b.pin_memory()
                except Exception:
                    pass
            batches.append(b)

        for idx in chosen:
            g = self._storage[idx]
            ge = int(getattr(g, "total_edges", 0))
            if cur_chunk and (len(cur_chunk) >= max_microbatch_graphs or (cur_edges + ge) > max_microbatch_edges):
                flush(cur_chunk)
                cur_chunk = []
                cur_edges = 0
            cur_chunk.append(g)
            cur_edges += ge

        flush(cur_chunk)
        return batches
