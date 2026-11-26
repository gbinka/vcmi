"""HoMM3 Battle Simulation, Tournament Benchmark & Visual Replay Tool (`v15` EHGT & GNN).

Modes:
1. `--mode benchmark`:
   Runs parallel multi-worker battle simulations against StupidAI, BattleAI, VIPBot, HARBot,
   official `vcmi_gym_v21` (`pdpspars` + `zvyspars`), `vcmi_gym_v11` (`nkjrmrsq` + `tukbajrv`),
   or any `SAVES/ai_models/*.onnx` checkpoint (both Attacker & Defender sides, optional `--mirror-armies`).
2. `--mode replay`:
   Plays and records detailed turn-by-turn ANSI battlefield replays (with chosen action type,
   policy confidence, and value estimate) to stdout and/or a file.
3. `--mode vcmi-cli`:
   Executes native C++ `mlclient-cli --headless` using `MMAI_MODEL` (`libMMAI.so` + `onnxruntime-cpp`)
   against built-in bots or self-play (`MMAI_MODEL vs MMAI_MODEL`) to verify production C++ inference.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

HOMM_ROOT = os.environ.get("HOMM_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VCMI_GYM_ROOT = os.environ.get("VCMI_GYM_ROOT") or os.path.join(HOMM_ROOT, "vcmi-gym")
MLCLIENT_BIN = os.path.join(VCMI_GYM_ROOT, "vcmi", "rel", "bin", "mlclient-cli")
VCMI_BIN_DIR = os.path.join(VCMI_GYM_ROOT, "vcmi", "rel", "bin")

for _p in (HOMM_ROOT, VCMI_GYM_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

from rl.v15.gnn_model import add_action_active_local_ids  # noqa: E402
from training.config import make_base_env_kwargs  # noqa: E402
from training.ehgt_model import EHGTModel  # noqa: E402
from training.export_onnx import extract_policy_gnn_from_weights  # noqa: E402
from training.worker_venv import FaultTolerantVcmiVecEnv  # noqa: E402


OFFICIAL_MODEL_PAIRS: dict[str, tuple[str, str]] = {
    # (attacker_side0_onnx, defender_side1_onnx)
    "vcmi_gym_v21": (
        "SAVES/ai_models/attacker-pdpspars-202610132318.onnx",
        "SAVES/ai_models/defender-zvyspars-202610152155.onnx",
    ),
    "vcmi_gym_v10": (
        "SAVES/ai_models/attacker-nkjrmrsq-202509291846.onnx",
        "SAVES/ai_models/defender-tukbajrv-202509241418.onnx",
    ),
}


def _load_policy(config_path: str | None, weights_path: str | None, device: torch.device):
    if not weights_path or weights_path == "random":
        return None, None
    assert config_path and os.path.isfile(config_path), f"Missing --config for weights {weights_path}"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    policy = extract_policy_gnn_from_weights(cfg, weights_path).to(device).eval()
    return policy, cfg


def _build_opponent_specs(opp: str, args: argparse.Namespace, ignored_edges: list[list[str]] | None = None) -> list[dict[str, Any]]:
    base_kw = make_base_env_kwargs(
        mapname=args.map,
        role=args.role if args.role != "both" else "attacker",
        swap_sides=1 if args.role == "both" else 0,
        random_armies=not args.fixed_map_armies,
        town_chance=args.town_chance,
        warmachine_chance=args.warmachine_chance,
        mirror_armies=bool(args.mirror_armies),
        ignored_edges=ignored_edges,
    )

    if opp in OFFICIAL_MODEL_PAIRS:
        att_onnx, def_onnx = OFFICIAL_MODEL_PAIRS[opp]
        specs = []
        n_envs = max(2, int(args.num_envs)) if args.role == "both" else max(1, int(args.num_envs))
        for env_i in range(n_envs):
            kw_i = dict(base_kw)
            kw_i["opponent"] = "MMAI_MODEL"
            kw_i["swap_sides"] = 0  # Official vcmi-gym models are single-side (side=0 or side=1)
            if args.role == "attacker" or (args.role == "both" and env_i % 2 == 0):
                # Our agent is Attacker (side 0) -> opponent must be Defender (side 1)
                kw_i["role"] = "attacker"
                kw_i["opponent_model"] = def_onnx
            else:
                # Our agent is Defender (side 1) -> opponent must be Attacker (side 0)
                kw_i["role"] = "defender"
                kw_i["opponent_model"] = att_onnx
            specs.append(kw_i)
        return specs

    if opp.endswith(".onnx"):
        base_kw["opponent"] = "MMAI_MODEL"
        base_kw["opponent_model"] = opp
    else:
        base_kw["opponent"] = opp

    specs = []
    for env_i in range(args.num_envs):
        kw_i = dict(base_kw)
        if args.role == "both":
            kw_i["role"] = "attacker" if (env_i % 2 == 0) else "defender"
            kw_i["swap_sides"] = 1
        specs.append(kw_i)
    return specs


def _extract_cfg_ignored_edges(cfg: dict[str, Any] | None) -> list[list[str]] | None:
    if not cfg:
        return None
    specs = cfg.get("train", {}).get("env_specs_per_rank") or []
    if specs and "ignored_edges" in specs[0]:
        return specs[0]["ignored_edges"]
    metas = cfg.get("train", {}).get("env_metas") or []
    if metas and "ignored_edges" in metas[0].get("kwargs", {}):
        return metas[0]["kwargs"]["ignored_edges"]
    return None


def run_benchmark(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    policy, cfg = _load_policy(args.config, args.weights, device)
    cfg_ignored = _extract_cfg_ignored_edges(cfg)
    opponents = [o.strip() for o in args.opponents.split(",") if o.strip()]

    from vcmi_gym.envs.v15.pyconnector import ACTION_TYPES
    inv_action_types = {int(v): k for k, v in ACTION_TYPES.items()}

    results: dict[str, Any] = {}
    print(f"=== HoMM3 Battle Benchmark (device={device}, player={args.weights or 'random'}) ===")

    for opp in opponents:
        specs = _build_opponent_specs(opp, args, ignored_edges=cfg_ignored)
        venv = FaultTolerantVcmiVecEnv(env_specs=specs, base_seed=args.seed)

        episodes: list[dict] = []
        action_counter: Counter[str] = Counter()
        total_steps = 0
        t0 = time.perf_counter()

        try:
            with torch.inference_mode():
                while len(episodes) < args.episodes:
                    hlist = venv.current_hdata_list
                    if policy is None:
                        acts = [
                            int(g.active_action_ids[np.random.randint(0, len(g.active_action_ids))].item())
                            for g in hlist
                        ]
                    else:
                        b = Batch.from_data_list(hlist).to(device)
                        add_action_active_local_ids(b)
                        act_t, _, _ = policy.forward_policy(
                            b, deterministic=not args.stochastic
                        )
                        acts = [int(x) for x in act_t.cpu().tolist()]

                    for g, a_id in zip(hlist, acts):
                        act_x = g["Action"].x[a_id]
                        atype_idx = int(torch.argmax(act_x[: len(inv_action_types)]).item())
                        action_counter[inv_action_types.get(atype_idx, f"ACT_{atype_idx}")] += 1

                    _, _, _, ep_infos = venv.step(acts)
                    episodes.extend(ep_infos)
                    total_steps += len(acts)
        finally:
            venv.close()

        dt = time.perf_counter() - t0
        episodes = episodes[: args.episodes]
        winrate = float(np.mean([e["is_success"] for e in episodes]))
        att_eps = [e for e in episodes if e["side"] == 0]
        def_eps = [e for e in episodes if e["side"] == 1]
        net_val = float(np.mean([e["net_value"] for e in episodes]))
        avg_rounds = float(np.mean([e["round"] for e in episodes]))
        avg_len = float(np.mean([e["l"] for e in episodes]))
        tot_act = max(1, sum(action_counter.values()))
        act_dist = {k: round(100.0 * v / tot_act, 1) for k, v in sorted(action_counter.items())}

        row = {
            "opponent": opp,
            "episodes": len(episodes),
            "winrate_pct": round(100.0 * winrate, 2),
            "attacker_winrate_pct": round(100.0 * float(np.mean([e["is_success"] for e in att_eps])), 2) if att_eps else None,
            "defender_winrate_pct": round(100.0 * float(np.mean([e["is_success"] for e in def_eps])), 2) if def_eps else None,
            "net_army_value_mean": round(net_val, 2),
            "avg_rounds": round(avg_rounds, 2),
            "avg_steps_per_battle": round(avg_len, 2),
            "steps_per_sec": round(total_steps / max(1e-6, dt), 1),
            "elapsed_sec": round(dt, 2),
            "action_pct": act_dist,
        }
        results[opp] = row
        print(
            f"  vs {opp:<16} | {len(episodes):3d} battles | Winrate: {row['winrate_pct']:6.2f}% "
            f"(Att={row['attacker_winrate_pct']}%, Def={row['defender_winrate_pct']}%) | "
            f"NetVal: {row['net_army_value_mean']:+7.1f} | Rounds: {row['avg_rounds']:4.1f} | "
            f"{row['steps_per_sec']:5.0f} steps/s | Actions%: {act_dist}"
        )

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved benchmark JSON to {args.output_json}")
    return results


def run_replay(args: argparse.Namespace, device: torch.device) -> None:
    policy, cfg = _load_policy(args.config, args.weights, device)
    opp = args.opponents.split(",")[0].strip()
    specs = _build_opponent_specs(opp, args, ignored_edges=_extract_cfg_ignored_edges(cfg))[:1]
    venv = FaultTolerantVcmiVecEnv(env_specs=specs, base_seed=args.seed)

    lines_out: list[str] = []

    def emit(text: str) -> None:
        print(text)
        lines_out.append(text)

    try:
        with torch.inference_mode():
            for ep_idx in range(args.episodes):
                emit(f"\n{'=' * 72}\nBATTLE REPLAY #{ep_idx + 1} (vs {opp}, map={args.map})\n{'=' * 72}")
                step_i = 0
                while True:
                    ansi = venv.render_env(0)
                    g = venv.current_hdata_list[0]

                    if policy is None:
                        chosen = int(g.active_action_ids[np.random.randint(0, len(g.active_action_ids))].item())
                        conf = 1.0 / max(1, len(g.active_action_ids))
                        val_est = 0.0
                    else:
                        b = Batch.from_data_list([g]).to(device)
                        add_action_active_local_ids(b)
                        if isinstance(policy, EHGTModel):
                            z_out = policy.encode_backbone(b)
                            val_est = float(policy._forward_value(z_out).view(-1)[0].item())
                            logits, _, local_ids, _ = policy._get_active_logits(z_out, b)
                        else:
                            gnn_out = policy.gnn(b)
                            val_est = float(policy._forward_value(gnn_out).view(-1)[0].item())
                            logits, _, local_ids, _ = policy._get_active_logits(gnn_out, b)
                        probs = logits.float().softmax(dim=0)
                        best_pos = int(torch.argmax(probs).item())
                        chosen = int(local_ids[best_pos].item())
                        conf = float(probs[best_pos].item())

                    emit(ansi)
                    emit(f"[Turn Step {step_i}] Chosen Action ID={chosen} | Confidence={conf:.1%} | ValueEst={val_est:+.3f}")

                    _, _rews, dones, ep_infos = venv.step([chosen])
                    step_i += 1
                    if dones[0]:
                        ep = ep_infos[0] if ep_infos else {}
                        outcome = "VICTORY" if ep.get("is_success", 0) > 0.5 else "DEFEAT"
                        emit(
                            f">>> BATTLE #{ep_idx + 1} FINISHED: {outcome} | "
                            f"Steps={ep.get('l')} | Rounds={ep.get('round')} | "
                            f"NetArmyValue={ep.get('net_value'):+.1f} | Return={ep.get('r'):+.2f}"
                        )
                        break
    finally:
        venv.close()

    if args.replay_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.replay_out)), exist_ok=True)
        with open(args.replay_out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines_out) + "\n")
        print(f"Saved ANSI battle replay to {args.replay_out}")


def run_vcmi_cli(args: argparse.Namespace) -> None:
    """Run native C++ `mlclient-cli --headless` with exported ONNX model."""
    assert args.onnx_model, "--onnx-model is required for --mode vcmi-cli"
    opp = args.opponents.split(",")[0].strip()

    cmd = [
        MLCLIENT_BIN,
        "--headless",
        "--map", args.map,
        "--max-battles", str(args.episodes),
        "--seed", str(args.seed),
        "--left-ai", "MMAI_MODEL",
        "--left-model", args.onnx_model,
    ]
    if opp == "SELF":
        cmd += ["--right-ai", "MMAI_MODEL", "--right-model", args.onnx_model]
    elif opp.endswith(".onnx"):
        cmd += ["--right-ai", "MMAI_MODEL", "--right-model", opp]
    else:
        cmd += ["--right-ai", opp]

    if not args.fixed_map_armies:
        cmd += [
            "--random-armies",
            "--random-obstacles", "1",
            "--random-terrain-chance", "100",
        ]
    if args.swap_sides:
        cmd += ["--swap-sides", "1"]

    env = dict(os.environ)
    ld_prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{os.path.join(HOMM_ROOT, '.env', 'lib')}:{ld_prev}"

    print(f"[Native C++ VCMI] Running: {' '.join(cmd)}")
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=VCMI_BIN_DIR, env=env, capture_output=True, text=True, check=False)
    dt = time.perf_counter() - t0
    print(f"[Native C++ VCMI] Exit code={res.returncode} in {dt:.2f}s ({args.episodes / max(1e-6, dt):.2f} battles/s)")
    if res.stdout:
        print(res.stdout[-2000:])
    if res.returncode != 0:
        print("STDERR:\n" + (res.stderr[-2000:] if res.stderr else ""))
        raise SystemExit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="HoMM3 VCMI v15 Battle Simulator & Benchmark (EHGT & GNN)")
    parser.add_argument("--mode", default="benchmark", choices=["benchmark", "replay", "vcmi-cli"])
    parser.add_argument("--config", default=None, help="Path to model config.json")
    parser.add_argument("--weights", default=None, help="Path to model_weights.pt (omit or 'random' for random policy)")
    parser.add_argument("--onnx-model", default="SAVES/ai_models/homm_target_v15_best.onnx", help="VCMI resource path for --mode vcmi-cli")
    parser.add_argument("--opponents", default="StupidAI,BattleAI,VIPBot,HARBot", help="Comma-separated opponents (supports vcmi_gym_v21, vcmi_gym_v11, SAVES/ai_models/*.onnx)")
    parser.add_argument("--role", default="both", choices=["attacker", "defender", "both"])
    parser.add_argument("--map", default="gym/ml-eval.vmap", help="VCMI map path under Maps/")
    parser.add_argument("--episodes", type=int, default=20, help="Number of battles per opponent")
    parser.add_argument("--num-envs", type=int, default=4, help="Parallel VCMI workers for benchmark mode")
    parser.add_argument("--town-chance", type=int, default=0)
    parser.add_argument("--warmachine-chance", type=int, default=20)
    parser.add_argument("--mirror-armies", action="store_true")
    parser.add_argument("--fixed-map-armies", action="store_true", help="Use map's static armies instead of random_armies")
    parser.add_argument("--swap-sides", action="store_true", default=True)
    parser.add_argument("--stochastic", action="store_true", help="Sample from policy instead of greedy argmax")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output-json", default=None, help="Save benchmark summary JSON")
    parser.add_argument("--replay-out", default=None, help="Save ANSI battle replay text")
    args = parser.parse_args()

    device = torch.device("cpu")
    if torch.cuda.is_available() and not args.cpu:
        best_gpu, best_free = None, 0
        for g_idx in range(torch.cuda.device_count()):
            try:
                free_b, _ = torch.cuda.mem_get_info(g_idx)
                if free_b > best_free:
                    best_free = free_b
                    best_gpu = g_idx
            except Exception:
                continue
        if best_gpu is not None and best_free >= 2 * (1024**3):
            device = torch.device(f"cuda:{best_gpu}")

    if args.mode == "benchmark":
        run_benchmark(args, device)
    elif args.mode == "replay":
        run_replay(args, device)
    elif args.mode == "vcmi-cli":
        run_vcmi_cli(args)


if __name__ == "__main__":
    main()
