"""Hardware-aware configurations for HoMM3 Battle AI (v15 EHGT & GNN, 3x RTX 3090 + 123 GB RAM)."""

from __future__ import annotations

import copy
from typing import Any


IGNORED_EDGES_V15 = [
    # Filtering these two dense relation types cuts per-graph edge count from ~50k+
    # down to ~7k-18k mean while keeping 100% ONNX schema v15 compatibility with libMMAI.so.
    ["Hex", "BecomesMeleeTargetAfter", "Action"],
    ["Hex", "BecomesShootTargetAfter", "Action"],
]

# EHGTModel uses Global/Hex/Unit Transformer self-attention directly and needs ONLY the 18
# non-redundant tactical & action relations; omitting these 12 unused/transpose-duplicate
# edge types cuts PyG collation & SharedMemory volume by ~36% with 100% identical math & ONNX v15!
IGNORED_EDGES_EHGT_V15 = [
    ["Global", "To", "Player"],
    ["Player", "To", "Global"],
    ["Global", "To", "Unit"],
    ["Unit", "To", "Global"],
    ["Global", "To", "Hex"],
    ["Hex", "To", "Global"],
    ["Global", "To", "Action"],
    ["Unit", "Has", "Action"],
    ["Hex", "IsEndOf", "Action"],
    ["Unit", "BlockedBy", "Action"],
    ["Hex", "BecomesMeleeTargetAfter", "Action"],
    ["Hex", "BecomesShootTargetAfter", "Action"],
]


def make_base_env_kwargs(
    mapname: str = "gym/ml-mini.vmap",
    role: str = "attacker",
    swap_sides: int = 1,
    random_armies: bool = True,
    random_obstacles: int = 1,
    random_terrain_chance: int = 100,
    town_chance: int = 10,
    warmachine_chance: int = 40,
    mirror_armies: bool = False,
    random_army_value_max: int = 350_000,
    ignored_edges: list[list[str]] | None = None,
) -> dict[str, Any]:
    return dict(
        mapname=mapname,
        role=role,
        max_steps=500,
        vcmi_loglevel_global="error",
        vcmi_loglevel_ai="error",
        vcmienv_loglevel="WARN",
        random_heroes=0,
        random_obstacles=random_obstacles,
        random_terrain_chance=random_terrain_chance,
        uniform_chance=0,
        opponent_uniform_chance=0,
        whitelist="",
        opponent_whitelist="",
        tight_formation_chance=15,
        creature_bank_chance=0,
        town_chance=town_chance,
        mirror_armies=mirror_armies,
        random_armies=random_armies,
        random_army_value_min=500,
        random_army_value_max=random_army_value_max,
        random_army_target_var=25,
        target_mod=1.0,
        opponent_target_mod=1.0,
        warmachine_chance=warmachine_chance,
        mana_min=0,
        mana_max=0,
        random_primary_skills=0,
        reward_step_fixed=-0.5,
        reward_prog_base=0.1,
        reward_prog_trigger=10,
        reward_prog_exponent=2,
        reward_prog_limit=16,
        reward_dmg_mult=0.01,
        reward_term_mult=0.01,
        reward_relval_mult=0.01,
        swap_sides=swap_sides,
        ignored_edges=copy.deepcopy(IGNORED_EDGES_V15 if ignored_edges is None else ignored_edges),
        user_timeout=600,
        vcmi_timeout=600,
        boot_timeout=300,
    )


def build_train_env_specs_per_rank(envs_per_rank: int) -> list[dict[str, Any]]:
    """Baseline 8-template mix for synchronous `3gpu_simple` profile."""
    templates = [
        dict(make_base_env_kwargs(role="attacker", swap_sides=1), opponent="StupidAI"),
        dict(make_base_env_kwargs(role="defender", swap_sides=1), opponent="StupidAI"),
        dict(make_base_env_kwargs(role="attacker", swap_sides=1), opponent="BattleAI"),
        dict(make_base_env_kwargs(role="defender", swap_sides=1), opponent="BattleAI"),
        dict(make_base_env_kwargs(role="attacker", swap_sides=1), opponent="VIPBot"),
        dict(make_base_env_kwargs(role="defender", swap_sides=1), opponent="VIPBot"),
        dict(
            make_base_env_kwargs(role="attacker", swap_sides=1),
            opponent="HARBot",
            random_army_value_min=10_000,
            random_army_value_max=100_000,
            random_army_target_var=30,
        ),
        dict(
            make_base_env_kwargs(
                role="defender",
                swap_sides=0,
                town_chance=0,
                warmachine_chance=0,
                random_obstacles=0,
            ),
            opponent="HARBot",
            creature_bank_chance=100,
            uniform_chance=100,
            whitelist="core:griffin",
            opponent_whitelist="core:angel,core:pikeman",
            random_army_value_min=7500,
            random_army_value_max=30_000,
            random_army_target_var=15,
            opponent_target_mod=0.8,
        ),
    ]
    return [copy.deepcopy(templates[i % len(templates)]) for i in range(envs_per_rank)]


def build_target_league_env_specs(
    envs_per_collector: int,
    league_model_keys: tuple[str, str] = (
        "SAVES/ai_models/homm_target_v15_league_0.onnx",
        "SAVES/ai_models/homm_target_v15_league_1.onnx",
    ),
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Create the 30-worker League mix per ActorCollector (60 async workers globally across 2 collectors):
    - 10 BattleAI (33%): 4 mirrored tactical duels + 6 varied random-army battles (attacker & defender)
    - 6 Self-Play League `MMAI_MODEL` (20%): 3 vs `league_0` (best) + 3 vs `league_1` (historical milestone),
      with mirrored armies on half for zero-luck tactical refinement!
    - 6 VIPBot (20%): priority-target & defensive formation bot
    - 5 HARBot (17%): 4 open-field kiting + 1 creature-bank formation
    - 3 StupidAI (10%): fast decisive finishing blows

    Returns:
        (specs, league_worker_bindings) where each binding is `(worker_idx, league_slot_idx)`.
    """
    l0, l1 = league_model_keys
    ehgt_kw = lambda **kw: make_base_env_kwargs(ignored_edges=IGNORED_EDGES_EHGT_V15, **kw)
    templates: list[tuple[dict[str, Any], int | None]] = [
        # 0-9: BattleAI (10 workers)
        (dict(ehgt_kw(role="attacker", swap_sides=1, mirror_armies=True), opponent="BattleAI"), None),
        (dict(ehgt_kw(role="defender", swap_sides=1, mirror_armies=True), opponent="BattleAI"), None),
        (dict(ehgt_kw(role="attacker", swap_sides=1, mirror_armies=True), opponent="BattleAI"), None),
        (dict(ehgt_kw(role="defender", swap_sides=1, mirror_armies=True), opponent="BattleAI"), None),
        (dict(ehgt_kw(role="attacker", swap_sides=1), opponent="BattleAI"), None),
        (dict(ehgt_kw(role="defender", swap_sides=1), opponent="BattleAI"), None),
        (dict(ehgt_kw(role="attacker", swap_sides=1), opponent="BattleAI"), None),
        (dict(ehgt_kw(role="defender", swap_sides=1), opponent="BattleAI"), None),
        (dict(ehgt_kw(role="attacker", swap_sides=1, town_chance=0), opponent="BattleAI"), None),
        (dict(ehgt_kw(role="defender", swap_sides=1, town_chance=0), opponent="BattleAI"), None),
        # 10-15: Self-Play League (6 workers: 3 vs best slot 0, 3 vs milestone slot 1)
        (dict(ehgt_kw(role="attacker", swap_sides=1, mirror_armies=True), opponent="MMAI_MODEL", opponent_model=l0), 0),
        (dict(ehgt_kw(role="defender", swap_sides=1, mirror_armies=True), opponent="MMAI_MODEL", opponent_model=l0), 0),
        (dict(ehgt_kw(role="attacker", swap_sides=1), opponent="MMAI_MODEL", opponent_model=l0), 0),
        (dict(ehgt_kw(role="defender", swap_sides=1, mirror_armies=True), opponent="MMAI_MODEL", opponent_model=l1), 1),
        (dict(ehgt_kw(role="attacker", swap_sides=1), opponent="MMAI_MODEL", opponent_model=l1), 1),
        (dict(ehgt_kw(role="defender", swap_sides=1), opponent="MMAI_MODEL", opponent_model=l1), 1),
        # 16-21: VIPBot (6 workers)
        (dict(ehgt_kw(role="attacker", swap_sides=1, mirror_armies=True), opponent="VIPBot"), None),
        (dict(ehgt_kw(role="defender", swap_sides=1, mirror_armies=True), opponent="VIPBot"), None),
        (dict(ehgt_kw(role="attacker", swap_sides=1), opponent="VIPBot"), None),
        (dict(ehgt_kw(role="defender", swap_sides=1), opponent="VIPBot"), None),
        (dict(ehgt_kw(role="attacker", swap_sides=1), opponent="VIPBot"), None),
        (dict(ehgt_kw(role="defender", swap_sides=1), opponent="VIPBot"), None),
        # 22-26: HARBot (5 workers)
        (dict(ehgt_kw(role="attacker", swap_sides=1), opponent="HARBot", random_army_value_min=10_000, random_army_value_max=100_000, random_army_target_var=30), None),
        (dict(ehgt_kw(role="defender", swap_sides=1), opponent="HARBot", random_army_value_min=10_000, random_army_value_max=100_000, random_army_target_var=30), None),
        (dict(ehgt_kw(role="attacker", swap_sides=1, mirror_armies=True), opponent="HARBot", random_army_value_min=10_000, random_army_value_max=100_000, random_army_target_var=30), None),
        (dict(ehgt_kw(role="defender", swap_sides=1, mirror_armies=True), opponent="HARBot", random_army_value_min=10_000, random_army_value_max=100_000, random_army_target_var=30), None),
        (
            dict(
                ehgt_kw(role="defender", swap_sides=0, town_chance=0, warmachine_chance=0, random_obstacles=0),
                opponent="HARBot",
                creature_bank_chance=100,
                uniform_chance=100,
                whitelist="core:griffin",
                opponent_whitelist="core:angel,core:pikeman",
                random_army_value_min=7500,
                random_army_value_max=30_000,
                random_army_target_var=15,
                opponent_target_mod=0.8,
            ),
            None,
        ),
        # 27-29: StupidAI (3 workers)
        (dict(ehgt_kw(role="attacker", swap_sides=1, mirror_armies=True), opponent="StupidAI"), None),
        (dict(ehgt_kw(role="defender", swap_sides=1), opponent="StupidAI"), None),
        (dict(ehgt_kw(role="attacker", swap_sides=1), opponent="StupidAI"), None),
    ]

    specs: list[dict[str, Any]] = []
    bindings: list[tuple[int, int]] = []
    for i in range(envs_per_collector):
        tpl, slot = templates[i % len(templates)]
        specs.append(copy.deepcopy(tpl))
        if slot is not None:
            bindings.append((i, slot))
    return specs, bindings


def build_eval_variants(
    mirrored: bool = False,
    episodes_per_rank: int = 8,
    ignored_edges: list[list[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluation suite covering both sides and all 4 built-in VCMI opponent AIs."""
    base_eval = make_base_env_kwargs(
        mapname="gym/ml-eval.vmap",
        role="attacker",
        swap_sides=1,
        random_armies=True,
        town_chance=0,
        warmachine_chance=20,
        mirror_armies=mirrored,
        ignored_edges=ignored_edges,
    )
    return {
        opp: dict(
            episodes_per_rank=episodes_per_rank,
            env_kwargs=dict(base_eval, opponent=opp),
        )
        for opp in ("StupidAI", "BattleAI", "VIPBot", "HARBot")
    }


def make_profile_config(profile: str = "3gpu_simple", algo: str = "dna") -> dict[str, Any]:
    """Generate a full training configuration."""
    assert algo in ("dna", "ppo"), f"Unsupported algo: {algo}"

    if profile == "3gpu_target_12h":
        envs_per_rank = 30  # 30 async C++ workers/collector * 2 collectors = 60 non-stop VCMI arenas
        num_vsteps = 64
        segments_per_rollout_per_rank = 32  # 32 * 64 = 2048 fresh steps/rank = 4096 fresh steps globally
        num_minibatches = 4  # 512 graphs/rank = 1024 global PPO minibatch
        max_microbatch_graphs = 256
        max_microbatch_edges = 3_600_000
        update_epochs = 2
        model_cfg = dict(
            arch="ehgt",
            d_model=256,
            nhead=8,
            stem_layers=2,
            transformer_layers=6,
            dim_feedforward=768,
            policy_head_hidden_channels=256,
            value_head_hidden_channels=256,
        )
        checkpoint_cfg = dict(
            rolling_every_rollouts=20,
            rolling_interval_s=300,      # Atomic checkpoint every 5 minutes
            milestone_interval_s=1200,   # Permanent milestone every 20 minutes
            max_milestones=20,
            num_rolling_slots=2,
            auto_export_onnx=True,
            onnx_latest_name="homm_target_v15_latest.onnx",
            onnx_best_name="homm_target_v15_best.onnx",
            league_slot_names=[
                "homm_target_v15_league_0.onnx",
                "homm_target_v15_league_1.onnx",
            ],
        )
        league_keys = tuple(f"SAVES/ai_models/{n}" for n in checkpoint_cfg["league_slot_names"])
        env_specs_per_rank, league_bindings = build_target_league_env_specs(envs_per_rank, league_keys)  # type: ignore[arg-type]
        compat_env_metas = [
            dict(
                type="BattleAI",
                num=envs_per_rank,
                kwargs=make_base_env_kwargs(role="attacker", swap_sides=1, ignored_edges=IGNORED_EDGES_EHGT_V15),
            )
        ]
        return dict(
            version=15,
            profile=profile,
            algo=algo,
            wandb_group="v15-target-ehgt-async",
            model=model_cfg,
            checkpoint=checkpoint_cfg,
            eval=dict(
                interval_s=1200,  # Mirrored-army eval every 20 minutes
                envs_per_rank=4,
                variants=build_eval_variants(mirrored=True, episodes_per_rank=12, ignored_edges=IGNORED_EDGES_EHGT_V15),
            ),
            train=dict(
                envs_per_rank=envs_per_rank,
                env_specs_per_rank=env_specs_per_rank,
                league_worker_bindings=league_bindings,
                env_metas=compat_env_metas,
                dual_side=True,
                actor_device="cuda:2",
                actor_min_batch=8,
                actor_max_wait_ms=2.5,
                num_vsteps=num_vsteps,
                segments_per_rollout_per_rank=segments_per_rollout_per_rank,
                num_minibatches=num_minibatches,
                max_microbatch_graphs=max_microbatch_graphs,
                max_microbatch_edges=max_microbatch_edges,
                update_epochs=update_epochs,
                dual_clip_c=3.0,
                replay_capacity_per_rank=24_576,  # 49,152 graphs globally in RAM (~11 GB RSS with 18 relations)
                replay_warmup_graphs=2_048,
                replay_batch_graphs_per_rank=512,
                max_elastic_replay_iters=4,
                distill_every_rollouts=4,
                distill_epochs=1,
                learning_rate=2.0e-4,
                min_learning_rate=3.0e-5,
                weight_decay=1e-4,
                gamma=0.96,
                gae_lambda=0.85,
                ent_coef=0.02,
                min_ent_coef=0.006,
                clip_coef=0.25,
                value_coef=0.5,
                norm_adv=True,
                clip_vloss=True,
                target_kl=0.04,
                max_grad_norm=1.0,
                distill_beta=1.0,
                use_bfloat16=True,
                use_tf32=True,
                vram_stage_rollout=True,
                vram_min_free_gb_for_staging=5.0,
                max_seconds=42_000,  # 11h 40m target run (~11.8h wall-clock incl. evals)
            ),
        )

    if profile == "cpu_ehgt_smoke":
        envs_per_rank = 3
        num_vsteps = 8
        model_cfg = dict(
            arch="ehgt",
            d_model=64,
            nhead=4,
            stem_layers=1,
            transformer_layers=2,
            dim_feedforward=128,
            policy_head_hidden_channels=64,
            value_head_hidden_channels=64,
        )
        checkpoint_cfg = dict(
            rolling_every_rollouts=1,
            rolling_interval_s=30,
            milestone_interval_s=60,
            max_milestones=4,
            num_rolling_slots=2,
            auto_export_onnx=True,
            onnx_latest_name="homm_smoke_ehgt_latest.onnx",
            onnx_best_name="homm_smoke_ehgt_best.onnx",
            league_slot_names=[
                "homm_smoke_ehgt_league_0.onnx",
                "homm_smoke_ehgt_league_1.onnx",
            ],
        )
        env_specs = build_train_env_specs_per_rank(envs_per_rank)
        compat_env_metas = [
            dict(type="BattleAI", num=envs_per_rank, kwargs=make_base_env_kwargs(role="attacker", swap_sides=1))
        ]
        return dict(
            version=15,
            profile=profile,
            algo=algo,
            wandb_group="v15-smoke-ehgt",
            model=model_cfg,
            checkpoint=checkpoint_cfg,
            eval=dict(
                interval_s=120,
                envs_per_rank=1,
                variants=build_eval_variants(mirrored=True, episodes_per_rank=2),
            ),
            train=dict(
                envs_per_rank=envs_per_rank,
                env_specs_per_rank=env_specs,
                league_worker_bindings=[],
                env_metas=compat_env_metas,
                dual_side=True,
                actor_device="cpu",
                actor_min_batch=1,
                actor_max_wait_ms=2.0,
                num_vsteps=num_vsteps,
                segments_per_rollout_per_rank=2,
                num_minibatches=2,
                max_microbatch_graphs=8,
                max_microbatch_edges=500_000,
                update_epochs=2,
                dual_clip_c=3.0,
                replay_capacity_per_rank=256,
                replay_warmup_graphs=16,
                replay_batch_graphs_per_rank=16,
                max_elastic_replay_iters=2,
                distill_every_rollouts=2,
                distill_epochs=1,
                learning_rate=2.0e-4,
                min_learning_rate=5.0e-5,
                weight_decay=1e-4,
                gamma=0.96,
                gae_lambda=0.85,
                ent_coef=0.02,
                min_ent_coef=0.01,
                clip_coef=0.25,
                value_coef=0.5,
                norm_adv=True,
                clip_vloss=True,
                target_kl=0.05,
                max_grad_norm=1.0,
                distill_beta=1.0,
                use_bfloat16=False,
                use_tf32=False,
                vram_stage_rollout=False,
                vram_min_free_gb_for_staging=6.0,
                max_seconds=300,
            ),
        )

    if profile == "3gpu_simple":
        envs_per_rank = 16
        num_vsteps = 64
        num_minibatches = 4
        max_microbatch_graphs = 128
        max_microbatch_edges = 1_800_000
        update_epochs = 2 if algo == "dna" else 3
        model_cfg = dict(
            arch="gnn",
            policy_head_hidden_channels=128,
            value_head_hidden_channels=128,
            gnn_num_layers=3,
            gnn_hidden_channels=128,
            gnn_out_channels=64,
            gnn_conv_cls="GENConv",
            gnn_conv_kwargs=dict(
                aggr="softmax",
                learn_t=True,
                num_layers=2,
                norm=None,
            ),
        )
        checkpoint_cfg = dict(
            rolling_every_rollouts=10,
            rolling_interval_s=300,
            milestone_interval_s=900,
            max_milestones=12,
            num_rolling_slots=2,
            auto_export_onnx=True,
        )
        eval_interval_s = 900
        max_seconds = 7200

    elif profile == "cpu_smoke":
        envs_per_rank = 2
        num_vsteps = 16
        num_minibatches = 2
        max_microbatch_graphs = 8
        max_microbatch_edges = 250_000
        update_epochs = 2
        model_cfg = dict(
            arch="gnn",
            policy_head_hidden_channels=64,
            value_head_hidden_channels=64,
            gnn_num_layers=2,
            gnn_hidden_channels=64,
            gnn_out_channels=32,
            gnn_conv_cls="GENConv",
            gnn_conv_kwargs=dict(
                aggr="softmax",
                learn_t=True,
                num_layers=2,
                norm=None,
            ),
        )
        checkpoint_cfg = dict(
            rolling_every_rollouts=1,
            rolling_interval_s=30,
            milestone_interval_s=60,
            max_milestones=4,
            num_rolling_slots=2,
            auto_export_onnx=True,
        )
        eval_interval_s = 60
        max_seconds = 300
    else:
        raise ValueError(f"Unknown profile: {profile}")

    env_specs_per_rank = build_train_env_specs_per_rank(envs_per_rank)
    compat_env_metas = [
        dict(
            type="BattleAI",
            num=envs_per_rank,
            kwargs=make_base_env_kwargs(role="attacker", swap_sides=1),
        )
    ]

    return dict(
        version=15,
        profile=profile,
        algo=algo,
        wandb_group="v15-local-ddp",
        model=model_cfg,
        checkpoint=checkpoint_cfg,
        eval=dict(
            interval_s=eval_interval_s,
            envs_per_rank=2,
            variants=build_eval_variants(),
        ),
        train=dict(
            envs_per_rank=envs_per_rank,
            env_specs_per_rank=env_specs_per_rank,
            env_metas=compat_env_metas,
            dual_side=True,
            num_vsteps=num_vsteps,
            num_minibatches=num_minibatches,
            max_microbatch_graphs=max_microbatch_graphs,
            max_microbatch_edges=max_microbatch_edges,
            update_epochs=update_epochs,
            learning_rate=1.5e-4,
            min_learning_rate=3e-5,
            gamma=0.96,
            gae_lambda=0.85,
            ent_coef=0.025,
            clip_coef=0.3,
            value_coef=0.5,
            norm_adv=True,
            clip_vloss=True,
            target_kl=0.05,
            max_grad_norm=1.0,
            distill_beta=1.0,
            use_bfloat16=True,
            use_tf32=True,
            vram_stage_rollout=True,
            vram_min_free_gb_for_staging=6.0,
            max_seconds=max_seconds,
        ),
    )
