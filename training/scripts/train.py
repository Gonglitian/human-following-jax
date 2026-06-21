#!/usr/bin/env python3
"""Full training driver — env + policy + PPO.

Supports data-parallel multi-GPU via ``jax.pmap`` (auto-detected from
``jax.local_device_count()``). ``--num-envs`` is interpreted as the *global*
env count and is split evenly across the local devices, so the per-device
rollout shape is ``(num_steps, num_envs // n_gpus, ...)``.

W&B logging is on by default (``--wandb-mode online``); pass
``--wandb-mode disabled`` for headless smoke tests.

Usage:
    python scripts/train.py --num-envs 1024 --total-timesteps 5000000

The entire env+policy+PPO update is fused into one ``lax.scan`` JIT program
that runs entirely on GPU. CPU is only used for initial compilation, logging,
and checkpoint I/O.

Outputs:
    runs/<timestamp>/
      params.pkl     — final policy parameters
      log.csv        — per-update mean reward + loss
      args.json      — config used for this run
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

# Allow ``import env, policy, training`` from src/
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from env.crowd_follow_env import EnvConfig, env_reset, env_step
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig
from policy.it_meta import ITMetaPolicy, init_policy, make_dummy_obs
from training.ppo import PPOConfig, make_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-envs', type=int, default=1024,
                    help='GLOBAL number of parallel envs; split evenly across local GPUs.')
    ap.add_argument('--num-steps', type=int, default=30, help='rollout length per update')
    ap.add_argument('--ppo-epoch', type=int, default=5)
    ap.add_argument('--num-mini-batch', type=int, default=8)
    ap.add_argument('--total-timesteps', type=int, default=30_000_000,
                    help='paper arguments.py:113-118 default num_env_steps=30e6')
    ap.add_argument('--lr', type=float, default=4e-5)
    ap.add_argument('--clip-param', type=float, default=0.02)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--n-rays', type=int, default=360, help='LiDAR rays (paper: lidar.n_angles = 360)')
    ap.add_argument('--max-human-num', type=int, default=45)
    # Default human_num follows the stage:
    #   stage=1: 40 (paper sim.human_num=40, baseline branch)
    #   stage=2: 30 (paper hf_pt train.py:107 override; audit C12)
    # If the user passes --human-num explicitly we honor it.
    ap.add_argument('--human-num', type=int, default=None,
                    help='Active humans per env. Default: 40 (stage 1) or 30 (stage 2).')
    ap.add_argument('--stage', type=int, default=1, choices=[1, 2],
                    help='Training stage: 1 = baseline/guiding-policy; '
                         '2 = meta (paper pure_rl_meta_guided). Audit C1/C2/C12.')
    ap.add_argument('--n-boxes', type=int, default=6)
    ap.add_argument('--max-steps', type=int, default=200)
    ap.add_argument('--seed', type=int, default=215,
                    help='paper arguments.py:47 default')
    ap.add_argument('--output', type=str, default='runs',
                    help='dir for checkpoint + log. Will create subdir by timestamp.')
    ap.add_argument('--log-interval', type=int, default=10, help='print every N updates')
    # Stage-1 guiding-policy training: pin every env to a single preference
    # idx (0..4) and turn on potential-based reward shaping so the policy
    # gets a per-step gradient signal toward the matching desired distance.
    # Stage-2 meta training: leave both at defaults (random pref, w=0) and
    # rely on KL distillation against pre-trained guiding policies.
    ap.add_argument('--fixed-preference', type=int, default=-1,
                    help='If 0..4, pin every env to this preference index '
                         '(stage-1 guiding-policy training). -1 = random (default).')
    ap.add_argument('--potential-reward-weight', type=float, default=None,
                    help='Coefficient on Ng-style potential-based shaping. '
                         'Default is STAGE-AWARE: 1.0 for stage-1 guiding '
                         '(reward = 1.0 * (potential_cur - prev_potential)), '
                         '0.0 for stage-2 meta-distillation (original '
                         'pure_rl_meta_guided has shaping OFF, preference is '
                         'learned via KL distillation only). Pass a value to '
                         'override the stage-aware default.')
    ap.add_argument('--dense-distance-weight', type=float, default=0.0,
                    help='V14.2: additive absolute-distance penalty '
                         '-w·|target_dist - preference|. 0 disables. '
                         'Try 0.1 to add a dense pref-following signal on '
                         'top of differential potential shaping.')
    ap.add_argument('--collision-penalty', type=float, default=-20.0,
                    help='V14.6: terminal collision penalty. Paper default '
                         '-20. With dense distance reward summing to -400 '
                         '/episode worst-case, collision is too cheap to '
                         'avoid; try -100 to make HCR avoidance dominate.')
    # Stage-2 distillation: load 5 pre-trained guiding policies and add a
    # KL(meta || guiding[pref_per_sample]) penalty to the PPO loss. The dir
    # must contain {0,1,2,3,4}.pkl files matching the 5 preference indices.
    ap.add_argument('--guiding-policies-dir', type=str, default=None,
                    help='Directory containing 0.pkl..4.pkl guiding policies. '
                         'When set with --kl-weight > 0, runs stage-2 meta '
                         'distillation training. Default: None (plain PPO).')
    ap.add_argument('--kl-weight', type=float, default=0.0,
                    help='Weight of the KL distillation term in the PPO loss. '
                         'Matches original PyTorch impl 0.01. 0 disables.')
    # D³PO diversity regularizer (V14): prevents preference mode collapse by
    # forcing KL(π(·|s,ω) || π(·|s,ω')) ≈ alpha * |ω - ω'|.
    ap.add_argument('--diversity-weight', type=float, default=0.0,
                    help='Weight of D³PO diversity loss. 0 disables. '
                         'Try 1.0 to enable.')
    ap.add_argument('--diversity-alpha', type=float, default=0.2,
                    help='Target slope KL/|Δω| in diversity loss. '
                         'Larger → stronger preference-action sensitivity.')
    ap.add_argument('--diversity-sigma', type=float, default=0.5,
                    help='Std of Gaussian noise for distractor preference '
                         'sampling. 0.5 covers ~1/4 of pref range [-2, 2].')
    # W&B
    ap.add_argument('--wandb-project', type=str, default='human-following-jax')
    ap.add_argument('--wandb-entity', type=str, default=None)
    ap.add_argument('--wandb-run-name', type=str, default=None)
    ap.add_argument('--wandb-mode', type=str, default='online',
                    choices=['online', 'offline', 'disabled'])
    ap.add_argument('--wandb-tags', type=str, nargs='*', default=None)
    # ---- CRL / PPO-Lagrangian (stage-1 guiding; paper §3.1, lidar_crl branch) ----
    ap.add_argument('--constrain-cost', action='store_true',
                    help='Train stage-1 guiding via PPO-Lagrangian constrained RL '
                         '(following + human/obstacle-safety costs). Single-device; '
                         'forces reward-shaping off (reward = terminal-only).')
    ap.add_argument('--following-cost-limit', type=float, default=15.0,
                    help='Equality target ℓ for the following (distance) cost. Vary '
                         'across the 5 guiding (paper: 9 / 12.5 / 16 / 19.5 / 23).')
    ap.add_argument('--human-safety-cost-limit', type=float, default=1.95)
    ap.add_argument('--obstacle-safety-cost-limit', type=float, default=0.8)
    ap.add_argument('--following-lag-init', type=float, default=0.0)
    ap.add_argument('--human-safety-lag-init', type=float, default=0.01)
    ap.add_argument('--obstacle-safety-lag-init', type=float, default=0.01)
    ap.add_argument('--lag-lr', type=float, default=6e-5,
                    help='Lagrange multiplier learning rate η (lidar_crl: 6e-5).')
    ap.add_argument('--aci-input', action='store_true',
                    help='Enable ACI (Adaptive Conformal Inference): env runs DtACI, '
                         'conformity scores augment the policy obs (12→17) AND form '
                         'the human-safety intrusion cost. Use for BOTH stage-1 CRL '
                         'guiding and stage-2 meta (the meta is distilled from ACI guiding).')
    args = ap.parse_args()

    # ---- Multi-GPU layout (data-parallel) ----
    n_devices = jax.local_device_count()
    if args.num_envs % n_devices != 0:
        raise SystemExit(
            f'--num-envs={args.num_envs} not divisible by {n_devices} local GPUs.'
        )
    local_num_envs = args.num_envs // n_devices
    print(f'[train] {n_devices} GPUs detected | global num_envs={args.num_envs} '
          f'(local={local_num_envs}/device)')

    # ---- Configs ----
    # FIX 2026-06-17 (#5): stage-aware human_num to match the original.
    #   stage-1 guiding: 40 (paper sim.human_num=40, config.py:60)
    #   stage-2 meta:    30 (original train.py:107 overrides sim.human_num=30)
    # A prior "audit fix" reverted stage-2 to 40 by trusting config.py's default
    # over the train.py runtime override; the original meta policy was actually
    # TRAINED with 30, so we restore 30. Explicit --human-num still wins.
    if args.human_num is None:
        human_num = 40 if args.stage == 1 else 30
    else:
        human_num = args.human_num
    # FIX 2026-06-17 (#2): stage-aware potential-shaping weight. The original
    # pure_rl_meta_guided branch has shaping OFF (reward starts from 0; the
    # preference is learned purely via KL distillation). So stage-2 defaults to
    # 0.0; stage-1 guiding keeps 1.0 for its per-step distance gradient.
    if args.potential_reward_weight is None:
        potential_reward_weight = 1.0 if args.stage == 1 else 0.0
    else:
        potential_reward_weight = args.potential_reward_weight
    dense_distance_weight = args.dense_distance_weight
    if args.constrain_cost:
        # CRL path: distance + safety enforced by cost constraints, NOT shaping
        # (lidar_crl reward-from-0). Force all shaping off regardless of stage.
        if potential_reward_weight != 0.0 or dense_distance_weight != 0.0:
            print('[train][CRL] --constrain-cost: forcing potential/dense reward '
                  'shaping to 0 (reward = terminal-only).')
        potential_reward_weight = 0.0
        dense_distance_weight = 0.0
    env_cfg = EnvConfig(
        stage=args.stage,
        max_human_num=args.max_human_num,
        human_num=human_num,
        n_boxes=args.n_boxes,
        max_steps=args.max_steps,
        fixed_pref_index=args.fixed_preference,
        potential_reward_weight=potential_reward_weight,
        dense_distance_reward_weight=dense_distance_weight,
        collision_penalty=args.collision_penalty,
        constrain_cost=args.constrain_cost,
        aci_input=args.aci_input,
    )
    lidar_cfg = LidarConfig(n_rays=args.n_rays)
    ogm_cfg = OgmConfig()
    human_cfg = HumanConfig()

    # PPOConfig's num_envs is per-device — that's what scan/rollout shapes use.
    ppo_cfg = PPOConfig(
        num_envs=local_num_envs,
        num_steps=args.num_steps,
        total_timesteps=args.total_timesteps,
        ppo_epoch=args.ppo_epoch,
        num_mini_batch=args.num_mini_batch,
        clip_param=args.clip_param,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
    )

    # ---- Output dir ----
    ts = time.strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.output) / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'args.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f'[train] output → {out_dir}')

    # ---- W&B init ----
    import wandb
    wandb_cfg = vars(args).copy()
    wandb_cfg.update({
        'n_gpus': n_devices,
        'local_num_envs': local_num_envs,
        'global_num_envs': args.num_envs,
        'jax_version': jax.__version__,
        'gpu_devices': [str(d) for d in jax.local_devices()],
    })
    wandb_run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        mode=args.wandb_mode,
        tags=args.wandb_tags,
        config=wandb_cfg,
        dir=str(out_dir),
    )
    print(f'[train] wandb mode={args.wandb_mode} run={wandb_run.url if wandb_run else "(none)"}')

    def _safe_wandb_log(payload):
        """wandb.log that swallows transient network errors so a 7-day run
        doesn't die from one flaky connection."""
        try:
            wandb.log(payload)
        except Exception as e:
            print(f'[train] wandb.log failed ({type(e).__name__}): {e}; continuing')

    # ---- Vmapped env fns (per-device) ----
    @jax.jit
    def env_reset_v(keys):
        return jax.vmap(env_reset, in_axes=(0, None, None, None, None))(
            keys, env_cfg, lidar_cfg, ogm_cfg, human_cfg
        )

    @jax.jit
    def env_step_v(state, keys, actions):
        return jax.vmap(env_step, in_axes=(0, 0, 0, None, None, None, None))(
            keys, state, actions, env_cfg, lidar_cfg, ogm_cfg, human_cfg
        )

    # ---- Init policy on dummy obs ----
    dummy = make_dummy_obs(B=1, max_human_num=args.max_human_num,
                           predict_steps=env_cfg.predict_steps,
                           ogm_size=ogm_cfg.grid_size,
                           history=ogm_cfg.history_len)
    model = ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num,
                         aci_input=args.aci_input)
    key = jax.random.PRNGKey(args.seed)
    key, k_init = jax.random.split(key)
    params = model.init(k_init, dummy)
    n_params = sum(p.size for p in jax.tree_util.tree_leaves(params))
    print(f'[train] policy params: {n_params:,}')
    wandb.config.update({'policy_params': int(n_params)}, allow_val_change=True)

    # Initialise optimizer state on the *un-replicated* params so that all
    # leaves (including Optax's rank-0 `count` scalar) have their canonical
    # shape; we broadcast both pytrees together below, so the scalar count
    # gets a leading device axis the same way Adam moments do.

    def apply_fn(params, obs):
        v, m, ls = model.apply(params, obs)
        return v, m, ls

    def env_step_for_ppo(state, keys, actions):
        new_state, obs, rew, done, info = env_step_v(state, keys, actions)
        return new_state, obs, rew, done, info

    # ---- Optionally load a SINGLE guiding policy for stage-2 distillation ----
    # V12 audit fix H3/H4: paper uses ONE distance-conditioned guiding net,
    # not 5 separate frozen-pref nets. ``guiding_policies_dir`` must contain
    # ``guiding.pkl``. Back-compat: if ``0.pkl`` is the only file, fall back
    # to it for legacy v11 dirs.
    guiding_params = None
    if args.guiding_policies_dir and args.kl_weight > 0.0:
        # Paper faithful: load the 5 discrete-preference guiding policies
        # (0.pkl..4.pkl, one per preference index) and tree-stack them so the
        # PPO grouped-KL term can distill each sample against its matching net.
        gp_dir = Path(args.guiding_policies_dir)
        gp_list = []
        for i in range(5):
            gp_path = gp_dir / f'{i}.pkl'
            if not gp_path.exists():
                raise SystemExit(
                    f'Guiding policy {gp_path} missing; stage-2 grouped-KL '
                    f'distillation needs all 5 of 0.pkl..4.pkl.')
            with open(gp_path, 'rb') as f:
                gp_list.append(pickle.load(f))
        # tree-stack the 5 param pytrees → leading axis 5 on every leaf.
        guiding_params = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs, axis=0), *gp_list)
        print(f'[train] loaded 5 guiding policies from {gp_dir} (0..4.pkl)')
        wandb.config.update({'stage': 2, 'guiding_policies': 5},
                            allow_val_change=True)
        print(f'[train] stage-2 grouped-KL distillation: kl_weight={args.kl_weight}')
    else:
        wandb.config.update({'stage': 1 if args.fixed_preference >= 0 else 0,
                              'guiding_policies': 0}, allow_val_change=True)

    # ================= CRL / PPO-Lagrangian guiding training =================
    # Stage-1 guiding via constrained RL (paper §3.1, lidar_crl). Single-device
    # (run one guiding per GPU); self-contained loop + save, then early-return so
    # the plain-PPO / meta path below is untouched.
    if args.constrain_cost:
        from training.ppo_crl import make_train_crl, CRLConfig
        if n_devices != 1:
            raise SystemExit('--constrain-cost requires a single GPU '
                             '(launch one guiding policy per device).')
        crl_cfg = CRLConfig(
            cost_limits=(args.following_cost_limit, args.human_safety_cost_limit,
                         args.obstacle_safety_cost_limit),
            lag_inits=(args.following_lag_init, args.human_safety_lag_init,
                       args.obstacle_safety_lag_init),
            lag_lrs=(args.lag_lr, args.lag_lr, args.lag_lr),
        )
        print(f'[train][CRL] cost_limits(f/h/o)={crl_cfg.cost_limits} '
              f'lag_inits={crl_cfg.lag_inits} lag_lr={args.lag_lr}')
        wandb.config.update({'crl': True,
                             'following_cost_limit': args.following_cost_limit,
                             'cost_limits': list(crl_cfg.cost_limits)},
                            allow_val_change=True)
        # 3 cost critics, tree-stacked (leading axis C); only their value is used.
        cps = []
        for _i in range(crl_cfg.n_costs):
            key, kc = jax.random.split(key)
            cps.append(model.init(kc, dummy))
        cost_params = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, 0), *cps)
        train_crl, optimizer, cost_optimizer, lam_optimizer = make_train_crl(
            env_reset_v, env_step_v, apply_fn, ppo_cfg, crl_cfg, axis_name=None)
        train_step = jax.jit(train_crl, static_argnames=('n_updates',))
        opt_state = optimizer.init(params)
        cost_opt_state = cost_optimizer.init(cost_params)
        lam = jnp.asarray(crl_cfg.lag_inits, jnp.float32)
        lam_opt_state = lam_optimizer.init(lam)
        key, k_reset = jax.random.split(key)
        state, obs = env_reset_v(jax.random.split(k_reset, args.num_envs))

        steps_per_update = args.num_envs * args.num_steps
        total_updates = max(args.total_timesteps // steps_per_update, 1)
        print(f'[train][CRL] {total_updates} updates × {steps_per_update} env steps')
        print('[train][CRL] compiling first update...')
        t0 = time.perf_counter()
        key, k_warm = jax.random.split(key)
        carry, hist = train_step(params, opt_state, cost_params, cost_opt_state,
                                 lam, lam_opt_state, state, obs, k_warm, 1)
        jax.block_until_ready(hist[0])
        print(f'[train][CRL] first update + compile: {time.perf_counter()-t0:.1f}s')
        (params, opt_state, cost_params, cost_opt_state, lam, lam_opt_state,
         _ep, state, obs, _k) = carry

        chunk = args.log_interval
        log_rows = []
        overall_t0 = time.perf_counter()
        n_remaining = total_updates - 1
        update_idx = 1
        while n_remaining > 0:
            this = min(chunk, n_remaining)
            key, k_run = jax.random.split(key)
            t_chunk = time.perf_counter()
            carry, hist = train_step(params, opt_state, cost_params, cost_opt_state,
                                     lam, lam_opt_state, state, obs, k_run, this)
            (params, opt_state, cost_params, cost_opt_state, lam, lam_opt_state,
             _ep, state, obs, _k) = carry
            mean_reward, Jc, lam_h = hist
            jax.block_until_ready(mean_reward)
            dt = time.perf_counter() - t_chunk
            sps = this * steps_per_update / dt
            mr = float(mean_reward.mean())
            Jc_l = [float(x) for x in Jc[-1]]
            lam_l = [float(x) for x in lam_h[-1]]
            print(f'[train][CRL] upd {update_idx:5d}-{update_idx+this-1:5d} | '
                  f'rew={mr:+.3f} | Jc(f/h/o)={Jc_l[0]:.2f}/{Jc_l[1]:.2f}/{Jc_l[2]:.2f} '
                  f'| λ={lam_l[0]:.4f}/{lam_l[1]:.4f}/{lam_l[2]:.4f} | {sps:.0f} sps {dt:.1f}s')
            log_rows.append((update_idx, mr, Jc_l[0], lam_l[0], sps))
            _safe_wandb_log({
                'reward/mean': mr, 'crl/Jc_following': Jc_l[0],
                'crl/Jc_human': Jc_l[1], 'crl/Jc_obstacle': Jc_l[2],
                'crl/lam_following': lam_l[0], 'crl/lam_human': lam_l[1],
                'crl/lam_obstacle': lam_l[2], 'perf/env_steps_per_sec': sps,
                'update': update_idx + this - 1,
                'env_steps': (update_idx + this - 1) * steps_per_update,
            })
            update_idx += this
            n_remaining -= this
        print(f'[train][CRL] ===== DONE ===== {time.perf_counter()-overall_t0:.1f}s '
              f'| final λ(f/h/o)={lam_l[0]:.4f}/{lam_l[1]:.4f}/{lam_l[2]:.4f}')
        with open(out_dir / 'params.pkl', 'wb') as f:
            pickle.dump(jax.device_get(params), f)
        import csv
        with open(out_dir / 'log.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['update', 'mean_reward', 'Jc_following', 'lam_following', 'sps'])
            w.writerows(log_rows)
        print(f'[train][CRL] saved params → {out_dir / "params.pkl"}')
        try:
            wandb.finish()
        except Exception as e:
            print(f'[train][CRL] wandb.finish failed: {e}')
        return

    # ---- Build pmap'd train_fn ----
    use_pmap = n_devices > 1
    axis_name = 'devices' if use_pmap else None
    train_fn, optimizer = make_train(
        env_reset_v, env_step_for_ppo, apply_fn, ppo_cfg, axis_name=axis_name,
        guiding_params=guiding_params, kl_weight=args.kl_weight,
        diversity_weight=args.diversity_weight,
        diversity_alpha=args.diversity_alpha,
        diversity_sigma=args.diversity_sigma,
    )
    if args.diversity_weight > 0.0:
        print(f'[train] D³PO diversity loss enabled: weight={args.diversity_weight} '
              f'alpha={args.diversity_alpha} sigma={args.diversity_sigma}')
    if use_pmap:
        # static_broadcasted_argnums=(5,): n_updates is the 6th positional
        # arg (params, opt_state, state, obs, key, n_updates).
        train_step = jax.pmap(train_fn, axis_name=axis_name,
                              static_broadcasted_argnums=(5,))
    else:
        train_step = jax.jit(train_fn, static_argnames=('n_updates',))

    # ---- Initial reset across all local envs ----
    key, k_reset = jax.random.split(key)
    keys = jax.random.split(k_reset, args.num_envs)
    state, obs = env_reset_v(keys)

    # Init opt_state on the (still un-replicated) params so all leaves —
    # including Optax's rank-0 `count` scalar — keep their canonical shape;
    # the explicit per-device placement below gives each leaf a leading device
    # axis just like Adam's moment estimates.
    opt_state = optimizer.init(params)

    if use_pmap:
        # JAX 0.10 removed both `device_put_replicated` and `device_put_sharded`;
        # the migration recipe is a single `device_put` with a NamedSharding.
        # We build a 1-D mesh over local devices and shard along its axis,
        # which is what pmap consumes — each device gets its own slice.
        mesh = Mesh(np.array(jax.local_devices()), ('devices',))
        shard_axis0 = NamedSharding(mesh, PartitionSpec('devices'))

        def _shard_across_devices(x):
            """Split ``(num_envs, ...)`` along axis 0 into one shard per device
            and physically place each on its target device. Replaces the older
            "reshape view + let pmap scatter" pattern, which left the
            un-sharded monolith resident on GPU0 (a 6-20 GB imbalance that
            grew linearly with num_envs)."""
            reshaped = x.reshape(n_devices, local_num_envs, *x.shape[1:])
            return jax.device_put(reshaped, shard_axis0)

        def _replicate_across_devices(x):
            """Identical copy on every device, no host monolith. Replacement
            for the removed-in-JAX-0.10 ``device_put_replicated``. We broadcast
            x along a new leading axis (cheap view), then `device_put` with the
            shard-along-axis-0 sharding so each device materialises its own
            copy of x in-place."""
            broadcasted = jnp.broadcast_to(x, (n_devices,) + x.shape)
            return jax.device_put(broadcasted, shard_axis0)

        state = jax.tree_util.tree_map(_shard_across_devices, state)
        obs = jax.tree_util.tree_map(_shard_across_devices, obs)
        params = jax.tree_util.tree_map(_replicate_across_devices, params)
        opt_state = jax.tree_util.tree_map(_replicate_across_devices, opt_state)
    print(f'[train] initial state ready '
          f'({"sharded across "+str(n_devices)+" devices" if use_pmap else "single device"})')

    # ---- Train! ----
    steps_per_update = args.num_envs * args.num_steps   # global env steps per update
    total_updates = max(args.total_timesteps // steps_per_update, 1)
    if total_updates * steps_per_update < args.total_timesteps:
        print(f'[train] warn: total_timesteps {args.total_timesteps:,} not divisible '
              f'by steps_per_update {steps_per_update:,}; running {total_updates} updates '
              f'({total_updates * steps_per_update:,} steps)')
    print(f'[train] {total_updates} updates × {steps_per_update} env steps = '
          f'{total_updates * steps_per_update:,} total')

    def _make_run_keys(k):
        """Produce a (n_devices,) array of PRNGKeys for one chunk."""
        if use_pmap:
            return jax.random.split(k, n_devices)
        return k

    # Compile + run first update to measure warmup
    print('[train] compiling first update...')
    t0 = time.perf_counter()
    key, k_warm = jax.random.split(key)
    params, opt_state, state, obs, _last_key, hist = train_step(
        params, opt_state, state, obs, _make_run_keys(k_warm), 1
    )
    jax.block_until_ready(hist[0])
    compile_time = time.perf_counter() - t0
    print(f'[train] first update + compile: {compile_time:.1f}s')
    _safe_wandb_log({'compile_time_s': compile_time, 'update': 0})

    # Run remaining updates in chunks for logging
    chunk = args.log_interval
    log_rows = []
    overall_t0 = time.perf_counter()
    n_remaining = total_updates - 1
    update_idx = 1
    while n_remaining > 0:
        this = min(chunk, n_remaining)
        key, k_run = jax.random.split(key)
        t_chunk = time.perf_counter()
        params, opt_state, state, obs, _last_key, hist = train_step(
            params, opt_state, state, obs, _make_run_keys(k_run), this
        )
        rewards, losses = hist
        jax.block_until_ready(rewards)
        dt = time.perf_counter() - t_chunk
        env_steps_done = this * steps_per_update
        sps = env_steps_done / dt
        # rewards/losses shape: (n_devices, this) when pmap, (this,) when single
        mean_r = float(rewards.mean())
        mean_l = float(losses.mean())
        print(f'[train] update {update_idx:5d}-{update_idx+this-1:5d} | '
              f'rew={mean_r:+.3f} loss={mean_l:+.3f} | '
              f'{sps:.0f} env steps/sec | chunk {dt:.1f}s')
        log_rows.append((update_idx, mean_r, mean_l, sps))
        _safe_wandb_log({
            'reward/mean': mean_r,
            'loss/mean': mean_l,
            'perf/env_steps_per_sec': sps,
            'perf/chunk_seconds': dt,
            'update': update_idx + this - 1,
            'env_steps': (update_idx + this - 1) * steps_per_update,
        })
        update_idx += this
        n_remaining -= this

    total_dt = time.perf_counter() - overall_t0
    # We ran 1 warmup update + (total_updates - 1) chunked updates = total_updates,
    # but `total_dt` only times the chunked portion (compile cost is separate),
    # so divide by (total_updates - 1) for the steady-state throughput.
    total_env_steps = total_updates * steps_per_update
    chunked_env_steps = max(total_updates - 1, 0) * steps_per_update
    sps_steady = chunked_env_steps / total_dt if total_dt > 0 else 0.0
    print(f'\n[train] ===== DONE =====')
    print(f'[train] {total_updates} updates, {total_env_steps:,} env steps total, {total_dt:.1f}s chunked')
    print(f'[train] steady-state throughput: {sps_steady:.0f} env steps/sec')
    wandb.summary['total_env_steps'] = int(total_env_steps)
    wandb.summary['total_time_s'] = float(total_dt)
    wandb.summary['mean_throughput_sps'] = float(sps_steady)

    # Un-replicate params before pickling (all replicas hold identical values
    # after pmean-synced training; take device-0 slice).
    if use_pmap:
        params_to_save = jax.tree_util.tree_map(lambda x: x[0], params)
    else:
        params_to_save = params
    with open(out_dir / 'params.pkl', 'wb') as f:
        pickle.dump(jax.device_get(params_to_save), f)
    import csv
    with open(out_dir / 'log.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['update', 'mean_reward', 'mean_loss', 'env_steps_per_sec'])
        w.writerows(log_rows)
    print(f'[train] saved params → {out_dir / "params.pkl"}')
    print(f'[train] saved log → {out_dir / "log.csv"}')

    # Push final ckpt as a W&B artifact (skipped in disabled/offline modes to keep it cheap)
    if args.wandb_mode == 'online':
        try:
            art = wandb.Artifact(name=f'final-params-{ts}', type='model')
            art.add_file(str(out_dir / 'params.pkl'))
            art.add_file(str(out_dir / 'log.csv'))
            art.add_file(str(out_dir / 'args.json'))
            wandb.log_artifact(art)
        except Exception as e:
            print(f'[train] artifact upload failed ({type(e).__name__}): {e}')
    try:
        wandb.finish()
    except Exception as e:
        print(f'[train] wandb.finish failed: {e}')


if __name__ == '__main__':
    main()
