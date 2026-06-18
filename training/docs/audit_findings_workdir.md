# Audit findings — JAX env vs paper (tasl-lab/human-following-robot)

Source branches: `pure_rl_baseline` (`/tmp/hf_baseline`) and `pure_rl_meta_guided` (`/tmp/hf_pt`).

JAX env files on HPCC (current branch `feat/env-fidelity-upgrade`, HEAD `556ee4d`):
- `training/src/env/crowd_follow_env.py`
- `training/src/env/lidar.py`
- `training/src/env/geometry.py`
- `training/src/env/human_dynamics.py` (mostly deprecated)
- `training/src/env/jax_orca.py`
- `training/src/env/jax_polygons.py`

## HIGH severity (apply ALL)

### C1. Preference scheme (fundamental)
- **Paper hf_baseline** (`crowd_sim_following.py:778`):
  `self.preference_distance = np.random.uniform(1.5, 3.0)` continuous per episode.
  Obs key `preference_distance` is a single float.
- **Paper hf_pt** (`crowd_sim_following.py:82, 412-414`): preference is categorical
  index value `following_preference ∈ {-2,-1,0,1,2}`; the env's reward has
  **no preference-distance term** at all — meta policy learns via KL distillation.
- **JAX current**: hardcoded 5 fabricated distances `[1.37, 1.90, 2.29, 3.31, 3.80]`
  used both for target-spawn AND potential-shaping.
- **Patch**:
  - Add `EnvConfig.stage: int = 1` (1 = baseline / guiding-training, 2 = meta-policy training).
  - Stage 1: sample `preference_distance ~ U(1.5, 3.0)` continuous each reset.
    Obs: `preference_distance` as float scalar shape (1,).
  - Stage 2: sample `pref_index ~ U{0..4}`, emit `following_preference = index - 2` (float)
    shape (1, 1). Reward has NO preference term (`potential_reward_weight = 0`).
  - For 5 guiding policies: train each with `preference_distance` FIXED to one of
    `[1.5, 1.875, 2.25, 2.625, 3.0]` (uniform 5-quantization of paper's U(1.5, 3.0)).
    Save as `0.pkl..4.pkl`. Stage 2 loads them by index.

### C2. Target spawn distance (per stage)
- **Paper hf_baseline** (line 425-426): target spawns at `preference_distance` from robot.
- **Paper hf_pt** (line 435-436): target spawns at **fixed 2.0 m** from robot.
- **JAX**: always `desired_dist` (from PREFERENCE_DISTANCES).
- **Patch**: branch on `cfg.stage`:
  - Stage 1: target spawn distance = `preference_distance` (continuous).
  - Stage 2: target spawn distance = `2.0`.

### C3. Initial robot yaw + scene rotation
- **Paper** (`crowd_sim_following.py:404`): `set(... yaw=U(0, 2π))` random.
  Then `rotate_environment(U(0, 360°))` rotates EVERY entity globally (data aug).
- **JAX**: `robot_yaw = 0.0`, no scene rotation.
- **Patch**:
  - Sample `robot_yaw0 ~ U(0, 2π)` at reset.
  - Apply a uniform-random global rotation to (robot_xy, target_xy, human_xy, polygons)
    around origin at reset. (`rotate(xy, θ) = R(θ) @ xy`.)

### C4. spatial_edges sentinel
- **Paper** (line 657): invisible / out-of-range slots padded with `15.0`.
- **JAX** (`build_obs`): pads with `0.0` (my earlier mis-fix).
- **Patch**: revert to `15.0`.

### C5. detected_human_num floor at 1
- **Paper** (line 660-661): `if num == 0: num = 1`. The downstream policy divides
  by `detected_human_num` somewhere (paper convention).
- **JAX**: no floor (my earlier mis-fix).
- **Patch**: `detected = jnp.maximum(detected, 1.0)`.

### C7. Future-collision should NOT gate by in_range
- **Paper** (line 1045-1054): uses every human's predicted positions, no visibility mask.
- **JAX**: masks by `state.human_valid & in_range_now` (my earlier mis-fix).
- **Patch**: drop `in_range_now` from the mask; keep only `human_valid`.

### C8. Robot should NOT be in the ORCA group
- **Paper**: `robot.visible = False` in `config.sim`. Humans' ORCA neighbor list
  does NOT contain the robot.
- **JAX** (`env_step`'s ORCA call): robot included as a member with its actual velocity.
- **Patch**: drop the robot row from the ORCA group input (or set robot's
  `valid_mask=False` so it imposes no constraint).

### C10. Target re-goal threshold + stuck detection
- **Paper hf_baseline** (line 906): `norm(goal_vec) < human.radius (0.2)`. Plus a
  stuck-detection that re-goals if target's net displacement over 3 s < 0.5 m
  (lines 909-930).
- **JAX**: `reached = dist_to_goal < 0.5`, no stuck-detection.
- **Patch**:
  - Threshold to `0.2` (human radius).
  - Add stuck-detection: track recent 3.0 / dt = 12 positions in EnvState; if
    cumulative displacement < 0.5 m, re-goal.

### C12. human_num for stage 2
- **Paper hf_pt** (`train.py:107`): override `env_config.sim.human_num = 30`.
- **JAX**: always 40.
- **Patch**: when `cfg.stage == 2`, set `human_num = 30`.

## MEDIUM severity (apply the critical ones)

### D2. LiDAR max_range = 5 m (CRITICAL)
- **Paper** `lidar.max_range = 5.0`, `robot.sensor_range = 5`.
- **JAX** `LidarConfig.max_range = 12.0`.
- **Impact**: corrupts OGM "hit vs maxed-out" detection. Cells 6 m away get marked
  as "hit" in JAX but "maxed-out" in paper.
- **Patch**: `LidarConfig.max_range = 5.0`.

### D6/D7. Human attribute randomization
- **Paper** (`sample_random_attributes`): `radius ~ U(0.3, 0.4)`, `v_pref ~ U(0.7, 1.4)`
  per human spawn.
- **JAX**: all humans use `human_radius=0.2`, `target_speed=1.0`.
- **Patch**:
  - Per-human radii at reset (M-vector).
  - Per-human v_pref at reset.
  - Both broadcast through ORCA (`OrcaConfig` already accepts per-agent radii).

### D8. OGM should be STATIC-ONLY (MOST IMPORTANT MEDIUM)
- **Paper** (`generate_filtered_ogm`): does two passes — full scan AND static-only
  scan; cells only marked occupied if the two distances agree within 0.1 m (i.e.
  endpoint is a static obstacle, not a human).
- **JAX** (`rasterize_ogm`): includes humans (`_humans_as_circles` adds them to
  `circles` argument of `simulate_scan`) → humans appear in OGM.
- **Impact**: HUGE perceptual mismatch. Policy double-encounters humans (OGM +
  spatial_edges). The audit ranks this as #1 patch priority.
- **Patch**: build OGM by running `simulate_scan` with `circles=jnp.empty((0,3))`
  (static-only scan), then `rasterize_ogm` as usual.

### D11. Free-space sampling restricted to 3-region union
- **Paper** `get_random_position_in_free_space` (line 366-378): pick uniform
  `area_name` from {main, upper_right, lower}, sample inside its AABB.
- **JAX** `_sample_free`: samples from `[-arena_size, +arena_size]^2` square; can
  spawn outside walls.
- **Patch**: track 3 region AABBs in EnvState; sample uniformly within union,
  then SDF-reject.

## DEFERRED (per audit, low impact or expensive)

- **C9** Per-human ORCA with neighbors pref_vel=0 — paper runs M separate ORCA
  solves per step; ours runs one global solve. Expensive to replicate exactly;
  audit says defer.
- **C11** Reward-timing 1-step shift — small effect at γ=0.99. Defer.
- **D1** LiDAR n_rays — set to 360 (vs JAX 1080). Cosmetic; OGM-bound anyway.
  Apply for completeness.
- **D4** Leg-rendering 2 small circles vs 1 big circle. Minor.
- **D5** ORCA `+0.01` to radius. Negligible.
