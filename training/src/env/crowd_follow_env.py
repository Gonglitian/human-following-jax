"""GPU-resident human-following env, JAX rewrite.

API (PureJaxRL-style functional, NOT gym.Env):

    cfg = EnvConfig()
    key, sub = jax.random.split(key)
    env_state, obs = env_reset(sub, cfg)
    for _ in range(...):
        key, sub = jax.random.split(key)
        action = policy(obs)                 # shape (2,) — vx, vy
        env_state, obs, reward, done, info = env_step(sub, env_state, action, cfg)

Vectorize via ``jax.vmap`` over the first axis of state arrays. The whole
``env_step`` is one ``jit``-compiled function — the entire rollout can be
fused into a single XLA program with ``lax.scan`` for max throughput.

Differences vs the original PyTorch env (see docs/PORT_SCOPE.md):
  * Obstacles are rotated-box / L-shape polygons matching the paper's
    ``generate_obstacles`` distribution (was: axis-aligned boxes).
  * Human dynamics use proper ORCA (was: Helbing social force placeholder).
  * Trajectory prediction uses constant velocity for ``predict_steps`` frames
    (good enough for spatial_edges; original used GST).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .lidar import (
    LidarConfig, OgmConfig, simulate_scan, rasterize_ogm,
    rasterize_filtered_ogm, make_angles,
)
from .human_dynamics import HumanConfig  # kept for back-compat (HumanConfig still has radius/desired_speed used by callers)
from . import aci as _aci
from .jax_orca import OrcaConfig, apply_orca
from .jax_polygons import (
    V_MAX,
    SpawnConfig,
    spawn_polygons,
    point_to_polygon_signed_distance,
    _polygon_edges,
)


# ----- Config -----------------------------------------------------------------
class EnvConfig(NamedTuple):
    arena_size: float = 18.0      # m (half-width). Matches paper sim.arena_size=18.
    # ``n_boxes``, ``box_min_size``, ``box_max_size`` are kept (deprecated)
    # so the old --n-boxes CLI plumbing in train.py / eval.py / bench keeps
    # constructing an EnvConfig without errors. They are NOT consumed by the
    # polygon-based obstacle pipeline; the paper's full distribution comes
    # from ``jax_polygons.SpawnConfig`` (10 walls + 10 rotated inner boxes).
    n_boxes: int = 6              # DEPRECATED — see comment above
    box_min_size: float = 1.5     # DEPRECATED
    box_max_size: float = 3.0     # DEPRECATED
    max_human_num: int = 45       # match original obs_space
    human_num: int = 40           # paper sim.human_num=40
    predict_steps: int = 5
    time_step: float = 0.25
    max_steps: int = 197          # paper triggers success at global_time >= time_limit-1
                                  # = 49s, i.e. step_count >= 196 → episode length 197.
                                  # (paper time_limit=50, time_step=0.25)
    robot_radius: float = 0.3
    human_radius: float = 0.2     # NEW: matches paper config.humans.radius
    robot_v_pref: float = 1.2
    follow_distance_min: float = 0.4              # collision with target
    follow_distance_max: float = 4.5              # target lost (paper: 4.5)
    collision_penalty: float = -20.0              # paper: -20
    success_reward: float = 25.0                  # paper: +25 on timeout-without-collision
    # Discomfort penalty fires per step when within zone:
    #   penalty = (d - zone) * factor * dt  (negative since d < zone)
    discomfort_dist_human: float = 0.25           # paper: 0.25
    discomfort_dist_obstacle: float = 0.50        # paper: 0.50
    discomfort_penalty_factor: float = 10.0       # paper: 10
    target_speed: float = 1.0                     # paper humans.v_pref = 1.0
    # Paper-fidelity preference scheme (audit C1):
    #
    # * Stage 1 (baseline / guiding-policy training): preference_distance is
    #   sampled continuously per episode from U(1.5, 3.0) — matches
    #   ``crowd_sim_following.py:778`` in the pure_rl_baseline branch.
    #   For training 5 *separate* guiding policies, set fixed_pref_index ∈
    #   {0..4}; the per-episode preference_distance is then snapped to one
    #   of ``GUIDING_PREFERENCE_DISTANCES = [1.5, 1.875, 2.25, 2.625, 3.0]``
    #   (uniform 5-quantization of the continuous range).
    # * Stage 2 (meta + KL distillation): the obs key is the categorical
    #   ``following_preference ∈ {-2..+2}`` (a float), and the reward has NO
    #   preference-distance term (``potential_reward_weight=0``). Meta
    #   policy learns preference behaviour via KL from the 5 guiding
    #   policies, matching ``pure_rl_meta_guided/crowd_sim_following.py:82``.
    stage: int = 1                                # 1 = baseline/guiding | 2 = meta
    # Legacy: kept so older configs / unit tests still construct EnvConfig.
    preference_dists: tuple = (1.37, 1.90, 2.29, 3.31, 3.80)
    # Stage-1: set fixed_pref_index ∈ {0..4} to FREEZE the continuous
    # preference distance to one of the 5 quantized values
    # ``GUIDING_PREFERENCE_DISTANCES``. -1 = continuous U(1.5, 3.0).
    fixed_pref_index: int = -1
    # Stage-1: Ng et al. 1999 potential-based shaping w * (Φ(s') - Φ(s)),
    # Φ(s) = -|target_dist - preference_distance|. Stage-2: 0.
    potential_reward_weight: float = 0.0
    # V14.2: additive dense penalty `-w · |target_dist - preference_distance|`
    # per step. Augments the differential potential shaping with a stable
    # absolute signal — useful because Δ-potential is 0 when the robot is
    # static at any distance, leaving "stay anywhere safe" as a local
    # optimum. 0 disables (legacy). 0.1 ≈ -0.4 reward/step at worst-case
    # |Δd| = 4 m; compare collision_penalty=-20 (one-shot), discomfort
    # ~-0.2/step → dense distance dominant but not overwhelming.
    dense_distance_reward_weight: float = 0.0

    # ==== CRL / PPO-Lagrangian (paper §3.1, lidar_crl branch) ====
    # When True, env_step emits 3 per-step costs in info AND the reward becomes
    # terminal-only (success/collision); following distance + safety are then
    # enforced by the cost constraints, not by reward shaping. Used for stage-1
    # guiding training under PPO-Lagrangian. (Leave False for plain-PPO / meta.)
    constrain_cost: bool = False
    personal_distance: float = 0.6                # d_comfort for following cost (lidar_crl: 0.6)
    following_cost_k: float = 0.05                 # k in C_following = k·(d - d_comfort) (lidar_crl: 0.05)
    # ACI (Adaptive Conformal Inference, lidar_crl dt_aci): when True, env_step
    # runs DtACI per agent, emits conformity scores in obs (aci_input) AND replaces
    # the human-safety cost with the conformal intrusion cost. Needs constrain_cost.
    aci_input: bool = False


# Legacy fabricated quantization (kept for back-compat tests).
PREFERENCE_DISTANCES = jnp.array([1.37, 1.90, 2.29, 3.31, 3.80])

# Paper-fidelity 5-quantization of U(1.5, 3.0) for stage-1 guiding policies.
# Index i (0..4) → 1.5 + (i / 4) * (3.0 - 1.5). Stage 2 maps index → value-2
# to produce following_preference ∈ {-2,-1,0,1,2}.
GUIDING_PREFERENCE_DISTANCES = jnp.array([1.5, 1.875, 2.25, 2.625, 3.0])

# Static polygon-layout config. Same SpawnConfig() instance for all envs —
# vmap broadcasts it as a Python (static) arg through ``spawn_polygons``.
# FIX 2026-06-17 (arena drift): spawn arena_size is now 18 (SpawnConfig default),
# matching the paper / PyTorch runtime (sim.arena_size=18). The previous default
# (10) came from a stale "# 10" comment in the baseline and collapsed the maze.
# EnvConfig.arena_size=18 is also the LiDAR / ORCA neighbour-reach half-width.
_POLY_SPAWN_CFG = SpawnConfig()
# Total padded segment count: each polygon contributes V_MAX edges. Padded
# edges + invalid slots are made degenerate-and-far so ORCA's distance gate
# masks them out.
_MAX_POLYS = _POLY_SPAWN_CFG.max_polygons
_NUM_OBSTACLE_SEGMENTS = _MAX_POLYS * V_MAX


def collision_radius(entity_kind: str, cfg: EnvConfig) -> float:
    """Single source of truth for an entity's collision-body radius.

    Both LiDAR rendering (``_humans_as_circles``) and the dynamics step's
    collision / discomfort / future-collision checks must agree on the radius
    of each entity — otherwise the agent sees a different-sized obstacle than
    the one that actually causes a termination, which is a silent training
    bug. Every site that needs a radius must come through this function.

    Args:
        entity_kind: ``"robot"``, ``"human"``, or ``"target"`` (the target is
            a special human and shares its footprint).
        cfg: env config (contains the underlying numerical values).

    Returns:
        Python float (NOT a JAX array) — resolved at trace time so JIT/vmap
        treat it as a compile-time constant.
    """
    if entity_kind == 'robot':
        return cfg.robot_radius
    if entity_kind in ('human', 'target'):
        return cfg.human_radius
    raise ValueError(f'Unknown entity_kind for collision: {entity_kind!r}')


# ----- State -----------------------------------------------------------------
class EnvState(NamedTuple):
    """Per-env dynamic state. Vmap over leading batch axis."""
    # Robot
    robot_xy: jax.Array          # (2,)
    robot_vel: jax.Array         # (2,)
    robot_yaw: jax.Array         # scalar
    # Target human (just one)
    target_xy: jax.Array         # (2,)
    target_vel: jax.Array        # (2,)
    target_goal: jax.Array       # (2,) — where the target is heading
    # Other humans (M = max_human_num; first `human_num` are valid)
    human_xy: jax.Array          # (M, 2)
    human_vel: jax.Array         # (M, 2)
    human_goal: jax.Array        # (M, 2)
    human_valid: jax.Array       # (M,) bool — currently active
    # Per-human attributes (audit D6/D7): sampled at reset from
    #   radius ~ U(0.3, 0.4),  v_pref ~ U(0.7, 1.4)
    # — matches utils/agent.py::sample_random_attributes().
    human_radius_arr: jax.Array  # (M,)  float — per-human radius
    human_v_pref_arr: jax.Array  # (M,)  float — per-human preferred speed
    # ORCA neighbor_dist: FIXED 3.0, matching the original config.orca.neighbor_dist=3
    # (config.py:145). It is NOT part of randomize_attributes (which only covers
    # radius / v_pref / policy), so the previous U(5,10) sampling was a deviation
    # — corrected 2026-06-17.
    orca_neighbor_dist: jax.Array  # scalar float (= 3.0)
    # Static obstacles (rotated-box / L-shape polygons matching paper distribution)
    polygons: jax.Array          # (max_polys, V_MAX, 2)
    n_verts: jax.Array           # (max_polys,) int32
    valid_polygons: jax.Array    # (max_polys,) bool
    # Pre-baked line segments for ORCA. Padded segments are degenerate
    # (a == b) and placed far away, so ORCA's distance gate masks them.
    obstacle_segments: jax.Array # (max_polys * V_MAX, 2, 2)
    # 3-region AABBs for free-space sampling (audit D11). Matches the
    # paper's get_random_position_in_free_space which picks uniformly from
    # {main, upper_right, lower}. Each AABB is [xmin, ymin, xmax, ymax],
    # rotated alongside the rest of the scene at reset.
    region_aabbs: jax.Array      # (3, 4)  float
    # OGM history rolling buffer
    ogm_history: jax.Array       # (history_len, H, W) int8
    # Stage-1: per-episode continuous preference_distance ∈ [1.5, 3.0]
    # (audit C1). For fixed_pref_index>=0 this is one of the 5
    # GUIDING_PREFERENCE_DISTANCES. Stage-2: the value is set from
    # pref_index (= index in {0..4}) to GUIDING_PREFERENCE_DISTANCES[idx]
    # but reward weight is 0; obs uses pref_index-2 as
    # ``following_preference``.
    preference_distance: jax.Array  # scalar float
    pref_index: jax.Array           # scalar int in [0..4]  (stage-2 obs)
    # Stuck-detection rolling buffer for target re-goal (audit C10):
    # last 12 target positions = 3.0 s window at dt=0.25.
    target_recent_xy: jax.Array     # (12, 2)
    target_recent_idx: jax.Array    # scalar int — next write slot
    # Bookkeeping
    step_count: jax.Array        # scalar
    key: jax.Array               # PRNG (for stochastic target re-goal)
    # Potential-based reward shaping carry: previous step's
    # Φ(s) = -|target_dist - desired_dist|. When cfg.potential_reward_weight
    # is 0 this is read but its contribution to reward is zero.
    prev_potential: jax.Array    # scalar
    # ---- ACI (DtACI conformal) state, agents = [target] + M humans = (M+1) ----
    # index 0 = target, 1..M = humans. See env/aci.py. Always present (fixed
    # shape); only evolved/consumed when cfg.aci_input is True.
    aci_ep: jax.Array            # (M+1, ACI_H, ACI_E) expert predictions
    aci_ew: jax.Array            # (M+1, ACI_H, ACI_E) expert weights
    aci_ce: jax.Array            # (M+1, ACI_H) int — current expert
    aci_hist_pos: jax.Array      # (M+1, ACI_H, 2) — last ACI_H agent positions
    aci_hist_vel: jax.Array      # (M+1, ACI_H, 2) — last ACI_H agent velocities


def _aci_init_fields(target_xy, human_xy, max_human_num):
    """Initial ACI state for the (M+1) agents (index 0 = target, 1..M = humans).
    History buffers are seeded with the spawn position (vel 0); per-horizon
    validity gates early-step updates until enough history accrues."""
    A = max_human_num + 1
    ep, ew, ce = _aci.aci_init(A)
    all_xy = jnp.concatenate([target_xy[None, :], human_xy], axis=0)          # (A,2)
    hist_pos = jnp.broadcast_to(all_xy[:, None, :], (A, _aci.ACI_H, 2)).astype(jnp.float32)
    hist_vel = jnp.zeros((A, _aci.ACI_H, 2), jnp.float32)
    return dict(aci_ep=ep, aci_ew=ew, aci_ce=ce, aci_hist_pos=hist_pos, aci_hist_vel=hist_vel)


# ----- Polygon helpers --------------------------------------------------------
def _polygons_to_segments(polygons: jax.Array, n_verts: jax.Array,
                          valid_polygons: jax.Array) -> jax.Array:
    """Flatten polygon edges into a ``(M*V_MAX, 2, 2)`` segment array for ORCA.

    Edge construction reuses :func:`jax_polygons._polygon_edges`, which
    correctly handles the closing edge under our "repeat last vertex" padding.
    Padded edges (``idx >= n_verts``) and invalid polygon slots are mapped to
    a degenerate segment at ``(+1e6, +1e6) → (+1e6, +1e6)`` — far outside the
    arena and zero-length, so ORCA's ``active = dist < neighbor_dist + r``
    gate suppresses them.
    """
    FAR = 1e6

    def per_poly(poly, nv, valid):
        a, b = _polygon_edges(poly, nv)                    # (V_MAX, 2) each
        edge_mask = jnp.arange(V_MAX) < nv                 # (V_MAX,)
        keep = edge_mask & valid                           # (V_MAX,)
        far_pt = jnp.full((2,), FAR, dtype=poly.dtype)
        a_out = jnp.where(keep[:, None], a, far_pt)
        b_out = jnp.where(keep[:, None], b, far_pt)
        return jnp.stack([a_out, b_out], axis=1)           # (V_MAX, 2, 2)

    segs = jax.vmap(per_poly)(polygons, n_verts, valid_polygons)  # (M, V_MAX, 2, 2)
    return segs.reshape(-1, 2, 2)                                 # (M*V_MAX, 2, 2)


def _min_polygon_clearance(point: jax.Array, polygons: jax.Array,
                           n_verts: jax.Array, valid_polygons: jax.Array
                           ) -> jax.Array:
    """Min signed distance from ``point`` to ANY valid polygon (positive = outside)."""
    sds = point_to_polygon_signed_distance(point, polygons, n_verts, valid_polygons)
    return jnp.min(sds)


# ----- Reset -----------------------------------------------------------------
def _sample_free(key: jax.Array, polygons: jax.Array, n_verts: jax.Array,
                 valid_polygons: jax.Array, region_aabbs: jax.Array,
                 cfg: EnvConfig,
                 n_attempts: int = 16, margin: float = 0.5) -> jax.Array:
    """JAX-friendly rejection sampler restricted to the paper's 3-region union.

    Paper ``get_random_position_in_free_space`` (audit D11): pick uniform
    ``area_name`` from {main, upper_right, lower}, then sample inside its
    AABB shrunk by 0.5 m. We replicate that: per attempt, choose a region
    uniformly, sample inside, then pick the candidate with the largest
    polygon SDF clearance.

    ``region_aabbs`` is in the env's frame *after* the global rotation, so
    "inside the AABB" is approximate after rotation — but the SDF max
    argmax across 16 candidates rejects bad samples anyway.
    """
    keys = jax.random.split(key, n_attempts)

    def _one(k):
        k_r, k_xy = jax.random.split(k)
        r_idx = jax.random.randint(k_r, (), 0, 3)
        aabb = region_aabbs[r_idx]
        # Note: after global rotation region_aabbs[*] still bounds the same
        # axis-aligned region rectangles in *unrotated* coords; the rotation
        # is applied at the end of reset to polygons + region_aabbs alike.
        # Sample inside the rectangle with a margin.
        u = jax.random.uniform(k_xy, (2,), minval=0.0, maxval=1.0)
        x = aabb[0] + margin + u[0] * jnp.maximum(0.0, aabb[2] - aabb[0] - 2 * margin)
        y = aabb[1] + margin + u[1] * jnp.maximum(0.0, aabb[3] - aabb[1] - 2 * margin)
        return jnp.stack([x, y])
    pts = jax.vmap(_one)(keys)                                          # (n_attempts, 2)
    sd_min = jax.vmap(lambda p: _min_polygon_clearance(
        p, polygons, n_verts, valid_polygons))(pts)                     # (n_attempts,)
    return pts[jnp.argmax(sd_min)]


def _spawn_agents(key: jax.Array, polygons: jax.Array, n_verts: jax.Array,
                  valid_polygons: jax.Array, region_aabbs: jax.Array,
                  cfg: EnvConfig, target_spawn_dist: jax.Array):
    """Spawn robot + target + other humans in free space (polygon-aware).

    The target spawns at ``target_spawn_dist`` from the robot — stage-1 uses
    the continuous preference distance (so Φ_0 = 0 spawn convention from
    pure_rl_baseline), stage-2 uses the fixed 2.0 m from pure_rl_meta_guided.

    All sampling happens in the unrotated frame; ``env_reset`` applies a
    rigid global rotation afterward to robot+target+humans+polygons.

    Returns (robot_xy, target_xy, target_goal, human_xys, human_goals).
    """
    M = cfg.max_human_num
    # Split keys: 1 robot, 1 target-direction, 1 target-goal, M human-xy, M human-goal
    keys = jax.random.split(key, 3 + 2 * M)
    robot_xy = _sample_free(keys[0], polygons, n_verts, valid_polygons,
                            region_aabbs, cfg)
    angle = jax.random.uniform(keys[1], (), minval=0, maxval=2 * jnp.pi)
    target_xy = robot_xy + jnp.array([jnp.cos(angle), jnp.sin(angle)]) * target_spawn_dist
    target_goal = _sample_free(keys[2], polygons, n_verts, valid_polygons,
                               region_aabbs, cfg)

    # Per-human free-space spawn + free-space goal — vmap over M
    h_xys = jax.vmap(lambda k: _sample_free(
        k, polygons, n_verts, valid_polygons, region_aabbs, cfg))(
        keys[3:3 + M])
    h_goals = jax.vmap(lambda k: _sample_free(
        k, polygons, n_verts, valid_polygons, region_aabbs, cfg))(
        keys[3 + M:3 + 2 * M])

    # Spawn min-distance vs the robot (matches original rejection sampling's
    # inter-agent spacing, crowd_sim_following.py:486-512). _sample_free only
    # avoids OBSTACLES, so a human can spawn on top of the robot → instant,
    # unavoidable HumanCollision at step 0 (a real HCR floor). Push any human
    # within (r_robot + r_human + discomfort) radially out to that distance.
    r_robot = collision_radius('robot', cfg)
    min_sep = r_robot + cfg.human_radius + cfg.discomfort_dist_human  # human radius (fixed 0.2, original random_radii=False)
    to_h = h_xys - robot_xy[None, :]                      # (M, 2)
    d = jnp.linalg.norm(to_h, axis=-1)                    # (M,)
    push = jnp.maximum(min_sep - d, 0.0)                  # (M,)
    h_xys = h_xys + (to_h / (d[:, None] + 1e-6)) * push[:, None]
    return robot_xy, target_xy, target_goal, h_xys, h_goals


def env_reset(key: jax.Array, cfg: EnvConfig,
              lidar_cfg: LidarConfig, ogm_cfg: OgmConfig,
              human_cfg: HumanConfig) -> tuple[EnvState, dict]:
    """Initial state + first observation.

    Patches applied (see audit_findings.md):
      * C1: stage-conditional preference scheme.
      * C2: stage-conditional target spawn distance
            (stage-1: preference_distance; stage-2: fixed 2.0 m).
      * C3: random robot yaw0 ∈ U(0, 2π) + rigid global rotation.
      * D6/D7: per-human radius FIXED 0.2, v_pref FIXED 1.0 (original code
        random_radii=False / random_v_pref=False; #4b 2026-06-17).
      * D11: 3-region free-space sampling (region_aabbs in state).
      * D8: OGM uses STATIC-only scan (no humans).
    """
    (key, k_poly, k_pref, k_pref_d, k_agent, k_yaw, k_rot,
     k_hradius, k_hvpref, k_nd, k_state) = jax.random.split(key, 11)

    polygons, n_verts, valid_polygons, region_aabbs = spawn_polygons(
        k_poly, _POLY_SPAWN_CFG)

    # ---- Stage-conditional preference (audit C1) ----
    # Stage 1: continuous U(1.5, 3.0) unless fixed_pref_index ≥ 0 (quantized).
    # Stage 2: pref_index ∈ U{0..4} (used to emit following_preference in obs).
    if cfg.stage == 2:
        pref_index = jax.random.randint(k_pref, (),
                                        0, GUIDING_PREFERENCE_DISTANCES.shape[0])
        # Stage-2 preference_distance is unused for the reward (w=0) but we
        # snap to the same quantization to keep info consistent.
        preference_distance = GUIDING_PREFERENCE_DISTANCES[pref_index]
        target_spawn_dist = jnp.asarray(2.0, dtype=jnp.float32)            # C2
    else:
        if cfg.fixed_pref_index >= 0:
            # Stage-1 guiding-policy: lock to one of the 5 quantized distances.
            pref_index = jnp.asarray(cfg.fixed_pref_index, dtype=jnp.int32)
            preference_distance = GUIDING_PREFERENCE_DISTANCES[pref_index]
        else:
            # Stage-1 baseline (default): continuous U(1.5, 3.0).
            preference_distance = jax.random.uniform(k_pref_d, (),
                                                     minval=1.5, maxval=3.0)
            # pref_index is not used in stage-1 obs (it's a stage-2 concept),
            # but EnvState needs a value; use the nearest of the 5 quantized.
            idx_f = (preference_distance - 1.5) / (3.0 - 1.5) * 4.0
            pref_index = jnp.clip(jnp.round(idx_f), 0, 4).astype(jnp.int32)
        target_spawn_dist = preference_distance                            # C2

    robot_xy, target_xy, target_goal, h_xys, h_goals = _spawn_agents(
        k_agent, polygons, n_verts, valid_polygons, region_aabbs, cfg,
        target_spawn_dist=target_spawn_dist,
    )
    valid = jnp.arange(cfg.max_human_num) < cfg.human_num

    # ---- Per-human attributes ----
    # FIX 2026-06-17 (#4b, align to ORIGINAL CODE): the baseline config has
    # humans.random_radii=False and humans.random_v_pref=False, so every human
    # has a FIXED radius (config.humans.radius=0.2) and a FIXED preferred speed
    # (config.humans.v_pref=1.0). Previously these were sampled U(0.3,0.4) /
    # U(0.7,1.4) to match the PAPER's stated ranges; user chose code-fidelity.
    # (k_hradius / k_hvpref keys are now unused but kept so the split layout and
    # downstream PRNG stream are unchanged.)
    human_radius_arr = jnp.full((cfg.max_human_num,), cfg.human_radius)  # 0.2
    human_v_pref_arr = jnp.full((cfg.max_human_num,), 1.0)               # humans.v_pref=1.0
    # FIX 2026-06-17: the original config FIXES orca.neighbor_dist=3
    # (config.py:145); it is NOT part of randomize_attributes. Align to that
    # fixed value instead of the previous U(5,10) sampling. (k_nd now unused.)
    orca_neighbor_dist = jnp.asarray(3.0, dtype=jnp.float32)

    # ---- Random initial robot yaw + global rotation (audit C3) ----
    robot_yaw0 = jax.random.uniform(k_yaw, (), minval=0.0, maxval=2 * jnp.pi)
    rot_theta = jax.random.uniform(k_rot, (), minval=0.0, maxval=2 * jnp.pi)
    cos_t = jnp.cos(rot_theta)
    sin_t = jnp.sin(rot_theta)
    robot_xy = _rotate_xy(robot_xy, cos_t, sin_t)
    target_xy = _rotate_xy(target_xy, cos_t, sin_t)
    target_goal = _rotate_xy(target_goal, cos_t, sin_t)
    h_xys = _rotate_xy(h_xys, cos_t, sin_t)
    h_goals = _rotate_xy(h_goals, cos_t, sin_t)
    polygons = _rotate_xy(polygons, cos_t, sin_t)
    region_aabbs = _rotate_aabbs(region_aabbs, cos_t, sin_t)
    # robot_yaw0 also rotates by rot_theta.
    robot_yaw0 = (robot_yaw0 + rot_theta) % (2 * jnp.pi)

    obstacle_segments = _polygons_to_segments(polygons, n_verts, valid_polygons)

    # ---- Initial filtered OGM (audit D4 + D8 extended) ----
    # Run dual scan (full = polygons + legs, static = polygons only) and
    # filter occupied cells by agreement. At reset, humans start with
    # zero velocity so leg orientation is taken from goal direction.
    h_zero_vel = jnp.zeros_like(h_xys)
    ogm0 = _filtered_ogm_step(
        robot_xy, robot_yaw0, polygons, n_verts, valid_polygons,
        target_xy, jnp.zeros(2), target_goal,
        h_xys, h_zero_vel, h_goals, valid,
        lidar_cfg, ogm_cfg,
    )
    # B1 audit fix: paper crowd_sim_following.py:709 collapses the
    # three-valued filtered OGM {-1=unknown, 0=free, 100=occupied} to
    # {0, 1} before feeding it to the policy. Our raw filtered OGM is
    # {-1, 0, +1}; map +1→1, else→0 to match paper.
    ogm0 = jnp.where(ogm0 == 1, jnp.int8(1), jnp.int8(0))
    ogm_hist = jnp.stack([ogm0] * ogm_cfg.history_len, axis=0)

    initial_target_dist = jnp.linalg.norm(target_xy - robot_xy)
    initial_prev_potential = -jnp.abs(initial_target_dist - preference_distance)

    # Stuck-detection buffer (audit C10) — seed with target's spawn pose so
    # cumulative displacement starts at 0.
    target_recent_xy = jnp.tile(target_xy[None, :], (12, 1))

    state = EnvState(
        robot_xy=robot_xy,
        robot_vel=jnp.zeros(2),
        robot_yaw=robot_yaw0,
        target_xy=target_xy,
        target_vel=jnp.zeros(2),
        target_goal=target_goal,
        human_xy=h_xys,
        human_vel=jnp.zeros((cfg.max_human_num, 2)),
        human_goal=h_goals,
        human_valid=valid,
        human_radius_arr=human_radius_arr,
        human_v_pref_arr=human_v_pref_arr,
        orca_neighbor_dist=orca_neighbor_dist,
        polygons=polygons,
        n_verts=n_verts,
        valid_polygons=valid_polygons,
        obstacle_segments=obstacle_segments,
        region_aabbs=region_aabbs,
        ogm_history=ogm_hist,
        preference_distance=preference_distance,
        pref_index=pref_index,
        target_recent_xy=target_recent_xy,
        target_recent_idx=jnp.array(0, dtype=jnp.int32),
        step_count=jnp.array(0),
        key=k_state,
        prev_potential=initial_prev_potential,
        **_aci_init_fields(target_xy, h_xys, cfg.max_human_num),
    )
    obs = build_obs(state, cfg, lidar_cfg, ogm_cfg)
    return state, obs


def _humans_as_circles(target_xy, human_xys, human_valid, cfg,
                       human_radii=None, target_radius=None):
    """Stack target + valid humans as ``(M+1, 3)`` circle obstacles for LiDAR.

    With paper-fidelity randomization (audit D6/D7), each human and the
    target carry their own sampled radius (U(0.3, 0.4)). If ``human_radii``
    / ``target_radius`` are None, falls back to the legacy single
    ``collision_radius`` value.

    Invalid humans get radius 0 (no LiDAR return).
    """
    if target_radius is None:
        r_target = collision_radius('target', cfg)
    else:
        r_target = target_radius
    target_circle = jnp.stack([target_xy[0], target_xy[1], jnp.asarray(r_target)])[None, :]
    if human_radii is None:
        r_human = collision_radius('human', cfg)
        radii = jnp.where(human_valid, r_human, 0.0)
    else:
        radii = jnp.where(human_valid, human_radii, 0.0)
    human_circles = jnp.concatenate([human_xys, radii[:, None]], axis=-1)
    return jnp.concatenate([target_circle, human_circles], axis=0)


# Paper LiDAR leg-rendering constants (audit D4).
# crowd_sim/envs/utils/lidar_sensor.py:369 / config.py:135-136
_LEG_RADIUS = 0.05
_LEG_SEPARATION = 0.15


def _human_theta(vel: jax.Array, goal_xy: jax.Array, agent_xy: jax.Array,
                 eps: float = 1e-3) -> jax.Array:
    """Heading angle for a moving agent.

    Paper's lidar_sensor.py uses ``human_theta`` directly (passed in from
    the human's state). For stationary humans (|v| < eps) we fall back to
    the goal direction, which matches what a planning-based ORCA agent
    would face. Both inputs broadcast — pass shapes ``(*..., 2)`` and get
    ``(*...,)`` thetas.
    """
    speed = jnp.linalg.norm(vel, axis=-1)
    theta_vel = jnp.arctan2(vel[..., 1], vel[..., 0])
    goal_diff = goal_xy - agent_xy
    theta_goal = jnp.arctan2(goal_diff[..., 1], goal_diff[..., 0])
    return jnp.where(speed > eps, theta_vel, theta_goal)


def _humans_as_legs(target_xy: jax.Array, target_vel: jax.Array,
                    target_goal: jax.Array,
                    human_xy: jax.Array, human_vel: jax.Array,
                    human_goal: jax.Array, human_valid: jax.Array,
                    leg_radius: float = _LEG_RADIUS,
                    leg_separation: float = _LEG_SEPARATION) -> jax.Array:
    """Render target + all humans as 2-leg circles per agent (audit D4).

    Each agent contributes 2 small circles of ``leg_radius`` (paper: 0.05 m)
    offset by ``±leg_separation/2`` (paper: 0.15 m) perpendicular to the
    agent's heading direction. Matches ``lidar_sensor.py:367-376`` exactly.

    Returns ``(2*(M+1), 3)`` array of ``[cx, cy, r]`` circles. Invalid
    humans get ``r=0`` so they don't return any LiDAR hit.
    """
    half_sep = leg_separation / 2.0

    # ---- Target legs ----
    t_theta = _human_theta(target_vel, target_goal, target_xy)
    t_sin = jnp.sin(t_theta)
    t_cos = jnp.cos(t_theta)
    t_left = jnp.stack([target_xy[0] - half_sep * t_sin,
                        target_xy[1] + half_sep * t_cos])
    t_right = jnp.stack([target_xy[0] + half_sep * t_sin,
                         target_xy[1] - half_sep * t_cos])
    r_t = jnp.asarray(leg_radius, dtype=t_left.dtype)
    t_legs = jnp.stack([
        jnp.concatenate([t_left, r_t[None]]),
        jnp.concatenate([t_right, r_t[None]]),
    ], axis=0)                                                 # (2, 3)

    # ---- Human legs ----
    h_theta = _human_theta(human_vel, human_goal, human_xy)    # (M,)
    h_sin = jnp.sin(h_theta)
    h_cos = jnp.cos(h_theta)
    h_left = jnp.stack([human_xy[..., 0] - half_sep * h_sin,
                        human_xy[..., 1] + half_sep * h_cos], axis=-1)
    h_right = jnp.stack([human_xy[..., 0] + half_sep * h_sin,
                         human_xy[..., 1] - half_sep * h_cos], axis=-1)
    h_r = jnp.where(human_valid, leg_radius, 0.0)              # (M,)
    h_left_circ = jnp.concatenate([h_left, h_r[:, None]], axis=-1)
    h_right_circ = jnp.concatenate([h_right, h_r[:, None]], axis=-1)
    h_legs = jnp.concatenate([h_left_circ, h_right_circ], axis=0)  # (2M, 3)

    return jnp.concatenate([t_legs, h_legs], axis=0)           # (2*(M+1), 3)


def _filtered_ogm_step(robot_xy: jax.Array, robot_yaw: jax.Array,
                       polygons: jax.Array, n_verts: jax.Array,
                       valid_polygons: jax.Array,
                       target_xy: jax.Array, target_vel: jax.Array,
                       target_goal: jax.Array,
                       human_xy: jax.Array, human_vel: jax.Array,
                       human_goal: jax.Array, human_valid: jax.Array,
                       lidar_cfg: LidarConfig,
                       ogm_cfg: OgmConfig) -> jax.Array:
    """Paper-fidelity filtered OGM (audit D4 + D8 extended).

    Runs two LiDAR scans:
    * ``scan_full``: includes target + humans rendered as 2 leg-circles each.
    * ``scan_static``: polygons only (no dynamic obstacles).

    Then ``rasterize_filtered_ogm`` produces the 3-value grid {-1, 0, +1}
    by marking endpoints as occupied only where the two scans agree
    within 0.1 m — humans are filtered out, and walls occluded by humans
    stay UNKNOWN rather than being recovered from the static scan.
    """
    leg_circles = _humans_as_legs(target_xy, target_vel, target_goal,
                                  human_xy, human_vel, human_goal, human_valid)
    scan_full = simulate_scan(robot_xy, robot_yaw,
                              polygons, n_verts, valid_polygons,
                              leg_circles, lidar_cfg)
    static_circles = jnp.empty((0, 3), dtype=jnp.float32)
    scan_static = simulate_scan(robot_xy, robot_yaw,
                                polygons, n_verts, valid_polygons,
                                static_circles, lidar_cfg)
    return rasterize_filtered_ogm(scan_full, scan_static, ogm_cfg, lidar_cfg)


def _rotate_xy(xy: jax.Array, cos_t: jax.Array, sin_t: jax.Array) -> jax.Array:
    """Apply 2D rotation around origin to ``xy`` of shape (..., 2)."""
    x = xy[..., 0]
    y = xy[..., 1]
    return jnp.stack([cos_t * x - sin_t * y,
                      sin_t * x + cos_t * y], axis=-1)


def _rotate_aabbs(aabbs: jax.Array, cos_t: jax.Array, sin_t: jax.Array) -> jax.Array:
    """Rotate ``(K, 4)`` axis-aligned bboxes; return new axis-aligned bboxes
    of the rotated rectangles (their bounding boxes).

    For free-space sampling we only need a containing region; using the
    AABB of the rotated rectangle is conservative-enough — the SDF check
    in ``_sample_free`` removes any candidate that fell inside a polygon.
    """
    xmin = aabbs[:, 0]; ymin = aabbs[:, 1]
    xmax = aabbs[:, 2]; ymax = aabbs[:, 3]
    corners = jnp.stack([
        jnp.stack([xmin, ymin], axis=-1),
        jnp.stack([xmax, ymin], axis=-1),
        jnp.stack([xmax, ymax], axis=-1),
        jnp.stack([xmin, ymax], axis=-1),
    ], axis=1)                                    # (K, 4, 2)
    rotated = _rotate_xy(corners, cos_t, sin_t)   # (K, 4, 2)
    new_min = jnp.min(rotated, axis=1)
    new_max = jnp.max(rotated, axis=1)
    return jnp.concatenate([new_min, new_max], axis=-1)


# ----- Observation -----------------------------------------------------------
def build_obs(state: EnvState, cfg: EnvConfig,
              lidar_cfg: LidarConfig, ogm_cfg: OgmConfig) -> dict:
    """Build the obs dict matching the original env's schema."""
    # robot_node: (1, 7) px, py, r, gx, gy, v_pref, theta
    robot_node = jnp.array([
        state.robot_xy[0], state.robot_xy[1],
        collision_radius('robot', cfg),
        state.target_xy[0], state.target_xy[1],  # gx, gy = current target pos
        cfg.robot_v_pref,
        state.robot_yaw,
    ])[None, :]

    # temporal_edges: (1, 2) — robot vel
    temporal_edges = state.robot_vel[None, :]

    # spatial_edges: (max_human_num, 2*(predict_steps+1)) — sorted by distance (O1)
    ks = jnp.arange(cfg.predict_steps + 1) * cfg.time_step
    rel = (state.human_xy[:, None, :] +
           state.human_vel[:, None, :] * ks[None, :, None] -
           state.robot_xy[None, None, :])  # (M, K, 2)
    spatial_edges_unsorted = rel.reshape(cfg.max_human_num, -1).astype(jnp.float32)

    cur_dist = jnp.linalg.norm(state.human_xy - state.robot_xy, axis=-1)
    # O3: visibility gated on EDGE distance (center − r_robot − r_human), matching
    # the original detect_visible (edge ≤ sensor_range), not centre distance.
    edge_dist = cur_dist - collision_radius('robot', cfg) - state.human_radius_arr
    in_range = edge_dist < lidar_cfg.max_range
    visible = state.human_valid & in_range
    sort_key = jnp.where(visible, cur_dist, jnp.inf)
    order = jnp.argsort(sort_key)
    spatial_edges_sorted = spatial_edges_unsorted[order]
    visible_sorted = visible[order]
    # Audit C4: invisible / out-of-range slots are padded with 15.0
    # (paper convention — line 657), NOT 0.0.
    spatial_edges = jnp.where(visible_sorted[:, None], spatial_edges_sorted, 15.0)

    # Audit C5: paper floors detected_human_num at 1 so the policy's
    # divide-by-detected-num doesn't blow up (line 660-661).
    detected = jnp.maximum(jnp.sum(visible).astype(jnp.float32), 1.0)
    detected = detected[None]

    # target_human_traj: (12,) predicted target xy
    target_rel = (state.target_xy[None, :] +
                  state.target_vel[None, :] * ks[:, None] -
                  state.robot_xy[None, :])
    target_traj = target_rel.reshape(-1).astype(jnp.float32)

    local_ogm = state.ogm_history

    # Compute following_preference as a CONTINUOUS float derived from
    # preference_distance (V12 audit fix H3/H4): paper baseline branch
    # trains the guiding with a continuous preference_distance ∈ U(1.5,
    # 3.0); paper meta consumes a discrete {-2..+2}. Linear remap
    #   (preference_distance - 2.25) / 0.375
    # gives the same {-2,-1,0,1,2} at the five quantized stage-2 values
    # AND a continuous float in [-2, 2] for stage-1 baseline training.
    # This lets the SAME policy network teach the meta in stage 2 — paper's
    # actual setup, not the 5-frozen-pref-nets we used in v6..v11.
    pref = (state.preference_distance - 2.25) / 0.375
    following_pref = jnp.asarray(pref, dtype=jnp.float32)[None, None]

    # ACI conformity scores (aci_input): per-human (sorted like spatial_edges,
    # masked for invisible) + per-target. Consumed by the policy when aci_input.
    if cfg.aci_input:
        conf_all = _aci.aci_conformity(state.aci_ep, state.aci_ce)       # (M+1, H)
        target_conformity = conf_all[0]                                  # (H,)
        human_conf_sorted = conf_all[1:][order]                          # align w/ spatial_edges
        conformity_scores = jnp.where(visible_sorted[:, None], human_conf_sorted, 0.0)
    else:
        conformity_scores = jnp.zeros((cfg.max_human_num, _aci.ACI_H), jnp.float32)
        target_conformity = jnp.zeros((_aci.ACI_H,), jnp.float32)

    return {
        'robot_node': robot_node,
        'temporal_edges': temporal_edges,
        'spatial_edges': spatial_edges,
        'detected_human_num': detected,
        'target_human_traj': target_traj,
        'local_ogm': local_ogm,
        'following_preference': following_pref,
        'conformity_scores': conformity_scores,
        'target_conformity': target_conformity,
    }


# ----- ORCA driver -----------------------------------------------------------
# B4 audit fix: deleted `_orca_config_from_env` — was dead code with wrong
# max_speed (1.0 vs the 1.4 used by _step_humans_orca). The actual ORCA
# config used in _step_humans_orca is built inline (matches paper RVO2).


def _goal_pref_velocity(pos: jax.Array, goal: jax.Array, v_max: float) -> jax.Array:
    """Unit vector toward ``goal`` scaled to ``v_max`` (or zero at the goal)."""
    diff = goal - pos
    dist = jnp.linalg.norm(diff)
    direction = diff / jnp.maximum(dist, 1e-6)
    # Slow down inside the last ``v_max * time_step`` so we don't overshoot;
    # this matches RVO2's convention of clamping pref-vel magnitude to dist/dt.
    speed = jnp.minimum(v_max, dist)
    return direction * speed


def _step_humans_orca(target_xy, target_vel, target_goal,
                     human_xy, human_vel, human_goal, human_valid,
                     human_radius_arr, human_v_pref_arr, neighbor_dist,
                     obstacle_segments, cfg: EnvConfig, human_cfg: HumanConfig):
    """Run one ORCA step for the target + all other humans.

    Audit C8: robot is NOT in the ORCA group (paper sets robot.visible=False
    in config.sim, so humans never see the robot as a reciprocal avoider).

    Returns ``(new_target_xy, new_target_vel, new_human_xy, new_human_vel)``.

    Layout
    ------
    ``N = 1 (target) + max_human_num (others)``. Per-agent radii and
    per-agent preferred-speed come from ``human_radius_arr`` /
    ``human_v_pref_arr`` (audit D6/D7). The target is index 0 and uses
    ``human_radius_arr[0] / human_v_pref_arr[0]`` (it IS the first sampled
    human in the paper's flow).
    """
    # OrcaConfig.max_speed clamps ALL agents to a single global cap; set it
    # to the maximum possible sampled v_pref (1.4) so per-human values pass
    # through unaltered.
    orca_cfg = OrcaConfig(
        time_step=cfg.time_step,
        max_speed=1.4,
        neighbor_dist=neighbor_dist,
    )
    M = cfg.max_human_num

    # ---- Assemble agent arrays (target + humans, NO robot) ----
    positions = jnp.concatenate([
        target_xy[None, :],          # (1, 2)
        human_xy,                    # (M, 2)
    ], axis=0)                       # (N=M+1, 2)
    velocities = jnp.concatenate([
        target_vel[None, :],
        human_vel,
    ], axis=0)

    # Per-agent preferred speed: target uses slot 0 of human_v_pref_arr (it
    # was the first sampled human in paper's flow).
    target_vmax = human_v_pref_arr[0]
    target_pref = _goal_pref_velocity(target_xy, target_goal, target_vmax)
    human_pref = jax.vmap(_goal_pref_velocity, in_axes=(0, 0, 0))(
        human_xy, human_goal, human_v_pref_arr)
    pref_velocities = jnp.concatenate([
        target_pref[None, :],
        human_pref,
    ], axis=0)

    # Per-agent radii (audit D6).
    target_radius = human_radius_arr[0]
    radii = jnp.concatenate([
        target_radius[None],
        human_radius_arr,
    ])

    # Validity: target always valid; humans use existing mask.
    valid_mask = jnp.concatenate([
        jnp.array([True]),
        human_valid,
    ])

    new_vels = apply_orca(positions, velocities, pref_velocities,
                          radii, valid_mask, obstacle_segments, orca_cfg)

    new_target_vel = new_vels[0]
    new_human_vel = new_vels[1:1 + M]

    new_target_xy = target_xy + new_target_vel * cfg.time_step
    new_human_xy_raw = human_xy + new_human_vel * cfg.time_step
    new_human_xy = jnp.where(human_valid[:, None], new_human_xy_raw, human_xy)
    new_human_vel = jnp.where(human_valid[:, None], new_human_vel, human_vel)

    return new_target_xy, new_target_vel, new_human_xy, new_human_vel


# ----- Step -----------------------------------------------------------------
def env_step(key: jax.Array, state: EnvState, action: jax.Array, cfg: EnvConfig,
             lidar_cfg: LidarConfig, ogm_cfg: OgmConfig,
             human_cfg: HumanConfig) -> tuple[EnvState, dict, jax.Array, jax.Array, dict]:
    """Single env step.

    Paper-fidelity ordering (audit C11): ``calc_reward`` is invoked BEFORE
    applying the action. The reward returned for step *t* is therefore
    ``R(s_t, a_t)`` evaluated on the PRE-step state ``s_t`` — matching
    ``crowd_sim_following.py:step()`` which calls ``calc_reward`` at line
    858 *before* ``self.robot.step(action)`` at line 861.

    Args:
        key: PRNG for this step (target re-goal sampling).
        state: previous EnvState.
        action: ``(2,)`` continuous vx, vy in robot frame (we use holonomic).
        cfg, *_cfg: static configs.

    Returns ``(new_state, obs, reward, done, info)``.
    """
    dt = cfg.time_step

    # ==========================================================================
    # (1) Reward computation on PRE-step state (audit C11).
    #     Matches paper crowd_sim_following.calc_reward() which reads
    #     self.robot.px, self.target_human.px, human.px BEFORE robot.step.
    # ==========================================================================
    target_dist = jnp.linalg.norm(state.target_xy - state.robot_xy)
    desired_dist = state.preference_distance
    distance_error = jnp.abs(target_dist - desired_dist)

    r_robot = collision_radius('robot', cfg)
    diffs_h = state.human_xy - state.robot_xy
    h_norm = jnp.linalg.norm(diffs_h, axis=-1)
    r_rh_per_h = r_robot + state.human_radius_arr                  # (M,)
    h_edge = jnp.where(state.human_valid, h_norm - r_rh_per_h, jnp.inf)
    min_h_edge = jnp.min(h_edge, initial=jnp.inf)
    min_h_center = jnp.min(jnp.where(state.human_valid, h_norm, jnp.inf), initial=jnp.inf)
    human_collision = min_h_edge < 0.0

    # FIX 2026-06-17 (#3): the followed target is a human too (in the original
    # it is humans[0], inside the humans list), so a robot-into-target contact
    # must terminate-and-penalise, and over-close approach must incur discomfort.
    r_target = collision_radius('target', cfg)
    target_edge = target_dist - (r_robot + r_target)
    target_collision = target_edge < 0.0
    # discomfort now sees the target as well (collision flag above stays
    # human-only; target contributes its own `target_collision`).
    min_edge_incl_target = jnp.minimum(min_h_edge, target_edge)

    target_lost = target_dist > cfg.follow_distance_max

    min_obs_sd = _min_polygon_clearance(
        state.robot_xy, state.polygons, state.n_verts, state.valid_polygons,
    )
    obstacle_dmin = min_obs_sd - r_robot
    box_collision = obstacle_dmin < 0.0
    min_box = jnp.maximum(min_obs_sd, 0.0)

    collision = human_collision | box_collision | target_lost | target_collision
    # Paper: ``self.global_time >= self.time_limit - 1`` evaluated PRE-increment.
    # ``state.step_count`` is the count BEFORE this step (i.e. paper's
    # pre-increment step idx), so the matching test is ``>= max_steps - 1``.
    timeout = state.step_count >= cfg.max_steps - 1
    success = timeout & ~collision

    reward_terminal = jnp.where(collision, cfg.collision_penalty,
                                jnp.where(success, cfg.success_reward, 0.0))

    reward_discomfort_h = jnp.where(
        min_edge_incl_target < cfg.discomfort_dist_human,
        (min_edge_incl_target - cfg.discomfort_dist_human) * cfg.discomfort_penalty_factor * cfg.time_step,
        0.0,
    )

    reward_discomfort_o = jnp.where(
        obstacle_dmin < cfg.discomfort_dist_obstacle,
        (obstacle_dmin - cfg.discomfort_dist_obstacle) * cfg.discomfort_penalty_factor * cfg.time_step,
        0.0,
    )

    # Future-trajectory collision: const-velocity extrapolation of PRE-step
    # agents. FIX 2026-06-17:
    #   (#3) include the target as an extra agent (original: it is humans[0]);
    #   (#4) apply the sensor-range visibility gate the original uses — it
    #        zeroes out the future of humans beyond sensor_range
    #        (crowd_sim_following.py:622-624) so they never trigger a future
    #        penalty. Here: only agents whose CURRENT center distance is within
    #        the LiDAR/sensor range contribute.
    ks = (jnp.arange(cfg.predict_steps) + 1).astype(jnp.float32) * cfg.time_step  # (K,)
    all_xy = jnp.concatenate([state.target_xy[None, :], state.human_xy], axis=0)   # (M+1, 2)
    all_vel = jnp.concatenate([state.target_vel[None, :], state.human_vel], axis=0)
    all_valid = jnp.concatenate([jnp.array([True]), state.human_valid])            # (M+1,)
    all_r = jnp.concatenate(
        [jnp.array([r_target], dtype=state.human_radius_arr.dtype),
         state.human_radius_arr])                                                  # (M+1,)
    all_cur_dist = jnp.linalg.norm(all_xy - state.robot_xy[None, :], axis=-1)      # (M+1,)
    all_in_range = all_cur_dist < lidar_cfg.max_range                             # (#4) gate
    pred = all_xy[:, None, :] + all_vel[:, None, :] * ks[None, :, None]            # (M+1, K, 2)
    pred_dists = jnp.linalg.norm(pred - state.robot_xy[None, None, :], axis=-1)    # (M+1, K)
    pred_collision = pred_dists < (r_robot + all_r)[:, None]
    coeffs = 2.0 ** (jnp.arange(cfg.predict_steps).astype(jnp.float32) + 2.0)
    pen_per_step = cfg.collision_penalty / coeffs
    masked = jnp.where(
        pred_collision & all_valid[:, None] & all_in_range[:, None],
        pen_per_step[None, :], 0.0,
    )
    reward_future = jnp.min(masked, initial=0.0)

    # Potential-based shaping (Ng et al. 1999) evaluated at PRE-step state.
    potential_cur = -jnp.abs(target_dist - desired_dist)
    reward_potential = cfg.potential_reward_weight * (potential_cur - state.prev_potential)
    # V14.2: stable absolute distance penalty (-w · |d - pref|) — gives a
    # dense pref-following signal even when robot is static at a wrong
    # distance. Differential potential alone is zero in that case.
    reward_distance = -cfg.dense_distance_reward_weight * jnp.abs(target_dist - desired_dist)

    # ==== CRL / PPO-Lagrangian costs (paper §3.1, lidar_crl crowd_sim_train.py) ====
    # following (distance) cost: C^f = k·(d - d_comfort) if d > d_comfort else 0.
    cost_following = jnp.where(
        target_dist > cfg.personal_distance,
        (target_dist - cfg.personal_distance) * cfg.following_cost_k,
        0.0)
    # obstacle-safety cost = -(obstacle discomfort) → positive when too close
    # (lidar_crl: obstacle_safety_cost = -(obstacle_dmin - disc)*factor*dt).
    cost_obstacle = -reward_discomfort_o
    # human-safety cost: Phase-A placeholder = -(human discomfort). Phase-B
    # replaces/augments this with the conformal ACI cost (dt_aci) in the training
    # loop (lidar_crl: env sets human_safety_cost=0, ACI adds it in train.py).
    cost_human = -reward_discomfort_h

    if cfg.constrain_cost:
        # CRL path: terminal-only reward; distance + safety handled by costs.
        reward = reward_terminal
    else:
        reward = (reward_terminal + reward_discomfort_h + reward_discomfort_o
                  + reward_future + reward_potential + reward_distance)
    done = collision | timeout

    # ==========================================================================
    # (2) Apply actions and advance the state.
    # ==========================================================================
    # 2a) Robot: L2-norm clip to v_pref (matches paper srnn.py:28-33).
    speed = jnp.linalg.norm(action) + 1e-6
    scale = jnp.minimum(1.0, cfg.robot_v_pref / speed)
    new_robot_vel = action * scale
    new_robot_xy = state.robot_xy + new_robot_vel * dt
    new_robot_yaw = jnp.arctan2(new_robot_vel[1], new_robot_vel[0])

    # 2b) Run ORCA over target + all humans (NO robot — audit C8). Use the
    # CURRENT target_goal (paper's target re-goal happens after the step,
    # not before).
    new_target_xy, new_target_vel, new_h_xy, new_h_vel = _step_humans_orca(
        state.target_xy, state.target_vel, state.target_goal,
        state.human_xy, state.human_vel, state.human_goal, state.human_valid,
        state.human_radius_arr, state.human_v_pref_arr, state.orca_neighbor_dist,
        state.obstacle_segments, cfg, human_cfg,
    )

    # 2c) Target re-goal AFTER the step (audit C10, matches paper hf_pt:916-937).
    k1, k_humans = jax.random.split(key, 2)
    dist_to_goal = jnp.linalg.norm(state.target_goal - new_target_xy) + 1e-6
    reached = dist_to_goal < 0.2
    deltas = jnp.diff(state.target_recent_xy, axis=0)            # (11, 2)
    cum_disp = jnp.sum(jnp.linalg.norm(deltas, axis=-1))         # scalar
    buffer_filled = state.step_count >= 12
    is_stuck = buffer_filled & (cum_disp < 0.5)
    new_goal_proposal = _sample_free(
        k1, state.polygons, state.n_verts, state.valid_polygons,
        state.region_aabbs, cfg,
    )
    needs_regoal = reached | is_stuck
    new_target_goal = jnp.where(needs_regoal, new_goal_proposal, state.target_goal)

    # 2c') Non-target human end-goal re-sampling (matches paper end_goal_changing,
    # crowd_sim_following.py:911-914): any human that reached its goal gets a new
    # free-space goal. Without this, the 40 humans freeze at their goals into
    # static clusters absent from training → inflates HCR/OCR (audit FIX2).
    h_dist_to_goal = jnp.linalg.norm(state.human_goal - new_h_xy, axis=-1)        # (M,)
    h_reached = h_dist_to_goal < state.human_radius_arr
    k_hgoals = jax.random.split(k_humans, cfg.max_human_num)
    new_h_goal_prop = jax.vmap(
        lambda k: _sample_free(k, state.polygons, state.n_verts,
                               state.valid_polygons, state.region_aabbs, cfg)
    )(k_hgoals)                                                                    # (M, 2)
    new_human_goal = jnp.where((h_reached & state.human_valid)[:, None],
                               new_h_goal_prop, state.human_goal)

    # 2d) Recompute LiDAR + OGM via the paper-fidelity dual-scan filter
    #     (audit D4 + D8 extended): full scan includes 2-leg circles per
    #     human/target; static scan polygons only; cells are marked occupied
    #     ONLY where the two distances agree within 0.1 m.
    new_ogm = _filtered_ogm_step(
        new_robot_xy, new_robot_yaw,
        state.polygons, state.n_verts, state.valid_polygons,
        new_target_xy, new_target_vel, new_target_goal,
        new_h_xy, new_h_vel, state.human_goal, state.human_valid,
        lidar_cfg, ogm_cfg,
    )
    # B1 audit fix: binarize {-1, 0, +1} → {0, 1} to match paper crowd_sim_following.py:709.
    new_ogm = jnp.where(new_ogm == 1, jnp.int8(1), jnp.int8(0))
    new_ogm_history = jnp.concatenate([state.ogm_history[1:], new_ogm[None]], axis=0)

    # Update stuck-detection buffer with new target position (ring buffer).
    new_recent_xy = state.target_recent_xy.at[state.target_recent_idx].set(new_target_xy)
    new_recent_idx = (state.target_recent_idx + 1) % 12

    # ---- ACI (DtACI conformal) update on POST-step agent positions ----
    # Agents = [target] + M humans. β = ‖new pos − const-vel prediction from the
    # history (i+1) steps ago‖; update each horizon's DtACI; the conformal
    # intrusion cost replaces the human-safety cost when aci_input is on.
    if cfg.aci_input:
        aci_cur_pos = jnp.concatenate([new_target_xy[None, :], new_h_xy], axis=0)      # (A,2)
        aci_cur_vel = jnp.concatenate([new_target_vel[None, :], new_h_vel], axis=0)    # (A,2)
        aci_agent_valid = jnp.concatenate([jnp.array([True]), state.human_valid])      # (A,)
        beta = _aci.aci_beta(aci_cur_pos, state.aci_hist_pos, state.aci_hist_vel, dt)  # (A,H)
        horizon_ok = state.step_count >= (jnp.arange(_aci.ACI_H) + 1)                  # (H,)
        aci_valid = aci_agent_valid[:, None] & horizon_ok[None, :]                     # (A,H)
        k_aci = jax.random.fold_in(k_humans, 0xAC1)
        new_aci_ep, new_aci_ew, new_aci_ce = _aci.aci_update(
            state.aci_ep, state.aci_ew, state.aci_ce, beta, aci_valid, k_aci)
        new_aci_hist_pos, new_aci_hist_vel = _aci.aci_hist_push(
            state.aci_hist_pos, state.aci_hist_vel, aci_cur_pos, aci_cur_vel)
        aci_conf = _aci.aci_conformity(new_aci_ep, new_aci_ce)                         # (A,H)
        r_agents = jnp.concatenate([jnp.asarray([r_target], dtype=state.human_radius_arr.dtype),
                                    state.human_radius_arr])                           # (A,)
        cost_human = _aci.aci_intrusion_cost(
            aci_conf, aci_cur_pos, aci_cur_vel, new_robot_xy, r_agents,
            r_robot, aci_agent_valid, dt, cfg.discomfort_penalty_factor)
    else:
        new_aci_ep, new_aci_ew, new_aci_ce = state.aci_ep, state.aci_ew, state.aci_ce
        new_aci_hist_pos, new_aci_hist_vel = state.aci_hist_pos, state.aci_hist_vel
        # cost_human keeps the discomfort placeholder from the reward block.

    new_state = state._replace(
        robot_xy=new_robot_xy,
        robot_vel=new_robot_vel,
        robot_yaw=new_robot_yaw,
        target_xy=new_target_xy,
        target_vel=new_target_vel,
        target_goal=new_target_goal,
        human_xy=new_h_xy,
        human_vel=new_h_vel,
        human_goal=new_human_goal,
        ogm_history=new_ogm_history,
        target_recent_xy=new_recent_xy,
        target_recent_idx=new_recent_idx,
        step_count=state.step_count + 1,
        key=k_humans,
        prev_potential=potential_cur,
        aci_ep=new_aci_ep,
        aci_ew=new_aci_ew,
        aci_ce=new_aci_ce,
        aci_hist_pos=new_aci_hist_pos,
        aci_hist_vel=new_aci_hist_vel,
    )

    info = {
        'target_dist': target_dist,
        'desired_dist': desired_dist,
        'distance_error': distance_error,
        'min_human_dist': min_h_center,
        'min_obs_dist': min_box,
        'success': success,
        'human_collision': human_collision,
        'box_collision': box_collision,
        'target_lost': target_lost,
        'timeout': timeout,
        'collision': collision,
        # CRL / PPO-Lagrangian per-step costs (paper §3.1). Always present (0-ish
        # when constrain_cost is off; consumers only read them under CRL).
        'cost_following': cost_following,
        'cost_obstacle': cost_obstacle,
        'cost_human': cost_human,
    }
    obs = build_obs(new_state, cfg, lidar_cfg, ogm_cfg)
    return new_state, obs, reward, done, info
