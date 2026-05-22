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

from .lidar import LidarConfig, OgmConfig, simulate_scan, rasterize_ogm, make_angles
from .human_dynamics import HumanConfig  # kept for back-compat (HumanConfig still has radius/desired_speed used by callers)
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
    max_steps: int = 200          # 200 * 0.25s = 50s episode (matches paper time_limit)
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
    # Following preference: which discrete distance to follow at
    # -2: 1.37 | -1: 1.90 | 0: 2.29 | 1: 3.31 | 2: 3.80
    preference_dists: tuple = (1.37, 1.90, 2.29, 3.31, 3.80)
    # Stage-1 (guiding-policy training): set fixed_pref_index ∈ {0,1,2,3,4}
    # to force every reset to use the same preference idx. -1 = random
    # sampling (default; matches the meta-training env).
    fixed_pref_index: int = -1
    # Stage-1 guiding-policy training: Ng et al. 1999 potential-based shaping
    # exactly matching the original repo's pure_rl_baseline calc_reward:
    #   reward += w * (Φ(s') - Φ(s)),  Φ(s) = -|target_dist - desired_dist|
    # Combined with target-at-preference spawn (so Φ_0 = 0) this gives the
    # agent a per-step gradient toward maintaining `desired_dist`. Stage-2
    # (meta + KL distillation) keeps w=0 so the meta policy's preference
    # behaviour comes from KL only, again matching pure_rl_meta_guided.
    potential_reward_weight: float = 0.0


PREFERENCE_DISTANCES = jnp.array([1.37, 1.90, 2.29, 3.31, 3.80])

# Static polygon-layout config. Same SpawnConfig() instance for all envs —
# vmap broadcasts it as a Python (static) arg through ``spawn_polygons``.
# arena_size=10 here matches the paper's generator (the env's arena_size=18
# is a half-width margin for the LiDAR / ORCA neighbour reach, not the
# polygon spawn region).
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
    # Static obstacles (rotated-box / L-shape polygons matching paper distribution)
    polygons: jax.Array          # (max_polys, V_MAX, 2)
    n_verts: jax.Array           # (max_polys,) int32
    valid_polygons: jax.Array    # (max_polys,) bool
    # Pre-baked line segments for ORCA. Padded segments are degenerate
    # (a == b) and placed far away, so ORCA's distance gate masks them.
    obstacle_segments: jax.Array # (max_polys * V_MAX, 2, 2)
    # OGM history rolling buffer
    ogm_history: jax.Array       # (history_len, H, W) int8
    # Following preference (which discrete d* to target)
    pref_index: jax.Array        # scalar int in [0..4]
    # Bookkeeping
    step_count: jax.Array        # scalar
    key: jax.Array               # PRNG (for stochastic target re-goal)
    # Potential-based reward shaping carry: previous step's
    # Φ(s) = -|target_dist - desired_dist|. When cfg.potential_reward_weight
    # is 0 this is read but its contribution to reward is zero.
    prev_potential: jax.Array    # scalar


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
                 valid_polygons: jax.Array, cfg: EnvConfig,
                 n_attempts: int = 16, margin: float = 0.4) -> jax.Array:
    """JAX-friendly rejection sampler: pick the candidate (out of ``n_attempts``
    uniform samples) farthest from any polygon obstacle. Replaces the original
    AABB clip-distance sampler. Uses the polygon SDF as the "distance from
    obstacle" metric: positive outside, negative inside, so a point with the
    largest min-SDF is the most free.
    """
    keys = jax.random.split(key, n_attempts)

    def _one(k):
        return jax.random.uniform(k, (2,),
                                  minval=-cfg.arena_size + margin,
                                  maxval=cfg.arena_size - margin)
    pts = jax.vmap(_one)(keys)                                          # (n_attempts, 2)
    sd_min = jax.vmap(lambda p: _min_polygon_clearance(
        p, polygons, n_verts, valid_polygons))(pts)                     # (n_attempts,)
    return pts[jnp.argmax(sd_min)]


def _spawn_agents(key: jax.Array, polygons: jax.Array, n_verts: jax.Array,
                  valid_polygons: jax.Array, cfg: EnvConfig,
                  target_spawn_dist: jax.Array):
    """Spawn robot + target + other humans in free space (polygon-aware).

    The target spawns at ``target_spawn_dist`` from the robot — for stage-1
    guiding-policy training this is the preference distance, so the initial
    geometry already matches the desired follow distance and Φ_0 = 0
    (matching the original `pure_rl_baseline` env's spawn convention).

    Returns (robot_xy, target_xy, target_goal, human_xys, human_goals).
    """
    M = cfg.max_human_num
    # Split keys: 1 robot, 1 target-direction, 1 target-goal, M human-xy, M human-goal
    keys = jax.random.split(key, 3 + 2 * M)
    robot_xy = _sample_free(keys[0], polygons, n_verts, valid_polygons, cfg)
    angle = jax.random.uniform(keys[1], (), minval=0, maxval=2 * jnp.pi)
    target_xy = robot_xy + jnp.array([jnp.cos(angle), jnp.sin(angle)]) * target_spawn_dist
    target_goal = _sample_free(keys[2], polygons, n_verts, valid_polygons, cfg)

    # Per-human free-space spawn + free-space goal — vmap over M
    h_xys = jax.vmap(lambda k: _sample_free(k, polygons, n_verts, valid_polygons, cfg))(
        keys[3:3 + M])
    h_goals = jax.vmap(lambda k: _sample_free(k, polygons, n_verts, valid_polygons, cfg))(
        keys[3 + M:3 + 2 * M])
    return robot_xy, target_xy, target_goal, h_xys, h_goals


def env_reset(key: jax.Array, cfg: EnvConfig,
              lidar_cfg: LidarConfig, ogm_cfg: OgmConfig,
              human_cfg: HumanConfig) -> tuple[EnvState, dict]:
    """Initial state + first observation.

    Note: lidar_cfg, ogm_cfg, human_cfg are passed separately so they can be
    static_argnames=()-style baked into jit.
    """
    key, k_poly, k_pref, k_agent, k_state = jax.random.split(key, 5)
    polygons, n_verts, valid_polygons = spawn_polygons(k_poly, _POLY_SPAWN_CFG)
    obstacle_segments = _polygons_to_segments(polygons, n_verts, valid_polygons)

    # Sample preference BEFORE spawning agents so the target can be placed
    # at the preference distance from the robot (Φ_0 ≈ 0 spawn convention).
    if cfg.fixed_pref_index >= 0:
        pref_index = jnp.asarray(cfg.fixed_pref_index, dtype=jnp.int32)
    else:
        pref_index = jax.random.randint(k_pref, (), 0, len(cfg.preference_dists))
    desired_dist = PREFERENCE_DISTANCES[pref_index]
    robot_xy, target_xy, target_goal, h_xys, h_goals = _spawn_agents(
        k_agent, polygons, n_verts, valid_polygons, cfg,
        target_spawn_dist=desired_dist,
    )
    valid = jnp.arange(cfg.max_human_num) < cfg.human_num

    # Initial OGM history: 3 copies of the first scan (no history yet)
    scan = simulate_scan(robot_xy, jnp.array(0.0),
                         polygons, n_verts, valid_polygons,
                         _humans_as_circles(target_xy, h_xys, valid, cfg),
                         lidar_cfg)
    ogm0 = rasterize_ogm(scan, ogm_cfg, lidar_cfg)
    ogm_hist = jnp.stack([ogm0] * ogm_cfg.history_len, axis=0)

    initial_target_dist = jnp.linalg.norm(target_xy - robot_xy)
    initial_prev_potential = -jnp.abs(initial_target_dist - desired_dist)

    state = EnvState(
        robot_xy=robot_xy,
        robot_vel=jnp.zeros(2),
        robot_yaw=jnp.array(0.0),
        target_xy=target_xy,
        target_vel=jnp.zeros(2),
        target_goal=target_goal,
        human_xy=h_xys,
        human_vel=jnp.zeros((cfg.max_human_num, 2)),
        human_goal=h_goals,
        human_valid=valid,
        polygons=polygons,
        n_verts=n_verts,
        valid_polygons=valid_polygons,
        obstacle_segments=obstacle_segments,
        ogm_history=ogm_hist,
        pref_index=pref_index,
        step_count=jnp.array(0),
        key=k_state,
        prev_potential=initial_prev_potential,
    )
    obs = build_obs(state, cfg, lidar_cfg, ogm_cfg)
    return state, obs


def _humans_as_circles(target_xy, human_xys, human_valid, cfg):
    """Stack target + valid humans as ``(M+1, 3)`` circle obstacles for LiDAR.

    Radii MUST come from :func:`collision_radius` so the LiDAR-rendered
    footprint matches what the env's collision check uses; otherwise the
    agent learns to avoid the wrong-sized obstacle. Invalid humans get
    radius 0 (no LiDAR return).
    """
    r_target = collision_radius('target', cfg)
    r_human = collision_radius('human', cfg)
    target_circle = jnp.array([[target_xy[0], target_xy[1], r_target]])
    radii = jnp.where(human_valid, r_human, 0.0)
    human_circles = jnp.concatenate([human_xys, radii[:, None]], axis=-1)
    return jnp.concatenate([target_circle, human_circles], axis=0)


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
    in_range = cur_dist < lidar_cfg.max_range
    visible = state.human_valid & in_range
    sort_key = jnp.where(visible, cur_dist, jnp.inf)
    order = jnp.argsort(sort_key)
    spatial_edges_sorted = spatial_edges_unsorted[order]
    visible_sorted = visible[order]
    spatial_edges = jnp.where(visible_sorted[:, None], spatial_edges_sorted, 0.0)

    detected = jnp.sum(visible).astype(jnp.float32)[None]

    # target_human_traj: (12,) predicted target xy
    target_rel = (state.target_xy[None, :] +
                  state.target_vel[None, :] * ks[:, None] -
                  state.robot_xy[None, :])
    target_traj = target_rel.reshape(-1).astype(jnp.float32)

    local_ogm = state.ogm_history

    pref = state.pref_index.astype(jnp.float32) - 2.0
    following_pref = pref[None, None]

    return {
        'robot_node': robot_node,
        'temporal_edges': temporal_edges,
        'spatial_edges': spatial_edges,
        'detected_human_num': detected,
        'target_human_traj': target_traj,
        'local_ogm': local_ogm,
        'following_preference': following_pref,
    }


# ----- ORCA driver -----------------------------------------------------------
def _orca_config_from_env(cfg: EnvConfig, human_cfg: HumanConfig) -> OrcaConfig:
    """Build an :class:`OrcaConfig` from the env + human dynamics configs.

    We keep almost all defaults from ``OrcaConfig`` (which already match the
    paper's RVO2 parameters); just align ``time_step`` and ``max_speed`` with
    the env's own values so the human group integrates at the correct rate.
    """
    return OrcaConfig(
        time_step=cfg.time_step,
        max_speed=human_cfg.desired_speed,
    )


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
                     robot_xy, robot_vel,
                     obstacle_segments, cfg: EnvConfig, human_cfg: HumanConfig):
    """Run one ORCA step for the target + all other humans + robot-as-obstacle.

    Returns ``(new_target_xy, new_target_vel, new_human_xy, new_human_vel)``.

    Layout
    ------
    The ORCA group has ``N = 1 (target) + max_human_num (others) + 1 (robot)``
    agents. The robot is included so humans see it as a reciprocal avoider,
    but its output velocity is ignored — the robot's pose is driven by the
    policy.
    """
    orca_cfg = _orca_config_from_env(cfg, human_cfg)
    v_max = human_cfg.desired_speed
    M = cfg.max_human_num

    # ---- Assemble agent arrays ----
    positions = jnp.concatenate([
        target_xy[None, :],          # (1, 2)
        human_xy,                    # (M, 2)
        robot_xy[None, :],           # (1, 2)
    ], axis=0)                       # (N, 2)
    velocities = jnp.concatenate([
        target_vel[None, :],
        human_vel,
        robot_vel[None, :],
    ], axis=0)

    # Preferred velocities = direction to goal at desired speed (target + humans);
    # robot's pref_vel is its current velocity (it's not being controlled here).
    target_pref = _goal_pref_velocity(target_xy, target_goal, v_max)
    human_pref = jax.vmap(_goal_pref_velocity, in_axes=(0, 0, None))(
        human_xy, human_goal, v_max)
    pref_velocities = jnp.concatenate([
        target_pref[None, :],
        human_pref,
        robot_vel[None, :],
    ], axis=0)

    # Radii: target & humans share the human collision radius; robot uses its own.
    r_human = collision_radius('human', cfg)
    r_robot = collision_radius('robot', cfg)
    radii = jnp.concatenate([
        jnp.array([r_human]),
        jnp.full((M,), r_human),
        jnp.array([r_robot]),
    ])

    # Validity: target always valid; humans use existing mask; robot always valid.
    valid_mask = jnp.concatenate([
        jnp.array([True]),
        human_valid,
        jnp.array([True]),
    ])

    new_vels = apply_orca(positions, velocities, pref_velocities,
                          radii, valid_mask, obstacle_segments, orca_cfg)

    # Integrate positions (Euler). Invalid humans get frozen at previous pose
    # (their new_vel is already zero from apply_orca's masking, but we also
    # freeze position to avoid drift from any rounding).
    new_target_vel = new_vels[0]
    new_human_vel = new_vels[1:1 + M]
    # robot output is discarded.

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

    Args:
        key: PRNG for this step (target re-goal sampling).
        state: previous EnvState.
        action: ``(2,)`` continuous vx, vy in robot frame (we use holonomic).
        cfg, *_cfg: static configs.

    Returns ``(new_state, obs, reward, done, info)``.
    """
    dt = cfg.time_step

    # 1) Robot: L2-norm clip to v_pref (matches paper srnn.py:28-33)
    speed = jnp.linalg.norm(action) + 1e-6
    scale = jnp.minimum(1.0, cfg.robot_v_pref / speed)
    new_robot_vel = action * scale
    new_robot_xy = state.robot_xy + new_robot_vel * dt
    new_robot_yaw = jnp.arctan2(new_robot_vel[1], new_robot_vel[0])

    # 2) Target re-goal if reached (matches paper end_goal_changing=True)
    k1, k_humans = jax.random.split(key, 2)
    dist_to_goal = jnp.linalg.norm(state.target_goal - state.target_xy) + 1e-6
    reached = dist_to_goal < 0.5
    new_goal_proposal = _sample_free(
        k1, state.polygons, state.n_verts, state.valid_polygons, cfg,
    )
    new_target_goal = jnp.where(reached, new_goal_proposal, state.target_goal)

    # 3) Run ORCA over target + all humans + robot-as-obstacle
    new_target_xy, new_target_vel, new_h_xy, new_h_vel = _step_humans_orca(
        state.target_xy, state.target_vel, new_target_goal,
        state.human_xy, state.human_vel, state.human_goal, state.human_valid,
        new_robot_xy, new_robot_vel,
        state.obstacle_segments, cfg, human_cfg,
    )

    # 4) Recompute LiDAR + OGM
    circles = _humans_as_circles(new_target_xy, new_h_xy, state.human_valid, cfg)
    scan = simulate_scan(new_robot_xy, new_robot_yaw,
                         state.polygons, state.n_verts, state.valid_polygons,
                         circles, lidar_cfg)
    new_ogm = rasterize_ogm(scan, ogm_cfg, lidar_cfg)
    new_ogm_history = jnp.concatenate([state.ogm_history[1:], new_ogm[None]], axis=0)

    new_state = state._replace(
        robot_xy=new_robot_xy,
        robot_vel=new_robot_vel,
        robot_yaw=new_robot_yaw,
        target_xy=new_target_xy,
        target_vel=new_target_vel,
        target_goal=new_target_goal,
        human_xy=new_h_xy,
        human_vel=new_h_vel,
        ogm_history=new_ogm_history,
        step_count=state.step_count + 1,
        key=k_humans,
    )

    # 5) Reward + done — MATCHES paper crowd_sim_following.calc_reward()
    target_dist = jnp.linalg.norm(new_target_xy - new_robot_xy)
    desired_dist = PREFERENCE_DISTANCES[state.pref_index]
    distance_error = jnp.abs(target_dist - desired_dist)

    # --- Collision detection (uses POST-step positions for both robot & humans) ---
    diffs_h = new_h_xy - new_robot_xy
    h_norm = jnp.linalg.norm(diffs_h, axis=-1)
    r_rh = collision_radius('robot', cfg) + collision_radius('human', cfg)
    h_edge = jnp.where(state.human_valid, h_norm - r_rh, jnp.inf)
    min_h_edge = jnp.min(h_edge, initial=jnp.inf)
    min_h_center = jnp.min(jnp.where(state.human_valid, h_norm, jnp.inf), initial=jnp.inf)
    human_collision = min_h_edge < 0.0

    target_lost = target_dist > cfg.follow_distance_max

    # Obstacle collision: polygon signed distance (positive outside, negative inside).
    # ``obstacle_dmin`` is the edge-to-edge clearance from the robot's circle
    # to the nearest polygon edge. Negative = penetration.
    min_obs_sd = _min_polygon_clearance(
        new_robot_xy, state.polygons, state.n_verts, state.valid_polygons,
    )
    obstacle_dmin = min_obs_sd - collision_radius('robot', cfg)
    box_collision = obstacle_dmin < 0.0
    # ``min_box`` is exposed in info for compat with prior logging; use SDF
    # value (clamped to >=0 for inside-polygon penetration cases).
    min_box = jnp.maximum(min_obs_sd, 0.0)

    collision = human_collision | box_collision | target_lost
    timeout = new_state.step_count >= cfg.max_steps
    success = timeout & ~collision

    # --- Reward terms (paper crowd_sim_following.py:992-1062) ---
    reward_terminal = jnp.where(collision, cfg.collision_penalty,
                                jnp.where(success, cfg.success_reward, 0.0))

    reward_discomfort_h = jnp.where(
        min_h_edge < cfg.discomfort_dist_human,
        (min_h_edge - cfg.discomfort_dist_human) * cfg.discomfort_penalty_factor * cfg.time_step,
        0.0,
    )

    reward_discomfort_o = jnp.where(
        obstacle_dmin < cfg.discomfort_dist_obstacle,
        (obstacle_dmin - cfg.discomfort_dist_obstacle) * cfg.discomfort_penalty_factor * cfg.time_step,
        0.0,
    )

    # (d) predictive future-trajectory collision (paper §V eq w/ exp decay)
    ks = (jnp.arange(cfg.predict_steps) + 1).astype(jnp.float32) * cfg.time_step  # (K,)
    pred_h = new_h_xy[:, None, :] + new_h_vel[:, None, :] * ks[None, :, None]     # (M, K, 2)
    rel_future = pred_h - new_robot_xy[None, None, :]
    pred_dists = jnp.linalg.norm(rel_future, axis=-1)                              # (M, K)
    pred_collision = pred_dists < r_rh
    coeffs = 2.0 ** (jnp.arange(cfg.predict_steps).astype(jnp.float32) + 2.0)
    pen_per_step = cfg.collision_penalty / coeffs
    cur_h_dist = jnp.linalg.norm(new_h_xy - new_robot_xy, axis=-1)
    in_range_now = cur_h_dist < lidar_cfg.max_range
    masked = jnp.where(
        pred_collision & state.human_valid[:, None] & in_range_now[:, None],
        pen_per_step[None, :], 0.0,
    )
    reward_future = jnp.min(masked, initial=0.0)

    # Potential-based shaping (Ng et al. 1999)
    potential_cur = -jnp.abs(target_dist - desired_dist)
    reward_potential = cfg.potential_reward_weight * (potential_cur - state.prev_potential)

    reward = (reward_terminal + reward_discomfort_h + reward_discomfort_o
              + reward_future + reward_potential)
    done = collision | timeout

    new_state = new_state._replace(prev_potential=potential_cur)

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
    }
    obs = build_obs(new_state, cfg, lidar_cfg, ogm_cfg)
    return new_state, obs, reward, done, info
