"""JAX LiDAR scan + OGM rasterization.

Replaces ``crowd_sim/envs/utils/lidar_sensor.py`` (682 LOC of Python that called
into C++ ``lidar_ogm_cpp`` once per polygon per LiDAR per env per step — that
loop was 62% of CPU time in the original training).

API:

* ``simulate_scan(robot_xy, robot_yaw, boxes, circles, cfg)`` →
      ``(n_rays,)`` distances. JIT-able + vmap-able over batch.
* ``rasterize_ogm(scan, robot_yaw, cfg)`` →
      ``(H, W)`` binary OGM in robot frame, dtype=int8.

The pipeline matches the real-robot OGM published by ``occupancy_generation``:
50x50 cells, 0.2m/cell, robot-centered, binary.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .geometry import ray_circle_intersect
from .jax_polygons import ray_cast_polygons


class LidarConfig(NamedTuple):
    # Paper config (audit D1, D2): lidar.n_angles = 360, lidar.max_range = 5.0,
    # robot.sensor_range = 5. Using 12 m corrupts OGM hit-vs-maxed-out
    # detection — cells 6m away get flagged as hits in JAX but max-outs in
    # paper. OGM grid 50 x 50 @ 0.2m = 10m x 10m view, so max_range=5 m
    # (radius) is the safe paper-aligned bound.
    n_rays: int = 360          # paper: lidar.n_angles = 360 (D1)
    max_range: float = 5.0     # m  (paper-fidelity; was 12.0)
    angle_min: float = -jnp.pi
    angle_max: float = jnp.pi


class OgmConfig(NamedTuple):
    grid_size: int = 50        # cells per side
    resolution: float = 0.2    # m per cell
    history_len: int = 3       # observation stack


def make_angles(cfg: LidarConfig) -> jax.Array:
    """``(n_rays,)`` evenly spaced ray angles in robot frame."""
    return jnp.linspace(cfg.angle_min, cfg.angle_max, cfg.n_rays, endpoint=False)


def simulate_scan(robot_xy: jax.Array, robot_yaw: jax.Array,
                  polygons: jax.Array, n_verts: jax.Array, valid_polygons: jax.Array,
                  circles: jax.Array,
                  cfg: LidarConfig) -> jax.Array:
    """Generate one LiDAR scan from given robot pose.

    Args:
        robot_xy:        ``(2,)`` robot world position.
        robot_yaw:       scalar yaw (rad).
        polygons:        ``(M, V_MAX, 2)`` padded vertex array (static obstacles).
        n_verts:         ``(M,)`` int32 — actual vertex count per polygon.
        valid_polygons:  ``(M,)`` bool — slot mask.
        circles:         ``(M_d, 3)`` dynamic obstacles ``[cx, cy, r]``.
        cfg:             LidarConfig.

    Returns:
        ``(n_rays,)`` distances, clipped to ``cfg.max_range``.
    """
    angles_local = make_angles(cfg)
    # FIX 2026-06-17 (OGM frame): cast at FIXED WORLD angles (NO +robot_yaw),
    # matching the PyTorch baseline (lidar_sensor.py:73 "fixed world coordinate
    # system - like real ROS"). rasterize_ogm / rasterize_filtered_ogm use the
    # same make_angles(), so the OGM is world-axis-aligned + robot-CENTERED
    # (not egocentric). Previously this added robot_yaw while rasterization used
    # local angles → the OGM rotated by -yaw with the robot's heading, an
    # egocentric frame inconsistent with both the scan and the original/real
    # robot. robot_yaw is retained in the signature for API stability.
    angles_world = angles_local

    # Polygon ray-cast (replaces the old AABB ray-cast)
    d_poly = ray_cast_polygons(robot_xy, angles_world,
                               polygons, n_verts, valid_polygons,
                               cfg.max_range)

    # Dynamic circle ray-cast: existing analytic ray-circle code in geometry.py.
    # vmap over rays (single origin, many angles).
    def _per_ray_circle(angle):
        ray_dir = jnp.array([jnp.cos(angle), jnp.sin(angle)])
        return jnp.min(ray_circle_intersect(robot_xy, ray_dir, circles),
                       initial=jnp.inf)
    d_circ = jax.vmap(_per_ray_circle)(angles_world)

    return jnp.minimum(jnp.minimum(d_poly, d_circ), cfg.max_range)


def rasterize_ogm(scan: jax.Array, cfg: OgmConfig, lidar_cfg: LidarConfig) -> jax.Array:
    """Convert LiDAR scan to a robot-centered binary OGM.

    Cells the laser passes through stay empty (0), cells where the laser
    terminates become occupied (1). Matches the real-robot OGM convention
    used by ``occupancy_generation`` (centered on robot, axis-aligned).

    Args:
        scan: ``(n_rays,)`` distances in robot frame (from ``simulate_scan``).
        cfg:  OgmConfig.
        lidar_cfg: LidarConfig (needed for ray angles).

    Returns:
        ``(H, W)`` int8 grid; 0 = free, 1 = occupied.
    """
    angles = make_angles(lidar_cfg)
    # Endpoint in robot frame (robot at (0, 0))
    ex = scan * jnp.cos(angles)
    ey = scan * jnp.sin(angles)

    # Grid: cell (i, j) covers [origin + i*res, origin + (i+1)*res). origin = -grid/2.
    half = cfg.grid_size * cfg.resolution / 2.0
    cx = ((ex + half) / cfg.resolution).astype(jnp.int32)
    cy = ((ey + half) / cfg.resolution).astype(jnp.int32)

    # In bounds + ray didn't reach max_range (a hit, not max-out)
    valid = (cx >= 0) & (cx < cfg.grid_size) & (cy >= 0) & (cy < cfg.grid_size)
    valid = valid & (scan < lidar_cfg.max_range)

    flat_idx = cy * cfg.grid_size + cx  # (n_rays,)
    flat_idx = jnp.where(valid, flat_idx, -1)

    # Scatter 1's at the hit cells.  ``segment_max`` gives us "any ray hit
    # this cell" without needing a Python loop.
    grid_flat = jnp.zeros(cfg.grid_size * cfg.grid_size, dtype=jnp.int8)
    ones = jnp.where(valid, jnp.int8(1), jnp.int8(0))
    grid_flat = grid_flat.at[jnp.where(valid, flat_idx, 0)].max(ones)
    return grid_flat.reshape(cfg.grid_size, cfg.grid_size)


def rasterize_filtered_ogm(scan_full: jax.Array, scan_static: jax.Array,
                           cfg: OgmConfig, lidar_cfg: LidarConfig,
                           agree_tol: float = 0.1) -> jax.Array:
    """Three-value filtered OGM (paper-fidelity).

    Matches ``crowd_sim/envs/utils/lidar_sensor.py:262-339`` in the
    pure_rl_meta_guided branch (audit D4 / D8). Returns an int8 grid:

    * ``-1`` — unknown (cell never touched by any ray).
    * ``0``  — free (cell traversed by a ray before its endpoint).
    * ``1``  — occupied: endpoint cell AND ``|scan_full - scan_static| <
      agree_tol`` AND ``scan_static < max_range``. This is the paper's
      "detected static obstacle" criterion — humans (rendered as legs in
      ``scan_full`` but absent in ``scan_static``) cause disagreement so
      they are FILTERED OUT of the occupied cells. Cells that humans
      occlude (i.e. behind humans) stay -1 (unknown) because the static
      scan still sees the wall but the human-scan stops earlier.

    Args:
        scan_full:   ``(n_rays,)`` distances with humans rendered as legs.
        scan_static: ``(n_rays,)`` distances with polygons only.
        cfg:  OgmConfig.
        lidar_cfg: LidarConfig.
        agree_tol: tolerance for the agreement check (paper: 0.1 m).

    Returns:
        ``(grid_size, grid_size)`` int8 grid with values in {-1, 0, +1}.
    """
    angles = make_angles(lidar_cfg)            # (n_rays,) local frame
    N = cfg.grid_size
    res = cfg.resolution
    half = N * res / 2.0
    # Cells along a ray up to (and excluding) the endpoint, sampled at
    # ``resolution`` spacing. K_MAX = ceil(max_range / res) + headroom.
    K_MAX = int(lidar_cfg.max_range / res) + 2

    ks = jnp.arange(K_MAX, dtype=jnp.float32)
    distances = ks * res                       # (K_MAX,)
    cos_a = jnp.cos(angles)[:, None]           # (n_rays, 1)
    sin_a = jnp.sin(angles)[:, None]
    xs = distances[None, :] * cos_a            # (n_rays, K_MAX)
    ys = distances[None, :] * sin_a
    cx_path = ((xs + half) / res).astype(jnp.int32)
    cy_path = ((ys + half) / res).astype(jnp.int32)

    in_bounds_path = (cx_path >= 0) & (cx_path < N) & (cy_path >= 0) & (cy_path < N)
    before_endpoint = distances[None, :] < scan_full[:, None]
    free_valid = in_bounds_path & before_endpoint        # (n_rays, K_MAX)
    free_flat_idx = cy_path * N + cx_path
    safe_free_idx = jnp.where(free_valid, free_flat_idx, 0).reshape(-1)
    free_val = jnp.where(free_valid, jnp.int8(0), jnp.int8(-1)).reshape(-1)

    # Endpoint cell, marked occupied iff paper's agreement test passes.
    ex = scan_full * jnp.cos(angles)
    ey = scan_full * jnp.sin(angles)
    cx_end = ((ex + half) / res).astype(jnp.int32)
    cy_end = ((ey + half) / res).astype(jnp.int32)
    in_bounds_end = (cx_end >= 0) & (cx_end < N) & (cy_end >= 0) & (cy_end < N)
    agree = jnp.abs(scan_full - scan_static) < agree_tol
    static_hit = scan_static < lidar_cfg.max_range
    occ_valid = in_bounds_end & agree & static_hit
    occ_flat_idx = cy_end * N + cx_end
    safe_occ_idx = jnp.where(occ_valid, occ_flat_idx, 0)
    occ_val = jnp.where(occ_valid, jnp.int8(1), jnp.int8(-1))

    grid_flat = jnp.full(N * N, jnp.int8(-1), dtype=jnp.int8)
    # FREE first (priority -1 < 0). Then OCC overrides (0 < 1).
    grid_flat = grid_flat.at[safe_free_idx].max(free_val)
    grid_flat = grid_flat.at[safe_occ_idx].max(occ_val)
    return grid_flat.reshape(N, N)


# Convenience batched variants ---------------------------------------------------
def simulate_scan_batch(robot_xys, robot_yaws, boxes, circles, cfg):
    """``(B, 2), (B,), (B, N, 4), (B, M, 3) → (B, n_rays)``."""
    return jax.vmap(simulate_scan, in_axes=(0, 0, 0, 0, None))(
        robot_xys, robot_yaws, boxes, circles, cfg
    )


def rasterize_ogm_batch(scans, cfg, lidar_cfg):
    """``(B, n_rays) → (B, H, W)``."""
    return jax.vmap(rasterize_ogm, in_axes=(0, None, None))(scans, cfg, lidar_cfg)
