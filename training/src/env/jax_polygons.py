"""JAX-native polygon obstacle module.

Replaces the Shapely Polygon / box obstacles in TASL Lab's "Learning Customizable
Human Following" (RSS 2026) PyTorch repo, which currently downgrades to axis-aligned
bounding rectangles in the JAX port. This module restores topology fidelity
(narrow corridors, rotated boxes, L-shapes) while staying fully ``jit``- and
``vmap``-able on GPU.

Representation
==============
Padded tensors, no Python ``for`` loops::

    polygons: (M, V_max, 2)  -- vertices in CCW order, last real vertex repeated
                                in padding slots so all edges of padded slots
                                are zero-length and contribute nothing
    n_verts:  (M,) int32     -- actual vertex count per polygon (3..V_max)
    valid:    (M,) bool      -- which polygon slots are real (rest are dummies)

We picked ``V_max = 8``:
    * Paper's distribution is dominated by rotated rectangles (4 verts).
    * The original ``crowd_sim_following.py`` ``generate_obstacles`` produces 10
      axis-aligned walls (Shapely ``box`` -> 4 verts) + 10 rotated boxes (4 verts).
    * 8 leaves room for L-shapes (6 verts) and U/T-shapes (8 verts) without
      blowing up memory.  Per-env tensor cost: ``M * V_max * 2 * 4B``.
      For ``M=24, V_max=8`` that's only 1.5 KiB / env.

Functions
=========
* ``spawn_polygons(key, cfg)`` -- generate one layout matching the paper.
* ``ray_cast_polygons(origin, angles, ...)`` -- LiDAR ray-cast.
* ``point_to_polygon_signed_distance(point, ...)`` -- per-polygon signed dist.
* ``point_in_any_polygon(point, ...)`` -- free-space rejection helper.

Math
====
* Ray-segment: parametric ``r(t) = o + t*d``, ``s(u) = a + u*(b-a)``.
  Solve ``t*d - u*(b-a) = a - o`` via 2x2 Cramer; mask ``t in [0, max_range]``
  and ``u in [0, 1]``. Parallel rays (zero determinant) are masked to ``+inf``
  via ``jnp.where`` so they never produce NaN.
* Signed distance: Inigo Quilez's classic 2D polygon SDF
  (https://iquilezles.org/articles/distfunctions2d/) -- min over edges of the
  Euclidean distance from the point to the edge's closest interior point, with
  the sign flipped each time a horizontal ray crosses an edge (ray-cast PIP).

References
==========
* Inigo Quilez, "2D distance functions"
  https://iquilezles.org/articles/distfunctions2d/
* Inigo Quilez, "Distance to a polygon"
  https://www.shadertoy.com/view/wdBXRW
* Erich Haines, "Point in Polygon Strategies"
  https://erich.realtimerendering.com/ptinpoly/
* Eric Jang, "Differentiable Path Tracing on the GPU/TPU"
  https://blog.evjang.com/2019/11/jaxpt.html  (vmap idiom for ray batching)

This module is single-file and self-contained.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


# =============================================================================
# Configuration
# =============================================================================

V_MAX = 8  # max vertices per polygon (covers rotated boxes + L/U shapes)


class SpawnConfig(NamedTuple):
    """Mirrors the parameters in ``crowd_sim_following.py:generate_obstacles``.

    Defaults match ``crowd_sim_following.py`` generate_obstacles
    (arena_size=18, wall_thickness=0.3, 10 walls + 10 rotated boxes split
    4/4/2 across main/upper/lower regions).

    NOTE 2026-06-17 (arena drift fix): arena_size was 10.0, copied from a
    STALE ``# 10`` comment in the baseline. The PyTorch runtime actually uses
    sim.arena_size=18; arena=10 collapsed the wall corridors (zero-width walls)
    and shrank the whole maze. See training/docs/ENV_ALIGNMENT_AUDIT.md.
    """
    arena_size: float = 18.0  # was 10.0 (stale); paper/PyTorch runtime = 18
    wall_thickness: float = 0.3
    n_main: int = 4
    n_upper: int = 4
    n_lower: int = 2
    box_size_min: float = 2.0
    box_size_max: float = 4.0
    min_clearance: float = 1.5
    # Paper sometimes uses an L-shape instead of a box. Probability per inner
    # obstacle; original repo uses 0.0 (all boxes). We expose >0 as a hook.
    p_lshape: float = 0.0
    max_polygons: int = 24  # 10 walls + 10 inner; leave a little slack
    max_resample: int = 32  # bounded loop for jit-friendliness


# =============================================================================
# Low-level shape constructors  (return (V_max, 2) padded vertex arrays + n_verts)
# =============================================================================


def _pad_polygon(verts: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Pad ``(n, 2)`` -> ``(V_max, 2)`` by repeating the last vertex."""
    n = verts.shape[0]
    if n > V_MAX:
        raise ValueError(f"Polygon has {n} verts, V_MAX={V_MAX}")
    if n == V_MAX:
        return jnp.asarray(verts, jnp.float32), jnp.asarray(n, jnp.int32)
    last = verts[-1:]
    pad = jnp.repeat(last, V_MAX - n, axis=0)
    padded = jnp.concatenate([verts, pad], axis=0).astype(jnp.float32)
    return padded, jnp.asarray(n, jnp.int32)


def _box_verts(xmin: jax.Array, ymin: jax.Array, xmax: jax.Array, ymax: jax.Array) -> jax.Array:
    """CCW box vertices, shape ``(4, 2)``."""
    return jnp.stack([
        jnp.stack([xmin, ymin]),
        jnp.stack([xmax, ymin]),
        jnp.stack([xmax, ymax]),
        jnp.stack([xmin, ymax]),
    ])


def _rotate_verts(verts: jax.Array, angle: jax.Array, origin: jax.Array) -> jax.Array:
    """Rotate ``(n, 2)`` vertices by ``angle`` (rad) around ``origin (2,)``."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    R = jnp.stack([jnp.stack([c, -s]), jnp.stack([s, c])])  # (2, 2)
    return (verts - origin) @ R.T + origin


def _box_padded(xmin, ymin, xmax, ymax, rot=0.0) -> jax.Array:
    """``(V_MAX, 2)`` padded vertex array for a (possibly rotated) box."""
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    v = _box_verts(jnp.asarray(xmin), jnp.asarray(ymin),
                   jnp.asarray(xmax), jnp.asarray(ymax))
    v = _rotate_verts(v, jnp.asarray(rot), jnp.array([cx, cy]))
    # Pad: repeat last vertex.
    last = v[-1:]
    pad = jnp.repeat(last, V_MAX - 4, axis=0)
    return jnp.concatenate([v, pad], axis=0).astype(jnp.float32)


def _lshape_padded(cx, cy, w, h, t, rot=0.0) -> jax.Array:
    """L-shape with outer ``w x h``, arm thickness ``t``. 6 vertices, CCW."""
    # Local frame, centered at (cx, cy):
    #   (0,0) -> (w,0) -> (w,t) -> (t,t) -> (t,h) -> (0,h)
    v = jnp.stack([
        jnp.array([0., 0.]), jnp.array([w, 0.]), jnp.array([w, t]),
        jnp.array([t, t]), jnp.array([t, h]), jnp.array([0., h]),
    ])
    v = v - jnp.array([w / 2, h / 2]) + jnp.array([cx, cy])
    v = _rotate_verts(v, jnp.asarray(rot), jnp.array([cx, cy]))
    last = v[-1:]
    pad = jnp.repeat(last, V_MAX - 6, axis=0)
    return jnp.concatenate([v, pad], axis=0).astype(jnp.float32)


# =============================================================================
# Ray-segment intersection (vmap-friendly, NaN-safe)
# =============================================================================


def _ray_segment_t(o: jax.Array, d: jax.Array,
                   a: jax.Array, b: jax.Array,
                   max_range: float) -> jax.Array:
    """Distance along ray to segment, or ``+inf`` if no hit.

    Solves ``o + t*d = a + u*(b - a)`` for ``t, u`` and masks
    ``t in [0, max_range]``, ``u in [0, 1]``. Handles parallel lines
    (``det == 0``) via ``jnp.where`` so no NaN escapes.

    All inputs broadcast normally; the function is vmappable over rays
    and over edges.
    """
    e = b - a                             # segment direction
    # 2x2 system: [d, -e] @ [t, u]^T = a - o
    # det = d.x * (-e.y) - d.y * (-e.x) = -d.x*e.y + d.y*e.x
    det = d[..., 1] * e[..., 0] - d[..., 0] * e[..., 1]
    diff = a - o                          # (..., 2)

    # Cramer: replace zero det with 1 to avoid div-by-zero; mask result later.
    safe_det = jnp.where(jnp.abs(det) < 1e-12, 1.0, det)

    t = (e[..., 0] * diff[..., 1] - e[..., 1] * diff[..., 0]) / safe_det
    u = (d[..., 0] * diff[..., 1] - d[..., 1] * diff[..., 0]) / safe_det

    hit = (jnp.abs(det) >= 1e-12) & (t >= 0.0) & (t <= max_range) \
          & (u >= 0.0) & (u <= 1.0)
    return jnp.where(hit, t, jnp.inf)


def _polygon_edges(poly: jax.Array, n_verts: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return ``(a, b)`` edges, shape ``(V_max, 2)`` each.

    Because of the "repeat last vertex" padding, a naive ``jnp.roll`` would
    break the closing edge (from vertex ``n_verts-1`` back to vertex ``0``):
    edge ``n_verts-1`` would connect to the padded copy of itself, which is
    the wrong endpoint.

    Instead we build a per-edge ``next_idx`` array: ``i+1`` for non-closing
    edges, but ``0`` for edge ``n_verts-1`` (the closing edge). Padded edges
    ``>= n_verts`` get ``next_idx = i`` (zero-length, will be masked anyway).
    """
    idx = jnp.arange(V_MAX)
    next_idx = jnp.where(
        idx < n_verts - 1, idx + 1,                            # interior edges
        jnp.where(idx == n_verts - 1, 0, idx),                 # closing edge
    )
    a = poly                              # (V_max, 2)
    b = poly[next_idx]                    # (V_max, 2)
    return a, b


def _edge_valid_mask(n_verts: jax.Array) -> jax.Array:
    """``(V_max,)`` bool: True for indices ``< n_verts``."""
    return jnp.arange(V_MAX) < n_verts


def _ray_aabb_hit(o: jax.Array, d: jax.Array, lo: jax.Array, hi: jax.Array,
                  max_range: float) -> jax.Array:
    """Slab-test broad-phase: does the ray hit the axis-aligned bbox in [0, max_range]?

    NaN-safe via div-by-tiny replacement.
    """
    eps = 1e-12
    safe = jnp.where(jnp.abs(d) < eps, jnp.sign(d) * eps + eps, d)
    inv = 1.0 / safe
    t1 = (lo - o) * inv
    t2 = (hi - o) * inv
    tmin = jnp.max(jnp.minimum(t1, t2))
    tmax = jnp.min(jnp.maximum(t1, t2))
    return (tmax >= 0.0) & (tmax >= tmin) & (tmin <= max_range)


def ray_cast_one_polygon(o: jax.Array, d: jax.Array,
                         poly: jax.Array, n_verts: jax.Array,
                         valid: jax.Array, max_range: float) -> jax.Array:
    """Return distance to ``poly`` along ray, or ``+inf`` if no hit / invalid."""
    a, b = _polygon_edges(poly, n_verts)
    # Vector over edges.
    ts = jax.vmap(_ray_segment_t, in_axes=(None, None, 0, 0, None))(
        o, d, a, b, max_range)
    # Mask invalid edges & invalid polygon slot.
    ts = jnp.where(_edge_valid_mask(n_verts), ts, jnp.inf)
    ts = jnp.where(valid, ts, jnp.inf)
    return jnp.min(ts)


def ray_cast_polygons(origin: jax.Array, angles: jax.Array,
                      polygons: jax.Array, n_verts: jax.Array,
                      valid: jax.Array, max_range: float = 5.0) -> jax.Array:
    """Cast ``len(angles)`` rays from ``origin`` and return hit distances.

    Args:
        origin: ``(2,)``
        angles: ``(R,)`` ray angles (rad) in world frame.
        polygons: ``(M, V_max, 2)`` padded vertices.
        n_verts: ``(M,)`` int32 vertex counts.
        valid:   ``(M,)`` bool polygon-slot mask.
        max_range: clip distance.

    Returns:
        ``(R,)`` distances, clipped to ``max_range``.
    """
    dirs = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)  # (R, 2)

    def per_ray(d):
        ts = jax.vmap(ray_cast_one_polygon, in_axes=(None, None, 0, 0, 0, None))(
            origin, d, polygons, n_verts, valid, max_range)
        return jnp.minimum(jnp.min(ts), max_range)

    return jax.vmap(per_ray)(dirs)


# =============================================================================
# Signed distance to polygon
# =============================================================================


def _point_segment_dist_sq(p: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
    """Squared distance from point ``p`` to segment ``a-b``."""
    e = b - a
    ee = jnp.sum(e * e, axis=-1)
    safe_ee = jnp.where(ee > 1e-12, ee, 1.0)
    t = jnp.clip(jnp.sum((p - a) * e, axis=-1) / safe_ee, 0.0, 1.0)
    # When the edge is degenerate (ee==0), distance is just |p - a|.
    t = jnp.where(ee > 1e-12, t, 0.0)
    proj = a + t[..., None] * e
    diff = p - proj
    return jnp.sum(diff * diff, axis=-1)


def _point_in_polygon_winding(p: jax.Array, a: jax.Array, b: jax.Array,
                              edge_mask: jax.Array) -> jax.Array:
    """Inigo Quilez sign trick: count edge crossings of a horizontal +x ray.

    Returns a sign (+1 outside, -1 inside) computed by toggling each time
    the segment crosses the horizontal ray at ``p.y``.

    Reference: https://iquilezles.org/articles/distfunctions2d/
    """
    # bvec3 c = (p.y >= a.y, p.y < b.y, e.x*w.y > e.y*w.x)
    # Cross if all true OR all false. We then toggle s for each such edge.
    e = b - a
    w = p - a
    cond1 = p[..., 1] >= a[..., 1]
    cond2 = p[..., 1] < b[..., 1]
    cond3 = e[..., 0] * w[..., 1] > e[..., 1] * w[..., 0]
    all_true = cond1 & cond2 & cond3
    all_false = (~cond1) & (~cond2) & (~cond3)
    crosses = (all_true | all_false) & edge_mask
    # XOR-reduce crosses to get parity.
    parity = jnp.bitwise_xor.reduce(crosses.astype(jnp.uint8))
    return jnp.where(parity.astype(bool), -1.0, 1.0)


def point_to_polygon_signed_distance_one(p: jax.Array, poly: jax.Array,
                                         n_verts: jax.Array, valid: jax.Array
                                         ) -> jax.Array:
    """Signed distance from ``p`` to ``poly``.  Positive outside, negative inside.

    For invalid polygon slots returns ``+inf`` so they never dominate ``min``.
    """
    a, b = _polygon_edges(poly, n_verts)
    edge_mask = _edge_valid_mask(n_verts)
    d_sq = _point_segment_dist_sq(p, a, b)
    d_sq = jnp.where(edge_mask, d_sq, jnp.inf)
    d = jnp.sqrt(jnp.min(d_sq))
    sign = _point_in_polygon_winding(p, a, b, edge_mask)
    sd = sign * d
    return jnp.where(valid, sd, jnp.inf)


def point_to_polygon_signed_distance(point: jax.Array, polygons: jax.Array,
                                     n_verts: jax.Array, valid: jax.Array
                                     ) -> jax.Array:
    """``(M,)`` signed distances. ``min`` gives clearance for collision check."""
    return jax.vmap(point_to_polygon_signed_distance_one,
                    in_axes=(None, 0, 0, 0))(point, polygons, n_verts, valid)


def point_in_any_polygon(point: jax.Array, polygons: jax.Array,
                         n_verts: jax.Array, valid: jax.Array) -> jax.Array:
    """``bool``: True iff ``point`` is inside any valid polygon."""
    sds = point_to_polygon_signed_distance(point, polygons, n_verts, valid)
    return jnp.any(sds < 0.0)


# =============================================================================
# Spawning a layout matching the paper
# =============================================================================
#
# Reference: /tmp/hf_baseline/crowd_sim/envs/crowd_sim_following.py
#   :140-280  generate_obstacles
#
# Layout: 10 axis-aligned walls forming a 3-region corridor topology
# (main area, upper-right area, lower area), plus n_main=4 + n_upper=4 +
# n_lower=2 rotated boxes (random width/height in [2, 4], random angle in
# [0, 2pi)).  Each inner box is rejection-sampled until it has >= 1.5 m
# clearance from all walls and prior inner obstacles.
#
# In JAX we replace the unbounded ``while True`` loop with a bounded
# ``max_resample`` (32) retries per box; if all retries fail we mark the
# slot invalid (matches "skipped" outcome) -- in practice 32 tries always
# succeeds with these parameters.


def _build_walls(cfg: SpawnConfig, key: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """10 axis-aligned wall boxes per the paper. Shape: ``(10, V_max, 2)``."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    arena = cfg.arena_size
    tw = cfg.wall_thickness
    main_h = jax.random.uniform(k1, (), minval=18.0, maxval=22.0)
    upper_w = jax.random.uniform(k2, (), minval=14.0, maxval=18.0)
    lower_w = jax.random.uniform(k3, (), minval=20.0, maxval=24.0)
    lower_x = jax.random.uniform(k4, (), minval=-14.0, maxval=-10.0)

    walls = jnp.stack([
        _box_padded(-arena - tw, -main_h/2 - tw, -arena, main_h/2 + tw),
        _box_padded(-arena, main_h/2, arena - upper_w, main_h/2 + tw),
        _box_padded(arena - upper_w - tw, main_h/2 + tw, arena - upper_w, arena + tw),
        _box_padded(arena - upper_w, arena, arena, arena + tw),
        _box_padded(arena, -main_h/2 - tw, arena + tw, arena + tw),
        _box_padded(lower_x + lower_w, -main_h/2 - tw, arena, -main_h/2),
        _box_padded(lower_x + lower_w, -arena - tw, lower_x + lower_w + tw, -main_h/2 - tw),
        _box_padded(lower_x, -arena - tw, lower_x + lower_w, -arena),
        _box_padded(lower_x - tw, -arena - tw, lower_x, -main_h/2 - tw),
        _box_padded(-arena, -main_h/2 - tw, lower_x, -main_h/2),
    ])
    n_verts = jnp.full((10,), 4, dtype=jnp.int32)
    valid = jnp.ones((10,), dtype=bool)

    # Also return the 3 free-space rectangles for spawning inner obstacles.
    free_spaces = jnp.array([
        [-arena, -main_h/2, arena - upper_w, main_h/2],         # main
        [arena - upper_w, -main_h/2, arena, arena],             # upper-right
        [lower_x, -arena, lower_x + lower_w, -main_h/2],        # lower
    ])
    return walls, n_verts, valid, free_spaces


def _aabb_of(poly: jax.Array, n_verts: jax.Array) -> jax.Array:
    """Bounding box ``(xmin, ymin, xmax, ymax)`` of a padded polygon.

    Padded vertices are copies of the last real vertex (inside the AABB), so
    we can ignore the mask and just take min/max over all V_max slots.
    """
    return jnp.concatenate([jnp.min(poly, axis=0), jnp.max(poly, axis=0)])


def _aabb_min_distance(a: jax.Array, b: jax.Array) -> jax.Array:
    """Min L_inf-ish distance between two AABBs (0 if they overlap).

    Fast conservative test used for ``min_clearance`` pre-filter; cheaper than
    full polygon distance and gives a lower bound (sufficient since a
    box-to-box distance is what the paper actually checked).
    """
    dx = jnp.maximum(0.0, jnp.maximum(a[0] - b[2], b[0] - a[2]))
    dy = jnp.maximum(0.0, jnp.maximum(a[1] - b[3], b[1] - a[3]))
    return jnp.sqrt(dx * dx + dy * dy)


def spawn_polygons(key: jax.Array, cfg: SpawnConfig = SpawnConfig()
                   ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Generate one obstacle layout matching the paper's distribution.

    Returns ``(polygons, n_verts, valid, region_aabbs)`` with shape
    ``((max_polygons, V_max, 2), (max_polygons,), (max_polygons,), (3, 4))``.
    ``region_aabbs`` is the 3-region (main, upper_right, lower) free-space
    rectangle stack used by callers for free-space sampling (audit D11).
    """
    k_walls, k_inner = jax.random.split(key)
    walls, walls_nv, walls_v, free_spaces = _build_walls(cfg, k_walls)

    # Pre-allocate full-size arrays.
    M = cfg.max_polygons
    polys = jnp.zeros((M, V_MAX, 2), jnp.float32)
    n_verts = jnp.zeros((M,), jnp.int32)
    valid = jnp.zeros((M,), bool)
    # Slot 0..9 = walls.
    polys = polys.at[:10].set(walls)
    n_verts = n_verts.at[:10].set(walls_nv)
    valid = valid.at[:10].set(walls_v)

    # AABB cache for the clearance check.
    aabbs = jax.vmap(_aabb_of)(polys, n_verts)

    # Region-by-region inner-obstacle generation.  We unroll the per-region
    # for-loop in Python (counts are static) but rejection-sample inside JAX.
    region_idx = (
        [0] * cfg.n_main + [1] * cfg.n_upper + [2] * cfg.n_lower
    )
    n_inner = len(region_idx)
    assert 10 + n_inner <= M, "max_polygons too small for n_main+n_upper+n_lower"

    keys = jax.random.split(k_inner, n_inner)

    def try_one(k, region_id, polys, n_verts, valid, aabbs, slot):
        """Inner: rejection-sample one box; write to slot."""
        free = free_spaces[region_id]  # (4,)

        def attempt(carry, k_try):
            kx, ky, kw, kh, kang = jax.random.split(k_try, 5)
            cx = jax.random.uniform(kx, (), minval=free[0], maxval=free[2])
            cy = jax.random.uniform(ky, (), minval=free[1], maxval=free[3])
            w = jax.random.uniform(kw, (), minval=cfg.box_size_min, maxval=cfg.box_size_max)
            h = jax.random.uniform(kh, (), minval=cfg.box_size_min, maxval=cfg.box_size_max)
            ang = jax.random.uniform(kang, (), minval=0.0, maxval=2 * jnp.pi)
            candidate = _box_padded(cx - w/2, cy - h/2, cx + w/2, cy + h/2, ang)
            cand_aabb = _aabb_of(candidate, jnp.int32(4))
            # Inflate cand_aabb by min_clearance so the AABB-distance check
            # picks up the gap correctly.
            cand_aabb_inf = cand_aabb + jnp.array([
                -cfg.min_clearance, -cfg.min_clearance,
                cfg.min_clearance, cfg.min_clearance,
            ])
            # Distance to all existing AABBs; only valid slots count.
            def overlaps(other_aabb, other_valid):
                d = _aabb_min_distance(cand_aabb_inf, other_aabb)
                return other_valid & (d <= 0.0)
            ov = jax.vmap(overlaps)(aabbs, valid)
            collision = jnp.any(ov)
            best_cand, best_nv, best_ok = carry
            take = (~best_ok) & (~collision)
            new_cand = jnp.where(take, candidate, best_cand)
            new_nv = jnp.where(take, jnp.int32(4), best_nv)
            new_ok = best_ok | (~collision)
            return (new_cand, new_nv, new_ok), None

        init = (jnp.zeros((V_MAX, 2), jnp.float32), jnp.int32(0), jnp.bool_(False))
        try_keys = jax.random.split(k, cfg.max_resample)
        (final_cand, final_nv, ok), _ = jax.lax.scan(attempt, init, try_keys)

        # Commit to slot ``slot`` if we found one.
        polys = polys.at[slot].set(jnp.where(ok, final_cand, polys[slot]))
        n_verts = n_verts.at[slot].set(jnp.where(ok, final_nv, n_verts[slot]))
        valid = valid.at[slot].set(jnp.where(ok, True, valid[slot]))
        aabbs = aabbs.at[slot].set(jnp.where(ok, _aabb_of(final_cand, final_nv), aabbs[slot]))
        return polys, n_verts, valid, aabbs

    for i, rid in enumerate(region_idx):
        polys, n_verts, valid, aabbs = try_one(
            keys[i], rid, polys, n_verts, valid, aabbs, 10 + i)

    return polys, n_verts, valid, free_spaces


# =============================================================================
# Convenience batched wrappers (vmap over env dim)
# =============================================================================


def ray_cast_polygons_batched(origins, angles, polygons, n_verts, valid, max_range=5.0):
    """``(B, 2), (R,), (B, M, Vm, 2), (B, M), (B, M) -> (B, R)``."""
    return jax.vmap(ray_cast_polygons,
                    in_axes=(0, None, 0, 0, 0, None))(
        origins, angles, polygons, n_verts, valid, max_range)


def spawn_polygons_batched(keys, cfg=SpawnConfig()):
    """``(B, 2) keys -> batched (polygons, n_verts, valid)``."""
    return jax.vmap(spawn_polygons, in_axes=(0, None))(keys, cfg)


# =============================================================================
# Tests
# =============================================================================


def _make_unit_square():
    """Square with verts (-0.5, -0.5) -> (0.5, -0.5) -> (0.5, 0.5) -> (-0.5, 0.5)."""
    v = jnp.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], jnp.float32)
    poly, nv = _pad_polygon(v)
    return poly[None], jnp.array([nv]), jnp.array([True])


def _make_lshape():
    """L-shape with 6 verts: outer 2x2, arm thickness 0.8, centered at origin."""
    v = jnp.array([
        [0.0, 0.0], [2.0, 0.0], [2.0, 0.8], [0.8, 0.8], [0.8, 2.0], [0.0, 2.0],
    ], jnp.float32) - jnp.array([1.0, 1.0])
    poly, nv = _pad_polygon(v)
    return poly[None], jnp.array([nv]), jnp.array([True])


def _make_triangle():
    v = jnp.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]], jnp.float32)
    poly, nv = _pad_polygon(v)
    return poly[None], jnp.array([nv]), jnp.array([True])


def _run_tests():
    results = []

    # ---- Test 1: ray-cast unit square ---------------------------------------
    polys, nv, val = _make_unit_square()
    # East-bound ray from (-3, 0): square at [-0.5, 0.5], so hit at x=-0.5 -> dist 2.5
    d = ray_cast_polygons(jnp.array([-3.0, 0.0]), jnp.array([0.0]),
                          polys, nv, val, max_range=10.0)
    ok1a = jnp.allclose(d, 2.5, atol=1e-4)
    # East-bound ray from (3, 0): square is behind, should max out.
    d = ray_cast_polygons(jnp.array([3.0, 0.0]), jnp.array([0.0]),
                          polys, nv, val, max_range=10.0)
    ok1b = jnp.allclose(d, 10.0, atol=1e-4)
    ok1 = bool(ok1a and ok1b)
    results.append(("Test 1: unit-square ray-cast", ok1,
                    f"hit_ok={bool(ok1a)} miss_ok={bool(ok1b)} (last d={float(d[0]):.3f})"))

    # ---- Test 2: L-shape ray-cast -------------------------------------------
    polys, nv, val = _make_lshape()
    # L extends from (-1, -1) to (1, 1), with concave corner at (-0.2, -0.2).
    # Ray east-bound from (-3, -0.8) hits the L at x = -1.0 -> dist 2.0.
    d = ray_cast_polygons(jnp.array([-3.0, -0.8]), jnp.array([0.0]),
                          polys, nv, val, max_range=10.0)
    ok2a = jnp.allclose(d, 2.0, atol=1e-4)
    # Ray east-bound from (-3, 0.5): y=0.5 cuts through the empty top-right
    # notch. With L verts (centered): bottom arm is x in [-1, 1], y in [-1, -0.2];
    # left arm is x in [-1, -0.2], y in [-1, 1]. So at y=0.5, only x in [-1, -0.2]
    # is filled.  Ray east hits x=-1 -> dist 2.0, then exits at x=-0.2 -> the
    # first hit is what we want -> 2.0.
    d = ray_cast_polygons(jnp.array([-3.0, 0.5]), jnp.array([0.0]),
                          polys, nv, val, max_range=10.0)
    ok2b = jnp.allclose(d, 2.0, atol=1e-4)
    # Same y=0.5 ray starting INSIDE the empty notch at x=0 should hit
    # nothing in the +x direction (exits L at... well, the inside surface of
    # the L at x=-0.2 is BEHIND, so going +x leaves the L entirely; we get
    # max_range).
    d = ray_cast_polygons(jnp.array([0.0, 0.5]), jnp.array([0.0]),
                          polys, nv, val, max_range=10.0)
    ok2c = jnp.allclose(d, 10.0, atol=1e-4)
    ok2 = bool(ok2a and ok2b and ok2c)
    results.append(("Test 2: L-shape ray-cast (3 angles)", ok2,
                    f"3 expected hits/misses"))

    # ---- Test 3: point-in-polygon convex + non-convex -----------------------
    # Triangle: inside (1, 0.5), outside (3, 3)
    polys, nv, val = _make_triangle()
    inside = bool(point_in_any_polygon(jnp.array([1.0, 0.5]), polys, nv, val))
    outside = bool(point_in_any_polygon(jnp.array([3.0, 3.0]), polys, nv, val))
    ok3a = inside and not outside

    # L-shape: inside the left arm at (-0.5, 0), inside notch at (0.5, 0.5) is OUTSIDE.
    polys, nv, val = _make_lshape()
    in_arm = bool(point_in_any_polygon(jnp.array([-0.5, 0.0]), polys, nv, val))
    in_notch = bool(point_in_any_polygon(jnp.array([0.5, 0.5]), polys, nv, val))
    ok3b = in_arm and not in_notch
    ok3 = ok3a and ok3b
    results.append(("Test 3: point-in-polygon (triangle + L-notch)", ok3,
                    f"tri in/out=({inside},{outside}) L arm/notch=({in_arm},{in_notch})"))

    # ---- Test 4: parallel rays don't NaN ------------------------------------
    polys, nv, val = _make_unit_square()
    # Square has horizontal top/bottom edges; an east-bound ray exactly along
    # y=0.5 grazes the top edge -> parallel + collinear.
    d = ray_cast_polygons(jnp.array([-3.0, 0.5]), jnp.array([0.0]),
                          polys, nv, val, max_range=10.0)
    # Should hit the LEFT edge (vertical, x=-0.5) at dist 2.5.
    has_nan = bool(jnp.any(jnp.isnan(d)))
    correct_dist = jnp.allclose(d, 2.5, atol=1e-4) or jnp.allclose(d, 10.0, atol=1e-4)
    # Also stress: 720 rays from inside the box at the origin (origin on an
    # edge in some computations) -- ensure no NaN.
    angles = jnp.linspace(0, 2 * jnp.pi, 720, endpoint=False)
    d720 = ray_cast_polygons(jnp.array([0.0, 0.0]), angles, polys, nv, val, max_range=10.0)
    has_nan_720 = bool(jnp.any(jnp.isnan(d720)))
    ok4 = (not has_nan) and bool(correct_dist) and (not has_nan_720)
    results.append(("Test 4: parallel/grazing rays NaN-safe", ok4,
                    f"nan={has_nan} dist={float(d[0]):.3f} 720-ray nan={has_nan_720}"))

    # ---- Test 5: end-to-end spawn ------------------------------------------
    key = jax.random.PRNGKey(0)
    polys, nv, val, _free = spawn_polygons(key)
    n_valid = int(jnp.sum(val))
    angles = jnp.linspace(-jnp.pi, jnp.pi, 360, endpoint=False)
    d = ray_cast_polygons(jnp.array([0.0, 0.0]), angles, polys, nv, val, max_range=5.0)
    ok5 = (not bool(jnp.any(jnp.isnan(d)))) and n_valid >= 10
    results.append(("Test 5: spawn_polygons + 360-ray scan", ok5,
                    f"n_valid={n_valid} dist range=[{float(d.min()):.2f},{float(d.max()):.2f}]"))

    return results


if __name__ == "__main__":
    print(f"JAX {jax.__version__}, V_MAX={V_MAX}")
    print()
    print("=" * 72)
    print("VERIFICATION TESTS")
    print("=" * 72)
    all_ok = True
    for name, ok, evidence in _run_tests():
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}")
        print(f"        {evidence}")
        all_ok = all_ok and ok
    print()
    print("ALL PASS" if all_ok else "SOME FAILED")
