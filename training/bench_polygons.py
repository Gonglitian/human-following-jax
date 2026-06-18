"""Benchmark: AABB ray-cast (current) vs polygon ray-cast (new) on Blackwell.

Workload mirrors the JAX repo's PPO env step:
  batch B=8192 envs x R=720 rays x M=20 polygons (10 walls + 10 inner boxes).

We compare:
  (a) current AABB ray-cast in human-following-jax/training/src/env/geometry.py
      cast_rays(orig, angles, boxes=(M,4), circles=(0,3), max_range)
  (b) new polygon ray-cast in /tmp/jax_polygons.py
      ray_cast_polygons(orig, angles, polys=(M,V_max,2), n_verts=(M,), valid=(M,))

Both jit+vmap over batch.  Each is timed after 3 warmups, mean of 10 runs.
"""

import sys
import time

sys.path.insert(0, "/bigdata/jlilab/lgong024/proj/human-following-jax/training/src")
sys.path.insert(0, "/tmp")

import jax
import jax.numpy as jnp
import numpy as np

print("JAX:", jax.__version__, "devices:", jax.devices())

from env.geometry import cast_rays as cast_rays_aabb  # current AABB
from jax_polygons import (
    ray_cast_polygons, spawn_polygons, SpawnConfig, V_MAX,
)

B = 8192
R = 720
M_AABB = 20
N_TRIALS = 10

# ---- Build inputs ---------------------------------------------------------
key = jax.random.PRNGKey(0)

# Origins: random within main area.
keys = jax.random.split(key, 4)
origins = jax.random.uniform(keys[0], (B, 2), minval=-5.0, maxval=5.0)
angles = jnp.linspace(-jnp.pi, jnp.pi, R, endpoint=False)

# AABB: 20 random boxes per env, each [xmin, ymin, xmax, ymax].
centers = jax.random.uniform(keys[1], (B, M_AABB, 2), minval=-10.0, maxval=10.0)
sizes = jax.random.uniform(keys[2], (B, M_AABB, 2), minval=1.0, maxval=3.0)
boxes_aabb = jnp.concatenate([centers - sizes / 2, centers + sizes / 2], axis=-1)
empty_circles = jnp.zeros((B, 0, 3))

# Polygons: use spawn_polygons for each env in batch (gives 20 boxes).
spawn_keys = jax.random.split(keys[3], B)
polys, n_verts, valid = jax.vmap(spawn_polygons, in_axes=(0, None))(spawn_keys, SpawnConfig())
print(f"Polys shape: {polys.shape}, n_verts shape: {n_verts.shape}, valid shape: {valid.shape}")
print(f"Mean valid per env: {float(jnp.mean(jnp.sum(valid, axis=-1))):.1f}")

# ---- Jit both pipelines ----------------------------------------------------
@jax.jit
def aabb_pipeline(origins, angles, boxes, circles):
    return jax.vmap(cast_rays_aabb, in_axes=(0, None, 0, 0, None))(
        origins, angles, boxes, circles, 5.0)


@jax.jit
def polygon_pipeline(origins, angles, polys, n_verts, valid):
    return jax.vmap(ray_cast_polygons, in_axes=(0, None, 0, 0, 0, None))(
        origins, angles, polys, n_verts, valid, 5.0)


def bench(fn, args, name):
    # Warmup
    for _ in range(3):
        out = fn(*args)
        out.block_until_ready()
    # Trials
    ts = []
    for _ in range(N_TRIALS):
        t0 = time.perf_counter()
        out = fn(*args)
        out.block_until_ready()
        ts.append(time.perf_counter() - t0)
    arr = np.array(ts) * 1e3  # ms
    print(f"  {name:30s}: {arr.mean():7.2f} +/- {arr.std():5.2f} ms  "
          f"(min {arr.min():6.2f}, max {arr.max():6.2f})")
    return arr.mean()


print(f"\nBenchmark workload: B={B} envs, R={R} rays, M={M_AABB} obstacles per env")
print(f"  Output shape (both): ({B}, {R})\n")
print("Pipeline timings:")

t_aabb = bench(aabb_pipeline, (origins, angles, boxes_aabb, empty_circles), "AABB (current)")
t_poly = bench(polygon_pipeline, (origins, angles, polys, n_verts, valid), "Polygon (new)")

ratio = t_poly / t_aabb
print(f"\nSlowdown: polygon / AABB = {ratio:.2f}x  (target < 2.0x)")

# ---- Bonus: smaller batch to estimate per-env cost ------------------------
print(f"\nSmaller batch B=256:")
B2 = 256
origins2 = origins[:B2]
boxes2 = boxes_aabb[:B2]
circles2 = empty_circles[:B2]
polys2 = polys[:B2]
nv2 = n_verts[:B2]
val2 = valid[:B2]
bench(aabb_pipeline, (origins2, angles, boxes2, circles2), "AABB B=256")
bench(polygon_pipeline, (origins2, angles, polys2, nv2, val2), "Polygon B=256")

# ---- Same workload with M=6 obstacles (matches --n-boxes 6 in user's runs) ----
print("\nReduced M=6 obstacles (matches user's train scripts):")
M6 = 6
boxes6 = boxes_aabb[:, :M6]
# Slice polygons too, but keep walls (slots 0..9 are walls). Use slots 0..5.
polys6 = polys[:, :M6]
nv6 = n_verts[:, :M6]
val6 = valid[:, :M6]
bench(aabb_pipeline, (origins, angles, boxes6, empty_circles), "AABB B=8192 M=6")
bench(polygon_pipeline, (origins, angles, polys6, nv6, val6), "Polygon B=8192 M=6")
