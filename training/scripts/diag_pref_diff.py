"""Diagnose preference-action sensitivity:
Load policy, reset N envs, take policy actions at 5 different preferences
on the SAME state, and report || action_pref_i - action_pref_j ||.
"""
import argparse, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import numpy as np, jax, jax.numpy as jnp
from env.crowd_follow_env import EnvConfig, env_reset, GUIDING_PREFERENCE_DISTANCES
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig
from policy.it_meta import ITMetaPolicy

ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True)
ap.add_argument('--n-envs', type=int, default=64)
ap.add_argument('--n-rays', type=int, default=360)
ap.add_argument('--max-human-num', type=int, default=45)
ap.add_argument('--human-num', type=int, default=30)
ap.add_argument('--stage', type=int, default=2)
args = ap.parse_args()

with open(args.params, 'rb') as f:
    params = pickle.load(f)
print(f'loaded {args.params}')

env_cfg = EnvConfig(
    max_human_num=args.max_human_num, human_num=args.human_num,
    stage=args.stage, max_steps=200,
)
lcfg = LidarConfig(n_rays=args.n_rays); ocfg = OgmConfig(); hcfg = HumanConfig()
model = ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num)

@jax.jit
def reset_v(keys):
    return jax.vmap(env_reset, in_axes=(0, None, None, None, None))(
        keys, env_cfg, lcfg, ocfg, hcfg)

@jax.jit
def apply(params, obs):
    return model.apply(params, obs)

keys = jax.random.split(jax.random.PRNGKey(42), args.n_envs)
state, obs = reset_v(keys)

# Now manually override 'following_preference' to 5 different values, take actions
pref_vals = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
all_actions = np.zeros((5, args.n_envs, 2))
for i, p in enumerate(pref_vals):
    obs_p = dict(obs)
    obs_p['following_preference'] = jnp.full_like(obs['following_preference'], p)
    _, mu, _ = apply(params, obs_p)
    all_actions[i] = np.array(mu)
    print(f'pref={p:+.1f}: mean(action)=[{mu.mean(axis=0)[0]:+.4f}, {mu.mean(axis=0)[1]:+.4f}], '
          f'std(action)=[{mu.std(axis=0)[0]:.4f}, {mu.std(axis=0)[1]:.4f}]')

# Pairwise L2 distance
print('\nPairwise ||μ(pref_i) - μ(pref_j)|| (avg over envs):')
print('       ' + ' '.join(f'{p:+.1f}'.rjust(7) for p in pref_vals))
for i, pi in enumerate(pref_vals):
    row = f'{pi:+.1f} '
    for j, pj in enumerate(pref_vals):
        d = float(np.linalg.norm(all_actions[i] - all_actions[j], axis=-1).mean())
        row += f' {d:.4f}'
    print(row)

print(f'\nAvg L2 dist across pref pairs: '
      f'{np.linalg.norm(all_actions[0] - all_actions[-1], axis=-1).mean():.4f} '
      f'(pref=-2 vs +2)')
