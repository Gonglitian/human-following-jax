"""PPO-Lagrangian (CRL) training for stage-1 guiding policies.

Faithful JAX port of the original PyTorch `rl/ppo/ppo_lag.py` + `lagrange.py`
(lidar_crl branch). Adds, on top of plain PPO:

* 3 separate cost critics (following / human-safety / obstacle-safety), each a
  full ITMetaPolicy whose VALUE output only is used (matches PyTorch's separate
  `*_cost_actor_critic`), with its own Adam at lr * cost_critic_lr_scale (=lr/2).
* per-step costs from env info, GAE per cost (same gamma/lambda as reward).
* combined advantage  Â' = (Â^R − Σ_k λ_k Â^{C_k}) / (1 + Σ_k λ_k)
  (ppo_lag.py:154 — the 3-cost generalisation of the paper §3.1 formula).
* 3 Lagrange multipliers λ updated ONCE per PPO update by dual ascent
  λ_k ← ReLU(λ_k + η_k (Ĵ_{C_k} − ℓ_k)) where Ĵ_{C_k} is the mean COMPLETED
  episode cost (lagrange.py:119-137). λ lives as a jnp scalar in the train carry
  (jit/scan/pmap-safe; no torch Parameter/Adam host object).

Reward under CRL is terminal-only (env_step with cfg.constrain_cost=True);
following distance + safety are enforced by the cost constraints, not shaping.
"""
from __future__ import annotations
from typing import Any, NamedTuple, Optional

import jax
import jax.numpy as jnp
import optax

from .ppo import PPOConfig, compute_gae, gaussian_log_prob, sample_action


class CRLConfig(NamedTuple):
    # order: (following, human_safety, obstacle_safety) — lidar_crl config.py
    cost_limits: tuple = (15.0, 1.95, 0.8)
    lag_inits: tuple = (0.0, 0.01, 0.01)
    lag_lrs: tuple = (6e-5, 6e-5, 6e-5)
    cost_critic_lr_scale: float = 0.5     # cost critic lr = lr * scale (ppo_lag.py:44 lr/2)
    n_costs: int = 3


class CRLRollout(NamedTuple):
    obs: Any
    actions: jax.Array       # (T, B, A)
    log_probs: jax.Array     # (T, B)
    values: jax.Array        # (T, B)        reward value
    cost_values: jax.Array   # (T, B, C)     cost values
    rewards: jax.Array       # (T, B)
    costs: jax.Array         # (T, B, C)
    dones: jax.Array         # (T, B)
    ep_cost_done: jax.Array  # (T, B, C)     accumulated episode cost AT done steps (else 0)
    done_f: jax.Array        # (T, B)        1.0 where an episode completed this step


def _cost_values(cost_params, apply_fn, obs):
    """Stacked cost critics → (C, B). cost_params has a leading axis C."""
    def one(cp):
        v, _, _ = apply_fn(cp, obs)
        return v.squeeze(-1)
    return jax.vmap(one)(cost_params)        # (C, B)


def make_train_crl(env_reset_v, env_step_fn, apply_fn, ppo_cfg: PPOConfig,
                   crl_cfg: CRLConfig, axis_name: Optional[str] = None):
    """Build the jitted CRL train function.

    Returns ``train(params, opt_state, cost_params, cost_opt_state, lam,
    state, obs, key, n_updates)`` → final carry + history.
    ``cost_params`` is a tree-stacked pytree (leading axis C) of cost critics.
    ``lam`` is a (C,) jnp array.
    """
    optimizer = optax.chain(optax.clip_by_global_norm(ppo_cfg.max_grad_norm),
                            optax.adam(ppo_cfg.lr, eps=1e-5))
    cost_optimizer = optax.chain(optax.clip_by_global_norm(ppo_cfg.max_grad_norm),
                                 optax.adam(ppo_cfg.lr * crl_cfg.cost_critic_lr_scale, eps=1e-5))
    # λ optimizer: Adam (lagrange.py:92 lambda_optimizer='Adam'). lag_lrs are
    # uniform in lidar_crl (all 6e-5); use the shared lr for the (C,) λ vector.
    # Adam normalises the step (~lr·sign), so |Jc−ℓ| magnitude can't blow λ up.
    lam_optimizer = optax.adam(crl_cfg.lag_lrs[0])
    C = crl_cfg.n_costs
    cost_limits = jnp.asarray(crl_cfg.cost_limits, jnp.float32)       # (C,)

    def collect_rollout(params, cost_params, state, obs, ep_acc, key):
        """ep_acc: (C, B) running per-env episode cost. Returns rollout + new carry."""
        def body(carry, _):
            state, obs, ep_acc, key = carry
            key, k_act, k_step, k_reset = jax.random.split(key, 4)
            value, mean, log_std = apply_fn(params, obs)
            value = value.squeeze(-1)                                  # (B,)
            cvals = _cost_values(cost_params, apply_fn, obs)           # (C, B)
            a_keys = jax.random.split(k_act, ppo_cfg.num_envs)
            actions, log_probs = jax.vmap(sample_action, in_axes=(0, 0, None))(
                a_keys, mean, log_std)
            step_keys = jax.random.split(k_step, ppo_cfg.num_envs)
            state, next_obs, reward, done, info = env_step_fn(state, step_keys, actions)
            costs = jnp.stack([info['cost_following'], info['cost_human'],
                               info['cost_obstacle']], axis=0)         # (C, B)
            ep_acc_new = ep_acc + costs                                # (C, B)
            done_f = done.astype(jnp.float32)                          # (B,)
            ep_cost_done = ep_acc_new * done_f[None, :]                # (C, B) full ep cost at done
            ep_acc = ep_acc_new * (1.0 - done_f)[None, :]              # reset on done
            # auto-reset envs
            reset_keys = jax.random.split(k_reset, ppo_cfg.num_envs)
            reset_state, reset_obs = env_reset_v(reset_keys)
            state = jax.tree_util.tree_map(
                lambda new, rst: jnp.where(done.reshape(-1, *([1] * (new.ndim - 1))), rst, new),
                state, reset_state)
            next_obs = jax.tree_util.tree_map(
                lambda new, rst: jnp.where(done.reshape(-1, *([1] * (new.ndim - 1))), rst, new),
                next_obs, reset_obs)
            per = (obs, actions, log_probs, value, cvals.T, reward, costs.T, done,
                   ep_cost_done.T, done_f)
            return (state, next_obs, ep_acc, key), per
        (state, obs, ep_acc, key), per = jax.lax.scan(
            body, (state, obs, ep_acc, key), None, length=ppo_cfg.num_steps)
        (obs_T, act_T, lp_T, val_T, cval_T, rew_T, cost_T, done_T, epcd_T, donef_T) = per
        roll = CRLRollout(obs=obs_T, actions=act_T, log_probs=lp_T, values=val_T,
                          cost_values=cval_T, rewards=rew_T, costs=cost_T, dones=done_T,
                          ep_cost_done=epcd_T, done_f=donef_T)
        return state, obs, ep_acc, key, roll

    def _norm(adv):
        if axis_name is not None:
            m = jax.lax.pmean(adv.mean(), axis_name)
            sq = jax.lax.pmean((adv ** 2).mean(), axis_name)
            std = jnp.sqrt(jnp.maximum(sq - m ** 2, 0.0))
            return (adv - m) / (std + 1e-5)
        return (adv - adv.mean()) / (adv.std() + 1e-5)

    def ppo_update(params, opt_state, cost_params, cost_opt_state, lam, roll,
                   last_value, last_cost_values, key):
        # reward GAE
        adv_R, ret_R = compute_gae(roll.rewards, roll.values, roll.dones, last_value, ppo_cfg)
        # per-cost GAE (vmap over C): inputs (T,B) per cost
        def cost_gae(costs_c, cvals_c, lastc):
            return compute_gae(costs_c, cvals_c, roll.dones, lastc, ppo_cfg)
        adv_C, ret_C = jax.vmap(cost_gae, in_axes=(2, 2, 0))(
            roll.costs, roll.cost_values, last_cost_values)            # (C,T,B),(C,T,B)
        adv_C = jnp.moveaxis(adv_C, 0, 2)                              # (T,B,C)
        ret_C = jnp.moveaxis(ret_C, 0, 2)                             # (T,B,C)

        # normalize advantages (reward + each cost independently)
        adv_R = _norm(adv_R)
        adv_C = jnp.stack([_norm(adv_C[..., k]) for k in range(C)], axis=-1)  # (T,B,C)

        # combined advantage Â' = (Â^R − Σλ_k Â^{C_k}) / (1 + Σλ_k)
        lam_sum = jnp.sum(lam)
        adv_comb = (adv_R - jnp.sum(lam[None, None, :] * adv_C, axis=-1)) / (1.0 + lam_sum)

        # flatten (T,B)→(N,)
        N = ppo_cfg.num_steps * ppo_cfg.num_envs
        flat = lambda x: x.reshape(N, *x.shape[2:])
        obs_flat = jax.tree_util.tree_map(flat, roll.obs)
        act_f, lp_f = flat(roll.actions), flat(roll.log_probs)
        advc_f, retR_f, voldR_f = flat(adv_comb), flat(ret_R), flat(roll.values)
        retC_f, voldC_f = flat(ret_C), flat(roll.cost_values)         # (N,C)
        mb = N // ppo_cfg.num_mini_batch

        def mb_update(carry, idx):
            params, opt_state, cost_params, cost_opt_state = carry
            sl = lambda x: jax.tree_util.tree_map(lambda a: a[idx], x)
            o, a, olp, adv, rR, vR, rC, vC = (sl(obs_flat), act_f[idx], lp_f[idx],
                                              advc_f[idx], retR_f[idx], voldR_f[idx],
                                              retC_f[idx], voldC_f[idx])

            def main_loss(p):
                v, mean, ls = apply_fn(p, o)
                v = v.squeeze(-1)
                lp = gaussian_log_prob(mean, ls, a)
                ratio = jnp.exp(lp - olp)
                s1 = ratio * adv
                s2 = jnp.clip(ratio, 1 - ppo_cfg.clip_param, 1 + ppo_cfg.clip_param) * adv
                pol = -jnp.mean(jnp.minimum(s1, s2))
                vclip = vR + jnp.clip(v - vR, -ppo_cfg.clip_param, ppo_cfg.clip_param)
                vl = 0.5 * jnp.mean(jnp.maximum((v - rR) ** 2, (vclip - rR) ** 2))
                A = a.shape[-1]
                ent = 0.5 * A * (1.0 + jnp.log(2.0 * jnp.pi)) + jnp.sum(ls)
                return pol + ppo_cfg.value_loss_coef * vl - ppo_cfg.entropy_coef * ent

            def cost_loss(cp):
                cv = _cost_values(cp, apply_fn, o)                    # (C, mb)
                return 0.5 * jnp.mean((rC.T - cv) ** 2)               # rC (mb,C)

            g_main = jax.grad(main_loss)(params)
            g_cost = jax.grad(cost_loss)(cost_params)
            if axis_name is not None:
                g_main = jax.lax.pmean(g_main, axis_name)
                g_cost = jax.lax.pmean(g_cost, axis_name)
            upd, opt_state = optimizer.update(g_main, opt_state, params)
            params = optax.apply_updates(params, upd)
            cupd, cost_opt_state = cost_optimizer.update(g_cost, cost_opt_state, cost_params)
            cost_params = optax.apply_updates(cost_params, cupd)
            return (params, opt_state, cost_params, cost_opt_state), None

        def epoch_body(carry, ek):
            params, opt_state, cost_params, cost_opt_state = carry
            perm = jax.random.permutation(ek, N)
            idxs = perm[:mb * ppo_cfg.num_mini_batch].reshape(ppo_cfg.num_mini_batch, mb)
            (params, opt_state, cost_params, cost_opt_state), _ = jax.lax.scan(
                mb_update, (params, opt_state, cost_params, cost_opt_state), idxs)
            return (params, opt_state, cost_params, cost_opt_state), None

        ekeys = jax.random.split(key, ppo_cfg.ppo_epoch)
        (params, opt_state, cost_params, cost_opt_state), _ = jax.lax.scan(
            epoch_body, (params, opt_state, cost_params, cost_opt_state), ekeys)
        return params, opt_state, cost_params, cost_opt_state

    def train_one_update(carry, _):
        (params, opt_state, cost_params, cost_opt_state, lam, lam_opt_state,
         ep_acc, state, obs, key) = carry
        state, obs, ep_acc, key, roll = collect_rollout(params, cost_params, state, obs, ep_acc, key)
        # bootstrap last values
        lastv, _, _ = apply_fn(params, obs); lastv = lastv.squeeze(-1)
        last_cvals = _cost_values(cost_params, apply_fn, obs)          # (C,B)
        # mean COMPLETED episode cost per cost channel (Ĵ_C)
        ep_done_sum = jnp.sum(roll.ep_cost_done, axis=(0, 1))          # (C,)
        n_done = jnp.sum(roll.done_f)                                  # scalar
        if axis_name is not None:
            ep_done_sum = jax.lax.psum(ep_done_sum, axis_name)
            n_done = jax.lax.psum(n_done, axis_name)
        Jc = ep_done_sum / jnp.maximum(n_done, 1.0)                    # (C,)
        # λ EQUALITY dual update via Adam (lagrange.py:104-137). Loss = −λ(Ĵ_C−ℓ)
        # ⇒ ∂/∂λ = −(Ĵ_C−ℓ); Adam MINIMISES, so λ rises when Ĵ_C>ℓ and FALLS
        # (can go NEGATIVE — equality) when Ĵ_C<ℓ. NO ReLU clamp (original applies
        # none; the ReLU is defined-but-unused). Soft floor −0.95 only guards the
        # (1+Σλ) denominator from ever hitting 0 (never triggers in practice).
        grad_lam = -(Jc - cost_limits)                                # (C,)
        lam_upd, lam_opt_state = lam_optimizer.update(grad_lam, lam_opt_state)
        lam = optax.apply_updates(lam, lam_upd)
        lam = jnp.maximum(lam, -0.95)
        key, k_upd = jax.random.split(key)
        params, opt_state, cost_params, cost_opt_state = ppo_update(
            params, opt_state, cost_params, cost_opt_state, lam, roll,
            lastv, last_cvals, k_upd)
        mean_reward = roll.rewards.mean()
        if axis_name is not None:
            mean_reward = jax.lax.pmean(mean_reward, axis_name)
        hist = (mean_reward, Jc, lam)
        return (params, opt_state, cost_params, cost_opt_state, lam, lam_opt_state,
                ep_acc, state, obs, key), hist

    def train(params, opt_state, cost_params, cost_opt_state, lam, lam_opt_state,
              state, obs, key, n_updates):
        ep_acc = jnp.zeros((C, ppo_cfg.num_envs), jnp.float32)
        carry = (params, opt_state, cost_params, cost_opt_state, lam, lam_opt_state,
                 ep_acc, state, obs, key)
        carry, hist = jax.lax.scan(train_one_update, carry, None, length=n_updates)
        return carry, hist

    return train, optimizer, cost_optimizer, lam_optimizer
