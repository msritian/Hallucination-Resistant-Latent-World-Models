"""E3 of docs/preregistration_detector_anatomy.md: the learned Bellman audit in a stochastic world.

Noise: executed action = clip(a + sigma * N(0, I), -1, 1) (ManiSkill3Env(action_noise=sigma)). For one robot and one
sigma: collect 50 episodes under noise (seeds 7000+), saving the simulator state before every step. Then, from every
window start, replay the window's 12 commanded actions K times from the saved state with fresh noise (branches). Saves,
per window and imagined step, the audit's signals, the single-sample answer key (the recorded episode, as in all earlier
results), the K branch rewards (distribution labels), and the one-step decomposition at the real start

	Delta_0 = c + m + j       c = mean_k[r_k + g V(z1_k)] - Q(z0, a0)                  (critic part)
	                          m = r_hat + g V(z_hat_1) - [mean_k r_k + g V(z1_bar)]      (model part, z1_bar = mean of z1_k)
	                          j = g [V(z1_bar) - mean_k V(z1_k)]                         (Jensen part)
	sigma_xi = std_k[r_k + g V(z1_k)]                                                    (aleatoric spread)

	python -m src.stochastic --task PushCube-v1 --model g/run/final_model.pt --sigma 0.1 --out st/s0.1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.auditor.signals import decode
from src.preflight.run_preflight import calibration_bias, load_agent, return_error, reward_windows, rollout_signals, value_fn, windows

H = 12


@torch.no_grad()
def collect(agent, task, episodes, seed_start, sigma):
	from src.envs.maniskill3 import ManiSkill3Env
	env = ManiSkill3Env(task, seed=seed_start, action_noise=sigma)
	out = dict(obs=[], action=[], reward=[], success=[], states=[])
	for i in range(episodes):
		obs, done, t = env.reset(seed=seed_start + i), False, 0
		o, a, r, s, st = [obs], [], [], [], []
		while not done:
			st.append(env.get_state())
			act = agent.act(obs, t0=t == 0, eval_mode=True)
			obs, rew, done, info = env.step(act)
			o.append(obs); a.append(act); r.append(float(rew)); s.append(info["success"]); t += 1
		out["obs"].append(torch.stack(o)); out["action"].append(torch.stack(a)); out["reward"].append(torch.tensor(r))
		out["success"].append(torch.tensor(s)); out["states"].append(st)
	return env, dict(obs=torch.stack(out["obs"]), action=torch.stack(out["action"]), reward=torch.stack(out["reward"]),
	                 success=torch.stack(out["success"])), out["states"]


@torch.no_grad()
def branches(env, data, states, eps, K, seed):
	"""For every window (same order as windows()): K branch rewards [K, H] and first next observations [K, D]."""
	rng = np.random.default_rng(seed)
	T = data["action"].shape[1]
	R, O1 = [], []
	for ep in eps:
		for s in range(T - H + 1):
			rk, ok = [], []
			for _ in range(K):
				env.set_state(states[ep][s])
				env._t = 0
				r = []
				for k in range(H):
					obs, rew, _, _ = env.step(data["action"][ep, s + k], rng=rng)
					r.append(float(rew))
					if k == 0:
						ok.append(obs)
				rk.append(torch.tensor(r))
			R.append(torch.stack(rk)); O1.append(torch.stack(ok))
	return torch.stack(R, -1), torch.stack(O1, 1)      # [K, H, M], [K, M, D]


@torch.no_grad()
def half(agent, data, eps, bias, R, O1):
	dev = next(agent.model.parameters()).device
	g = float(agent.discount)
	o, a, ep = windows(data, H, eps)
	z0 = agent.model.encode(o[0].to(dev), None)
	zr = agent.model.encode(o.to(dev), None)
	sig, err, roll = rollout_signals(agent, zr, a.to(dev), 1.0, bias=bias.to(dev))
	r_true = reward_windows(data, H, eps)
	# one-step decomposition at the real start
	K = O1.shape[0]
	q0 = decode(agent.model.Q(z0, a[0].to(dev), None, return_type="all"), agent.cfg).mean(0).squeeze(-1)
	r_hat0 = roll.r_hat[0].squeeze(-1)
	v_hat1 = roll.v_mean[1].squeeze(-1)
	z1 = torch.stack([agent.model.encode(O1[k].to(dev), None) for k in range(K)])          # [K, M, d]
	v1 = torch.stack([value_fn(agent, z1[k]) for k in range(K)])                             # [K, M]
	r0 = R[:, 0].to(dev)                                                                      # [K, M]
	v_bar = value_fn(agent, z1.mean(0))
	tgt = r0 + g * v1
	c = tgt.mean(0) - q0
	m = r_hat0 + g * v_hat1 - (r0.mean(0) + g * v_bar)
	j = g * (v_bar - v1.mean(0))
	return dict(signals={k: v.cpu() for k, v in sig.items()}, v_hat=roll.v_mean[1:].squeeze(-1).cpu(),
	            r_hat=roll.r_hat.squeeze(-1).cpu(), signed=roll.signed_residual().squeeze(-1).cpu(), lat_err=err.cpu(),
	            r_true=r_true, R=R, episode=ep,
	            E_single=return_error(roll, r_true, g),
	            decomp=dict(delta0=(r_hat0 + g * v_hat1 - q0).cpu(), c=c.cpu(), m=m.cpu(), j=j.cpu(), xi=tgt.std(0).cpu() if K > 1 else torch.zeros_like(c).cpu()))


def main(argv=None):
	p = argparse.ArgumentParser()
	p.add_argument("--task", required=True)
	p.add_argument("--model", required=True)
	p.add_argument("--run", default="grounded")
	p.add_argument("--sigma", type=float, required=True)
	p.add_argument("--episodes", type=int, default=50)
	p.add_argument("--seed_start", type=int, default=7000)
	p.add_argument("--K", type=int, default=16)
	p.add_argument("--out", required=True)
	a = p.parse_args(argv)
	out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
	agent = load_agent(a.model, a.run, a.task)
	dev = next(agent.model.parameters()).device
	env, data, states = collect(agent, a.task, a.episodes, a.seed_start, a.sigma)
	K = a.K   # also at sigma = 0: the smoke showed ~4% of windows diverge after contacts (simulator chaos), a measured floor
	Ne = data["obs"].shape[0]
	cal, ev = list(range(Ne // 2)), list(range(Ne // 2, Ne))
	o, ac, _ = windows(data, H, cal)
	with torch.no_grad():
		bias = calibration_bias(agent, agent.model.encode(o.to(dev), None), ac.to(dev), 1.0, H)
	dump = dict(task=a.task, sigma=a.sigma, K=K, H=H, discount=float(agent.discount), success=data["success"], bias=bias)
	for name, eps, sd in (("cal", cal, 1), ("ev", ev, 2)):
		R, O1 = branches(env, data, states, eps, K, seed=a.seed_start * 10 + sd)
		dump[name] = half(agent, data, eps, bias, R, O1)
	env.close()
	if a.sigma == 0:   # determinism floor: how far branches drift from the recorded episode without injected noise
		dump["determinism_max_abs"] = float((dump["ev"]["R"] - dump["ev"]["r_true"].unsqueeze(0)).abs().max())
	torch.save(dump, out / "stoch.pt")
	succ = float(data["success"][:, -1].float().mean())
	print(json.dumps(dict(task=a.task, sigma=a.sigma, K=K, success=succ, determinism=dump.get("determinism_max_abs"))), flush=True)


if __name__ == "__main__":
	main()
