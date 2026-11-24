"""Detector anatomy dump (docs/preregistration_detector_anatomy.md, experiments E1, E2 and E4).

For one robot (model + its 50 saved simulator-labelled episodes; 25 calibration / 25 test, as in the main results),
saves per imagined step (H = 12 windows along the real actions, from every real start):

  signals      the 14 critic signals of the learned audit (+ D, M for grounded models), v_hat, r_hat
  signed       Delta_k = r_hat_k + g V(z_hat_{k+1}) - Q(z_hat_k, a_k)            (A = |Delta|, Ao = max(Delta, 0))
  signed_real  the same residual on the ENCODED REAL path                        (critic part, no imagination)
  floor        Proposition 1 split of the anchored residual: C (critic floor), I (imagination error)
  lat_err      ||z_hat_{k+1} - z_{k+1}||                                         (latent-error labels)
  r_true       simulator rewards along the window                                (per-step and signed return labels)
  horde        pseudo-reward critics (Horde, reading A of the 2026-11-16 pointer): named cumulants built from the
               state observation (object height, tcp-to-object distance, gripper opening, ...) plus the task reward,
               each with an ensemble of K general value functions G^k trained on the robot's real experience
               (frozen world model): next-cumulant predictor c_hat, G^k(z_hat_k, a_k), G^k(z_hat_{k+1}, pi), real c.

	python -m src.anatomy --task StackCube-v1 --model g/run/final_model.pt --run grounded \
	    --episodes_file old/preflight/episodes_grounded.pt --train_ckpt g/run/checkpoint.pt --out an/grounded
"""
import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

from src.auditor.signals import decode, pi_mean
from src.preflight.run_preflight import (calibration_bias, critic_floor, load_agent, reward_windows, rollout_signals,
                                         value_fn, windows)

H = 12


# ---------------------------------------------------------------- pseudo-reward cumulants
def obs_layout(task):
	"""[(key, start, size)] of the flattened state observation, from ManiSkill's state_dict; [] if unavailable."""
	try:
		import gymnasium as gym
		import mani_skill.envs  # noqa: F401
		from src.envs.lavapipe import register_lavapipe
		env = gym.make(task, num_envs=1, obs_mode="state_dict", sim_backend="cpu", control_mode="pd_ee_delta_pose",
		               render_backend=register_lavapipe())
		obs, _ = env.reset(seed=0)
		env.close()
		out, pos = [], 0

		def walk(prefix, x):
			nonlocal pos
			if isinstance(x, dict):
				for k, v in x.items():
					walk(f"{prefix}/{k}" if prefix else k, v)
			else:
				n = int(torch.as_tensor(x).reshape(-1).numel())
				out.append((prefix, pos, n))
				pos += n
		walk("", obs)
		return out
	except Exception as exc:  # pragma: no cover
		print(f"observation layout unavailable: {exc!r}", flush=True)
		return []


def cumulant_spec(task, obs_dim):
	"""Named pseudo-rewards as (name, kind, idx): kind in {"norm", "value", "mean"} over observation indices idx.

	Fixed rule (written before any result): every 3-vector whose key holds "pos" or "_to_" -> its norm (a distance);
	every 7-vector pose -> its height (z); agent qpos -> mean of the last two dims (gripper opening); agent qvel ->
	norm (arm speed); every scalar entry (e.g. is_grasped) -> itself. Fallback when the layout is unknown or does not
	match the observation size: the 8 observation dims with the largest variance (chosen later, from the data)."""
	lay = obs_layout(task)
	if not lay or sum(n for _, _, n in lay) != obs_dim:
		return None
	spec = []
	for key, s, n in lay:
		idx = list(range(s, s + n))
		leaf = key.split("/")[-1]
		if key.endswith("qpos") and key.startswith("agent"):
			spec.append(("gripper", "mean", idx[-2:]))
		elif key.endswith("qvel") and key.startswith("agent"):
			spec.append(("arm_speed", "norm", idx))
		elif n == 7 and "pose" in leaf:
			spec.append((f"{leaf}.z", "value", [idx[2]]))
		elif n == 3 and ("pos" in leaf or "_to_" in leaf):
			spec.append((f"|{leaf}|", "norm", idx))
		elif n == 1:
			spec.append((leaf, "value", idx))
	return spec


def cumulants(obs, spec):
	"""obs [..., D] -> raw cumulants [..., C] (before standardisation)."""
	cols = []
	for _, kind, idx in spec:
		x = obs[..., idx]
		cols.append(x.norm(dim=-1) if kind == "norm" else x.mean(-1) if kind == "mean" else x[..., 0])
	return torch.stack(cols, -1)


def mlp(i, o, h=256):
	return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.Mish(), nn.Linear(h, h), nn.LayerNorm(h), nn.Mish(), nn.Linear(h, o))


class PseudoRewardCritics(nn.Module):
	"""One next-cumulant predictor c_hat(z, a) -> R^C and an ensemble of K GVFs G^k(z, a) -> R^C (independent nets)."""

	def __init__(self, latent, act, C, K):
		super().__init__()
		self.C = mlp(latent + act, C)
		self.G = nn.ModuleList([mlp(latent + act, C) for _ in range(K)])

	def c(self, z, a):
		return self.C(torch.cat([z, a], -1))

	def g(self, z, a):  # [K, ..., C]
		x = torch.cat([z, a], -1)
		return torch.stack([g(x) for g in self.G])


def train_critics(agent, Z0, Z1, A0, Cn, gamma, K=5, updates=20000, batch=1024, lr=3e-4, seed=0):
	"""Fit c_hat and the K GVFs on encoded REAL transitions; world model and policy stay frozen. Each GVF bootstraps
	from its own Polyak target (as TD-MPC2's critics) and sees its own minibatch (bootstrap-style diversity)."""
	torch.manual_seed(seed)
	dev = next(agent.model.parameters()).device
	net = PseudoRewardCritics(Z0.shape[-1], A0.shape[-1], Cn.shape[-1], K).to(dev)
	target = copy.deepcopy(net.G).requires_grad_(False)
	opt = torch.optim.Adam(net.parameters(), lr=lr)
	N = Z0.shape[0]
	for _ in range(updates):
		loss = 0.0
		i = torch.randint(N, (batch,))
		loss = loss + ((net.c(Z0[i].to(dev), A0[i].to(dev)) - Cn[i].to(dev)) ** 2).mean()
		for k in range(K):
			i = torch.randint(N, (batch,))
			z0, z1, a0, c = Z0[i].to(dev), Z1[i].to(dev), A0[i].to(dev), Cn[i].to(dev)
			with torch.no_grad():
				tgt = c + gamma * target[k](torch.cat([z1, pi_mean(agent.model, z1)], -1))
			loss = loss + ((net.G[k](torch.cat([z0, a0], -1)) - tgt) ** 2).mean()
		opt.zero_grad(); loss.backward(); opt.step()
		with torch.no_grad():
			for p, q in zip(target.parameters(), net.G.parameters()):
				p.lerp_(q, 0.01)
	net.eval()
	return net


@torch.no_grad()
def critic_rollout(net, agent, zs, a):
	"""Along an imagined rollout zs [H+1, M, d] with actions a [H, M, A]: c_hat [H, M, C], G(z_k, a_k) [K, H, M, C],
	G(z_{k+1}, pi(z_{k+1})) [K, H, M, C]."""
	c_hat = torch.stack([net.c(zs[k], a[k]) for k in range(a.shape[0])])
	g_sa = torch.stack([net.g(zs[k], a[k]) for k in range(a.shape[0])], 1)
	g_nx = torch.stack([net.g(zs[k + 1], pi_mean(agent.model, zs[k + 1])) for k in range(a.shape[0])], 1)
	return c_hat.cpu(), g_sa.cpu(), g_nx.cpu()


# ---------------------------------------------------------------- per-half dump
@torch.no_grad()
def half(agent, data, eps, bias, net, cstat, spec, chunk=1024):
	dev = next(agent.model.parameters()).device
	g = float(agent.discount)
	o, a, ep = windows(data, H, eps)
	T = data["action"].shape[1]
	out = {k: [] for k in ("signals", "signed", "signed_real", "C", "I", "lat_err", "v_hat", "r_hat", "q_sa",
	                       "h_chat", "h_gsa", "h_gnx", "h_creal")}
	for s in range(0, a.shape[1], chunk):
		zr = agent.model.encode(o[:, s:s + chunk].to(dev), None)
		ac = a[:, s:s + chunk].to(dev)
		sig, err, roll = rollout_signals(agent, zr, ac, 1.0, bias=bias.to(dev))
		out["signals"].append({k: v.cpu() for k, v in sig.items()})
		out["signed"].append(roll.signed_residual().squeeze(-1).cpu())
		q_real = decode(agent.model.Q(zr[:-1], ac, None, return_type="all"), agent.cfg).mean(0).squeeze(-1)
		r_real = decode(agent.model.reward(zr[:-1], ac, None), agent.cfg).squeeze(-1)
		out["signed_real"].append((r_real + g * value_fn(agent, zr[1:]) - q_real).cpu())
		fl = critic_floor(agent, zr, ac, roll)
		out["C"].append(fl["C"]); out["I"].append(fl["I"])
		out["lat_err"].append(err.cpu())
		out["v_hat"].append(roll.v_mean[1:].squeeze(-1).cpu())
		out["r_hat"].append(roll.r_hat.squeeze(-1).cpu())
		out["q_sa"].append(roll.q_sa.squeeze(-1).cpu())
		if net is not None:
			c_hat, g_sa, g_nx = critic_rollout(net, agent, roll.z, ac)
			out["h_chat"].append(c_hat); out["h_gsa"].append(g_sa); out["h_gnx"].append(g_nx)
			c_real = cumulants(o[1:, s:s + chunk].float(), spec)
			if cstat.get("reward"):
				c_real = torch.cat([c_real, data_reward_windows(data, eps)[:, s:s + chunk].unsqueeze(-1)], -1)
			out["h_creal"].append((c_real - cstat["mu"]) / cstat["sd"])
	cat = lambda xs, d=1: torch.cat(xs, d)
	res = dict(signals={k: cat([x[k] for x in out["signals"]]) for k in out["signals"][0]},
	           **{k: cat(out[k]) for k in ("signed", "signed_real", "C", "I", "lat_err", "v_hat", "r_hat", "q_sa")},
	           r_true=reward_windows(data, H, eps), episode=ep, start=torch.tensor([s_ for _ in eps for s_ in range(T - H + 1)]))
	if net is not None:
		res["horde"] = dict(c_hat=cat(out["h_chat"]).half(), g_sa=cat(out["h_gsa"], 2).half(), g_nx=cat(out["h_gnx"], 2).half(),
		                    c_real=cat(out["h_creal"]).half())   # float16: the dumps live in a nearly full home quota
	return res


def data_reward_windows(data, eps):
	return reward_windows(data, H, eps).float()


def main(argv=None):
	p = argparse.ArgumentParser()
	p.add_argument("--task", required=True)
	p.add_argument("--model", required=True)
	p.add_argument("--run", default="grounded")
	p.add_argument("--episodes_file", required=True)
	p.add_argument("--train_ckpt", default=None, help="checkpoint.pt with stored training episodes (for the pseudo-reward critics)")
	p.add_argument("--train_episodes", type=int, default=3000)
	p.add_argument("--K", type=int, default=5)
	p.add_argument("--updates", type=int, default=20000)
	p.add_argument("--out", required=True)
	a = p.parse_args(argv)
	out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
	agent = load_agent(a.model, a.run, a.task)
	dev = next(agent.model.parameters()).device
	g = float(agent.discount)
	data = torch.load(a.episodes_file)
	Ne = data["obs"].shape[0]
	cal, ev = list(range(Ne // 2)), list(range(Ne // 2, Ne))

	o, ac, _ = windows(data, H, cal)
	with torch.no_grad():
		bias = calibration_bias(agent, agent.model.encode(o.to(dev), None), ac.to(dev), 1.0, H)

	net, cstat, spec, names = None, {}, None, []
	if a.train_ckpt:
		src = torch.load(a.train_ckpt, map_location="cpu", weights_only=False)["episodes"]
		n = src["reward"].shape[0]
		obs = src["obs"][n - a.train_episodes:].float()                  # [E, T+1, D]
		act = src["action"][n - a.train_episodes:, 1:].float()           # [E, T, A]
		rew = torch.nan_to_num(src["reward"][n - a.train_episodes:, 1:].float())   # [E, T]
		act = torch.nan_to_num(act)
		spec = cumulant_spec(a.task, obs.shape[-1])
		if spec is None:   # fallback: the 8 highest-variance observation dims
			top = obs.flatten(0, 1).var(0).argsort(descending=True)[:8].tolist()
			spec = [(f"obs[{i}]", "value", [i]) for i in top]
		names = [s[0] for s in spec] + ["reward"]
		C = torch.cat([cumulants(obs[:, 1:], spec), rew.unsqueeze(-1)], -1)   # cumulant of transition t = f(o_{t+1}), r_t
		mu, sd = C.flatten(0, 1).mean(0), C.flatten(0, 1).std(0) + 1e-6
		cstat = dict(mu=mu, sd=sd, reward=True)
		with torch.no_grad():
			z = torch.cat([agent.model.encode(obs[i].to(dev), None).cpu() for i in range(obs.shape[0])]).view(obs.shape[0], obs.shape[1], -1)
		net = train_critics(agent, z[:, :-1].flatten(0, 1), z[:, 1:].flatten(0, 1), act.flatten(0, 1),
		                    ((C - mu) / sd).flatten(0, 1), g, K=a.K, updates=a.updates)
		print(f"pseudo-reward critics: {len(names)} cumulants x {a.K} GVFs on {obs.shape[0]} episodes: {names}", flush=True)

	dump = dict(cal=half(agent, data, cal, bias, net, cstat, spec), ev=half(agent, data, ev, bias, net, cstat, spec),
	            success=data["success"].cpu(), H=H, discount=g, bias=bias, cumulants=names, task=a.task, run=a.run)
	torch.save(dump, out / "anatomy.pt")
	print(json.dumps(dict(task=a.task, run=a.run, M_cal=int(dump["cal"]["signed"].shape[1]), M_ev=int(dump["ev"]["signed"].shape[1]),
	                      signals=sorted(dump["cal"]["signals"]), cumulants=names)), flush=True)


if __name__ == "__main__":
	main()
