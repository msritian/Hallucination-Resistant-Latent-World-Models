"""E1, E2 and E4 of docs/preregistration_detector_anatomy.md, from the an_<robot>.tar.gz dumps of src/anatomy.py.

	.venv/bin/python -m src.tools.anatomy_report results/an_*.tar.gz --out docs/results_anatomy --stage dev|exam|all

--stage dev   development robots only: E1 tables and forward selection; writes S* to <out>/selection.json.
--stage exam  exam robots: claims S1-S3, H1-H3 using the frozen selection.json (+ the stock replication set).
"""
import argparse
import json
import math
import multiprocessing
import os
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from src.preflight.metrics import stratified_auroc

CRITIC = ["A", "Aa", "Ac", "Ab", "Acb", "P", "B", "E", "At", "Ao", "A2", "A3", "A5", "A8"]
SIGN = ["Am", "Pc", "Nc", "Tc", "rho"]          # A-, P_t, N_t, T_t, rho_t  (names avoid clashing with signal P)
HORDE = ["h_max", "h_mean", "ha_max", "ha_mean", "hs_max", "hs_mean", "hr", "hr_s"]
HORDE_RF = HORDE[:6]
GROUPS = {"one-step {A, Ab, Ao, At}": ["A", "Ab", "Ao", "At"], "multi-step {A2, A3, A5, A8}": ["A2", "A3", "A5", "A8"],
          "cumulative/anchored {Ac, Acb, Aa}": ["Ac", "Acb", "Aa"], "spread {B, E, P}": ["B", "E", "P"]}
DEV_SEEDS, EXAM_SEEDS = ("s10", "s20", "s30"), ("s40", "s50")
LABELS = ("ret", "step", "lat", "ret+", "ret-")


# ---------------------------------------------------------------- loading and derived quantities
def load(paths):
	out = {}
	for p in map(Path, paths):
		tmp = Path(tempfile.mkdtemp())
		with tarfile.open(p) as tf:
			tf.extractall(tmp, filter="data")
		base = p.name.replace(".tar.gz", "").replace("an_", "")
		for f in tmp.rglob("anatomy.pt"):
			out[f"{base}/{f.parent.name}"] = torch.load(f, weights_only=False)
	return out


def seed_of(robot):
	return next((s for s in DEV_SEEDS + EXAM_SEEDS if f"_{s}" in robot), "?")


def derive(part, g, L):
	"""Adds sign-split signals, Horde features and the three label errors to one half (cal or ev)."""
	d = part["signed"].float()                                      # [H, M]
	H = d.shape[0]
	disc = g ** torch.arange(H, dtype=torch.float32).view(-1, 1)
	P, N = torch.cumsum(disc * d.clamp(min=0), 0), torch.cumsum(disc * (-d).clamp(min=0), 0)
	T = P + N
	sig = dict(part["signals"])
	sig.update(Am=(-d).clamp(min=0), Pc=P, Nc=N, Tc=T, rho=(P - N).abs() / (T + 1e-8))
	part["sig"] = {k: v[:L].float() for k, v in sig.items()}
	dr = part["r_hat"].float()[1:] - part["r_true"].float()[1:]     # [H-1, M] aligned as the main labels
	dd = disc[:H - 1]
	S = torch.cumsum(dd * dr, 0)
	part["err"] = dict(ret=S.abs(), step=dr.abs(), lat=part["lat_err"].float()[:L], signed_ret=S)
	part["extras"] = [part["v_hat"].float()[:L], part["r_hat"].float()[:L]]
	return part


def horde_raw(part, g):
	"""Per cumulant (last = reward): scaled-later |mean-head residual|, anchored residual, head spread: [L, M, C] each."""
	h = part["horde"]
	c_hat, g_sa, g_nx = h["c_hat"].float(), h["g_sa"].float(), h["g_nx"].float()   # [H,M,C], [K,H,M,C], [K,H,M,C]
	delta = c_hat + g * g_nx - g_sa                                                   # [K, H, M, C]
	H = c_hat.shape[0]
	disc = g ** torch.arange(H + 1, dtype=torch.float32).view(-1, 1, 1)
	anch = (g_sa.mean(0)[:1] - (torch.cumsum(disc[:H] * c_hat, 0) + disc[1:] * g_nx.mean(0))).abs()
	return dict(one=delta.mean(0).abs(), anch=anch, spread=delta.std(0))


def add_horde(dump, L):
	g = dump["discount"]
	raw = {h: horde_raw(dump[h], g) for h in ("cal", "ev")}
	scale = {k: v.flatten(0, 1).median(0).values + 1e-6 for k, v in raw["cal"].items()}  # [C] per cumulant, calibration
	for h in ("cal", "ev"):
		r = {k: (v / scale[k])[:L] for k, v in raw[h].items()}
		nr = slice(0, r["one"].shape[-1] - 1)                                                # non-reward cumulants
		s = dump[h]["sig"]
		s.update(h_max=r["one"][..., nr].max(-1).values, h_mean=r["one"][..., nr].mean(-1),
		         ha_max=r["anch"][..., nr].max(-1).values, ha_mean=r["anch"][..., nr].mean(-1),
		         hs_max=r["spread"][..., nr].max(-1).values, hs_mean=r["spread"][..., nr].mean(-1),
		         hr=r["one"][..., -1], hr_s=r["spread"][..., -1])


def prepare(dump):
	L = dump["cal"]["signed"].shape[0] - 1
	for h in ("cal", "ev"):
		derive(dump[h], dump["discount"], L)
	if "horde" in dump["cal"]:
		add_horde(dump, L)
	# labels: thresholds from calibration step 0
	lab = {}
	for name in ("ret", "step", "lat"):
		e0 = dump["cal"]["err"][name][0].flatten()
		lo, hi = torch.quantile(e0, 0.9).item(), torch.quantile(e0, 0.99).item()
		for h in ("cal", "ev"):
			e = dump[h]["err"][name]
			lab[(h, name)] = (e > hi, (e > hi) | (e <= lo))
	for h in ("cal", "ev"):
		pos, keep = lab[(h, "ret")]
		sgn = dump[h]["err"]["signed_ret"]
		neg = keep & ~pos
		lab[(h, "ret+")] = (pos & (sgn > 0), (pos & (sgn > 0)) | neg)
		lab[(h, "ret-")] = (pos & (sgn < 0), (pos & (sgn < 0)) | neg)
	dump["labels"] = lab
	dump["L"] = L
	return dump


# ---------------------------------------------------------------- detectors
def gbt():
	from sklearn.ensemble import HistGradientBoostingClassifier
	return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
	                                      class_weight="balanced", random_state=0)


def X_of(part, keys, extras=True):
	cols = []
	for k in keys:
		x = part["sig"][k]
		cols += [x, torch.cummax(x, 0).values]
	if extras:
		cols += part["extras"]
	L, M = part["sig"]["A"].shape
	cols.append(torch.arange(L, dtype=torch.float32).view(-1, 1).expand(L, M))
	return torch.stack(cols, -1)


def auroc_of(s, pos, keep):
	steps = torch.arange(s.shape[0]).view(-1, 1).expand_as(s)
	if not pos[keep].any() or pos[keep].all():
		return float("nan")
	return stratified_auroc(s[keep], pos[keep], steps[keep])


def detector(dump, keys, label="ret", extras=True, fit_label=None, permute=None):
	"""Fit trees on calibration (label fit_label or label), AUROC on the test half for `label`."""
	cal, ev = dump["cal"], dump["ev"]
	pc, kc = dump["labels"][("cal", fit_label or label)]
	Xc = X_of(cal, keys, extras)
	F = Xc.shape[-1]
	y, k = pc.reshape(-1), kc.reshape(-1)
	if y[k].sum() < 5 or (~y[k]).sum() < 5:
		return float("nan")
	clf = gbt().fit(Xc.reshape(-1, F)[k].numpy(), y[k].numpy())
	Xe = X_of(ev, keys, extras)
	pe, ke = dump["labels"][("ev", label)]
	s = torch.as_tensor(clf.predict_proba(Xe.reshape(-1, F).numpy())[:, 1]).view(pe.shape).float()
	out = auroc_of(s, pe, ke)
	if permute is None:
		return out
	imp = {}
	gen = torch.Generator().manual_seed(0)
	for j, key in enumerate(keys):
		Xp = Xe.clone().reshape(-1, F)
		perm = torch.randperm(Xp.shape[0], generator=gen)
		Xp[:, 2 * j:2 * j + 2] = Xp[perm, 2 * j:2 * j + 2]
		sp = torch.as_tensor(clf.predict_proba(Xp.numpy())[:, 1]).view(pe.shape).float()
		imp[key] = out - auroc_of(sp, pe, ke)
	return out, imp


# ---------------------------------------------------------------- helpers
def mean(xs):
	xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
	return sum(xs) / len(xs) if xs else float("nan")


def boot_ci(diffs, n=2000):
	d = torch.tensor([x for x in diffs if not math.isnan(x)])
	if len(d) == 0:
		return float("nan"), float("nan"), float("nan")
	g = torch.Generator().manual_seed(0)
	b = d[torch.randint(len(d), (n, len(d)), generator=g)].mean(1)
	return d.mean().item(), torch.quantile(b, 0.025).item(), torch.quantile(b, 0.975).item()


def fmt(v):
	return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def _job(args):
	path, keys, label, extras = args
	return detector(DUMPS[path], keys, label, extras)


DUMPS = {}


def _init():
	os.environ["OMP_NUM_THREADS"] = "1"
	torch.set_num_threads(1)


def eval_sets(robots, sets, label="ret", extras=True, workers=8):
	"""{set name: {robot: AUROC}} for named key lists, parallel over (set, robot)."""
	jobs = [(r, tuple(keys), label, extras) for keys in sets.values() for r in robots]
	with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"), initializer=_init) as ex:
		res = list(ex.map(_job, jobs))
	out, i = {}, 0
	for name in sets:
		out[name] = {}
		for r in robots:
			out[name][r] = res[i]; i += 1
	return out


# ---------------------------------------------------------------- E1
def e1(robots, pool):
	L = ["## E1 — signal anatomy", ""]
	L += ["### (a) Each signal alone (raw, no trees): mean AUROC over robots", "",
	      "| Signal | L_ret | L_step | L_lat | optimistic (L_ret+) | pessimistic (L_ret−) |", "| :-- | :-: | :-: | :-: | :-: | :-: |"]
	for k in pool:
		row = []
		for lab in LABELS:
			row.append(mean([auroc_of(DUMPS[r]["ev"]["sig"][k], *DUMPS[r]["labels"][("ev", lab)]) for r in robots if k in DUMPS[r]["ev"]["sig"]]))
		L.append(f"| {k} | " + " | ".join(fmt(v) for v in row) + " |")
	share = mean([float(DUMPS[r]["labels"][("ev", "ret+")][0].sum() / max(int(DUMPS[r]["labels"][("ev", "ret")][0].sum()), 1)) for r in robots])
	L += ["", f"Share of L_ret hallucinations that are optimistic (imagined > real): {share:.2f}.", ""]

	L += ["### (b) Critic part vs imagination part of the one-step residual (median, mean over robots)", "",
	      "| Steps | \\|Δ_real\\| (critic, real path) | \\|Δ − Δ_real\\| (imagination) | ratio critic / imagination | \\|C\\| (Prop. 1) | \\|I\\| (Prop. 1) |",
	      "| :-- | :-: | :-: | :-: | :-: | :-: |"]
	for name, sel in (("clean (L_ret negative)", False), ("hallucinated (L_ret positive)", True)):
		vals = []
		for r in robots:
			ev, Lr = DUMPS[r]["ev"], DUMPS[r]["L"]
			pos, keep = DUMPS[r]["labels"][("ev", "ret")]
			m = pos if sel else keep & ~pos
			cr = ev["signed_real"].float()[:Lr][m].abs()
			im = (ev["signed"].float()[:Lr] - ev["signed_real"].float()[:Lr])[m].abs()
			C, I = ev["C"].float()[:Lr][m].abs(), ev["I"].float()[:Lr][m].abs()
			if m.any():
				vals.append([cr.median().item(), im.median().item(), (cr.median() / (im.median() + 1e-8)).item(), C.median().item(), I.median().item()])
		L.append(f"| {name} | " + " | ".join(fmt(mean([v[i] for v in vals])) for i in range(5)) + " |")

	L += ["", "### (c) Redundancy: Spearman correlation between signals (pooled test steps, mean over robots)", ""]
	keys = [k for k in ["A", "Ao", "Am", "Ab", "At", "A2", "A3", "A5", "A8", "Aa", "Ac", "Acb", "Tc", "rho", "P", "B", "E"] if k in pool]
	C = torch.zeros(len(keys), len(keys))
	for r in robots:
		X = torch.stack([DUMPS[r]["ev"]["sig"][k].flatten() for k in keys], 1)
		R = X.argsort(0).argsort(0).float()
		C += torch.corrcoef(R.T) / len(robots)
	L += ["| | " + " | ".join(keys) + " |", "| :-- |" + " :-: |" * len(keys)]
	for i, k in enumerate(keys):
		L.append(f"| {k} | " + " | ".join(f"{C[i, j]:.2f}" for j in range(len(keys))) + " |")

	L += ["", "### (d) Cancellation in Ac", "",
	      "| Quantity | mean over robots |", "| :-- | :-: |"]
	frac, a_ac, a_t, cov = [], [], [], []
	for r in robots:
		ev = DUMPS[r]["ev"]
		pos, keep = DUMPS[r]["labels"][("ev", "ret")]
		canc = ev["sig"]["rho"] < 0.3
		frac.append(float((pos & canc).sum() / max(int(pos.sum()), 1)))
		k2 = keep & (canc | ~pos)        # cancelled hallucinations vs all clean steps
		a_ac.append(auroc_of(ev["sig"]["Ac"], pos & canc, k2))
		a_t.append(auroc_of(ev["sig"]["Tc"], pos & canc, k2))
		# guarantee coverage: imagination part of Ac exceeds twice the summed critic floor (Bound 1 in the theory note)
		g, Lr = DUMPS[r]["discount"], DUMPS[r]["L"]
		disc = g ** torch.arange(Lr, dtype=torch.float32).view(-1, 1)
		imag = torch.cumsum(disc * (ev["signed"].float()[:Lr] - ev["signed_real"].float()[:Lr]), 0).abs()
		floor = torch.cumsum(disc * ev["signed_real"].float()[:Lr].abs(), 0)
		cov.append(float(((imag > 2 * floor) & pos).sum() / max(int(pos.sum()), 1)))
	L += [f"| hallucinated steps where Ac cancelled (ρ < 0.3) | {fmt(mean(frac))} |",
	      f"| AUROC on those: Ac | {fmt(mean(a_ac))} |", f"| AUROC on those: T (total variation) | {fmt(mean(a_t))} |",
	      f"| hallucinated steps with an Ac guarantee (imagination part > 2 × summed critic floor) | {fmt(mean(cov))} |", ""]
	return L


# ---------------------------------------------------------------- E2
def forward(robots, pool, base_keys=(), max_steps=None, label="ret"):
	chosen, path = list(base_keys), []
	remaining = [k for k in pool if k not in chosen]
	while remaining and (max_steps is None or len(path) < max_steps):
		sets = {k: chosen + [k] for k in remaining}
		res = eval_sets(robots, sets, label)
		best = max(remaining, key=lambda k: mean(list(res[k].values())))
		chosen.append(best); remaining.remove(best)
		path.append((list(chosen), mean(list(res[best].values()))))
		print(f"forward: +{best} -> {path[-1][1]:.4f}", flush=True)
	return path


def e2_dev(robots, pool, out):
	L = ["## E2 — which signals are needed (development robots)", ""]
	base = eval_sets(robots, {"extras only": [], "full-14": CRITIC, "full-14 + sign set": CRITIC + SIGN,
	                          "{A}": ["A"], "{A, Ac}": ["A", "Ac"], "{A, Ac} + sign set": ["A", "Ac"] + SIGN})
	full = mean(list(base["full-14"].values()))
	L += ["| Set | mean dev AUROC (L_ret) |", "| :-- | :-: |"]
	for n, v in base.items():
		L.append(f"| {n} | {fmt(mean(list(v.values())))} |")
	path = forward(robots, CRITIC + SIGN)
	star = next((s for s, v in path if v >= full - 0.01), path[-1][0])
	L += ["", "Forward selection (pool: 14 signals + sign set):", "", "| Step | added | mean dev AUROC |", "| :-: | :-- | :-: |"]
	for i, (s, v) in enumerate(path):
		L.append(f"| {i + 1} | {s[-1]} | {fmt(v)} |")
	L += ["", f"Full-14 on development: {fmt(full)}. **S\\* = {{{', '.join(star)}}}** (shortest prefix ≥ full − 0.01).", ""]
	# drop-one and groups
	drops = eval_sets(robots, {f"− {k}": [x for x in CRITIC if x != k] for k in CRITIC})
	grp = eval_sets(robots, {f"− {n}": [x for x in CRITIC if x not in ks] for n, ks in GROUPS.items()})
	L += ["Drop-one and group ablations from full-14 (Δ = set − full-14):", "", "| Removed | Δ mean dev AUROC |", "| :-- | :-: |"]
	for n, v in {**drops, **grp}.items():
		L.append(f"| {n} | {mean(list(v.values())) - full:+.3f} |")
	imps = [detector(DUMPS[r], CRITIC, permute=True)[1] for r in robots]
	L += ["", "Permutation importance in full-14 (AUROC drop when one signal and its running max are shuffled):", "",
	      "| Signal | importance |", "| :-- | :-: |"]
	for k in sorted(CRITIC, key=lambda k: -mean([i[k] for i in imps])):
		L.append(f"| {k} | {mean([i[k] for i in imps]):+.3f} |")
	(out / "selection.json").write_text(json.dumps(dict(S_star=star, path=path, full_dev=full), indent=1))
	return L + [""]


# ---------------------------------------------------------------- claims (exam)
def claim(name, a, b, robots, rule_lo):
	d = [a[r] - b[r] for r in robots]
	m, lo, hi = boot_ci(d)
	ok = lo > rule_lo
	return f"| {name} | {fmt(mean(list(a.values())))} | {fmt(mean(list(b.values())))} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {sum(x > 0 for x in d)}/{len(d)} | {'PASS' if ok else 'FAIL'} |"


def exam(robots, out, verdicts=True):
	star = json.loads((out / "selection.json").read_text())["S_star"]
	has_h = all("h_max" in DUMPS[r]["ev"]["sig"] for r in robots)
	head = ["| Claim | set | reference | difference [95% CI] | robots better | verdict |", "| :-- | :-: | :-: | :-: | :-: | :-: |"]
	L = head[:]
	r_ret = eval_sets(robots, {"star": star, "full": CRITIC, "sign": CRITIC + SIGN})
	r_step = eval_sets(robots, {"full": CRITIC, "sign": CRITIC + SIGN}, label="step")
	L.append(claim(f"S1 S* = {{{', '.join(star)}}} vs full-14 (L_ret; pass if CI lo > −0.02)", r_ret["star"], r_ret["full"], robots, -0.02))
	L.append(claim("S2 full-14 + sign set vs full-14 (L_ret)", r_ret["sign"], r_ret["full"], robots, 0.0))
	L.append(claim("S3 full-14 + sign set vs full-14 (L_step)", r_step["sign"], r_step["full"], robots, 0.0))
	if has_h:
		h_ret = eval_sets(robots, {"h": CRITIC + HORDE})
		r_lat = eval_sets(robots, {"full": CRITIC, "h": CRITIC + HORDE}, label="lat")
		rf = eval_sets(robots, {"rf": HORDE_RF}, extras=False)["rf"]
		L.append(claim("H1 full-14 + Horde set vs full-14 (L_ret)", h_ret["h"], r_ret["full"], robots, 0.0))
		L.append(claim("H2 full-14 + Horde set vs full-14 (L_lat)", r_lat["h"], r_lat["full"], robots, 0.0))
		m = mean(list(rf.values()))
		L.append(f"| H3 reward-free Horde set alone (L_ret; pass if mean ≥ 0.70) | {fmt(m)} | – | – | – | {'PASS' if m >= 0.70 else 'FAIL'} |")
	if not verdicts:
		L = [l.replace("| PASS |", "| (pass) |").replace("| FAIL |", "| (fail) |") for l in L]
	L += ["", "Per robot (L_ret): S*, full-14, full-14 + sign set" + (", full-14 + Horde" if has_h else ""), "",
	      "| Robot | S* | full-14 | + sign set |" + (" + Horde |" if has_h else ""), "| :-- | :-: | :-: | :-: |" + (" :-: |" if has_h else "")]
	for r in robots:
		L.append(f"| {r} | {fmt(r_ret['star'][r])} | {fmt(r_ret['full'][r])} | {fmt(r_ret['sign'][r])} |" + (f" {fmt(h_ret['h'][r])} |" if has_h else ""))
	return L + [""]


def main(argv=None):
	p = argparse.ArgumentParser()
	p.add_argument("paths", nargs="+")
	p.add_argument("--out", default="docs/results_anatomy")
	p.add_argument("--stage", choices=["dev", "exam", "all"], default="dev")
	a = p.parse_args(argv)
	out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
	DUMPS.update({k: prepare(v) for k, v in load(a.paths).items()})
	g_dev = sorted(r for r in DUMPS if r.endswith("/grounded") and seed_of(r) in DEV_SEEDS)
	g_exam = sorted(r for r in DUMPS if r.endswith("/grounded") and seed_of(r) in EXAM_SEEDS)
	s_exam = sorted(r for r in DUMPS if r.endswith("/stock") and seed_of(r) in EXAM_SEEDS)
	pool = CRITIC + SIGN + [k for k in HORDE if all(k in DUMPS[r]["ev"]["sig"] for r in DUMPS)]
	if a.stage in ("dev", "all"):
		L = [f"# Detector anatomy — development robots ({len(g_dev)} grounded)", "",
		     "Pre-registration: docs/preregistration_detector_anatomy.md. Tool: src/tools/anatomy_report.py.", ""]
		L += e1(g_dev, pool) + e2_dev(g_dev, pool, out)
		(out / "dev.md").write_text("\n".join(L))
		print("\n".join(L))
	if a.stage in ("exam", "all"):
		L = [f"# Detector anatomy — exam robots ({len(g_exam)} grounded; stock replication {len(s_exam)})", "",
		     "S* frozen on the development robots (selection.json) before this run.", "", "## Claims (grounded exam robots)", ""]
		L += exam(g_exam, out)
		L += ["## Replication: stock exam robots (no verdict)", ""] + exam(s_exam, out, verdicts=False)
		L += [f"# E1 on the exam robots (grounded)", ""] + e1(g_exam, pool)
		(out / "exam.md").write_text("\n".join(L))
		print("\n".join(L))


if __name__ == "__main__":
	main()
