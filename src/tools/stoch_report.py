"""E3 of docs/preregistration_detector_anatomy.md, from st_*.tar.gz (E3a) and stn_*.tar.gz (E3b) dumps of src/stochastic.py.

	.venv/bin/python -m src.tools.stoch_report results/st_*.tar.gz results/stn_*.tar.gz > docs/results_anatomy/stochastic.md

Robot names: st_<task>_s<seed>_n<sigma> (E3a, trained without noise) and stn_nz<1|2>_<task>_s<seed> (E3b, trained at
sigma 0.1 / 0.2 and evaluated at it). E3b development = seed 80, exam = seeds 81, 82.
"""
import math
import re
import sys
import tarfile
import tempfile
from pathlib import Path

import torch

from src.tools.anatomy_report import CRITIC, auroc_of, boot_ci, detector, fmt, mean


def load(paths):
	out = {}
	for p in map(Path, paths):
		tmp = Path(tempfile.mkdtemp())
		with tarfile.open(p) as tf:
			tf.extractall(tmp, filter="data")
		for f in tmp.rglob("stoch.pt"):
			out[p.name.replace(".tar.gz", "")] = torch.load(f, weights_only=False)
	return out


def prepare(d):
	g = d["discount"]
	for h in ("cal", "ev"):
		part = d[h]
		L = part["signed"].shape[0] - 1
		part["sig"] = {k: v[:L].float() for k, v in part["signals"].items()}
		part["extras"] = [part["v_hat"].float()[:L], part["r_hat"].float()[:L]]
		disc = g ** torch.arange(L, dtype=torch.float32).view(-1, 1)
		r_hat = part["r_hat"].float()[1:]
		part["err"] = dict(single=part["E_single"].float(),
		                   exp=torch.cumsum(disc * (r_hat - part["R"].float().mean(0)[1:]), 0).abs())
	lab = {}
	for name in ("single", "exp"):
		e0 = d["cal"]["err"][name][0].flatten()
		lo, hi = torch.quantile(e0, 0.9).item(), torch.quantile(e0, 0.99).item()
		for h in ("cal", "ev"):
			e = d[h]["err"][name]
			lab[(h, name)] = (e > hi, (e > hi) | (e <= lo))
	d["labels"] = lab
	return d


def shares(d):
	"""Median over clean test windows (L_exp negative at t = 0) of each part's share of |Delta_0|, and (|c|+|j|+xi)/|Delta_0|."""
	dc = d["ev"]["decomp"]
	pos, keep = d["labels"][("ev", "exp")]
	clean = (keep & ~pos)[0]
	a = dc["delta0"].abs()[clean] + 1e-8
	part = lambda x: (x.abs()[clean] / a).median().item()
	return dict(c=part(dc["c"]), m=part(dc["m"]), j=part(dc["j"]), xi=part(dc["xi"]),
	            nonmodel=((dc["c"].abs() + dc["j"].abs() + dc["xi"])[clean] / a).median().item())


def ceiling(d):
	"""AUROC of the oracle (the true expected error itself) against single-sample labels."""
	pos, keep = d["labels"][("ev", "single")]
	return auroc_of(d["ev"]["err"]["exp"], pos, keep)


def name_info(n):
	m = re.match(r"st_(push|stack)_s(\d+)_n([\d.]+)", n)
	if m:
		return dict(set="E3a", task=m[1], seed=int(m[2]), sigma=float(m[3]))
	m = re.match(r"stn_nz(\d)_(?:grounded_)?(push|stack)_s(\d+)", n)
	if m:
		return dict(set="E3b", task=m[2], seed=int(m[3]), sigma=0.1 * int(m[1]))
	return None


def main(paths):
	D = {k: prepare(v) for k, v in load(paths).items()}
	info = {k: name_info(k) for k in D}
	L = ["# E3 — the learned Bellman audit in a stochastic world", "",
	     "Pre-registration: docs/preregistration_detector_anatomy.md (E3). Tool: src/tools/stoch_report.py.",
	     "Noise: executed action = clip(a + σ·N(0, I)). Labels: single-sample L_ret (recorded episode) and L_exp "
	     "(imagined vs mean of K = 16 replays from the same simulator state). Detector = full-14 trees (as published).", ""]
	det = [f"{k}: {v['determinism_max_abs']:.2e}" for k, v in D.items() if "determinism_max_abs" in v]
	if det:
		L += ["Determinism check at σ = 0 (max |branch − recorded| reward): " + ", ".join(det), ""]
	rows = {}
	for k in sorted(D, key=lambda k: (info[k]["set"], info[k]["task"], info[k]["sigma"], info[k]["seed"])):
		d, i = D[k], info[k]
		sh = shares(d)
		rows[k] = dict(**i, **sh, ceiling=ceiling(d),
		               lba_single=detector(d, CRITIC, "single"), lba_exp=detector(d, CRITIC, "exp", fit_label="single"),
		               lba_exp_fit_exp=detector(d, CRITIC, "exp", fit_label="exp"),
		               succ=float(d["success"][:, -1].float().mean()))
	L += ["| Robot | set | σ | success | share critic \\|c\\| | model \\|m\\| | Jensen \\|j\\| | noise σ_ξ | non-model total | ceiling AUROC | LBA on single | LBA on L_exp | LBA fit on L_exp |",
	      "| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"]
	for k, r in rows.items():
		L.append(f"| {k} | {r['set']} | {r['sigma']:.1f} | {r['succ']:.2f} | {fmt(r['c'])} | {fmt(r['m'])} | {fmt(r['j'])} | {fmt(r['xi'])} | "
		         f"{fmt(r['nonmodel'])} | {fmt(r['ceiling'])} | {fmt(r['lba_single'])} | {fmt(r['lba_exp'])} | {fmt(r['lba_exp_fit_exp'])} |")
	L += ["", "## Means by set, task and σ", "", "| set | task | σ | n | non-model share | ceiling | LBA single | LBA L_exp |", "| :-- | :-- | :-: | :-: | :-: | :-: | :-: | :-: |"]
	keys = sorted({(r["set"], r["task"], r["sigma"]) for r in rows.values()})
	for s, t, sg in keys:
		rs = [r for r in rows.values() if (r["set"], r["task"], r["sigma"]) == (s, t, sg)]
		L.append(f"| {s} | {t} | {sg:.1f} | {len(rs)} | {fmt(mean([r['nonmodel'] for r in rs]))} | {fmt(mean([r['ceiling'] for r in rs]))} | "
		         f"{fmt(mean([r['lba_single'] for r in rs]))} | {fmt(mean([r['lba_exp'] for r in rs]))} |")

	exam = {k: r for k, r in rows.items() if r["set"] == "E3b" and r["seed"] in (81, 82)}
	if exam:
		L += ["", "## Claims (E3b exam robots: seeds 81, 82)", ""]
		e2 = [r for r in exam.values() if abs(r["sigma"] - 0.2) < 1e-6]
		base = {t: mean([r["nonmodel"] for r in rows.values() if r["set"] == "E3a" and r["sigma"] == 0 and r["task"] == t]) for t in ("push", "stack")}
		n_big = sum(r["nonmodel"] > 0.5 for r in e2)
		n_up = sum(r["nonmodel"] > base[r["task"]] for r in e2 if not math.isnan(base[r["task"]]))
		ok1 = len(e2) > 0 and n_big >= 3 and n_up == len(e2)
		L.append(f"- **T1** non-model share > 0.5 at σ = 0.2 in {n_big}/{len(e2)} robots (need ≥ 3 of 4); above the σ = 0 level of the same task in "
		         f"{n_up}/{len(e2)} (need all): **{'PASS' if ok1 else 'FAIL'}**")
		e1 = [r for r in exam.values() if abs(r["sigma"] - 0.1) < 1e-6]
		m1 = mean([r["lba_exp"] for r in e1])
		L.append(f"- **T2** LBA AUROC on L_exp at σ = 0.1: mean {fmt(m1)} over {len(e1)} robots (need ≥ 0.75): **{'PASS' if m1 >= 0.75 else 'FAIL'}**")
		m, lo, hi = boot_ci([r["lba_exp_fit_exp"] - r["lba_exp"] for r in exam.values()])
		L.append(f"- **T3** fit on L_exp minus fit on single-sample labels (both scored on L_exp): {m:+.3f} [{lo:+.3f}, {hi:+.3f}] over "
		         f"{len(exam)} robots (need CI lo > 0): **{'PASS' if lo > 0 else 'FAIL'}**")
	print("\n".join(L))


if __name__ == "__main__":
	main(sys.argv[1:])
