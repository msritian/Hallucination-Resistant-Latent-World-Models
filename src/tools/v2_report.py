"""Detector v2 on held-out robots (docs/preregistration_detector_v2.md), from v2_*.tar.gz dumps of src/stochastic.py.

	.venv/bin/python -m src.tools.v2_report results/v2_*.tar.gz > docs/results_detector_v2.md

Robot names: v2_<task>_s<seed>_n<sigma>.
"""
import math
import multiprocessing
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import torch

from src.tools.anatomy_report import CRITIC, boot_ci, detector, fmt, mean
from src.tools.stoch_report import load, prepare, shares

SSTAR = ["A3", "Nc"]
DET = {"v1": (CRITIC, "single"), "v2": (SSTAR, "exp"), "v1-exp": (CRITIC, "exp"), "v2-single": (SSTAR, "single")}
D = {}


def add_sign(d):
	g = d["discount"]
	for h in ("cal", "ev"):
		p = d[h]
		x = p["signed"].float()
		disc = g ** torch.arange(x.shape[0], dtype=torch.float32).view(-1, 1)
		L = p["sig"]["A"].shape[0]
		p["sig"]["Nc"] = torch.cumsum(disc * (-x).clamp(min=0), 0)[:L]
	return d


def info(n):
	m = re.match(r"v2_(\w+?)_s(\d+)_n([\d.]+)$", n)
	return dict(task=m[1], seed=int(m[2]), sigma=float(m[3]))


def _job(a):
	k, det, lab = a
	keys, fit = DET[det]
	return detector(D[k], keys, lab, fit_label=fit)


def _init():
	os.environ["OMP_NUM_THREADS"] = "1"
	torch.set_num_threads(1)


def main(paths):
	D.update({k: add_sign(prepare(v)) for k, v in load(paths).items()})
	I = {k: info(k) for k in D}
	jobs = [(k, det, lab) for k in D for det in DET for lab in ("exp", "single")]
	with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork"), initializer=_init) as ex:
		R = dict(zip(jobs, ex.map(_job, jobs)))
	ok = lambda x: not (isinstance(x, float) and math.isnan(x))
	L = ["# Detector v2 on held-out robots", "",
	     "Pre-registration: docs/preregistration_detector_v2.md. Tool: src/tools/v2_report.py. AUROC scored on the test half; "
	     "primary label L_exp (imagined vs mean of K = 16 replays).", ""]
	det = [f"{k}: {v['determinism_max_abs']:.2f}" for k, v in sorted(D.items()) if "determinism_max_abs" in v]
	if det:
		L += ["σ = 0 replay divergence (max |branch − recorded| reward): " + ", ".join(det), ""]
	L += ["| Robot | σ | success | non-model share | v1 | v2 | v1-exp | v2-single | v1 (single labels) | v2 (single labels) |",
	      "| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"]
	order = sorted(D, key=lambda k: (I[k]["sigma"], I[k]["task"], I[k]["seed"]))
	for k in order:
		d = D[k]
		L.append(f"| {k} | {I[k]['sigma']:.1f} | {float(d['success'][:, -1].float().mean()):.2f} | {fmt(shares(d)['nonmodel'])} | "
		         + " | ".join(fmt(R[(k, det, 'exp')]) for det in DET) + f" | {fmt(R[(k, 'v1', 'single')])} | {fmt(R[(k, 'v2', 'single')])} |")
	L += ["", "## Means (L_exp)", "", "| σ | task | n | v1 | v2 | v1-exp | v2-single |", "| :-: | :-- | :-: | :-: | :-: | :-: | :-: |"]
	for sg in sorted({i["sigma"] for i in I.values()}):
		for t in sorted({i["task"] for i in I.values()}) + ["all"]:
			ks = [k for k in D if I[k]["sigma"] == sg and (t == "all" or I[k]["task"] == t)]
			L.append(f"| {sg:.1f} | {t} | {len(ks)} | " + " | ".join(fmt(mean([R[(k, det, 'exp')] for k in ks])) for det in DET) + " |")

	def diffs(sigmas):
		by, dropped = {}, []
		for k in D:
			if I[k]["sigma"] in sigmas:
				a, b = R[(k, "v2", "exp")], R[(k, "v1", "exp")]
				if ok(a) and ok(b):
					by.setdefault((I[k]["task"], I[k]["seed"]), []).append(a - b)
				else:
					dropped.append(k)
		return [sum(v) / len(v) for v in by.values()], dropped

	L += ["", "## Claims", ""]
	d0, x0 = diffs({0.0})
	m, lo, hi = boot_ci(d0)
	L.append(f"- **V1** σ = 0, v2 − v1: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(d0)} robots (need CI lo > −0.02): "
	         f"**{'PASS' if lo > -0.02 else 'FAIL'}**" + (f"; dropped {x0}" if x0 else ""))
	dn, xn = diffs({0.1, 0.2})
	m, lo, hi = boot_ci(dn)
	L.append(f"- **V2** σ = 0.1 and 0.2, v2 − v1: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(dn)} robots (need CI lo > 0): "
	         f"**{'PASS' if lo > 0 else 'FAIL'}**" + (f"; dropped {xn}" if xn else ""))
	v3 = mean([R[(k, "v2", "exp")] for k in D if I[k]["sigma"] == 0.2])
	L.append(f"- **V3** mean v2 AUROC on L_exp at σ = 0.2: {fmt(v3)} (need ≥ 0.75): **{'PASS' if v3 >= 0.75 else 'FAIL'}**")
	print("\n".join(L))


if __name__ == "__main__":
	main(sys.argv[1:])
