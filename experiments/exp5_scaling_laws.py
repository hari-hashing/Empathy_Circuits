"""Exp 5 - Subspace clarity vs model size, C(N) = a*log10(N_billions) + b, with leave-one-out error and a power-law comparison.

Run exp1 for each model, then:
  python experiments/exp5_scaling_laws.py --runs results/tinyllama/default results/mistral-7b/default ...
With <= 5 models any fitted law is weakly constrained: read r2 together with loo_rmse.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from empathy_circuits.scaling.scaling_laws import fit_log_law, fit_power_law, leave_one_out, paper_law  # noqa: E402
from empathy_circuits.utils.common import ensure_dir, load_json, save_json  # noqa: E402
from empathy_circuits.utils.visualization import plot_scaling  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--output_dir", default="results/scaling")
    args = ap.parse_args(argv)
    rows = []
    for r in args.runs:
        s = load_json(Path(r) / "summary.json")
        if s.get("params_b") is None:
            raise SystemExit(f"{r}: summary.json has no params_b (use a registry model key or add it by hand).")
        rows.append((s["model"], float(s["params_b"]), float(s["clarity_top10"])))
    rows.sort(key=lambda x: x[1])
    names, n_b, c = [x[0] for x in rows], np.array([x[1] for x in rows]), np.array([x[2] for x in rows])
    res = {"models": names, "params_billions": n_b.tolist(), "clarity": c.tolist(),
           "log_law": fit_log_law(n_b, c), "power_law": fit_power_law(n_b, c),
           "paper_law_prediction_(a=.12,b=.15)": paper_law(n_b).tolist()}
    if len(c) >= 3:
        res["leave_one_out"] = leave_one_out(n_b, c)
    out = ensure_dir(args.output_dir)
    save_json(res, out / "scaling.json")
    xs = np.logspace(np.log10(n_b.min() * 0.8), np.log10(n_b.max() * 1.2), 50)
    f = res["log_law"]
    plot_scaling(n_b, c, xs, f["a"] * np.log10(xs) + f["b"], out / "scaling.png", f"C={f['a']:.3f} log10(N)+{f['b']:.3f}")
    print(res["log_law"], res.get("leave_one_out"))


if __name__ == "__main__":
    main()
