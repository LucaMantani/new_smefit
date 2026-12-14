"""Issue #48 on the real template: per-source Fisher matrices, current vs expected.

Builds the datasets and the external likelihood of
template_runcards/report.yaml, finds the gradient-descent best fit, and for
every source compares what smefit computes now (0.5 * Hessian of its chi2)
with the expected Fisher information J^T C^-1 J (data-based sources only:
smefit cannot form J for an external likelihood). Prints the sources whose
current matrix has a negative eigenvalue, and the sum over all sources.

Run from anywhere, with the smefit environment active::

    python dev_notes/issue_48/real_template_check.py /path/to/smefit_database
"""

import logging
import pathlib
import sys
import time

import jax
import numpy as np
import yaml

from smefit.api import smefitAPI

logging.disable(logging.WARNING)

REPO = pathlib.Path(__file__).resolve().parents[2]
DB = pathlib.Path(sys.argv[1]).resolve()
rc = yaml.safe_load(open(REPO / "template_runcards" / "report.yaml"))
rc["data_path"] = str(DB / "commondata")
rc["theory_path"] = str(DB / "theory")
rc["external_chi2"]["CMS_DYMee_13TeV"]["path"] = str(
    REPO / "external_chi2" / "drell_yan" / "CMS_DYMee_13TeV.py"
)
for key in ("actions_", "template_text"):
    rc.pop(key)

t = time.perf_counter()
bf = np.asarray(smefitAPI.best_fit_point(**rc))
dchi2 = smefitAPI.datasets_chi2(**rc)
model = smefitAPI.eft_model(**rc)
cov = np.asarray(smefitAPI.fit_covmat(**rc))
data = smefitAPI.data(**rc)
names = dchi2[0].param_names
print(
    f"built in {time.perf_counter() - t:.0f}s; best fit:",
    {n: round(float(v), 5) for n, v in zip(names, bf)},
)

J_all = np.asarray(jax.jacfwd(model.forward_map)(bf))
offsets = dict(zip(data.names, np.cumsum([0, *data.ndata_list[:-1]])))
sizes = dict(zip(data.names, data.ndata_list))

rows = []
for chi2 in dchi2:
    F_obs = np.asarray(0.5 * jax.hessian(chi2)(bf))
    if chi2.name in offsets:
        s, n = offsets[chi2.name], sizes[chi2.name]
        J = J_all[s : s + n]
        F_exp = J.T @ np.linalg.solve(cov[s : s + n, s : s + n], J)
    else:
        F_exp = None  # external: no J available
    rows.append((chi2.name, F_obs, F_exp))


def fmt(F):
    return (
        "  ".join(f"{v:+10.3g}" for v in np.diag(F))
        + f"   min eig {np.linalg.eigvalsh(F).min():+10.3g}"
    )


hdr = "  ".join(f"{n:>10s}" for n in names)
bad = [
    r for r in rows if np.linalg.eigvalsh(r[1]).min() < -1e-10 * max(1, abs(r[1]).max())
]
print(f"\n{len(bad)} of {len(rows)} sources have a negative eigenvalue in 0.5*Hessian")
print(f"{'source':34s} {'':4s} {hdr}")
for name, F_obs, F_exp in bad:
    print(f"{name:34s} obs  {fmt(F_obs)}")
    if F_exp is not None:
        print(f"{'':34s} exp  {fmt(F_exp)}")

tot_obs = sum(r[1] for r in rows)
print(f"\nsum over sources, obs: {fmt(tot_obs)}")
print(
    f"sum, exp (+ext obs) : {fmt(sum(r[2] if r[2] is not None else r[1] for r in rows))}"
)
neg_diag = [(r[0], names[i]) for r in rows for i in range(len(names)) if r[1][i, i] < 0]
print(f"\nnegative diagonal entries under current code: {len(neg_diag)}")
print("  coefficients involved:", sorted({c for _, c in neg_diag}))
