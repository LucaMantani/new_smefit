"""Negative entries in the Fisher and global-information tables of a template.

Usage, from the repository root with the smefit environment active:
    python dev_notes/issue_48/check_template_shares.py RUNCARD DB [VARIANT]

e.g. template_runcards/report_pre_fit.yaml /path/to/smefit_database square

VARIANT changes the runcard before evaluating it:
    asis      the runcard as it is (default)
    square    OtG = y**2 + 0.5*OpWB**2, the relation of the templates
              before issue #48 (OpBox = 100*y unchanged)
    linear    OtG = y + 0.5*OpWB, the relation of the templates now
    otg=EXPR  OtG = EXPR, e.g. "otg=y**2 + 0.5*OpWB"
    norge     remove the rge block
    drop:X    remove coefficient X
Modifiers combine with commas: square,drop:O8qt

Evaluates at the gradient-descent best fit (settings of report_pre_fit.yaml
when the runcard has none), groups the sources as the runcard does, and prints
the grouped Fisher shares and global-information shares, plus a count of
per-source negative diagonals and eigenvalues.
"""

import logging
import pathlib
import sys
import time

import jax
import numpy as np
import pandas as pd
import yaml

from smefit.api import smefitAPI
from smefit.fisher import (
    aggregate_fisher_information_matrices,
    global_information_matrix,
)

logging.disable(logging.WARNING)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

REPO = pathlib.Path(__file__).resolve().parents[2]
runcard = pathlib.Path(sys.argv[1])
DB = pathlib.Path(sys.argv[2])
variant = sys.argv[3] if len(sys.argv) > 3 else "asis"

rc = yaml.safe_load(open(runcard))
pre = yaml.safe_load(open(REPO / "template_runcards" / "report_pre_fit.yaml"))
rc["data_path"] = str(DB / "commondata")
rc["theory_path"] = str(DB / "theory")
for name, entry in (rc.get("external_chi2") or {}).items():
    entry["path"] = str(REPO / entry["path"].removeprefix("new_smefit/"))
for key in ("actions_", "template_text", "ultranest_settings"):
    rc.pop(key, None)
rc.setdefault("optimizer_settings", pre["optimizer_settings"])
rc.setdefault("gradient_descent_settings", pre["gradient_descent_settings"])

coeffs = rc["coefficients"]
for mod in variant.split(","):
    if mod == "square":
        coeffs["OtG"]["expr"] = "y**2 + 0.5*OpWB**2"
    elif mod == "linear":
        coeffs["OtG"]["expr"] = "y + 0.5*OpWB"
    elif mod.startswith("otg="):
        coeffs["OtG"]["expr"] = mod[4:]
    elif mod == "norge":
        rc.pop("rge", None)
    elif mod.startswith("drop:"):
        coeffs.pop(mod[5:])
    elif mod != "asis":
        raise SystemExit(f"unknown variant {mod}")
print(
    f"== {runcard.name} [{variant}]  OtG = {coeffs['OtG']['expr']}, "
    f"OpBox = {coeffs['OpBox']['expr']}"
)

t = time.perf_counter()
bf = np.asarray(smefitAPI.best_fit_point(**rc))
dchi2 = smefitAPI.datasets_chi2(**rc)
groups = smefitAPI.data_groups(**rc)
names = dchi2[0].param_names
print(
    f"built in {time.perf_counter() - t:.0f}s; best fit:",
    {n: float(f"{v:.4g}") for n, v in zip(names, bf)},
)

fim = {}
for chi2 in dchi2:
    F = np.asarray(0.5 * jax.hessian(chi2)(bf))
    fim[chi2.name] = pd.DataFrame(F, index=names, columns=names)

neg_diag = [(s, c) for s, F in fim.items() for c in names if F.loc[c, c] < 0]
neg_eig = [
    s
    for s, F in fim.items()
    if np.linalg.eigvalsh(F.values).min() < -1e-10 * max(1.0, abs(F.values).max())
]
print(
    f"per source: {len(neg_eig)} of {len(fim)} with a negative eigenvalue, "
    f"{len(neg_diag)} negative diagonals over {sorted({c for _, c in neg_diag})}"
)

agg = aggregate_fisher_information_matrices(fim, groups)
print(
    "smallest eigenvalue of each source as grouped (negative: some basis, e.g. "
    "the PCA one, shows a negative Fisher share):"
)
for g, F in agg.items():
    lam = np.linalg.eigvalsh(F.values)
    flag = "  <-- negative" if lam[0] < -1e-10 * max(1.0, abs(lam).max()) else ""
    print(f"  {g:28s} {lam[0]:+.3e}  (largest {lam[-1]:.3e}){flag}")
diag = pd.DataFrame({g: np.diag(F.values) for g, F in agg.items()}, index=names)
fisher_shares = diag.div(diag.sum(axis=1), axis=0)
gim = global_information_matrix(agg)

for title, table in (("Fisher shares", fisher_shares), ("Global information", gim)):
    print(f"\n{title}:")
    print(table.round(4).to_string())
    bad = table.stack()
    bad = bad[(bad < 0) | (bad > 1)]
    print(
        "  entries outside [0, 1]:",
        (
            "none"
            if bad.empty
            else ", ".join(f"{c} <- {g}: {v:+.4f}" for (c, g), v in bad.items())
        ),
    )

# The pcabasis section of report_post_fit.yaml: normalised diagonals of the
# grouped matrices rotated into the eigenvectors of the total (here the sum,
# which is the total when no systematic is shared across datasets).
lam, V = np.linalg.eigh(sum(F.values for F in agg.values()))
order = np.argsort(lam)[::-1]
V = V[:, order]
pcs = [f"PC{i + 1}" for i in range(len(names))]
rot = pd.DataFrame({g: np.diag(V.T @ F.values @ V) for g, F in agg.items()}, index=pcs)
pca_shares = rot.div(rot.sum(axis=1), axis=0)
print("\nFisher shares of the principal components:")
print(pca_shares.round(4).to_string())
bad = pca_shares.stack()
bad = bad[(bad < 0) | (bad > 1)]
print(
    "  entries outside [0, 1]:",
    (
        "none"
        if bad.empty
        else ", ".join(f"{c} <- {g}: {v:+.2e}" for (c, g), v in bad.items())
    ),
)
