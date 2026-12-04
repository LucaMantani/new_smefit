# Tutorial

*Based on the SMEFiT tutorial by Jaco ter Hoeve.*

This tutorial studies how top-quark measurements constrain a two-dimensional
slice of the SMEFT parameter space, spanned by two four-fermion operators. It
goes from a linear fit that is solved exactly to a quadratic fit sampled with
nested sampling, and it uses the report actions to compare the fits. Each fit
runs in seconds on a laptop.

You need SMEFiT installed and the database configured, see [](../getting_started/installation.md)
and [](../getting_started/local_setup.md). Download the runcards into a working
directory and run everything from there:

| Runcard | Exercise |
|---|---|
| {download}`ttV.yaml <runcards/ttV.yaml>` | 1 — $t\bar{t}Z$ and $t\bar{t}W$ |
| {download}`tt_mtt.yaml <runcards/tt_mtt.yaml>` | 2 — $t\bar{t}$ invariant-mass distributions |
| {download}`combined.yaml <runcards/combined.yaml>` | 2B — both together |
| {download}`report_linear.yaml <runcards/report_linear.yaml>` | report comparing exercises 1 and 2 |
| {download}`combined_quad.yaml <runcards/combined_quad.yaml>` | 3 — quadratic corrections |
| {download}`report_quad.yaml <runcards/report_quad.yaml>` | report comparing linear and quadratic |

## The operators

Consider the four-fermion Wilson coefficients $c_{Qq}^{1,8}$ and
$c_{Qq}^{3,8}$, defined as

$$
\begin{aligned}
c_{Qq}^{1,8} &= c_{qq}^{1(i33i)} + 3 c_{qq}^{3(i33i)} \, , \\
c_{Qq}^{3,8} &= c_{qq}^{1(i33i)} - c_{qq}^{3(i33i)} \, ,
\end{aligned}
$$

with the corresponding operators on the right-hand side given by

$$
\begin{aligned}
\mathcal{O}_{qq}^{1(i33i)} &= \left(\bar{q}_i\gamma^\mu Q \right)\left(\bar{Q} \gamma_\mu q_i\right) , \\
\mathcal{O}_{qq}^{3(i33i)} &= \left(\bar{q}_i\gamma^\mu \tau^I Q \right)\left(\bar{Q} \gamma_\mu \tau^I q_i\right) .
\end{aligned}
$$

Here $q_i$ and $Q$ are the light ($i=1,2$) and heavy quark $SU(2)$ doublets, and
the $\tau^I$ are the Pauli matrices. In SMEFiT these coefficients are called
`O81qq` and `O83qq`.

```{admonition} Question 0
:class: tip
Do $\mathcal{O}_{qq}^{1(ijkl)}$ and $\mathcal{O}_{qq}^{3(ijkl)}$ define valid
SMEFT operators at dimension six? Why?
```

These operators modify processes measured at the LHC. The goal of the
exercises is to bound their coefficients and check whether the data are
compatible with the SM.

The exercises build on each other:

```{toctree}
:maxdepth: 1

exercise1
exercise2
exercise3
```
