# Sharing fits and reports

Fits and reports are shared through the collaboration's WebDAV server. A
`registry.json` on the server records every resource with its metadata.
Locally, everything lives under the `smefit_results/` directory configured by
`smefit_setup_local`. A runcard that references a fit missing locally, in
`fits:`, `bayesian_update:` or `rge.rg_matrix:`, downloads it automatically.

```{include} ../../../SERVER.md
:start-line: 1
```
