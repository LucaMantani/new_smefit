---
name: smefit-dev
description: Use this skill when developing smefit itself — adding or changing a runcard key, a reportengine node (parse_*/produce_*), an action, a settings block, a prior distribution, or an external chi2 contract; wiring a new provider module; or working out why reportengine cannot resolve a resource ("Bad configuration encountered", "cannot find a way to compute"). Also covers which tests to extend and when to regenerate the skill references.
---

# Developing smefit

smefit is a **reportengine** application: a runcard is not read top-to-bottom,
it is a set of inputs from which reportengine builds a DAG and executes the
requested `actions_`. Almost every extension is "add a node to that graph".
Keeping this design intact is the one invariant that matters — nodes compose,
ad-hoc plumbing between modules does not.

## The three node kinds

| Kind | Where | Contract |
|---|---|---|
| `parse_<key>` | `smefit/config.py` | Turns the raw YAML value of runcard key `<key>` into a validated object. Called only when `<key>` is present. |
| `@element_of("<keys>")` on `parse_<key>` | `smefit/config.py` | Turns **one entry** of the list-valued runcard key `<keys>` into an object. reportengine generates `parse_<keys>` from it. |
| `produce_<name>` | `smefit/config.py` | Builds a derived resource `<name>` from other resources (its own arguments). Never written in a runcard. |
| provider function | a module listed in `smefit_providers` (`smefit/app.py`) | Its parameters are resource names; reportengine resolves them. Public ones can be used as actions. |

Resolution is by **name**: a provider parameter called `fit_covmat` is
satisfied by `produce_fit_covmat`, a parameter called `use_quad` by the raw
runcard key. This is why renaming a parameter is an API change, and why a
typo'd parameter name surfaces as "cannot find a way to compute" rather than
as a `NameError`.

A `produce_` can also be decorated with `@explicit_node`, which changes what it
returns and lets it pick its *own* dependencies — see below.

## `=None` defaults turn failures silent

`resolve_signature_params` (`reportengine/configparser.py`) resolves each
parameter and **catches `KeyError`** — and `InputNotFoundError` is a `KeyError`
subclass. So when a parameter has a default, *any* failure to resolve it,
including a genuine error deep inside its own `produce_`, is swallowed and the
default substituted. The only trace is `log.debug("Can't satisfy production rule
for X")`.

The rule that follows:

> A `=None` default belongs only on something that may **legitimately be
> absent** — a runcard key the user need not write, or an environment value that
> genuinely may not exist. Never on a derived node.

Push the default down to the single place where "absent" is a valid state, and
let every consumer above it require the resource:

```python
# rge: is optional in a runcard -> the default lives HERE, and only here
def produce_rge_matrix(self, coefficients, theory, rge=None, output_path=None):
    if rge is None:
        return None
    ...


# ...so eft_model can require it, and a broken RGE build raises
def produce_eft_model(self, theory, coefficients, rge_matrix, use_quad=False):
    return EFTModel(theory, coefficients, use_quad, rge_matrix)
```

Written the other way round (`produce_eft_model(..., rge_matrix=None)`), a
runcard *with* an `rge:` block whose matrix failed to build silently yields a
chi2 with no RGE running — a wrong likelihood, no error. That was a real bug.
Guard the invariant with a signature test: `tests/test_config.py` pins
`rge_matrix` as having no default for exactly this reason.

`produce_chi2`'s `eft_model=None` / `data=None` is the deliberate exception: an
external-`chi2`-only runcard has no `datasets:`, so `eft_model` genuinely cannot
resolve. It pays for that with an explicit check in `_build_chi2_impl` that
raises when data *is* present but `eft_model` is `None`.

The external likelihoods follow the rule: the chi2
consumers require `ext_chi2_func` (and its `individual_`/`individual_mass_`
variants), and the default lives on the runcard key, `external_chi2=None`,
for which `produce_ext_chi2_func` returns `None`. `load_external_chi2` also
re-raises every failure as a `ValueError` naming the plugin, so a `KeyError`
can never leave it. `tests/test_config.py` pins both signatures.

## `output_path` is an environment value, not a node

`output_path` is a reportengine **`Environment` attribute** — not a runcard key
and not a `produce_`. `smefitApp` sets it from `-o/--output`, but `smefitAPI`
(`smefit/api.py`) constructs `smefitEnvironment()` with no output folder, and
`Environment.ns_dump()` exports only non-`None` attributes, so under the API the
name is **absent from the namespace entirely** and can never be resolved.

Consequences for a `produce_`/`parse_` that takes it:

- Declare it `output_path=None`. Otherwise the node is unresolvable under the
  API and — per the section above — its failure is swallowed by whichever
  consumer has a default.
- If it only drives a **write**, skip the write when it is `None`
  (`produce_rge_matrix` builds the matrix unconditionally and only calls
  `rge_matrix.write(output_path)` when `output_path is not None`).
- If it only supplies a **default for another key**, fall back to `None` so the
  node still resolves, and say in the docstring that the user must then set that
  key explicitly. Both sampler blocks do this for `log_dir`:

  ```python
  reactive_defaults = {
      "log_dir": (
          str(output_path / "ultranest_logs") if output_path is not None else None
      ),
      "resume": False,
      "vectorized": False,
  }
  ```

Actions listed under `actions_:` always run through the CLI, so they may keep
`output_path` required.

## Dynamic dependencies: `@explicit_node`

A plain `produce_X` returns the **value** of `X`, and its dependencies are
fixed: whatever its own signature names, always. An `@explicit_node`-decorated
`produce_X` instead returns a **function**, and reportengine builds the node
from *that* function — resolving its parameters as further graph requirements.
The dependency set is therefore chosen at graph-build time, from the runcard.

The one instance in smefit is `produce_whitening_transformation`
(`smefit/config.py`), dispatching to the workers in `smefit/whitening.py`:

```python
@explicit_node
def produce_whitening_transformation(self, whitening=None):
    if whitening is None:
        return lambda: None  # no deps
    if whitening["shift"] == "gradient_descent":
        return _whitening_gradient_descent_shift  # (chi2, gd_best_fit, whitening)
    return _whitening_baseline_shift  # (chi2, whitening)
```

Only `shift: gradient_descent` pulls `gd_best_fit` into the DAG — and with it
`optimizer` and `gradient_descent_settings`. With a plain `produce_`, every
whitened fit would have to declare a `gradient_descent_settings` block and pay
for a gradient descent it does not use.

Rules:

- **Return a callable, always.** Reportengine calls `inspect.signature` on the
  returned object (`_make_callspec` in `reportengine/resourcebuilder.py`), so
  the "feature disabled" branch must be a zero-argument callable —
  `lambda: None`, never a bare `None`.
- **The workers are plain module-level functions** living next to the feature
  (not in `config.py`), and their parameter names are resource names, resolved
  by the usual rules. Keep them private (`_`-prefixed) so the generated
  reference does not advertise them as actions.
- **It must stay a method on `smefitConfig`.** The dispatch reads parsed
  runcard values (`whitening["shift"]`), which only the config sees; a provider
  function would already be a node and could not rewrite its own edges.
- **Do not call the worker yourself.** Returning `worker(...)` defeats the
  point: the deferral *is* the mechanism.
- **Reach for it only when the alternatives have different dependencies.** Same
  deps, different maths → a plain `produce_` with an `if` is simpler and easier
  to read.
- Document *why* in the method docstring, as the whitening one does — the next
  reader's instinct will be to "simplify" it back into a plain `produce_`.

Machinery, if you need to check behaviour: `explicit_node`/`ExplicitNode` in
`reportengine/configparser.py`, consumed in `ResourceBuilder._process_requirement`
→ `_make_node((name, val.value))` → `_make_callspec`.

## Explicit type annotations and runtime checking

Every function and method in library modules under `smefit/` (excluding
`smefit/scripts/`) must have **explicit parameter and return type annotations**.
This is enforced by `mypy` (`disallow_untyped_defs = true` and
`disallow_incomplete_defs = true` in `pyproject.toml`), run via the `mypy` hook
in `.pre-commit-config.yaml`.

reportengine does not treat annotations as documentation. It runs
`isinstance(value, annotation)` in three places:

- on the input (first parameter after `self`) of every `parse_*` (`_parse_func`
  in `reportengine/configparser.py`);
- while building the graph, on every provider parameter whose value the config
  has **already produced** (`check_types` in `reportengine/resourcebuilder.py`).
  That means runcard keys and `parse_`/`produce_` results such as `prior`,
  `chi2`, `coefficients` and `blackjax_settings`, but not other providers'
  outputs, which do not exist yet at that point;
- on every `@explicit_node` / `ExplicitNode` worker function when it is bound
  into the graph.

Four rules follow for those runtime-checked parameters:

- **Plain runtime-checkable classes only.** `isinstance` rejects parametrised
  generics (`Mapping[str, Any]`, `list[str]`, `Callable[[str], str]`) and
  `typing.Any` with `TypeError`. Write plain classes (`Mapping`, `Sequence`,
  `list`, `dict`, `Callable`, `str | Sequence | None`, `int | float | None`),
  use `object` when any value is accepted, and put the element-type detail in
  the docstring. Return annotations, non-provider helpers, dataclass fields,
  and `produce_*` methods are not `isinstance`-checked and should use full
  parametrised types.
- **No `from __future__ import annotations` in `config.py` or provider
  modules.** PEP 563 turns annotations into strings, which `isinstance` rejects.
- **An `ExplicitNode` resource is an `ExplicitNode` when it is checked.** The
  config's value is the wrapper around the chosen worker; the real value exists
  only after that node runs. Annotate such a parameter with a `TYPE_CHECKING`
  alias that admits `ExplicitNode` at runtime while exposing the resolved type
  to `mypy`:

  ```python
  if TYPE_CHECKING:
      FitNode: TypeAlias = Fit
  else:
      FitNode = Fit | ExplicitNode
  ```

  Use `smefit.whitening.WhitenTransformNode` for `whitening_transformation`,
  `smefit.fit_result.FitNode` for `fit`, and
  `smefit.fisher.AggregateFisherNode` for
  `aggregate_fisher_information_matrices`. Annotating `fit: Fit` or
  `whitening_transformation: WhitenTransform | None` fails with `BadInputType`.
- **Duck-typing in `smefit.utils`.** Because `smefit/utils.py` cannot import
  other `smefit` modules, annotate domain-shaped parameters there with
  `@runtime_checkable` `Protocol` classes rather than adding imports.

Unit tests that call a provider directly skip reportengine's checks, which is
how `Mapping[str, Any]` on `blackjax_fit` broke every `run_blackjax_fit` (issue
#138). `tests/test_app.py` scans every provider, `parse_`, and `ExplicitNode`
worker statically for these rules, and `test_blackjax_fit_graph_resolves` in
`tests/test_blackjax_fit.py` shows how to resolve a target's graph on
`tests/fixtures/` without executing it. Add the same kind of test for a new
action.

## Fanning a node out over a list: `NSList` + `collect`

The other way to make the graph depend on the runcard is to build *many* copies
of a subgraph, one per element of a list. A `produce_` returns an `NSList`
(`reportengine.namespaces`) carrying an `nskey`; reportengine then runs the
dependent nodes once per element, with `nskey` bound to that element in the
namespace. A `collect(...)` at module level gathers the per-element results
back into a plain list.

Two instances, both in `smefit/config.py` + `smefit/chi2_scan.py`:

```python
# config.py — the fan-out point
def produce_individual_fit_coefficients(self, coefficients):
    return NSList(coefficients.free_names, nskey="individual_fit_coefficient")


# chi2_scan.py — the fan-in point
individual_chi2_scans = collect(
    "individual_chi2_scan", ("individual_fit_coefficients",)
)
```

Rules:

- **The `nskey` becomes a resolvable resource name.** Any node under the
  fan-out may take `individual_fit_coefficient` (singular) as a parameter and
  receives the current element. Nodes *outside* the fan-out cannot — asking for
  it there is the "cannot find a way to compute" case.
- **Pass `nskey` as a string literal, in `config.py`.**
  `scripts/generate_skill_reference.py` AST-scans that file for
  `NSList(..., nskey="...")` and excludes the names it finds
  (`_extract_nskeys`) — a computed or imported `nskey`, or one created in
  another module, is invisible to it. This matters because an nskey looks
  exactly like a raw runcard key to the generator (a `produce_` parameter
  satisfied by neither a `parse_` nor a `produce_` — the plural-producer →
  singular-parameter hop happens inside reportengine, not in any signature).
  Missed, it gets published in `runcard-keys.md` as a user-writable key, and
  `validate_runcard.py` stops warning when someone writes it in a runcard.
- **Everything downstream is duplicated, including the expensive parts.** The
  mass scan re-derives `individual_mass_rge_matrix` per scan point on purpose
  (each point *is* a different `init_scale`); make sure that is what you want
  before hanging a node off a fan-out, and say so in the docstring.
- **Name the collected result plural** (`individual_chi2_scans`) and let the
  consuming table/figure action take that. Merging per-element dicts belongs in
  the consumer, not in a shared mutable accumulator.
- Fan-out plus `@figuregen` (`smefit/figures.py`) is the natural pairing for
  per-element plots: yield `(fig, name)` and reportengine writes
  `figures/<action>_<name>.png`.
## List-valued runcard keys: `element_of`

A runcard key that is a **list of independent things** must never be parsed by
a hand-rolled loop. Write the rule for *one* entry and let reportengine
generate the plural:

```python
@element_of("fits")
def parse_fit(self, fit: (str, Mapping)):
    ...
    return Fit.from_folder(path, label=label)
```

`ElementOfResolver` (`reportengine/configparser.py:197`) then synthesises
`parse_fits`, which loops the list and calls `parse_fit` on each element.
Three things come with it that a loop inside a `parse_`/`produce_` pair cannot
have:

- **`fits` becomes a namespace list** — `NSList(..., nskey="fit")`. A provider
  then takes a single `fit` and is run once per entry, instead of taking the
  whole list and looping internally. Two ways to drive it, and the runcard
  picks, not the provider: a runcard names the namespace at the call site
  (`{@with fits@}`…`{@endwith@}` in a report, or `- fits <action>` in
  `actions_`), which is what `plot_posterior_correlations` in
  `smefit/figures.py` relies on; or another *provider* gathers the per-entry
  results with `collect("<provider>", ("fits",))`, the way
  `individual_fit.py` collects over `individual_fit_coefficients`.
- **Type checking, free** — the generated plural is annotated `param: list`, so
  `fits: my_fit` (missing dash) raises `BadInputType` instead of iterating the
  characters of the string. The singular's own annotation checks each element.
- **Per-element traps** — an entry can be `{from_: ...}`, and the singular key
  (`fit:`) works on its own.

Rules:

- **It goes on the singular `parse_`, never on a `produce_`.** A `produce_X`
  only runs when `X` is *absent* from the runcard (`_resolve_key`,
  `reportengine/configparser.py:471`), so a `produce_` named after a key the
  user writes is dead code. Needing a second name for it (`fit_objects`) is the
  symptom that the entry-level work belongs in a parser.
- **What the singular returns is what providers receive.** Return the finished
  object when one entry maps to exactly one thing (`fits` → a `Fit`); return a
  validated spec when several derived resources are built from the same entry,
  and add per-namespace `produce_`s on top.
- **The reference generator keys off `_element_of`.** `collect_config_surface`
  (`scripts/generate_skill_reference.py`) skips names with no source-level
  `def`, so the generated `parse_fits` is invisible to it; the documented key
  comes from `getattr(method, "_element_of", ...)`. Without that the key
  vanishes from `runcard-keys.json` and `validate_runcard.py` reports it as
  unknown in every valid runcard.

Not every list-valued key wants it: `parse_coefficients` stays a whole-dict
parser because `CoefficientGroup` is a cohesive object (ordering, `free_names`,
cross-coefficient constraints), not a bag of independent entries.

## Adding a runcard key

**First ask whether it needs adding at all.** reportengine resolves a
provider's parameters by name, so a keyword parameter with a default is
*already* a runcard key — settable three ways with no configuration code
behind it:

```yaml
cmap: PuOr                                     # top-level key
template_text: |
  {@fits plot_posterior_correlations(cmap="PuOr")@}   # action argument, wins
actions_:
  - fits plot_posterior_correlations(cmap="PuOr")     # the same in actions_
```

That is how `use_quad`, `n_samples`, `seed`, `tol` and the heatmap options
(`cmap`, `value_fmt`, `colorbar` on both figures in `smefit/figures.py`)
work. Prefer it for anything that tunes a provider — above all presentation
— and reach for a settings block only when the extra surface pays for
itself. What it costs you:

- **An argument that is not a parameter is silently ignored.** `_make_callspec`
  (`reportengine/resourcebuilder.py`) matches arguments against the signature
  and drops the rest, so `cmpa="PuOr"` does nothing and says nothing. A
  settings block's `known_keys` would have warned.
- **The name is global.** Two providers with a `cmap` parameter both take the
  same top-level key; only an action argument separates them. Keep names
  specific enough to mean one thing.
- **The same action cannot appear twice with different arguments** — the node
  key is built from the action's name only (`_create_default_key`), so the
  calls collapse onto one output and the first arguments win.
- Anything that must not vary — a colour scale that makes two plots
  comparable, an invariant of the maths — should stay hardcoded rather than
  become a parameter. Being settable is a decision, not a default.

When a block really is warranted (several related keys, validation, defaults
that depend on each other):

1. **A settings block** (`<thing>_settings:`) → add `parse_<thing>_settings`
   to `smefit/config.py`, following `parse_hessian_settings`:
   - a `known_keys = {...}` set literal, then
     `log.warning("Unknown key '%s' in <thing>_settings.", k)` for the rest —
     unknown keys warn, never raise (see the note below), and
   - return a dict built with explicit `settings.get(key, default)` calls.

   Both of those shapes are load-bearing: `scripts/generate_skill_reference.py`
   AST-extracts the `known_keys` literal and the `.get()` defaults to build
   `runcard-keys.md`/`.json`, which is what `validate_runcard.py` checks
   against. Depart from the pattern and the key silently vanishes from the
   documented surface.

2. **A raw scalar** (like `use_quad`) → no parser needed; just take it as a
   provider/`produce_` parameter with a default, as above.

3. **A path** → resolve it through `smefit.paths.resolve_path` so the shareable
   prefix form (`smefit_database/...`, `smefit_results/...`) keeps working; see
   `parse_data_path`. A path the parser only forwards — an `external_chi2` entry
   passes every key but `path` straight to a user-authored constructor — cannot
   be resolved by name at this layer; resolve it in whatever loads the file, as
   `RGEMatrix.read_cache` does for `rg_matrix` (through `RGEMatrix.locate`).

**Unknown keys warn rather than raise** — that is a deliberate
backwards-compatibility choice, and the reason `validate_runcard.py` exists.
Every new key must reach the generated reference (step above) or users get no
protection against misspelling it.

## Adding an action

1. Write the function in the right provider module — `smefit/fit_actions.py`
   for "run a fit and write it", `smefit/utils_actions.py` for other
   side-effecting actions, `smefit/tables.py` / `smefit/figures.py` for report
   output. Keep actions thin: compute in a `produce_`/provider node, and let
   the action print and write (`run_ultranest_fit` is the model). Machinery
   that is neither a node nor tied to one module's nodes — running an
   external tool, a format other outputs could share — goes in a helper module
   outside `smefit_providers`, which the action imports: `write_dataset_table`
   compiles its preview through `smefit/latex_preview.py`, as `tables.py` and
   `figures.py` use `smefit/plot_utils.py`.
2. If the module is new, add it to `smefit_providers` in `smefit/app.py`.
3. Take `output_path` as a parameter if you write files — never construct
   output paths yourself. An action may require it; a `produce_`/`parse_` that
   takes it must default it to `None` (see "`output_path` is an environment
   value, not a node" above).
4. Name it so the generated reference classifies it correctly: the generator
   treats `run_*`, `write_*`, `plot_*`, anything in `smefit.tables` /
   `smefit.figures`, and an explicit allowlist as *runnable actions*, and
   everything else as an internal provider. A new action outside those
   conventions must be added to `EXTRA_ACTION_NAMES` in
   `scripts/generate_skill_reference.py`, or it will be documented as
   "never write this under `actions_:`".
   **A new report table** in `smefit.tables` takes `table` from
   `smefit.latex_tables`, not `reportengine.table`: it writes `<name>.tex`
   beside `<name>.csv`, and `tests/test_tables.py` fails for a table without
   it. Only `dataset_table` opts out (`csv_table`), because its cells are
   markdown links and `write_dataset_table` is its LaTeX form.
5. **A new fit action** must be named `run_<fit type>_fit`, or
   `run_individual_<fit type>_fits` when it fits one coefficient at a time:
   `_parse_fit_action` (`smefit/fit_result.py`) reads the fit type and
   individual-ness straight off the name. That is how a fit loaded from disk
   knows which sampler produced it and how it was driven — the action in
   `input/runcard.yaml` is the only record — so a name outside the convention
   silently leaves `fit_type` unset.
6. **An action that reports on finished fits** takes the `fit` (or `fits`)
   resource, which is how you would write it anyway. `collect_fit_reading_actions`
   (`scripts/generate_skill_reference.py`) reads that parameter name to build
   the `fit_reading_actions` list in `runcard-keys.json`: it is what tells
   `validate_runcard.py` that a `fits:`-only runcard running this action needs
   no `datasets`/`coefficients` of its own.
7. **A node that recomputes something from a loaded fit** (its chi2, its
   predictions at the best fit, …) rebuilds it through the API from
   `fit.rebuild_runcard()` — never by reimplementing the config logic on
   `Fit`. `rebuild_runcard` checks the fit's `input/manifest.json` and raises
   a `ValueError` when a commondata/theory/external chi2 file changed since the
   fit ran — the recomputed quantity would not be the fit's.

   Where recomputing from changed files is still meaningful (a report asking
   how an old fit does on corrected data), accept it through a plain
   `allow_changed_inputs=False` parameter, which makes it a top-level runcard
   key, and pass it on — one key for the whole run, never a per-feature
   sub-key:

   ```python
   def plot_predictions_at_best_fit(fit, allow_changed_inputs=False):
       from smefit.api import smefitAPI  # local: smefit.api imports every provider

       runcard = fit.rebuild_runcard(allow_changed_inputs=allow_changed_inputs)
       model = smefitAPI.eft_model(**runcard)
       ...
   ```

   Where it is not, leave the parameter out: the Bayesian update has none,
   because its prior pairs the stored samples with the rebuilt likelihood,
   which agree only on unchanged files. Only rebuilding is checked: a node
   that reads the stored samples alone needs none of this.

## A fit's setup as a namespace: `fitcontext`

`produce_fitcontext` (`smefit/config.py`) returns the setup keys of a fit
already run (`_FIT_SETUP_KEYS`: datasets, coefficients, paths, covariance
flags, `rge`, `external_chi2`, `bayesian_update`), parsed, plus its stored
best-fit point as `best_fit_point`. A runcard uses it as a namespace —
`- fits::fitcontext pca_spectrum`, `{@with fits::fitcontext@}` — and reportengine
looks a name up in the namespace before building it, so every node under it
rebuilds `chi2`, `datasets_chi2`, `data_groups`, … from the fit's setup.

So a node that should also work on a finished fit needs **no code for it**: do
not give it a `fit` parameter or a fit/runcard dispatch, write it on the setup
keys like any other node. Three rules keep that true:

- **No state on the config outside the namespace.** Under `fits::fitcontext`
  one `smefitConfig` builds the nodes of every fit. A `produce_` caching its
  result on `self` must key the cache on its inputs (`self._cached(resource,
  key, build)`), and a `parse_` must put everything it reads into its return
  value: a value kept on `self` is the first fit's, handed to all the others.
  The setup keys are parsed by a config of their own, so state a `parse_`
  keeps on `self` never reaches this one at all.
- **A node evaluated at the best fit takes `best_fit_point`**, not
  `gd_best_fit`. Outside `fitcontext` the first is the second; under it, it is
  the fit's stored point and no descent runs. Take `gd_best_fit` only when the
  node needs an actual gradient descent, as `hessian_fit` does.
- **A new setup key goes into `_FIT_SETUP_KEYS`**, or under `fitcontext` the
  runcard's value (or the provider default) stands in for the fit's. A key
  saying how to fit (sampler, optimizer, whitening settings) or how to report
  is not a setup key.

## A transformed fit as a namespace: `pcabasis`

`produce_pcabasis` (`smefit/config.py`) is the other direction: where
`fitcontext` keeps `fit` and replaces the setup around it, `pcabasis` replaces
`fit` itself, by the fit rotated into its principal components
(`Fit.in_pca_basis`), and the per-source Fisher matrices, by the same matrices
rotated into those components. Every routine taking either then reports in
that basis, so a transformed view of a fit needs **no second copy of any action** — do not
write a `plot_<basis>_bounds` beside `plot_coefficient_bounds`.

```python
def produce_pcabasis(self, fit, coefficients=None):
    ...
    return {
        "unrotated_fit": fit,
        "fit": ExplicitNode(_fit_in_pca_basis),  # (unrotated_fit, pca)
        # (fisher_information_matrices, data_groups, pca, unrotated_fit)
        "aggregate_fisher_information_matrices": ExplicitNode(_fisher_in_pca_basis),
    }
```

The rotation needs `pca`, a provider, which exists only once the graph runs and
which a `produce_` therefore cannot take. So the namespace holds `fit` as an
`ExplicitNode`, and the node's result replaces it. Rules for a namespace of
this kind:

- **The worker reads the original from the namespace, under another name.**
  reportengine stores a node's result at the outermost namespace holding all of
  its inputs (`_make_callspec`, `reportengine/resourcebuilder.py`). A worker
  closing over `fit` and taking only `pca` is placed in `fitcontext`: its result
  overwrites the `fit` there, and the `ExplicitNode` stays in `pcabasis`, where
  consumers receive it raw (`'ExplicitNode' object has no attribute …`).
  `unrotated_fit`, present only in this namespace, pins the node to it.
- **A worker never takes the name it overrides.** Inside `pcabasis`,
  `aggregate_fisher_information_matrices` *is* the rotation node, so
  `_fisher_in_pca_basis` takes the raw `fisher_information_matrices` and
  `data_groups` and aggregates them itself.
- **Pin with `unrotated_fit` even when the worker does not use it.** All of the
  Fisher worker's real inputs live in `fitcontext`, so without the pin its
  result would overwrite the coefficient-basis matrices there. Pin with
  `unrotated_fit`, not the rotated `fit`: that would make the Fisher depend on
  the posterior samples, and fail for a fit stored without them.
- **The worker is a private module-level function** next to the feature
  (`_fit_in_pca_basis`, `smefit/fit_result.py`; `_fisher_in_pca_basis`,
  `smefit/fisher.py`), annotated with plain runtime-checkable classes, as for
  any `@explicit_node` worker.
- **A consumer annotating `fit: Fit` would fail under it**: the value is an
  `ExplicitNode` when reportengine type-checks (see "Explicit type annotations
  and runtime checking"). Report routines annotate `fit: FitNode` and
  `aggregate_fisher_information_matrices: AggregateFisherNode`.
- **Refuse the namespaces it cannot work in, in the `produce_`.** It takes
  `coefficients=None` only to raise a `ConfigError` when there is no likelihood
  to take the PCA of; left to the graph, that failure is unreadable.
- **Test it through reportengine**, with the consumer resolved in both
  namespaces at once (`tests/test_fitcontext.py`): calling the worker directly
  exercises none of the above.

## Coefficients, priors, external chi2

- **Coefficient sub-keys** are the fields of the `Coefficient` dataclass in
  `smefit/core.py`, passed straight through by `parse_coefficients`. Add a
  field there and it becomes a runcard key automatically — including in the
  generated reference, which introspects the dataclass. Invariants between
  fields belong in `__post_init__`, and must be mirrored in
  `../smefit-runcard/references/coefficients.md` and in
  `validate_runcard.py`'s `check_coefficient`.
- **Priors**: add the distribution class to `_DIST_REGISTRY` in
  `smefit/priors.py`; the constructor signature becomes the required prior
  parameters in the generated `priors.md` and in the validator. Implement all
  of `ppf`, `log_prob`, `sample`, `__str__`, plus the bijector trio
  `to_unconstrained` / `from_unconstrained` / `log_det_jacobian` that gradient
  samplers need — identity is the right answer for any distribution already
  supported on all of R. Keep the log-det in a form that survives the tails
  (`_UniformDist` uses `log_sigmoid(u) + log_sigmoid(-u)` for exactly that
  reason) and make any epsilon dtype-aware: the test suite runs float32, where
  a hardcoded `1e-12` rounds away. The trio is deliberately `@abstractmethod`
  and **must not** gain a default identity implementation: a bounded
  distribution that inherited one would not crash, it would quietly return a
  biased posterior. Add the new distribution to `_CONTRACT_SPECS` in
  `tests/test_priors.py` — a test asserts that dict covers `_DIST_REGISTRY`
  exactly, and the contract tests keyed off it then check round-trip, log-det
  against autodiff, and that the bijector lands inside the support.
- **Adding a joint prior**: subclass `JointPrior`, the ABC that declares what
  samplers consume. Supply the five abstract primitives (`log_prob`, `sample`,
  and the bijector trio `from_unconstrained`/`to_unconstrained`/
  `log_det_jacobian`), pass `param_names` and `prior_specs` up through
  `super().__init__` (the base class owns them, since `param_names` fixes the
  coordinate order of every array the prior returns), and
  `log_prob_unconstrained`/`sample_unconstrained` come derived — do not
  override them. `Prior` lifts the per-parameter trio over its own `dists`;
  `WhitenedToPhysicalPrior` composes the bijector with the affine transform;
  `ExactPosteriorPrior` delegates it to its base prior, since reweighting by a
  likelihood changes the density, not the support. That uniformity is what lets
  `smefit.blackjax_samplers.nuts.run` sample a `bayesian_update`.
  `prior_transform` is the one **optional** capability: UltraNest needs that
  inverse CDF, which a prior known through samples cannot supply, so the base
  class raises `NotImplementedError` with the explanation and the
  `smefit-runcard` validator flags the pairing up front.
- **Building a `Prior` from runcard specs**: use `Prior.from_specs(specs,
  param_names)`, never `Prior(dists, names, specs=...)` with the two paired by
  hand. `dists` and `prior_specs` are two representations of the same prior and
  `prior_specs` is what lands in `fit_results.json`, so a mismatch means a fit
  whose recorded prior is not the one that ran.
- **BlackJAX algorithms**: `blackjax_settings.algorithm` dispatches through
  `_SAMPLER_REGISTRY` in `smefit/blackjax_samplers/__init__.py` — the same
  registry pattern as `_DIST_REGISTRY`, since every algorithm has identical DAG
  dependencies (this is why it is *not* an `@explicit_node`). Each algorithm is
  one module in the package, exposing exactly two names:
  `run(rng_key, prior, log_likelihood, n_samples, settings)` returning a
  `SamplerOutput`, and `SETTINGS`, the frozenset of `blackjax_settings` keys it
  owns. `__init__.py` derives both `_SAMPLER_REGISTRY` and
  `BJ_ALGORITHM_SETTINGS` from the `_ALGORITHM_MODULES` map, so a new algorithm
  is one new module plus one entry there — the two cannot drift apart. Its keys
  still have to be added to the literal `known_keys` set in
  `parse_blackjax_settings`; that set must stay an inline set literal (the
  generator AST-extracts it), and
  `tests/test_config.py::test_parse_blackjax_known_keys_cover_all_algorithm_settings`
  is what keeps it in step with `BJ_ALGORITHM_SETTINGS`. Shared pieces
  (`SamplerOutput`, the `_HealthReport` fail/warn/verdict scaffolding,
  `_write_diagnostics`) live in `_common.py`; per-algorithm diagnostics stay
  with their runner, because no statistic transfers between algorithms. Do not
  register the package in `smefit_providers` — it holds helpers, not nodes.
- **Expression constraints**: functions available inside `expr:` are exactly
  `_EXPR_NAMESPACE` in `smefit/core.py` (JAX-backed, so constraints stay
  differentiable). Adding one there widens the runcard language — update
  `coefficients.md` too.
- **External chi2 modules** must accept `coefficients=` and `rge_dict=` plus
  the runcard's extra keys, and expose `compute_chi2`, `num_data`,
  `param_names`. See `parse_external_chi2` and `smefit/external_chi2.py`.
  `max_scale` is the one key smefit resolves before forwarding (the entry's,
  else the global one, `null` exempting it) and passes only when a cut
  applies, so a module with nothing to cut needs no such argument; a module
  that can be cut takes `max_scale=None` and loads its data through
  `smefitAPI.data`/`smefitAPI.theory` with the cut on its dataset entry, as
  the Drell-Yan modules do, so datasets and modules share one cut rule
  (`produce_scale_masks`) — do not reimplement it with the loader. A cut reaching a constructor without the argument raises
  (`_accepts_max_scale`) — never silently leave a likelihood uncut.
  `path` is required (`parse_external_chi2` raises without it), and any
  failure to import or construct a module, or a built object without a
  callable `compute_chi2` and an integer `num_data` (`_check_interface`),
  is a `ValueError` naming the class, chained to the cause. Keep it that way
  when touching the loader: see "`=None` defaults turn failures silent".

## Keep it JAX-differentiable

`chi2.build_chi2` returns a JAX-differentiable loss, and
`EFTModel.forward_map` is JIT-compiled. Inside anything reachable from them:
no Python branching on traced values, no numpy in the hot path, no in-place
mutation. Precision is set once at startup by `smefitEnvironment`
(`-f32` flag) — never call `jax.config` yourself.

The opposite holds outside the hot path: **per-dataset code stays in NumPy**.
Datasets differ in shape, and eager `jnp` compiles every operation once per
new shape, so a `jnp` slice, product or `inv` in a per-dataset loop costs one
XLA compilation per dataset (hundreds on the full database). `Dataset`,
`Theory`, `data_utils` and the block slicing in `build_datasets_chi2` work on
NumPy arrays; the groups and the final covariance convert to `jnp` once.
Even `jnp.asarray` compiles per new shape, so leave per-dataset blocks that
only feed a jitted function as NumPy: `jit` embeds them as constants.
`tests/test_loading_compilations.py` counts the compilations of loading,
`fit_covmat` and `datasets_chi2` — extend it when you add per-dataset work.

## `smefit.utils` is the bottom of the import graph

`smefit/utils.py` imports nothing from `smefit` — only the standard library,
JAX/numpy and third-party packages. That is what lets any module, including
`core.py`, `priors.py` and `fit_result.py`, do `from smefit.utils import ...`
without a circular import. `tests/test_utils.py::test_utils_imports_no_smefit_module`
enforces it.

- **Put a helper in `utils.py`** when it works on plain values and arrays, or
  only duck-types a smefit object by its attributes (`resolve_posterior` takes
  anything with `.resolve` and `.names`; it never imports `CoefficientGroup`).
- **Put it next to its domain object** as soon as it needs to import one —
  a `Fit`, a `Prior`, a `CoefficientGroup` used for more than a type hint. The
  Bayesian-update prior builder needs `Fit` and the prior classes, so it lives
  in `smefit/bayesian_update.py`, not `utils.py`. If the only smefit import
  would be for an annotation, use a `@runtime_checkable` `Protocol` rather than
  add the import.
- Do not reach for a function-local import to sneak a smefit module into
  `utils.py`: it hides the cycle instead of removing it, and the test above
  rejects it anyway.

`utils.py` is also a provider module (it is in `smefit_providers`, for
`chi2_timing`), so the rule applies to actions
added there too: an action that needs domain imports goes in
`smefit/utils_actions.py`.

## After the change

1. **Tests** — mirror the module: `smefit/<mod>.py` → `tests/test_<mod>.py`.
   Config surface goes in `tests/test_config.py`; use `tests/fixtures/`
   (`TESTDATA`) rather than the real database, and mark anything that calls a
   real sampler or RGE evolution `@pytest.mark.slow`. A new action also gets a
   test that resolves its graph through reportengine (see "Type annotations
   are checked at runtime"), since calling the provider directly skips the
   framework's checks.
   ```bash
   pytest -m "not slow"
   ```
2. **Regenerate the skill references** whenever the user-facing surface
   changed (a runcard key, an action, a prior, a coefficient field, a
   template):
   ```bash
   python scripts/generate_skill_reference.py
   pytest tests/test_skill_scripts.py -q
   ```
   CI (`.github/workflows/skills.yml`) fails if the committed files are stale.
   Hand-written skill files it cannot generate — `coefficients.md`,
   `recipes.md`, `troubleshooting.md`, `output-layout.md` — are yours to update
   in the same commit.
3. **Formatting and type checking**: `pre-commit run --all-files` (includes
   `mypy` over library modules under `smefit/`).

## When reportengine will not resolve something

- *"cannot find a way to compute `X`"* — no `parse_X`, no `produce_X`, and no
  provider named `X`; usually a typo in a parameter name, or a provider module
  missing from `smefit_providers`.
- *An action silently does nothing* — it was resolved as a value, not run;
  check it is in a module listed in `smefit_providers`.
- *A settings block is ignored* — the runcard key and the `parse_` suffix must
  match exactly (`ultranest_settings` ↔ `parse_ultranest_settings`).
- *A resource is demanded that the runcard never asked for* (e.g. a fit without
  `gradient_descent_settings` complaining about it) — follow the
  `@explicit_node` dispatch: the branch taken decides the dependencies.
- *`isinstance() argument 2 cannot be a parameterized generic`* or
  *`BadInputType` … `ExplicitNode`* before anything runs — an annotation
  reportengine checks at runtime; see "Type annotations are checked at runtime".
- *A runcard key appears to be ignored, with no error* — a consumer's `=None`
  default swallowed the resolution failure. Re-run at debug log level and look
  for `Can't satisfy production rule for X`, then fix the signature rather than
  the symptom (see "`=None` defaults turn failures silent").
- Runtime symptoms of a *user's* fit (not the code) belong to the
  `smefit-analysis` skill's `references/troubleshooting.md` and the
  `smefit-fit-doctor` agent.
