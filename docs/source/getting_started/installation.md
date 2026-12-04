# Installation

SMEFiT requires Python 3.14 or later. It is not yet released on PyPI, so it
is installed from a clone of the repository.

```bash
git clone https://github.com/LucaMantani/new_smefit.git
cd new_smefit

conda create -n new_smefit python=3.14
conda activate new_smefit
pip install -e .
```

The editable install (`-e`) puts the `smefit` command and the server commands
(`smefit_setup_local`, `smefit_ls`, `smefit_get`, …) on your path, and picks up
changes to the code without reinstalling. The Python dependencies, including JAX, UltraNest,
BlackJAX and reportengine, come with it.

The next step is to tell SMEFiT where the datasets live. See [](local_setup.md).

## GPU support

SMEFiT runs on the CPU by default. Every likelihood is a JAX function, so it
runs on a GPU without changes once a CUDA-enabled JAX is installed:

```bash
pip install -U "jax[cuda12]"
```

If no GPU is found, JAX falls back to the CPU.

## Development install

To work on the code itself, also install the development tooling:

```bash
conda install pre-commit pandoc
pre-commit install
```

The test suite runs with `pytest`. The slow tests call real samplers or RGE
evolution, and `pytest -m "not slow"` skips them. Formatting and linting run with
`pre-commit run --all-files`.

## Building this documentation

```bash
pip install -e ".[docs]"
cd docs
make html      # output in docs/build/html
make server    # serve it on http://127.0.0.1:8000
```

The API pages are regenerated from the package at every build. The reference
pages for runcard keys, actions and priors are pulled in from the files that
`scripts/generate_skill_reference.py` writes, so they always match the code.
