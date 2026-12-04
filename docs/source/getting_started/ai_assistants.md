# Using SMEFiT with an AI assistant

The repository ships instructions that teach an AI coding assistant how
SMEFiT works: which datasets exist, what every runcard key means, how to run a
fit and read the result. With them you can set up and run an analysis by
describing it in plain language, instead of learning the YAML format and the
command line first. You still have to make the physics decisions. The assistant
handles the mechanics.

The instructions are written as [Agent Skills](https://agentskills.io), an
open format read by Claude Code, OpenAI Codex CLI and Gemini CLI. They live in
`.agents/skills/` and are picked up automatically when the assistant is started
inside the repository with the conda environment active:

```bash
cd new_smefit
conda activate new_smefit
claude          # or: codex  /  gemini
```

| Skill | What it covers |
|---|---|
| `smefit-runcard` | writing and validating runcards: keys, coefficients, priors, settings blocks |
| `smefit-datasets` | finding datasets, operators and external likelihoods in `smefit_database` |
| `smefit-analysis` | running fits, reading the output, reports, Fisher information, troubleshooting |
| `smefit-dev` | extending SMEFiT itself: new nodes, runcard keys, actions, priors |
| `smefit-server` | the server and registry infrastructure |

Typical requests:

> Which datasets are available for top-quark pair production, and which
> operators do they constrain?
>
> Build me a runcard that fits `OtG` and `OtW` to the ATLAS and CMS top-pair
> data at NLO, including quadratic terms.
>
> My fit has been running for two hours and seems stuck.

The skills read the same auto-generated references this documentation
includes ([](../reference/runcard_keys.md), [](../reference/actions.md)), so
they stay in sync with the code. The `README.md` of the repository has the full
guide: which tools work, installing the skills for your user account, and
troubleshooting.
