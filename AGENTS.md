# Working agreements

Notes for anyone, human or coding agent, who changes this repository.

## Commands

```bash
python -m pip install -e ".[dev,tokens]"
python -m pytest -q                 # torch-dependent tests skip without the training stack
ruff check src scripts tests
mypy
```

## Code

- The library (`src/coding_agent_rl`) depends only on the standard library. Tokenizers and the training stack are optional extras, imported where they are used.
- Validate at external boundaries (model endpoints, manifests, saved artifacts) and keep internal contracts typed. No broad exception handling, silent fallbacks or speculative compatibility layers.
- Every behaviour change comes with a test. Numerical changes to training code are checked against a reference computation on a tiny CPU model.
- `zip` is always `strict=True`.

## Experiments

- Training and model evaluation run on the GPU host only, never as part of the test suite. Development machines run CPU checks and analysis of saved artifacts.
- Freeze the question, the decision rule and the budget in `docs/EXPERIMENT_*.md` before a run. Append results afterwards; never edit a frozen rule. Correct mistakes with a dated note.
- Do not modify archived experiment data under `docs/data/`. Add new files next to it.

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for the full workflow.
