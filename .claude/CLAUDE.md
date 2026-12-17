# Project notes

## What this is

This is a fork `crps-random-forest`, a CRPS-splitting random forest regressor.
The creator of the package maintains the original repository, but may have
limited time to work on this project. Assume the user is the only person working
on this fork.

In general, the user wants be closely involved with the code you write. Always
err on the side of writing less and asking for further directions.

## Current direction

We are rewriting the package and adding features:

- Add a boosted-forest equivalent of the existing random forest model.
- Move to relying on XGBoost under the hood.

Most of the source code is expected to change substantially, so don't treat the
current architecture as frozen. The user will explain the technical details separately.

There flexibility to break the API at this stage.

## Naming (subject to change)

- The user may propose renaming the package to `crps-forests`, and has named the
  fork accordingly, but this change has not been agreed upon by the team yet.
- The plan is to make the decision once a branch has the new architectures
  implemented, profiled and tested.
- **Leave the project names in `pyproject.toml` alone for now.** Make the rename
  last, as its own commit or PR.
- `crps-forests` was available on PyPI when the user checked (December 2026).
- If the distribution name changes, the entry under `[tool.pixi.pypi-dependencies]` must change with it.

## Git workflow

- The fork's `main` is the version the user actually uses.
- Do each reviewable piece on a feature branch. The user will open PRs to the
  original repo's `main` from that branch, not from the fork's `main`.
- Push the feature branch before merging it into `main`. Put review fixes on the
  feature branch, then merge it again.
- If a branch builds on work that is not yet merged upstream, say so in the PR.
- Code used elsewhere should be installed from the fork at a tag or commit hash.
- In general, the user should be the one to take Git actions, but you may suggest
  what actions are in order following these guidelines.

## Environment

- The user manages the environment with `pixi`, configured in `pyproject.toml`.
- Run tests with `pixi run test`.
- CI (`.github/workflows/tests.yml`) tests Python 3.10 to 3.13 using `pip`, not `pixi`.
- It is fine for the pixi configuration to reach the original repository through a later PR.
