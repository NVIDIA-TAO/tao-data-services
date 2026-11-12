# AGENTS.md — khai_data_services (GitLab khai/tao-data-services)

## Repository responsibility

Own the data gear: the `khai.gears` package `khai_data_services.gear` (the data gear's steps and
decisions) and the `khai.stacks` ops plug-in `khai_data_services.ops` (the data stack — model-free:
gap analysis, mining, augmentation, generation, auto-labeling, verification, dataset services).
This folder is both the project root (the `khai-data-services` distribution) and the import package
`khai_data_services`; TAO's code and root files elsewhere in the repository are untouched and
nothing here imports `nvidia_tao_*`. Shared contracts live in tao-core's `khai.core.cv`; the runner
framework in `khai.harness.cv`; the operation runtime in `khai.op`.

## The folder's parts

| path | what |
|---|---|
| `gear/` | the `khai.gears` "data_gear" package: step builders and decisions, runs on the agent host |
| `ops/` | the `khai.stacks` "data" plug-in: flows, services, components, methods, task analyzers, dataset importers; runs in the data container |
| `skills/khai-data-gear/` | the gear's SKILL.md and `references/ops.yaml`, shipped as package data |
| `tests/` | `gear/`, `ops/` suites and the cross-gear import check |
| `docs/`, `docker/` | the mining notes; the data container image |

## Import rules

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_data_services.gear` | the agent host | `khai.core.cv`, `khai.harness.cv.documents`, `khai.harness.cv.errors`, `khai.harness.cv.runner.engine` (and `.components`), `khai.harness.cv.registries.packaged`, `khai.harness.cv.runner.gears.common`, `khai.harness.cv.runner.mining` (steps.py and decisions/iteration.py only) | `ops`, `khai.op`, other gear packages, NumPy, PyTorch, PIL, SciPy, cv2 | `khai-data-services[gear]` | `khai.gears` "data_gear" |
| `khai_data_services.ops` | the data container | `khai.core.cv`, `khai.op` | `gear`, `khai.harness`, `khai_pytorch`, `khai_deploy`, torch and friends | `khai-data-services[ops]` | `khai.stacks` "data" |

- An op decides nothing from its own defaults: every decision value arrives in the Job.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds.
- The data ops are model-free: a Job that needs a model pack runs in the PyTorch container.

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` editable from the sibling tao-khai checkout `$(TAO_CORE)` (default
`../../tao-khai`, its `khai/` folder is the `khai` project) plus this project editable; `make test` runs
the suites (no PyTorch); `make lint` runs lint-imports; `make image` builds the container from the
`dist/` wheels.
