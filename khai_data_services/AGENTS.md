# AGENTS.md — khai_data_services (GitHub NVIDIA-TAO/tao-data-services)

## Repository responsibility

Own the data gear's ops: the `khai.stacks` ops plug-in `khai_data_services.ops` (the data stack —
model-free: gap analysis, mining, augmentation, generation, auto-labeling, verification, dataset
services). The data gear's steps and decisions are khai's (tao-khai
`khai/skills/deft*/`, `khai/harness/cv/deft/`); change them there.
This folder is both the project root (the `khai-data-services` distribution) and the import package
`khai_data_services`; TAO's code and root files elsewhere in the repository are untouched and
nothing here imports `nvidia_tao_*`. Shared contracts live in tao-core's `khai.core.cv`; the runner
framework in `khai.harness.cv`; the operation runtime in `khai.op`.

## The folder's parts

| path | what |
|---|---|
| `ops/` | the `khai.stacks` "data" plug-in: flows, services, components, methods, task analyzers, dataset importers; runs in the data container |
| `skills/khai-data-gear/` | the gear's SKILL.md and `references/ops.yaml`, shipped as package data |
| `tests/` | `ops/` suites, `gear/test_ops_yaml.py` (ops.yaml against khai's data gear builders) and the cross-gear import check |
| `docs/`, `docker/` | the mining notes; the data container image |

## Import rules

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_data_services.ops` | the data container | `khai.core.cv`, `khai.op` | `khai.harness` (the gear rules), `khai_pytorch`, `khai_deploy`, torch and friends | `khai-data-services[ops]` | `khai.stacks` "data" |

- An op decides nothing from its own defaults: every decision value arrives in the Job.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds.
- The data ops are model-free: a Job that needs a model pack runs in the PyTorch container.

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` editable from the `tao-core` submodule `$(TAO_CORE)` (default
`../tao-core`, its `khai/` folder is the `khai` project) plus this project editable; `make test` runs
the suites (no PyTorch); `make lint` runs lint-imports; `make wheels` builds the wheels in place, from the
checkout (with uv, or `python3.12` and pip when uv is missing); `make image` builds the container from the
`dist/` wheels and fails unless every module imports in it (`make image-check` checks an image alone).

## Licences

- Every `.py` and `.sh` file starts with the SPDX header (`# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.` and `# SPDX-License-Identifier: Apache-2.0`), after any shebang. Files with their own third-party or full-text licence header keep it.
- Add a third-party dependency only if it is under Apache-2.0, MIT or BSD; ask before adding one under any other licence.
