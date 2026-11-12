# Where the code in `khai_data_services/` came from

This folder is the KHAI part of this repository. TAO's own code is not changed, and neither side
imports the other. The code was moved and renamed from the repositories below; behaviour is unchanged.

| Folder | Holds | From |
|---|---|---|
| `gear/` | The data gear's steps and decisions (agent side) | khai-harness `cv/runner/gears/data_gear/`, `runner/selections.py` |
| `ops/` | Data methods, dataset importers, mining, pool and dataset services, gap analysis (op side; no model) | khai-cv `data_gear/`, `datasets/`, `core/components/data_enhancer.py` and `gap_analyzer.py`, `core/runtime/` `mining`, `pool`, `services`, `analysis`, the task gap analyzers, the dataset services of `core/datasets.py` |
| `skills/khai-data-gear/` | The gear's skill and its list of ops | new |
| `tests/gear/`, `tests/ops/` | The tests of the two parts | the same repositories' tests |
| `docker/` | The data op image (slim Python base) | new |

Sources: khai-cv `120c0ee`, khai-harness `9be804b`, khai-core `e01007e`.

## Names

| Before | Now |
|---|---|
| `khai_cv` modules of this gear | `khai_data_services.ops` |
| The gear's folder under `khai_harness.cv.runner.gears` | `khai_data_services.gear` |
| Shared code: `khai_core.cv`, `khai_harness.cv`, the op service of `khai_cv` | `khai.core.cv`, `khai.harness.cv`, `khai.op` (the `khai` distribution in tao-core) |

The distribution is `khai-data-services`. It is found through entry points: `khai.gears` (agent side),
`khai.stacks` (op side).

## Notes

- tao-core is this repository's `tao-core` submodule, pinned to khai/tao-khai. Until `khai` is published
  as a package, `make dev`, `make wheels` and `make image` read it from there (`TAO_CORE`, default `../tao-core`).
- The image is `khai-data:dev`. It installs wheels only.
