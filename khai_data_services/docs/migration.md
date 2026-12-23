# Where the code in `khai_data_services/` came from

This folder is the KHAI part of this repository. TAO's own code is not changed, and neither side
imports the other. The code was moved and renamed from the repositories below; behaviour is unchanged.

| Folder | Holds | From |
|---|---|---|
| `ops/` | Data methods, dataset importers, mining, pool and dataset services, gap analysis (op side; no model) | khai-cv `data_gear/`, `datasets/`, `core/components/data_enhancer.py` and `gap_analyzer.py`, `core/runtime/` `mining`, `pool`, `services`, `analysis`, the task gap analyzers, the dataset services of `core/datasets.py` |
| `.agents/skills/khai-data-gear/` | The gear's skill and its list of ops | new |
| `tests/gear/test_ops_yaml.py`, `tests/ops/` | ops.yaml against khai's data gear builders; the ops' tests | the same repositories' tests |
| `docker/` | The data op image (slim Python base) | new |

Sources: khai-cv `120c0ee`, khai-harness `9be804b`, khai-core `e01007e`.

## Names

| Before | Now |
|---|---|
| `khai_cv` modules of this gear | `khai_data_services.ops` |
| Shared code: `khai_core.cv`, `khai_harness.cv`, the op service of `khai_cv` | `khai.core.cv`, `khai.harness.cv`, `khai.op` (the `khai` distribution in tao-khai) |

The distribution is `khai-data-services`. It is found through the `khai.stacks` entry point (op
side). The data gear's steps and decisions, once `khai_data_services.gear`, moved back to khai
(`khai.harness.cv.runner.gears.data_gear`), so the host needs no install of this repository.

## Notes

- tao-khai is this repository's `tao-core` submodule, pinned to khai/tao-khai. Until `khai` is published
  as a package, `make dev`, `make wheels` and `make image` read it from there (`TAO_KHAI`, default `../tao-khai`).
- The image is `khai-data:dev`. It installs wheels only.
