# AGENTS.md — khai_data_services (GitLab khai/tao-data-services)

## Repository responsibility

Own the data gear's ops: the `khai.stacks` ops plug-in `khai_data_services.ops` (the data stack —
model-free: gap analysis, mining, the accumulated selection, augmentation, generation,
auto-labeling, verification, dataset services), and the gear's rules `khai_data_services.gear`:
its declarations, its decisions (routing, iteration settings, failure modes), the layouts of
its `route` and `mine` steps, the seeds of a hybrid mining round and the gear's part of a stage
result, which the plug-in registers and a `decide` Job runs. tao-khai carries no
copy of these rules: its engine sends decide Jobs and reads `layout` and `components.yaml`.
This folder is both the project root (the `khai-data-services` distribution) and the import package
`khai_data_services`; TAO's code and root files elsewhere in the repository are untouched and
nothing here imports `nvidia_tao_*`. Shared contracts live in tao-khai's `khai.core.cv`; the runner
framework in `khai.harness.cv`; the operation runtime in `khai.op`.

## The folder's parts

| path | what |
|---|---|
| `ops/` | the `khai.stacks` "data" plug-in: `modules.py` (the names of the stack's four modules, which the methods' base classes declare and tao-khai does not list), the file-reading operations (`flows.py`, `select.py`; `select.py` also holds the `select` Job's component a step graph names), services, components, methods, task analyzers, dataset importers; runs in the data container |
| `gear/` | the gear's declarations (`gear.yaml`, `steps.yaml`, `components.yaml`, `workflows/`); `decisions/`: the rules, the `route` / `mine` layouts (`data.route.layout`, `data.mine.layout`; the mine layout of a neighbour-selector site also returns `prepare`, the `check_embeddings` Job the engine runs before it lays out the entries), the seeds of a hybrid mining round (`data.mine.seeds`) and the stage result the DEFT workflows name (`data.result`), pure functions (JSON in, JSON out) with their input and output schemas; `mining.py` (the site's mining method as the rules read it) and `report.py` (the DEFT history, the gear's part of a stage result); `names.py`: the gear's own names tao-khai does not list (its stop causes, whose contract reasons `gear.yaml` `stops` declares, and its own operations) and `decisions/answers.py`: the models of its decision points' answers |
| `contracts.py` | the gear's request/result classes, including mining results, gap reports, analyzer results and pool checks; `gear/components.yaml` declares the analyzer with `bound: model` and the pool check as a site component. The shared prediction-to-analysis request (`AnalysisRequest` and nested types) and selection-to-training result (`Selection`) stay in core because model-operation schemas embed them too |
| `.agents/skills/khai-data-gear/` | the gear's SKILL.md and `references/ops.yaml` (agent-facing, not packaged) |
| `tests/` | `ops/` suites, `gear/` suites (the decisions, the layouts against what tao-khai's Python builders recorded before they left tao-khai: `fixtures/coded_layouts.json`, recorded by `fixtures/make_coded_layouts.py`; the declarations against tao-khai's checker, `scripts/make_declarations.py` which generates the schemas the YAML files carry, `fixtures/result_cases.json`: what tao-khai's result function returned, recorded by `fixtures/make_result_cases.py`) and the cross-gear import check |
| `docs/`, `docker/` | the mining notes; the data container image |

## Import rules

Analyzer settings are the adjacent `ops/tasks/<category>/<task>/gap_analysis.yaml`, packaged with
the distribution and loaded by `ops/tasks/settings.py`. Shared core task profiles carry no analyzer
thresholds or failure vocabulary. The declaring image publishes them in `capabilities.task_analyzers`.
`scripts/make_declarations.py` also generates `gear/schemas.yaml` for the versioned gap report and
mining result; their public IDs and schema bodies must remain stable.

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_data_services.ops` | the data container | `khai.core.cv`, `khai.op`, `khai_data_services.contracts` | `khai.harness` (the gear rules), `khai_pytorch`, `khai_deploy`, torch and friends | `khai-data-services[ops]` | `khai.stacks` "data" |

| `khai_data_services.contracts` | everywhere | `khai.core`, pydantic | `ops`, `gear`, `khai.op`, `khai.harness`, other gears | `khai-data-services` | imported by `ops`, `gear` and the generator of the declarations |
| `khai_data_services.gear` | the data container, in a `decide` Job | the standard library, `khai.core`, its own package, `khai_data_services.contracts` | `khai.harness`, `khai.op`, `ops`, other gears, any third-party library | `khai-data-services` | `Registries.decisions` (filled by `ops/plugin.py`, the one ops module that imports `gear.decisions`) |

- The plug-in declares its khai API majors as `khai_api={"op": <khai.op.api major>, "core": <khai.core.cv.api major>}` on the `StackPlugin` in `ops/plugin.py`; `plugins.active()` refuses a plug-in that declares none or the wrong majors — bump the declaration with the API the plug-in builds against.
- An op decides nothing from its own defaults: every decision value arrives in the Job.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds.
- The data ops are model-free: none takes a model pack. What only a model can do (`predict`, `infer`, `embed`,
  `score`) runs in the model's container and saves a file.
- Gears exchange files, not imports: `analyze` reads the measurements `predict` saved, `pseudo_label` the
  predictions `infer` saved, `mine` the gap report and the embeddings `embed` saved (`khai.op.embeddings`) or,
  for hybrid mining (`select`), the mining scores `score` saved (`khai.op.mining`).

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` plus this project editable in `.venv`: the `khai` requirement is the Makefile's `KHAI_SPEC` — the editable sibling `-e $(TAO_KHAI)/khai[op]` (default `../tao-khai`) when its `pyproject.toml` is there, else `khai[op]@git+…tao-khai.git@$(KHAI_REF)` (`KHAI_REF ?= khai`); `KHAI_SPEC='dist/khai-<version>-py3-none-any.whl[op]'` installs a built wheel and `KHAI_INDEX_URL` adds `--extra-index-url`.  `make test` runs
the suites (no PyTorch); `make lint` runs lint-imports; `make wheels` builds the wheels in place, from the
checkout (with uv, or `python3.12` and pip when uv is missing); `make image` builds the container from the
`dist/` wheels and fails unless every module imports in it (`make image-check` checks an image alone).
