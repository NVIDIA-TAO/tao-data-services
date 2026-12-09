---
name: khai-data-gear
description: Use when running or debugging the data gear (the DEFT loop that improves a model with better data) - which workflow to pick, what each step does, where the loop stops and what it asks.
---

# The data gear

The data gear improves the bound model with better data: it evaluates on the proxy set, finds the failures, mines
pool samples near them, fine-tunes on everything mined so far and keeps the better checkpoint. The gear's rules —
the step builders and the decisions — are khai's (tao-khai `khai/harness/cv/runner/gears/data_gear/`); this package
holds the ops they start. A rule decides from numbers and metadata only; every step
that touches data or a model is one Job in an operation container.

## Workflow

The workflows are configuration files in khai, `khai/core/cv/workflows/data_gear/`:

| Workflow | State |
|---|---|
| `deft_mining.yaml` | Builds and runs. Use this one. |
| `deft.yaml` | Does not build yet: it also uses `augment`, `generate`, `auto_label` and `verify`, which are not built. |

One run is a baseline (`evaluate`, `check`) and up to `iterations` rounds. A round of `deft_mining` is:
`check_pool` → `predict` → `analyze` → `route` → `mine` → `train` → `evaluate` → `keep_best` → `check`.
`evaluate`, `predict`, `train` and `keep_best` are common steps of the harness, not of this package.
Required setting: `selection_policy`. Optional: `iterations`, `epochs`, `deployment`, `routed_kinds`.

## Steps of this package

| Step | What it does | Runs | Component | Op | Stops the loop when |
|---|---|---|---|---|---|
| `check_pool` | Counts the pool samples not trained on yet. | Job | `inspect.pool.remaining` | `profile` | the count is 0: `annotated_pool_exhausted` |
| `analyze` | Finds the failures with the task's gap analyzer, from the predictions `predict` saved. No model is loaded. | Job | the bound model's analyzer, `analyze.<model>.<task>` | `analyze` | never |
| `route` | First settles the iteration's settings (a step `<id>_settings`, component `decide.iteration.settings`), then routes each failure kind to the mining fix. | in-process | `route.failures` | none | the routing needs review: `routing_requires_review`; there is nothing to fix: `no_proxy_failures` |
| `mine` | Selects pool samples near the failures with the site's mining method, never from the held-out roles and never a sample already trained on. | Job | `select.annotated.embedding-neighbors` (neighbour selector), or `mine.<model>` (hybrid mining: the bound model mines) | `mine` | it selects nothing: `no_unused_training_candidates` |
| `check` | The KPI and configuration checker on the latest evaluation: picks the next branch (data gear, model gear, stop). | in-process | `decide.branch.kpi-config` | none | the verdict has a cause; that cause is the run's outcome |

Two more things this package adds to a run:

- Before any Job, `mine` with the neighbour selector checks that every query and pool sample has an embedding in
  the policy's space (a `check_embeddings` Job). Hybrid mining needs none.
- `mine` makes the common `train` step train on every sample mined so far: a step `<train id>_accumulate`
  (component `select.accumulated`, in-process) joins the earlier iterations' selections with this one's.

## Decisions

Each decision point has a coded default, so a run without an agent answers itself.

| Decision point | Decides | Coded default | Parks to ask when |
|---|---|---|---|
| `routing` | Which path each failure kind takes. | `default_routes`: every kind takes the first path the workflow configures. Today that is mining. | the run's answerer is not the policy: `route` then always parks on a `routing` decision |
| `iteration_settings` | The iteration's mining parameters and, for a model that accepts an epoch count, its training epochs. | `keep_previous`: the previous iteration's settings, or the workflow's in the first iteration. | the run's answerer is not the policy |
| `failure_modes` | The failure modes and root causes read from the gap report. | `failure_modes`: one mode per ranked failure group, root cause `unmapped_failure`. A skeleton: no step uses it yet. | never |

An answer is checked against the same rules: a route must be a configured path for a reported kind, and iteration
settings must stay inside the mining method's parameter contract and keep its pinned fields.

## What is asked

Only when the run's answerer decides (not the policy):

- `routing`: for each reported failure kind, one of the configured paths.
- `iteration_settings`: the mining parameters and the epochs of this iteration. The evidence given is the latest
  and the accepted evaluation's metrics, each iteration's kept flag, the previous iteration's mined count and the
  gap report's failure shares.

With the policy as answerer nothing is asked. A failure kind that no rule routes then ends the loop with
`routing_requires_review`.

## Not built yet

Building a workflow that uses one of these fails with `not_implemented`, naming the step:

| Step | What it still needs |
|---|---|
| `augment` | the mining & augmentation path needs `augment.guided_augment` and its component |
| `generate` | the data generation path needs a qualified synthetic-data component |
| `auto_label` | labelling each path's output needs a labeler component |
| `verify` | VLM verification needs `verify.vlm_verify` and its component |

## Where the ops run

`profile`, `analyze`, `check_embeddings` and `mine` with the neighbour selector are model-free: they run in any
container whose active stacks include `data`. Hybrid mining runs the bound model, so that `mine` Job needs a
container that also has the model's pack (the PyTorch container, stacks `model,data`); in a data-only container
it fails with `model_not_in_image`. `ops.yaml` lists the ops this package starts.
