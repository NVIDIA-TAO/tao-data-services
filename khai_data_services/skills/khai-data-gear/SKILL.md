---
name: khai-data-gear
description: Use when running or debugging the data gear's ops in the data container (gap analysis, mining by embeddings, the dataset checks) - which KHAI step starts each op, where it runs, and what is not built yet.
---

# The data gear, ops of the data container

The data gear is DEFT: a loop that improves a model with better data. The loop itself is KHAI's. This package holds
only the ops that its steps start in the data container. A step is a step card in KHAI, and a gear is a workflow file
made of such steps:

| What | Where (tao-core) |
|---|---|
| What DEFT is, its rules, and its ready workflow file | `khai/skills/data-gear/` |
| Each step: its card (`skill.yaml`) and its text (`SKILL.md`) | `khai/skills/data-gear/*/` |
| The rules that decide in the host (routes, the best checkpoint, the rows so far) | `scripts/` in `khai/skills/data-gear/route/`, `data-gear/keep-best/` and `data-gear/train/` |
| The engine that runs a workflow file | `khai/harness/workflow/`, `docs/harness/workflow-engine.md` |

Change a rule or the order of the steps there, not here.

## The ops

`references/ops.yaml` lists the ops with their inputs, outputs and methods, and names the step cards that start each
one. `tests/gear/test_ops_yaml.py` keeps it equal to the cards.

| Op | What it does | Started by |
|---|---|---|
| `analyze` | Finds the failures with the task's gap analyzer, from the predictions that the evaluation saved. No model is loaded. | `data-gear/analyze` |
| `mine` | Selects pool samples near the failures. This image has the neighbour selector (`select.annotated.embedding-neighbors`). | `data-gear/mine`, which runs `mine.<model>` in the PyTorch image |
| `profile` | Counts the pool samples not trained on yet. | no step now |
| `check_embeddings` | Checks that every query and pool sample has an embedding in the policy's space. | no step now |

The dataset services (`probe`, `snapshot`, `check_disjoint`) also run in this image. KHAI's `data-gear/data` steps start them.

## Not used or not built yet

KHAI has no step for `augment`, `auto_label` and `verify`. `augment.guided_augment` works, but nothing starts it. The
methods of the other two, and `synthetic.copy_paste`, are skeletons that fail with `not_implemented`. Synthetic data
comes from `generate` in the PyTorch image (KHAI's skill `data-gear/generate`).

## Where the ops run

`profile`, `analyze`, `check_embeddings` and `mine` with the neighbour selector are model-free: they run in any
container whose active stacks include `data`. `mine.<model>` runs the bound model, so that Job needs a container that
also has the model's pack (the PyTorch container, stacks `model,data`). In a data-only container it fails with
`model_not_in_image`.
