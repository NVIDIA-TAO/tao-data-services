# khai-data-services

The KHAI data gear's ops: the `data` stack plug-in — gap analysis, mining, augmentation,
generation, auto-labeling, verification and the dataset services. The data gear's steps and
decisions are khai's own: the step cards and the workflow file in `khai/skills/data-gear/`, and
`khai.harness.cv.deft`, in tao-khai.

- `ops/` runs in the data container: it may import `khai.core.cv` and `khai.op`; never
  `khai.harness`, another gear package or PyTorch — the data ops are model-free.

`lint-imports` keeps the contract (see `pyproject.toml`); `tests/ops/test_imports.py` keeps
`khai.harness` out.

```bash
make dev          # editable khai[op] from the tao-core submodule (TAO_CORE, default ../tao-core)
                  # plus this project — in a fresh clone run `git submodule update --init tao-core` first
make test         # pytest tests (ops + ops.yaml against khai's data gear — no PyTorch)
make lint         # lint-imports
make wheels       # build dist/*.whl in place (this repo, khai), with uv or else python3.12 and pip
make image        # docker build khai-data:dev from the wheels, then image-check it (needs Docker)
make image-check  # every module of the image must import in it (KHAI_DATA_IMAGE, default khai-data:dev)
```

For mining commands and configuration, see [image mining](docs/mining.md) and [NV PAS mining and DEFT replay](docs/tasks/embedding/retrieval/pas.md).
