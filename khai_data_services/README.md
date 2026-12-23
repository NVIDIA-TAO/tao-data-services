# khai-data-services

The KHAI data gear's ops: the `data` stack plug-in — gap analysis, mining, augmentation,
generation, auto-labeling, verification and the dataset services — and the gear's declarations
and rules (`gear/`: `gear.yaml`, `steps.yaml`, `components.yaml`, `workflows/` and `decisions/`,
which a `decide` Job runs). `contracts.py` holds the request and result classes of the gear's
own components (routing, the pool selection). tao-khai carries no rule, contract class or name
of this gear: its modules (`ops/modules.py`), its component kinds and its own names
(`gear/names.py`) are text here.

- `ops/` runs in the data container: it may import `khai.core.cv`, `khai.op` and `contracts`
  (which imports `khai.core` and pydantic only; the rules import it too); never
  `khai.harness`, another gear package or PyTorch — the data ops are model-free.

`lint-imports` keeps the contract (see `pyproject.toml`); `tests/ops/test_imports.py` keeps
`khai.harness` out.

```bash
make dev          # khai[op] (KHAI_SPEC: editable $(TAO_KHAI)/khai when present, else the git
                  #   pin KHAI_REF, a wheel path, or KHAI_INDEX_URL) plus this project
make test         # pytest tests (ops + ops.yaml against khai's data gear — no PyTorch)
make lint         # lint-imports
make wheels       # build dist/*.whl in place (this repo, khai), with uv or else python3.12 and pip
make image        # docker build khai-data:dev from the wheels, then image-check it (needs Docker)
make image-check  # every module of the image must import in it (KHAI_DATA_IMAGE, default khai-data:dev)
```
