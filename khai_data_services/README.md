# khai-data-services

The KHAI data gear: its gear (the data gear's steps and decisions for the host's workflow runner)
and its ops (the `data` stack plug-in — gap analysis, mining, augmentation, generation,
auto-labeling, verification and the dataset services).

- `gear/` runs on the agent side: it may import `khai.core.cv` and the allowed `khai.harness.cv`
  modules; never `ops`, `khai.op`, another gear package, NumPy, PyTorch, PIL, SciPy or cv2.
- `ops/` runs in the data container: it may import `khai.core.cv` and `khai.op`; never `gear`,
  `khai.harness`, another gear package or PyTorch — the data ops are model-free.

`lint-imports` keeps both contracts (see `pyproject.toml`).

```bash
make dev      # editable khai[op] from the sibling tao-khai checkout (TAO_CORE, default
              # ../../tao-khai) plus this project — a fresh clone needs that sibling checkout
              # until tao-core is pushed and pinned
make test     # pytest tests (gear + ops — no PyTorch)
make lint     # lint-imports
make wheels   # build dist/*.whl for the image (this repo, khai)
make image    # docker build khai-data:dev from the wheels (needs Docker)
```
