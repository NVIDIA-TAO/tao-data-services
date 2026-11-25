# khai-data-services: the data gear's model-free ops for the data container (its rules are khai's).
# tao-core is this repository's tao-core submodule (khai/tao-khai, pinned): TAO_CORE names it; its khai/
# folder is the `khai` project.
TAO_CORE ?= ../tao-core
KHAI = $(TAO_CORE)/khai
PY ?= python3.12
VERSION_OF = sed -n 's/^version = "\(.*\)"/\1/p'
CONTRACT_OF = sed -n 's/^CONTRACT_VERSION = \([0-9][0-9]*\).*/\1/p'
# `make wheels` builds the wheels in place, from this checkout, so a package that is a symlink (ops/tmm ->
# ../../tao_tmm) is packaged as the checkout has it: with uv when it is installed, else with $(PY) and pip (UV= forces
# pip). KHAI_DATA_IMAGE names the image `make image` builds and `make image-check` checks, as in the container tests.
UV := $(shell command -v uv 2>/dev/null)
KHAI_DATA_IMAGE ?= khai-data:dev

# The image check: after each stack's register(), every module of the image's stack packages (its khai.stacks entry
# points) and of khai.op imports in the image, as a Job's loads would, so a module the wheels lack fails the build
# instead of a Job.
define IMAGE_CHECK
import importlib, pkgutil, sys
from importlib.metadata import entry_points
from khai.op.plugins import registries
registries()
packages = sorted({entry.value.split(".")[0] for entry in entry_points(group="khai.stacks")} | {"khai.op"})
failed, count = [], 0
for name in packages:
    for module in pkgutil.walk_packages(importlib.import_module(name).__path__, name + ".", onerror=lambda _: None):
        count += 1
        try:
            importlib.import_module(module.name)
        except Exception as error:
            failed.append(f"{module.name}: {type(error).__name__}: {error}")
print(f"image check: {count - len(failed)} of {count} modules of {', '.join(packages)} import")
for line in failed:
    print(f"  {line}", file=sys.stderr)
sys.exit(1 if failed else 0)
endef
export IMAGE_CHECK
CHECK_IMAGE = docker run --rm --network none --entrypoint python3 $(KHAI_DATA_IMAGE) -c "$$IMAGE_CHECK"

.PHONY: dev test lint wheels image image-check
dev:
	@test -d $(KHAI) || { echo 'TAO_CORE has no khai/ folder (default ../tao-core): run git submodule update --init tao-core'; exit 1; }
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e "$(KHAI)[op]" -e ".[dev]"

test:
	.venv/bin/python -m pytest tests

lint:
	.venv/bin/lint-imports --config pyproject.toml

wheels:
	@rm -f dist/*.whl && mkdir -p dist
ifneq ($(UV),)
	$(UV) build --wheel --out-dir dist .
	$(UV) build --wheel --out-dir dist $(KHAI)
else
	@echo 'uv is not installed; building the wheels with $(PY) and pip.'
	$(PY) -m pip wheel --no-deps --disable-pip-version-check --wheel-dir dist . $(KHAI)
endif

image: wheels
	docker build --platform linux/$${ARCH:-amd64} -f docker/Dockerfile \
		--build-arg KHAI_DATA_VERSION=$$($(VERSION_OF) pyproject.toml) \
		--build-arg KHAI_CORE_VERSION=$$(unzip -p dist/khai-*.whl '*/METADATA' | sed -n 's/^Version: //p') \
		--build-arg KHAI_CONTAINER_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/container.py' | $(CONTRACT_OF)) \
		--build-arg KHAI_CV_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/schema/packs.py' | $(CONTRACT_OF)) \
		-t $(KHAI_DATA_IMAGE) .
	$(CHECK_IMAGE)

image-check:
	$(CHECK_IMAGE)
