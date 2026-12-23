# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The suites' task profiles come the way production's do.

Task profiles are the declaring gear's data (``ConfigSpec.tasks`` — the model stack's
``khai_pytorch.config.tasks``), which ``khai.op.plugins.active`` pushes as a configuration
declaration when the plug-ins load. The suites load them the same way — ``plugins.reset`` then
``plugins.active`` — rather than installing a second declaration of the same package (two packages
defining one task id is a duplicate). With no plug-in declaring task profiles (a data-only
image's world), the shared ``fixture_tasks`` package — copies of the stack's task documents —
stands in. The declarations are in place from configure time (module-level ``tasks.get`` calls
need them at collection) until collection ends, and again around each test.
"""

import contextlib
from collections.abc import Iterator

import pytest
from khai.core.cv.config import ConfigSpec, installed
from khai.op import plugins

_COLLECTION = contextlib.ExitStack()


@contextlib.contextmanager
def loaded_plugins() -> Iterator[None]:
    """Load the stack plug-ins as production does for a block (``plugins.active`` pushes each
    plug-in's ``config_package`` and ``tasks_package`` declarations); without a plug-in declaring
    task profiles, declare the shared ``fixture_tasks`` package instead. ``reset`` first drops the
    caches and a ``plugin_specs`` an earlier suite left; ``reset`` after drops what it loaded."""
    plugins.reset()
    plugins.active()
    try:
        fallback = (contextlib.nullcontext() if any(plugin.tasks_package for plugin in plugins.active())
                    else installed(ConfigSpec(name="fixture-tasks", tasks="fixture_tasks")))
        with fallback:
            yield
    finally:
        plugins.reset()


def pytest_configure(config: pytest.Config) -> None:
    _COLLECTION.enter_context(loaded_plugins())


def pytest_collection_finish(session: pytest.Session) -> None:
    """Drop the collection-time declaration once every suite's modules are imported."""
    _COLLECTION.close()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    stack = contextlib.ExitStack()
    stack.enter_context(loaded_plugins())
    item._loaded_plugins = stack


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    stack = getattr(item, "_loaded_plugins", None)
    if stack is not None:
        stack.close()
