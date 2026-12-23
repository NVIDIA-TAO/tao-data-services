# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``tests/fixture_tasks`` is a byte-for-byte copy of the model stack's declared task contracts
(``tao-pytorch/khai_pytorch/config/tasks``): when the sibling repo is checked out beside this one
the test compares every file, so a task change there shows the copies here as stale until they are
re-copied (``cp -r ../tao-pytorch/khai_pytorch/config/tasks/* tests/fixture_tasks/``)."""

import unittest
from pathlib import Path

FIXTURE_TASKS = Path(__file__).resolve().parent / "fixture_tasks"
STACK_TASKS = (
    Path(__file__).resolve().parents[3] / "tao-pytorch" / "khai_pytorch" / "config" / "tasks"
)


@unittest.skipUnless(STACK_TASKS.is_dir(), "the sibling tao-pytorch checkout is not there")
class FixtureTaskCopyTests(unittest.TestCase):
    def test_every_copy_is_byte_identical_to_the_stack_contract(self):
        copies = sorted(
            path.relative_to(FIXTURE_TASKS) for path in FIXTURE_TASKS.rglob("*.yaml")
        )
        self.assertTrue(copies, "no fixture_tasks copies")
        for relative in copies:
            with self.subTest(file=str(relative)):
                source = STACK_TASKS / relative
                self.assertTrue(source.is_file(), f"no stack contract at {source}")
                self.assertEqual(
                    (FIXTURE_TASKS / relative).read_bytes(),
                    source.read_bytes(),
                    "stale copy — re-copy tao-pytorch's config/tasks",
                )


if __name__ == "__main__":
    unittest.main()
