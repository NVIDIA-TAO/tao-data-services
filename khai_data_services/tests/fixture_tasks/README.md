`fixture_tasks` holds byte-for-byte copies of tao-pytorch's declared task contracts
(`khai_pytorch/config/tasks`) — the suites' stand-in when no `khai.stacks` plug-in declares
task profiles. Refresh after a task change with
`cp -r ../tao-pytorch/khai_pytorch/config/tasks/* tests/fixture_tasks/`; `test_fixture_tasks.py`
checks the copies are identical when the sibling checkout exists.
