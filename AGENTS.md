# Notes for coding agents

DIANNA's contributor and maintainer documentation is in
[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) and
[docs/developer_info.rst](docs/developer_info.rst). The points below are the ones
that are easy to miss.

- **Every pull request adds a changelog fragment** in `changes/`, named
  `<issue>.<type>.md`. Write it for DIANNA's users, not its developers; for a
  `breaking` change, say what users have to change. The format and types are in
  [changes/README.md](changes/README.md). CI fails pull requests without one.
- **Link the issue:** pull request descriptions contain `Fixes #<issue>`.
- **Before pushing,** run the tests (`pytest -v`), the linter
  (`ruff check dianna tests`) and the type checker (`mypy`), from an environment
  with `pip install -e .[dev,dashboard]` (mypy needs the dashboard extra).
- Do not commit `flake.lock`; it is ignored on purpose.
