# Contributing guidelines

We welcome any kind of contribution to our software, from simple comment or question to a full fledged [pull request](https://help.github.com/articles/about-pull-requests/). Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md).

A contribution can be one of the following cases:

1. you have a question;
1. you think you may have found a bug (including unexpected behavior);
1. you want to make some kind of change to the code base (e.g. to fix a bug, to add a new feature, to update documentation).

The sections below outline the steps in each case. Maintainers will find the release process and notes on the project's infrastructure [further down](#for-maintainers).

## You have a question

1. use the search functionality [here](https://github.com/dianna-ai/dianna/issues) to see if someone already filed the same issue;
2. if your issue search did not yield any relevant results, make a new issue;
3. apply the "Question" label; apply other labels when relevant.

## You think you may have found a bug

1. use the search functionality [here](https://github.com/dianna-ai/dianna/issues) to see if someone already filed the same issue;
1. if your issue search did not yield any relevant results, make a new issue, making sure to provide enough information to the rest of the community to understand the cause and context of the problem. Depending on the issue, you may want to include:
    - the [SHA hashcode](https://help.github.com/articles/autolinked-references-and-urls/#commit-shas) of the commit that is causing your problem;
    - some identifying information (name and version number) for dependencies you're using;
    - information about the operating system;
1. apply relevant labels to the newly created issue.

## You want to make some kind of change to the code base

1. (**important**) announce your plan to the rest of the community *before you start working*. This announcement should be in the form of a (new) issue;
1. (**important**) wait until some kind of consensus is reached about your idea being a good idea;
1. if needed, fork the repository to your own Github profile and create your own feature branch off of the latest `main` commit. While working on your feature branch, make sure to stay up to date with the `main` branch by pulling in changes, possibly from the 'upstream' repository (follow the instructions [here](https://help.github.com/articles/configuring-a-remote-for-a-fork/) and [here](https://help.github.com/articles/syncing-a-fork/));
1. make sure the existing tests still work by running ``pytest``;
1. add your own tests (if necessary);
1. update or expand the documentation;
1. add a changelog fragment: a small file in the `changes/` directory of the repository, such as `changes/925.added.md`, that says in a sentence or two what changed for users. Its name gives the issue number and the kind of change; changes that break existing code are of type `breaking`, and say what users have to change. Changes without effect for users (CI, tests) get an `internal` fragment, which may be empty. `changes/README.md` in the repository explains the details, and a CI check fails pull requests without a fragment;
1. push your feature branch to (your fork of) the dianna repository on GitHub;
1. create the pull request, e.g. following the instructions [here](https://help.github.com/articles/creating-a-pull-request/). Write `Fixes #<issue number>` in the description, so merging the pull request closes the issue.

In case you feel like you've made a valuable contribution, but you don't know how to write or run tests for it, or how to generate the documentation: don't let this discourage you from making the pull request; we can help you! Just go ahead and submit the pull request, but keep in mind that you might be asked to append additional commits to your pull request.
We also have a [developer documentation chapter](https://dianna.readthedocs.io/en/latest/developer_info.html) that you can use for reference.

## For maintainers

### Making a release

DIANNA uses [semantic versioning](https://semver.org/): a release that breaks existing user code is a new major version. The steps below take a few hours, most of it waiting for CI.

1. **Check `main`.** All workflows on the latest `main` commit should pass, including `notebooks`, which only runs on pull requests and pushes to `main`.
1. **Prepare the release in a pull request.**
   - Compile the changelog fragments in `changes/` into `CHANGELOG.md` with [towncrier](https://towncrier.readthedocs.io/) (in the `dev` extra):

     ```shell
     towncrier build --draft --version 2.0.0   # preview
     towncrier build --version 2.0.0           # write CHANGELOG.md and git rm the fragments
     ```

     Then read the new section as a user would: merge entries that belong together, remove what users do not need, and check that the breaking changes say what users have to change. A pull request that changes `CHANGELOG.md` passes the fragment check, so the release pull request needs no fragment of its own.
   - Check `CITATION.cff`: are new contributors listed?
   - If the release adds non-Python files to the package, list them in `MANIFEST.in`.
   - Bump the version with [bump2version](https://github.com/c4urself/bump2version) (in the `dev` extra), in its own commit:

     ```shell
     bump2version major   # or minor, or patch
     ```

     It updates `pyproject.toml`, `dianna/__init__.py`, `CITATION.cff`, `docs/conf.py` and `.bumpversion.cfg`. It does not commit or tag.
   - Merge the pull request once CI passes.
1. **Test the upload on TestPyPI.** On GitHub, open Actions → *Build and upload to PyPI* → *Run workflow* on `main`. A manual run uploads to [TestPyPI](https://test.pypi.org/project/dianna/) only. Then install it in a fresh environment, with only DIANNA itself from TestPyPI:

   ```shell
   python -m pip download --no-deps --index-url https://test.pypi.org/simple/ --dest testpypi dianna==2.0.0
   python -m pip install testpypi/dianna-2.0.0-py3-none-any.whl
   python -c "import dianna; print(dianna.__version__)"
   ```

   Do not install with `--extra-index-url https://pypi.org/simple/`: pip then takes each dependency from whichever index has the higher version, and TestPyPI has test uploads of some of DIANNA's dependencies that are not on PyPI.

   TestPyPI accepts each version number only once. If you have to fix something after a successful test upload, test the fix with a pre-release version such as `2.0.0rc1` (bump2version cannot make one: edit the four files by hand on a branch and run the workflow from that branch).
1. **Publish the release.** [Draft a new release on GitHub](https://github.com/dianna-ai/dianna/releases/new) with a new tag `v2.0.0` on `main`, title `v2.0.0`, and the version's section from `CHANGELOG.md` as release notes. Publishing it:
   - runs the same workflow, which uploads to [PyPI](https://pypi.org/project/dianna/);
   - makes Zenodo archive the release and give it a DOI.
1. **Check the result:** the new version on PyPI, a clean `pip install dianna` in a fresh environment, the Zenodo record, and the [documentation](https://dianna.readthedocs.io/).

The upload uses PyPI's [Trusted Publishing](https://docs.pypi.org/trusted-publishers/): there is no API token. PyPI and TestPyPI each trust the workflow file `.github/workflows/release.yml` together with a GitHub environment (`pypi_release` and `testpypi_release`). Renaming the workflow file or an environment breaks the upload until the trusted publisher is updated on PyPI or TestPyPI by one of the project's owners there.

### Continuous integration

The workflows are in [.github/workflows](https://github.com/dianna-ai/dianna/tree/main/.github/workflows). All of them pin their actions to a commit hash.

| workflow | what it does |
|---|---|
| `build` | tests on Python 3.11–3.14 on Linux, macOS and Windows; the dashboard tests, also against the browser version |
| `notebooks` | runs the tutorial notebooks, on Python 3.11 only |
| `documentation` | builds the Sphinx documentation, including doctests and a check for undocumented objects |
| `linting` | `ruff check` and `mypy` |
| `changelog` | fails a pull request without a changelog fragment in `changes/` (skipped for Dependabot) |
| `coverage` | test coverage, and the coverage badge |
| `markdown-link-check` | dead links in markdown files; also monthly (`markdown_link_check_cron`) |
| `fair-software`, `cffconvert` | FAIR software badge, and a check that `CITATION.cff` is valid |
| `release` | builds the package and uploads it, see [Making a release](#making-a-release) |
| `draft-pdf` | built the JOSS paper; disabled since the paper is published |

[Dependabot](https://github.com/dianna-ai/dianna/blob/main/.github/dependabot.yml) opens one pull request a month that updates the pinned actions, for releases at least 7 days old.

### Known constraints

- The notebooks run on Python 3.11 only, which pulls in an older shap than the other jobs use. Problems with new shap releases can therefore show up in user reports before they show up in CI.
- Python 3.14 cannot run all notebooks: TensorFlow does not support it yet (#940), and the notebooks pin `transformers<4.46` (#888).
- The browser version of the dashboard (`web/`) runs in Pyodide. Packages without a Pyodide build are replaced by shims in `web/shims`, and the Streamlit custom components are pinned in `pyproject.toml`. Check the browser dashboard after changing those dependencies; `pytest --web` tests it.

### Development environment with Nix

Besides the pip install in the [developer documentation](https://dianna.readthedocs.io/en/latest/developer_info.html), `flake.nix` provides a development shell (`nix develop`). `flake.lock` is listed in `.gitignore`, and Nix ignores files that git does not track, so it locks the inputs again on every command. To keep a local lock without committing it, mark it as intended to be added:

```shell
git add --intent-to-add --force flake.lock
```

Do not commit it (`git commit -a` would). `git rm --cached flake.lock` undoes this.
