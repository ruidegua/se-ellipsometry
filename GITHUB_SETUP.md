# GitHub workflow — se-ellipsometry

How this repository is published, and how a change is released.
This replaces the Phase-6 "manual push" checklist: the repository is
public, CI runs on every push and pull request, and releases are cut from
tags.

## Repository

| | |
|---|---|
| URL | https://github.com/ruidegua/se-ellipsometry |
| Visibility | public |
| License | MIT (see `LICENSE`) |
| Default branch | `master` |
| CI | `.github/workflows/ci.yml` — ruff + pytest on ubuntu/macos/windows x Python 3.10/3.11/3.12 |
| Releases | v0.1.0, v0.2.0, v0.2.1, v0.2.2 |

## Clone and install

```bash
git clone https://github.com/ruidegua/se-ellipsometry.git
cd se-ellipsometry
pip install -e ".[dev]"      # runtime + pytest + ruff
# or, runtime only:
pip install -e ".[gui]"
```

Requires Python >= 3.10. Tkinter ships with CPython on Windows/macOS; on
Linux install `python3-tk` separately.

## Run

```bash
# GUI (Generate + Fit tabs)
se-ellipsometry
python -m se_ellipsometry            # same thing

# CLI
python -m se_ellipsometry gen --stack examples/stack_3layer.yaml --out out.csv
python -m se_ellipsometry fit --data out.csv --stack examples/stack_3layer.yaml
python -m se_ellipsometry bspline --data synth.csv --out result.json
```

## Develop

```bash
python -m pytest                              # full suite
python -m pytest -k "not slow and not gui"    # exactly what CI runs
python -m ruff check .                        # exactly what CI runs
```

## Make a change

1. `git checkout -b feat/<topic>` from `master`.
2. Commit with a conventional prefix: `feat(gui): ...`, `fix(fitting): ...`,
   `test(db): ...`, `fix(ci): ...`.
3. `git push -u origin feat/<topic>`, then open a pull request against
   `master`.
4. Wait for the CI matrix to go green (9 jobs). A green pull request is not
   enough — merging to `master` triggers the same matrix again, and that
   run has to be green too.
5. Merge the pull request.

## Cut a release

1. Bump `version` in `pyproject.toml` **and** `__version__` in
   `src/se_ellipsometry/__init__.py` (the scaffold test compares the two).
2. Add a `CHANGELOG.md` section for the new version.
3. Merge to `master`, tag `vX.Y.Z` on the master commit and publish the
   release with that changelog section as the release notes.

## Gotchas

- **ruff is pinned** (`ruff==0.17.8` in the `dev` extra). Unpinning it lets
  CI adopt every new rule release, which can turn the build red without a
  single code change — that is how this repository went 38 consecutive
  red runs in August 2026.
- **Tests that need local data skip instead of failing.** The
  refractiveindex.info catalog (`~/.refractiveindex.info-database`, ~300 MB,
  an opt-in local download) and the legacy data folder used by a few
  integration tests only exist on the maintainer's machine; those tests
  call `pytest.skip(...)` when the resource is missing.
- **Encoding**: a Windows console with codepage 936 renders UTF-8
  box-drawing characters, `ε` and CJK text as mojibake. Judge encodings from
  raw bytes (`open(path, 'rb')`), never from console output.