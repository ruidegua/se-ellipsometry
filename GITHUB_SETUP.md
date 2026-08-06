# GitHub setup

Phase 6: this document describes the manual steps to push `se-ellipsometry`
to GitHub. Everything is local-ready; only the `gh` remote + push need
to happen interactively.

## Repository name

`se-ellipsometry`

## Visibility

Public (research tool, MIT license).

## Push steps

From `D:\xiaorui_macOS\scripts\se-ellipsometry\`:

```bash
# Create the repo on github.com first (with empty initial state, no README)
# Then:
git remote add origin https://github.com/<your-username>/se-ellipsometry.git
git push -u origin master
```

The CI workflow at `.github/workflows/ci.yml` runs automatically on push:

- Ruff lint
- pytest on Linux + macOS + Windows, Python 3.10 + 3.11 + 3.12
- Slow tests are run but failures are non-blocking (CI passes either way)

## Tag the first release

```bash
git tag -a v0.1.0 -m "Phase 0-6 complete: integrate SE_DataGenerator + SE_GUIFit into se_ellipsometry package"
git push origin v0.1.0
```

Or use the GitHub UI: Releases > Draft a new release > Tag = v0.1.0.

## GitHub Pages (optional, post-1.0)

The docs/ directory has Markdown source. To publish via GitHub Pages:

1. Settings > Pages > Source: "Deploy from a branch"
2. Branch: `gh-pages`, folder: `/docs` (or root)
3. Add a `.github/workflows/docs.yml` that builds mkdocs / sphinx

Not in 0.1.0 scope.

## Topics / description (for the GitHub repo sidebar)

Topics: `ellipsometry`, `refractive-index`, `optical-constants`,
        `spectroscopic-ellipsometry`, `python`, `physics`, `thin-film`

Description: `Generate, invert and fit spectroscopic ellipsometry (Psi, Delta)
              data. Pure-Python package + Tk GUI. Refractive-index DB
              integration. ~250x faster bare-substrate fit path.`

## What to commit (already done in this branch)

- All Phase 0-6 code (1.0-rc1): 14 commits on master
- 156 tests (4 scaffold + 65 phase1 + 50 phase2 + 21 phase3 + 13 phase5 + 3 cli)
- 4 docs + 4 examples + 2 stack YAMLs
- CI workflow (Linux/macOS/Windows x 3 Python versions)
- LICENSE (MIT), README, CHANGELOG

## Post-push checklist

- [ ] Verify CI passes on first push (GitHub Actions tab)
- [ ] Add a "About" section in repo settings with description + topics
- [ ] Enable Discussions (optional)
- [ ] Create v0.1.0 release from the v0.1.0 tag
- [ ] Archive the legacy scripts: tar the legacy `D:\xiaorui_macOS\scripts\refellips\` folder
      into `D:\xiaorui_macOS\scripts\refellips_archive_2026-08-06.tar.gz` and remove the
      active folder. (Long-term project rule: legacy stays accessible
      but doesn't shadow the new package.)

## Long-term project workflow

After 0.1.0:

- New features go on `feature/*` branches, PRs to master
- Backlog: see docs/ROADMAP.md "Post-1.0 follow-ups"
  (multi-layer fast path, EMA fast path, bootstrap error bars,
  cross-tab workflow polish, etc.)
- Each phase gets its own commit with the `Phase N:` prefix for
  easy history reading.