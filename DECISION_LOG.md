# LVM DRP Decision Log

This file records workflow decisions and repository changes.
Meeting decisions and implementation details are listed separately.

## 2026-10-29 — Development workflow

The LVM-Data meeting established the following workflow:

- Use task- or issue-specific branches. Multiple developers may
  collaborate on the same branch.
- Rename the existing `master` branch to `dev`, preserving its history.
- Use `dev` for integration and regression testing.
- Create a stable `main` branch from DRP tag `1.2.1`.
- Review, test, and document changes before promoting them to `main`.
- Maintain a chronological record of decisions in the repository.

The initial stable baseline is `1.2.1`; subsequent development remains
available in `dev` for evaluation before promotion.

## 2026-11-04 — Repository reorganization

### Completed changes

- Created and verified a full Git backup before reorganizing branches.
- Renamed `master` to `dev`.
- Created `main` from tag `1.2.1`, at commit
  `e3517d340cf89db1a494cbc2d8fb04275c39dffe`.
- Kept `dev` as the default branch.
- Configured separate protection rulesets for `main` and `dev`.
- Verified that all three existing open pull requests target `dev`.

### Initial protection settings

These settings implement the workflow and are recorded separately
from the meeting decisions:

- Changes to `main` and `dev` require a pull request.
- Pull requests require one approving review.
- New reviewable commits dismiss previous approvals.
- Review conversations must be resolved before merging.
- Branch deletion and force pushes are restricted.
- No bypass entries were added.
- Required status checks are not yet configured.

Automated checks remain enabled. Their results must be reviewed
before merging, even while they are not enforced by the rulesets.

### CI follow-up

The initial CI run on `main` reported a lint failure:

- Check: `Build and Test / build (ubuntu-latest, true, 3.12) (push)`
- Reported findings: 1,085 lint errors.
- Exit code: 1.

This result does not, by itself, establish a scientific regression.
The lint configuration, tool versions, and remaining build and test
results need investigation before selecting required status checks.

### Pending work

- Resolve or characterize the CI failures.
- Define and enable appropriate required status checks.
- Document regression tests and criteria for stable promotion.
- Keep this log updated as further decisions are adopted.

## 2026-12-11 — Promote 1.3.2 to `main`

### Decision

Move `main` from tag `1.2.1` to tag `1.3.2`, so that the stable branch
holds the release used for the current processing. Observations not
yet processed with 1.3.2 are to be reduced from `main`.

### Change

- Pull request #308 merges tag `1.3.2`, commit
  `7f2ac0d64f48a487fe8892da0a3243a0aedfd1b2` (2026-09-02), into `main`
  (previously `bedf1a624c3f862a9bc701916ffca4da234d781e` = tag `1.2.1`
  plus this log).
- After the merge, `main` contains exactly the code of tag `1.3.2`
  plus this file. No pipeline code was changed for the promotion.
- Tags `1.3.0` and `1.3.1` were yanked (see `CHANGELOG.rst`); `1.3.2`
  is the first usable 1.3 release.

### CI result

- Lint passes. One test fails, on Python 3.10, 3.11 and 3.12:
  `tests/core/test_sky.py::test_sky_pars_header`.
- The extra job marked as allowed to fail does not install: its matrix
  entry sets `python` instead of `python-version`, so it runs on the
  runner's default Python (now 3.14), where the pinned `numexpr` 2.8.4
  does not build. `dev` has since moved to Python 3.12 and NumPy 2.
- The cause is the test, not the pipeline: CI now installs pytest 9.2,
  which rejects `approx(..., rel=...)` on string values. The same test
  passed when `1.3.2` was tagged.
- The fix (compare strings exactly) is in `dev` as commit `6efb8690`
  and reaches `main` with the next promotion. It was not added here,
  so that `main` matches the tag.
- Required status checks are still not configured on `main`.
