# Release Process

Releasing `synth-nmr` is one action: **push a tag**. Everything else is done by
`.github/workflows/publish.yml`, which triggers on any tag matching `v*.*.*`.

Do not upload to PyPI by hand. A release is irreversible — a version number on
PyPI can never be reused, even after deleting the file — so the steps below
exist to get everything right *before* the tag is pushed.

## 1. Prepare the release on a branch

Four files carry the version, and tests enforce that they agree:

| File | What to change |
| --- | --- |
| `pyproject.toml` | `version = "X.Y.Z"` |
| `synth_nmr/__init__.py` | `__version__ = "X.Y.Z"` |
| `CITATION.cff` | `version:` and `date-released:` |
| `CHANGELOG.md` | promote `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` |

`tests/test_citation.py` checks that `CITATION.cff` matches `pyproject.toml`,
and that its `date-released` matches the date on the changelog entry. Both dates
are written by hand ahead of time and then the release slips, so **set them to
the day you actually publish**, not the day you prepare.

Open a pull request and let CI finish. The tag should point at a commit whose
test run is green.

## 1a. Optional: dry-run it first

Before tagging, you can run everything a release does except the publishing.
From the **Actions** tab, choose **Release dry run** and pick the branch or tag
to check. It verifies that all four files agree on the version, runs the suite,
builds both distributions, confirms the trained checkpoint is in each, runs
`twine check`, prints exactly what would be uploaded, and attaches the
distributions as an artifact for seven days so you can install them into a
clean environment.

It has no PyPI credentials and no publish step, so it cannot upload. This
replaces the old `./publish.sh test`, which pushed to TestPyPI.

## 2. Push the tag

Once the pull request is merged:

```bash
git checkout master
git pull --ff-only origin master
git tag -a v0.12.0 -m "synth-nmr 0.12.0"
git push origin v0.12.0
```

That is the release. The tag must be on `master`, and the `v` prefix is
required — `0.12.0` without it does not match the trigger and nothing happens.

## 3. What the workflow does

| Job | Steps |
| --- | --- |
| **Build distribution** | Runs the full test suite, builds the wheel and sdist, and verifies the trained checkpoint is present in **both**. |
| **Publish to PyPI** | Uploads via [trusted publishing](https://docs.pypi.org/trusted-publishers/) (OIDC). No API token is stored anywhere. |
| **Create GitHub Release** | Extracts this version's changelog section as the release notes, titles it `synth-nmr X.Y.Z`, and attaches the distributions. |

The checkpoint check exists because `synth_nmr/models/neural_shifts_v1.pt` is
data, not code: a packaging mistake drops it silently, the build still succeeds,
and the published package falls back to **random weights**. Every 0.11.x release
shipped that way. The job now fails instead of publishing.

## 4. Verify the published package

The workflow passing means the upload succeeded, not that the artifact is
correct. Install it from PyPI into a clean environment and check:

```bash
python -m venv /tmp/verify && /tmp/verify/bin/pip install --no-cache-dir synth-nmr==X.Y.Z
/tmp/verify/bin/python -c "
import os, synth_nmr
from synth_nmr import neural_shifts as ns
print(synth_nmr.__version__)
print(os.path.getsize(ns._DEFAULT_CHECKPOINT))  # expect 86969, not a missing file
"
```

## If something goes wrong

**The tag was pushed with a mistake in it.** PyPI is append-only, so the version
is spent. Fix the problem and release the next patch version. Do not delete and
re-push the tag: the distributions are already uploaded, and
`gh-action-pypi-publish` is configured with `skip-existing: true`, so a re-run
will quietly skip the upload and succeed without changing anything.

**The workflow failed.** Check which job. A failure in *Build distribution*
means nothing was published and the tag can be deleted, fixed and re-pushed. A
failure after that means the upload may already have happened — check
[PyPI](https://pypi.org/project/synth-nmr/) before doing anything else.

**The GitHub Release is missing but PyPI has the version.** The release job runs
independently of the upload. Create it by hand with `gh release create`, using
the changelog section as the body; the PyPI release is unaffected.
