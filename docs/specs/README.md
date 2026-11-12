# Rules for every implementer and reviewer

Read first: `docs/BRIEF.md` (the requirement, including the verified facts), `docs/DESIGN.md` (the contract between
modules), `docs/DECISIONS.md`.

## Where you work

- Your worktree and branch are given in your assignment. All code goes there.
- **Your shell starts inside `/global/u1/j/jkrupa/multidetector-dataset`, which is read-only reference.** Never edit,
  commit or push there, and never import from it. `cd` does not persist between commands, so **begin every shell command
  with `cd <your worktree> && ...`**, and always include that for `git`. Use absolute paths with the file tools.
- To reuse a function from `multidetector-dataset`, copy it with a comment naming the source file and commit (`5823182`).
- Commit to your task branch only. Never push, merge, or touch `main` or another task's worktree.
- End each commit message with these two lines:

```
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017nSBJFsA99zbe349widoJ9
```

## Environment

- Python: `/pscratch/sd/j/jkrupa/collision-views/venv/bin/python` (3.13, pinned packages). Do not install anything into it.
- Run tests from your worktree:

```
cd <worktree> && mkdir -p /pscratch/sd/j/jkrupa/collision-views/tmp/<task id> && TMPDIR=/pscratch/sd/j/jkrupa/collision-views/tmp/<task id> COLVIEWS_TESTDATA=/pscratch/sd/j/jkrupa/collision-views/testdata/prod100k_v1/ttbar_13TeV/seed1001341 PYTHONPATH=src /pscratch/sd/j/jkrupa/collision-views/venv/bin/python -m pytest -q
```

- The test seed has `atlas/DAOD_PHYSLITE.out.pool.root`, `atlas/pfo_weight.root`, `cms/step6_nano.root`,
  `gen/events.hepmc3.gz`, `PROVENANCE`.
- Temporary files go in `/pscratch/sd/j/jkrupa/collision-views/tmp/<task id>/`, not in the repo or `/tmp`.

**At CERN (lxplus)**, the environment is LCG_110 with the overlay of `batch/htcondor/` (`docs/DESIGN.md`, D15, D29), and the test data is a local copy
of the same seed's five input files (`PROVENANCE`, `atlas/DAOD_PHYSLITE.out.pool.root`, `atlas/pfo_weight.root`, `cms/step6_nano.root`,
`gen/events.hepmc3.gz`) in `/tmp/$USER/colviews-testdata/prod100k_v1/ttbar_13TeV/seed1001341`. It must sit alone in its directory, as on Perlmutter: some
tests convert every seed in the parent, which on EOS is the whole production sample (`docs/RUN_prod100k_v1.md`).

```
cd ~/collision-views && export COLVIEWS_OVERLAY=$PWD/batch/htcondor/overlay && source batch/htcondor/env.sh && mkdir -p /tmp/$USER/colviews-tests && TMPDIR=/tmp/$USER/colviews-tests COLVIEWS_TESTDATA=/tmp/$USER/colviews-testdata/prod100k_v1/ttbar_13TeV/seed1001341 python3 -m pytest -q -p no:cacheprovider
```

Build the overlay once with `batch/htcondor/make_overlay.sh batch/htcondor/overlay`. Temporary files go on local disk, never on EOS.

## Code standards

- **Understandable.** A physicist new to the repo should follow any module in one read. Use names from the experiments'
  own vocabulary (flow element, PF candidate, topo-cluster, CHSG, PUPPI weight). Every public function has type hints and
  a docstring stating units and what each index or link refers to.
- **Structured.** One responsibility per module, in the layout of `docs/DESIGN.md`. Experiment-specific details live in
  config files and source readers, never in views or writers.
- **Minimal.** Write only what this task needs. No speculative options, plugin systems, or abstractions with a single
  user. No dependencies beyond the listed ones. Delete dead code. Prefer the shorter clear version.
- **Tested.** Every verified fact assigned to your task and every link resolution has a test. Every bug fix comes with a
  test that would have caught it. A test that needs the data fails when the data is missing; it never skips.

## Verified facts

The numbers in `docs/BRIEF.md` were measured on these same 100 events, so a correct definition reproduces them to the
rounding of the quoted value. Assert them that tightly. **If your result contradicts a verified fact, do not loosen the
test or work around it: stop and report exactly what you measured and how.** The same applies when a fact is ambiguous
enough that two definitions give different answers.

## Finishing (implementer)

Report: what you built, the test command and its summary line, anything you measured, and anything that surprised you
or differs from the spec or from `docs/DESIGN.md`. Do not edit `docs/`; ask for changes in your report.

## Reviewing (reviewer)

You did not write this code. You are given a spec and a branch. Do not change code.

1. Read the spec, this file, and the diff against the branch's base (`git diff main...<branch>`).
2. Run the tests yourself.
3. Check each acceptance test in the spec exists and asserts what the spec says. Look for tests that cannot fail.
4. Check the code against the standards. Ask of every diff: **what here could be removed?**
5. Check physics and units against `docs/BRIEF.md`. Confirm link indices point at the collection claimed.

Return either **approved**, or a numbered list of concrete required changes, each with file, line and the reason. Keep
preferences out of the required list.
