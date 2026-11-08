# T13: physics closure of the jet table

**Goal.** Check the jet table against the lead's numbers on the same 100 events (brief, "Physics closure"):

| Quantity | ATLAS | CMS |
|---|---|---|
| Matched-jet response (truth jet pT > 30 GeV, \|η\| < 2.5) | mean 0.969 | mean 1.017 |
| Mean constituents per matched jet (truth 18.3) | 17.9 | 21.4 |
| Leading-jet pT correlation, ATLAS vs CMS | 0.95 | |

## Files

- `tests/test_physics_closure.py`
- `scripts/closure_jets.py`: prints the table above from a sample's output directory, measured against the expected values.

No change to `src/`. If the table needs a helper in `src/`, say so in your report instead of adding one.

## Definitions to use first

From the T11 rows (`views/jets/<side>/seed<N>.parquet`), on the test seed:

- Matched: a truth jet with pT > 30 GeV and |η| < 2.5, joined to a reco row with the same (seed, event_number, `pair_id`).
- Response: reco `pt` / truth `pt`, mean over matched jets.
- Constituents: per matched jet, the count of list members with `is_constituent` true, over all lists holding that flag and reached
  as jet constituents (ATLAS `flow_element_charged` and `flow_element_neutral`; CMS `pf_candidate`). Truth: the length of `particle`.
- Correlation: Pearson r over the 100 events between the pT of the leading ATLAS jet and the leading CMS jet, from the source
  files' full jet lists.

## What to do if a number does not reproduce

The lead's explorer that made these numbers is not in any repository, so its exact definitions are unknown. The brief's rule stands:
do not loosen an assertion to pass, and do not change the data to fit.

- A correct definition should reproduce a value to its quoted rounding. Assert that tightly.
- If one does not reproduce, try the plausible alternative definitions: for example both reco sides matched rather than one; the
  η of the truth or reco jet; nearest match rather than one-to-one; ATLAS `constit_scale_pt` or CMS `pt * (1 - raw_factor)`; the
  leading jet within |η| < 2.5 or 4.5, or the two leading jets. Record every value in your report.
- Commit tests only for quantities you reproduced. Report those you did not, with the table of what each definition gave, and stop:
  the organiser brings them to the lead. Do not leave a failing test and do not mark one xfail.

## Report back

The table as measured, the definition that gives each number, and every alternative tried for any that did not reproduce.
