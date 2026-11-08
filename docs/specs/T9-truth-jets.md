# T9: common truth jets from HepMC

**Goal.** One list of anti-kt R = 0.4 truth jets per event, computed from the shared HepMC record with fastjet and labelled
with B/C flavour. This is the common truth that ATLAS and CMS jets are paired through. The definitions are in
`docs/DECISIONS.md`, D19 and D21; follow them exactly.

## Files

- `pyproject.toml`: add `fastjet==3.5.2.0` and `particle==0.26.0` (both already in the venv)
- `src/colviews/truth.py`
- `src/colviews/cli.py`: the `build truth` subcommand
- `tests/test_truth.py`, `tests/test_cli_build_truth.py`

Only truth jets. Truth MET and the hard-process record come later and are out of scope.

## Public interface

```python
# truth.py
TRUTH_JET_RADIUS = 0.4
TRUTH_JET_PT_MIN = 20.0        # GeV
FLAVOUR_HADRON_PT_MIN = 5.0    # GeV
CONE_LABEL_MAX_DELTA_R = 0.3

def weakly_decaying_hadrons(particles: ak.Array) -> tuple[ak.Array, ak.Array]:
    """(is_b, is_c): var * bool masks over the event's HepMC particles, True for a weakly decaying B (C) hadron.

    particles needs pdg_id, production_vertex_index and end_vertex_index (positions in the event's vertex list, as the
    hepmc3 reader writes them). No momentum cut is applied here."""

def build_truth_jets(particles: ak.Array) -> ak.Array:
    """var * record, one list per event, jets above TRUTH_JET_PT_MIN sorted by decreasing pT.

    particles: the `particle` collection of the converted HepMC events, in GeV.
    Fields: pt, eta, phi, mass (float32; GeV and rad, phi in [-pi, pi), E-scheme sum of the constituents);
    hadron_flavour_ghost, hadron_flavour_cone (int8: 5, 4 or 0);
    n_b_hadrons_ghost, n_c_hadrons_ghost (int32);
    constituent_index (var * int32: positions in the event's HepMC `particle` list; ghosts never appear)."""
```

Private helpers are your call. Prefer fastjet's awkward (multi-event) interface; if you loop per event, say why.

## CLI

```
colviews build truth <sample config name> --out DIR
```

For each `<out>/<config name>/hepmc3/seed<N>.parquet`, write `<out>/<config name>/truth/seed<N>.parquet` with one row per
event in the input's order, and fields `seed`, `event_number`, `truth_jet`. An existing output is skipped and said so, as
`convert` does. Provenance as for the event view: `provenance_metadata`, with `input_file` naming the converted HepMC file
relative to the sample directory. Exit non-zero with a clear message when there are no converted HepMC files.

## Acceptance tests

Synthetic (small awkward arrays, no data files):

- A hadron with pT > 5 GeV inside a jet gives the ghost label; one with pT below 5 GeV does not.
- A B hadron decaying to another B hadron counts once, as the last one (B* → B γ, B0 → anti-B0); same for charm.
- A jet with a B and a C hadron is labelled 5; a jet with only a C hadron 4; a jet with neither 0.
- A quark is not a hadron and never labels a jet.
- The ghost hadrons leave pt, eta, phi and mass unchanged compared with clustering without them, and are absent from
  `constituent_index`.
- Cone label: a hadron goes only to its nearest jet; at ΔR just above 0.3 it labels nothing; phi wrap-around across ±pi.
- Neutrinos and particles with status other than 1 are not clustered; muons are. A jet just below 20 GeV is not stored.
- An event with no particles or no jets gives an empty list, and the column types still match the docstring.

On the test seed (`sample_output` fixture in `tests/conftest.py`, or the reader directly):

- Every constituent has status 1 and is not a neutrino; no particle is in two jets of an event; jets are sorted by pT.
- The sum of each jet's constituent four-momenta reproduces its pt and mass within float32 rounding.
- Two runs give identical arrays.
- Truth jets against CMS `gen_jet` (same HepMC record, also without neutrinos), for truth jets with pT > 30 GeV and |η| < 2.5:
  the share with a `gen_jet` within ΔR < 0.1 and the median pT ratio. Measure them and pin them to the rounding of what you
  measure.
- `hadron_flavour_ghost` against CMS `gen_jet.hadron_flavour`, and `hadron_flavour_cone` against ATLAS
  `truth_jet.raw.HadronConeExclTruthLabelID`, on jets matched within ΔR < 0.1: the agreement. Measure and pin in the same way.
- `build truth`: writes the file with correct provenance, two runs are byte-identical, and a rerun skips.

If the `gen_jet` match share is below 95 %, or either flavour agreement is below 95 %, stop and report what you measured
rather than adjusting a definition or a limit.

## Report back

The numbers pinned above, plus:

- the mean number of constituents per truth jet at pT > 30 GeV, |η| < 2.5 (the brief's closure table says 18.3 for matched
  jets; just report it, T13 owns that check);
- the number of truth jets labelled 5 per event at the same cut;
- events/s for `build_truth_jets` on one core.

## Out of scope

Truth MET, hard-process record, R = 1.0, matching to reco jets (T10), the jet view (T11).
