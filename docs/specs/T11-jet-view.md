# T11: the jet-level view and `colviews build jets`

**Goal.** The paired-jet table: one row per jet per side, with its associated particles, tracks and clusters, joined across
sides by `pair_id`. The decisions are `docs/DECISIONS.md` D17, D19 and D20; the brief's text is section 5, "Jet level".

`views/jets.py` knows no experiment. Everything specific sits in `views/jets.yaml`, so a new source needs a YAML entry only.

## Files

- `src/colviews/views/jets.py`, `src/colviews/views/jets.yaml`
- `src/colviews/cli.py`: the `build jets` subcommand
- `tests/test_views_jets.py` (synthetic), `tests/test_jets_test_seed.py` (data), `tests/test_cli_build_jets.py`

## `views/jets.yaml`

```yaml
pairing_max_delta_r: 0.3          # D20
association_delta_r: 0.4          # D17
unmatched_reco_jet_pt_min: 20.0   # GeV, D20
truth:
  source: hepmc3
  particles: particle
reco:
  atlas_physlite:
    jet: jet
    records:                      # one record per jet, taken through a single link
      btagging: {link: btagging}
    lists:                        # flag name -> the link whose objects get the flag True
      flow_element_charged:
        is_constituent: {link: constituent, target: flow_element_charged}
      flow_element_neutral:
        is_constituent: {link: constituent, target: flow_element_neutral}
      track:
        is_ghost_associated: {link: ghost_track}
        is_constituent: {link: constituent, target: flow_element_charged, then: track_index}
      topo_cluster:
        is_constituent: {link: constituent, target: flow_element_neutral, then: topo_cluster_index}
  cms_nano:
    jet: jet
    lists:
      pf_candidate:
        is_constituent: {link: constituent}
      track: {}
      pf_cluster_ecal: {}
      pf_cluster_hcal: {}
      pf_cluster_hf: {}
      pf_cluster_ho: {}
```

- `link: X` is the jet's columns `X_index` and, if `target` is given, `X_target`. The code for a `target` comes from the source
  schema's `targets` order (`docs/DESIGN.md`, Links); do not hard-code it.
- `then: C` follows the column `C` of the object reached, one further hop.

## Which rows exist

Per paired event (manifest rows with `paired` true, as `build events` uses):

- **Truth side:** every truth jet of `truth/seed<N>.parquet`. `pair_id` equals its position in that list.
- **Each reco side:** `pair_id` comes from `links.one_to_one_delta_r_match` with the truth jets as references (T10). A jet has
  a row if `pair_id >= 0`, whatever its pT, or if its pT is above `unmatched_reco_jet_pt_min`, with `pair_id = -1`. Other jets
  have no row.

So a jet whose partner on the other side is missing keeps its row and no row on that side carries its `pair_id`.

## Fields

Every side: `seed` (int64), `event_number` (int64), `jet_index` (int32, position in the source's jet list), `pair_id` (int32).

**Reco jet row:**
- every field of the source's jet record except link columns (`*_index`, `*_target`), including `raw` (the experiments' own
  flavour labels are there or in the canonical fields, and must stay alongside);
- each entry of `records` as a nested record of that name, null when the link is -1;
- `truth_flavour_ghost`, `truth_flavour_cone` (int8): the common labels of the partner truth jet, -1 when `pair_id` is -1;
- `event`: the source's canonical `event` record without `raw` (as `_canonical_only` in `views/events.py`; move it somewhere
  shared rather than copying it). It carries the vertex positions the brief asks for;
- one var * record per entry of `lists`.

**Truth row:** the truth-jet fields except `constituent_index`; `weight` (the event weight); `particle`, the constituents as a
var * record.

**Every list member:** the object's full record except link columns, including `raw`, plus:

| Field | Type | Meaning |
|---|---|---|
| `delta_eta` | float32 | object eta − jet eta |
| `delta_phi` | float32 | object phi − jet phi, wrapped into [-pi, pi) |
| `log_pt` | float32 | ln(pt/GeV), NaN if pt ≤ 0 or undefined. Where the collection has no `pt`, pt = energy / cosh(eta) |
| `log_energy` | float32 | ln(E/GeV), NaN if E ≤ 0 or undefined. Where the collection has no `energy`, E = sqrt((pt cosh eta)² + m²), with m the object's `mass`, or 0 if it has none |
| one bool per flag in the YAML | bool | whether this object is reached through that link for this jet |
| `associated_by_link` | bool | any flag is true; false means it is here through ΔR only |

Reco members are the objects reached through any flag's link, or strictly within `association_delta_r` of the jet axis. An object
with a NaN coordinate is included only through a link. Keep the source collection's order; do not sort. Truth members are the
truth jet's constituents only, with `associated_by_link` and `is_constituent` true.

Objects with a link index of -1 are ignored, not treated as position -1.

## Public interface

```python
@dataclass(frozen=True)
class JetViewConfig: ...          # what views/jets.yaml declares

def load_jet_view_config() -> JetViewConfig: ...

def build_jet_view(
    sources: Mapping[str, ak.Array], truth_jets: ak.Array, config: JetViewConfig,
) -> dict[str, ak.Array]:
    """Rows per side: 'truth' and each reco source name -> one element per jet (docs/DECISIONS.md, D20).

    sources: source name -> converted events, every array holding the same events in the same order; truth_jets: the
    `truth_jet` column for those events. Units GeV, mm, rad. Raises ValueError if the events do not line up."""
```

## CLI and output

```
colviews build jets <sample config name> --out DIR
```

Writes `<out>/<sample>/views/jets/<side>/seed<N>.parquet`, side being `truth` or the reco source name. Provenance as in
`_write_seed_view`, naming the converted and truth files in `input_file`. It needs the manifest and the `truth/` files, and says
which `colviews` command to run if they are missing. An existing output is skipped, as `convert` does.

## Acceptance tests

Synthetic, with small arrays and a small config:

- The row rule: matched reco jet below the threshold is kept; unmatched above it is kept with `pair_id` -1; unmatched below it is
  dropped; a truth jet matched only on one side has a row there and none on the other.
- Membership: linked objects outside the cone are present with their flag true; cone objects with no link are present with flags
  false and `associated_by_link` false; objects outside both are absent; the `then` hop; `target` selecting one collection;
  link -1 ignored; a NaN coordinate outside a link absent; phi wrap-around in membership and in `delta_phi`.
- An object in the cones of two jets appears in both rows, each with the right flags for that jet.
- `log_pt` and `log_energy` for collections with and without `pt`, `energy`, `mass`; NaN for zero.
- `records` is null at link -1.
- The `event` record has no `raw`; no list member and no jet record has a link column.
- Events that do not line up raise `ValueError`. Events with no jets give no rows, and column types are preserved when a side has no rows.

On the test seed:

- On each reco side, `pair_id >= 0` is unique within an event and each value is a position in that event's truth list.
- ATLAS closure through the rows: for each jet, CHSG charged and neutral `chsg_pt` of the `is_constituent` members, in a vector sum
  with their `chsg_eta`, `chsg_phi`, `chsg_mass`, over `constit_scale_pt`, within the brief's 1e-4.
- CMS closure through the rows: the vector sum of `is_constituent` PF candidates over `pt * (1 - raw_factor)` has median 1.000 to the
  rounding of `tests/test_cross_source_facts.py` or wherever M1 pinned it (0.99996).
- The `is_constituent` count per jet equals the length of the source's link list, on every side.
- Every member with `associated_by_link` false lies strictly within ΔR 0.4 of the jet, and the count of such members equals an
  independent recount from the source collections.
- CMS `track` and `pf_cluster_*` members all have `associated_by_link` false.
- `truth_flavour_*` on a reco row equals the partner truth jet's labels.
- `build jets`: correct provenance, two runs byte-identical, a rerun skips, and the manifest's unpaired rows are left out.

## Report back

Rows per event per side; kB/event per side and in total; the mean number of list members per jet, per collection. The earlier
estimate was about 34 kB/event in total. If the total is above 70 kB/event, stop and report what takes the space.

## Out of scope

The h5 export (T12), the closure table (T13), padding, sorting, truncation.
