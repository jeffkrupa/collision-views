# T5: CMS NanoAOD schema and reader

**Goal.** `read_events` for `step6_nano.root`: the full event array of `docs/DESIGN.md`, canonical units, with the links
of `JetPFCands` and `GenJetCands` resolved, and every CMS fact in `docs/BRIEF.md` that needs only this file under test.

## Files

- `src/colviews/schemas/cms_nano.yaml`
- `src/colviews/sources/cms_nano.py`
- `tests/test_source_cms_nano.py`

## Public interface

```python
def member_branches(all_branches: Sequence[str], container: str | None) -> dict[str, str]:
    """The MemberLookup for NanoAOD: `<container>_<member>` branches, or for None the per-event scalars
    (branches that belong to no counted collection)."""

def handled_branches(path: str, schema: SourceSchema) -> set[str]:
    """Branches read other than as canonical fields or raw: the counters n<Collection> and the link tables."""

def read_events(path: str, schema: SourceSchema, step_size: int) -> Iterator[ak.Array]:
    """Yield chunks of events (docs/DESIGN.md). GeV, mm, rad; NanoAOD lengths are cm in the file.
    jet.constituent_index counts positions in this event's pf_candidate; gen_jet.constituent_index in gen_cand."""
```

Reuse `sources/uproot_common.py` and `links.index_table_to_lists`. No per-event Python loops.

## Schema

Canonical names are the choice of this task, in the vocabulary of `docs/DESIGN.md`. Required:

- **Collections:** `pf_candidate` (PFCands), `jet` (Jet), `fat_jet` (FatJet), `sub_jet` (SubJet), `gen_jet` (GenJet),
  `gen_jet_ak8` (GenJetAK8), `gen_cand` (GenCands), `gen_part` (GenPart), `track` (Track), `pf_cluster_ecal`, `pf_cluster_hcal`,
  `pf_cluster_hf`, `pf_cluster_ho`, `other_pv` (OtherPV), `sv` (SV), `electron`, `muon`, `photon`, `tau`.
  Decide the rest by reading the branch list: declare or ignore, each ignore with a reason.
- **`pf_candidate` canonical fields** include `pt`, `eta`, `phi`, `mass`, `pdg_id`, `charge`, `puppi_weight`,
  `puppi_weight_no_lep`, `d0`, `d0_err`, `dz`, `dz_err`, `pv_assoc_quality`, track parameters and hit counts.
- **`event` canonical fields:** the ρ variants; `PV_x/y/z`, `PV_npvs`, `PV_npvsGood`; `GenVtx_x/y/z`; `Pileup_nTrueInt`,
  `Pileup_nPU`; `genWeight`; and pT and φ of every MET variant in the file (MET, PuppiMET, RawMET, RawPuppiMET, CaloMET, ChsMET,
  TkMET, DeepMET tunes, GenMET).
- Ignoring `HLT_*` and `L1_*` is acceptable: they are 849 branches no view uses. State that as the reason.

Check the unit of every field by reading the NanoAOD documentation strings in the branch titles (`branch.title`); lengths
are cm, including `d0`, `dz`, their errors and vertex positions.

## Acceptance tests (on the test file)

Verified facts assigned to this task, from `docs/BRIEF.md`:

- Tree `Events`, 1,589 branches; `run` and `luminosityBlock` are 1 for every event.
- `uncovered_branches` is empty.
- A length field in mm is the raw cm value × 10; an energy field is unchanged.
- `JetPFCands` covers every stored jet: every jet has at least one constituent, and every `jetIdx` is valid.
- Every constituent lies within ΔR 0.6 of its jet; the maximum is 0.57.
- Median of (vector sum of constituent pT) / `Jet_pt` over all jets is 0.96 (`docs/DECISIONS.md`, C3).
  Also assert the closure this explains: vector sum / (`Jet_pt` × (1 − `rawFactor`)) has median 1 within 1e-3. Report the value.
- `gen_jet.constituent_index` is valid and points into `gen_cand`; report the closure of the vector sum against `GenJet_pt`.
- Charged PUPPI weights: about 15 % exactly 1, about 4 % strictly between 0 and 1. State what "charged" means in the test.
- `OtherPV` count is at most 3, and `PV_npvs` exceeds 3 in some events.
- Mean per event: PF candidates 1495, tracks 646, clusters 1300 of which HF 873.
- Standard deviation of `GenVtx_z` in mm is 33 (the brief's σz).

Reader behaviour:

- Chunks concatenate to the same arrays as one big step, including the link columns.
- `jet.constituent_index` matches a brute-force loop over the raw `JetPFCands` columns for all events.

## Out of scope

PF candidate ↔ truth matching (M2), associating `Track` and `PFCluster` to jets, the `READERS` table.
