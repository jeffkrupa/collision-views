# T6a: ATLAS PHYSLITE schema and reader, without links

**Goal.** `read_events` for PHYSLITE: all collections, canonical units, the CHSG and CSSK shallow copies as columns, the
PFlow weight, and the event record. T6b adds the links on top of this.

## Files

- `src/colviews/schemas/atlas_physlite.yaml`
- `src/colviews/sources/atlas_physlite.py`
- `tests/test_source_atlas_physlite.py`

## Public interface

```python
def member_branches(all_branches: Sequence[str], container: str | None) -> dict[str, str]:
    """The MemberLookup for PHYSLITE: <C>Aux. static members (uproot key `<C>Aux./<C>Aux.<v>`) and <C>AuxDyn.<v>."""

def handled_branches(path: str, schema: SourceSchema) -> set[str]:
    """Branches read other than as canonical fields or raw, or structural (split parents)."""

def read_events(path: str, schema: SourceSchema, step_size: int) -> Iterator[ak.Array]:
    """Yield chunks of events (docs/DESIGN.md). GeV, mm, rad; PHYSLITE energies are MeV in the file."""
```

Reuse `sources/uproot_common.py`.

## Shallow copies (`docs/DECISIONS.md`, D5)

The rule from `multidetector-dataset/docs/ATLAS.md`: if a shallow-copy variable is absent, or its vector is empty while the
Global container has elements, the value is the Global one. Apply it per event, and test it on a synthetic case.

- `flow_element_charged` (GlobalCharged…): columns `chsg_pt`, `chsg_eta`, `chsg_phi`, `chsg_mass`, `chsg_matched_to_pv`;
  `pflow_weight` = `chsg_pt` / `pt`, derived in the reader.
- `flow_element_neutral` (GlobalNeutral…): `chsg_*` kinematics, and `cssk_pt`, `cssk_eta`, `cssk_phi`, `cssk_mass`,
  `cssk_cs_weight`, `cssk_soft_killer_weight` (removed objects have `cssk_pt` 0).

## Schema

Canonical names are the choice of this task, in the vocabulary of `docs/DESIGN.md`. Required:

- **Collections:** `flow_element_charged`, `flow_element_neutral`, `track` (InDetTrackParticles), `topo_cluster`
  (CaloCalTopoClusters), `jet` (AnalysisJets), `large_r_jet` (AnalysisLargeRJets), `btagging` (BTagging_AntiKt4EMPFlow),
  `vertex` (PrimaryVertices), `truth_particle` (TruthParticles), `truth_vertex` (TruthVertices), `truth_primary_vertex`
  (TruthPrimaryVertices), `truth_jet` (AntiKt4TruthDressedWZJets), `electron`, `muon`, `photon`, `tau`.
  Decide the rest by reading the branch list: declare or ignore, each ignore with a reason.
- **`track`:** derive `pt`, `eta`, `charge` from `theta`, `qOverP`; canonical `d0`, `z0`, `vz`, hit counts where stored.
- **`jet`:** kinematics, `constit_scale_pt` (`JetConstitScaleMomentum_pt`), the JVT decision.
- **`btagging`:** GN2v00 and DL1dv01 pb, pc, pu.
- **`event`** (`container: EventInfo`): the common names of `docs/DESIGN.md` (`mu`, `n_vertices`, `rho`, `reco_vertex_*`,
  `truth_vertex_*`), plus `mu_average`, lumi block, and the MET terms `met_truth_*` (NonInt term of `MET_Truth`) and
  `met_soft_trk_*` (`MET_Core_AnalysisMET`). The MET, vertex and event-shape fields need reader code; keep it small.
- `GlobalNeutralParticleFlowObjectsAuxDyn.N_BAD_CELLS` is filled in only 18 of 100 events and must be listed under `ignore`
  with that reason. Link branches go in `ignore` for now, with the reason "resolved in T6b" when T6b will, and a specific
  reason otherwise. `AnalysisTrigMatch_*` may be ignored, with a reason.
- Never declare `METAssoc_AnalysisMETAux.jetLink`: uproot appears to misread it (keys like 1, 2 and 65536, and a real hash
  with its halves swapped, found in the T2 review). `TruthParticlesAux.prodVtxLink` and `decayVtxLink` cannot be read at all.
  List all three under `ignore` with those reasons.

## Acceptance tests (on the test file)

Verified facts assigned to this task, from `docs/BRIEF.md`:

- `uncovered_branches` is empty.
- Energies are the raw MeV × 1e-3; lengths are unchanged.
- PFlow weight equals `pfo_weight.root` per object, within float32 precision (join on `eventNumber`; uproot 5.7.1 reads that RNTuple).
- CHSG is index-aligned with Global (same length per event); `chsg_matched_to_pv` exists.
- `cssk_*` columns exist, with `cssk_pt` = 0 for removed objects.
- No charged flow element above 100 GeV.
- No `AnalysisMuons` below 3 GeV.
- `mu` takes the values 15.5 and 31.5 for 50 events each, fixed per lumi block.
- `event_number` is exactly 1…100, unique, and not in increasing order in the file.
- Exactly one `vertexType == 1` vertex per event with a reconstructed primary vertex; report any event without one.
- Standard deviation of the truth hard-scatter vertex z is 38 mm. Say which container and index gives it.
- Geant4 secondaries in `truth_particle` have barcode > 200000; report the counts on each side of the boundary.
- Mean per event: flow elements 650, tracks 315, topo-clusters 457, TruthParticles 1640.

Reader behaviour:

- Chunks concatenate to the same arrays as one big step.
- The shallow-copy fallback, on a synthetic case: absent branch, and empty vector with non-empty Global.

## Out of scope

All link columns (T6b), the low-pT muon question (`docs/DECISIONS.md`, Q1), METMaker, the `READERS` table.
