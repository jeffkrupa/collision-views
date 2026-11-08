# T6b: ATLAS links

**Goal.** Add every link listed in `docs/BRIEF.md` to the reader of T6a as index columns (`docs/DESIGN.md`, "Links"), and test
each one against physics.

## Files

Change `src/colviews/schemas/atlas_physlite.yaml`, `src/colviews/sources/atlas_physlite.py`.
Add `tests/test_links_atlas_physlite.py`.

## Links

| Owner | Link column | Raw branch | Kind | Target |
|---|---|---|---|---|
| `jet` | `constituent` | `constituentLinks` | element_link_list | CHSGCharged → `flow_element_charged`, CHSGNeutral → `flow_element_neutral` |
| `jet` | `ghost_track` | `GhostTrack` | element_link_list | `track` |
| `jet` | `btagging` | `btaggingLink` | element_link | `btagging` |
| `flow_element_charged` | `track` | `chargedObjectLinks` | element_link_first | `track` |
| `flow_element_neutral` | `topo_cluster` | `otherObjectLinks` | element_link_first | `topo_cluster` |
| `track` | `truth_particle` | `truthParticleLink` | element_link | `truth_particle` |
| `vertex` | `track` | `trackParticleLinks` | element_link_list | `track` |
| `truth_jet` | `constituent` | `constituentLinks` | element_link_list | `truth_particle` |

Use `read_key_map` once per file and `links.resolve_element_links`, `links.first_link`. Several of these branches are static
members in `<C>Aux.`, and split links must be read through their `.m_persKey` and `.m_persIndex` sub-branches
(`extra_branches` of `iterate_tree`). Remove the corresponding `ignore` entries.

## Acceptance tests (on the test file)

Verified facts assigned to this task, from `docs/BRIEF.md`:

- Every resolved index is within its target collection, for every link, every event.
- Sum of the CHSG constituent four-vectors × `constituentWeights` over `constit_scale_pt` is 1 within 1e-4 for every jet;
  `constituentWeights` are all 1.
- Using Global charged pT instead overshoots: p99 of the same ratio is 1.73.
- `jet.ghost_track_index` is resolved, and each ghost track is near its jet. Report the ΔR maximum.
- `jet.btagging_index` resolves for every jet, and the btagging scores are probabilities in [0, 1].
- Flow-element kinematics equal the linked track's: ΔR = 0 within float32 rounding (maximum measured 2.4e-7).
- Neutral flow element → topo-cluster: median ΔR < 0.01 against `calEta`/`calPhi`, and 0.00000 against `rawEta`/`rawPhi`
  (`docs/DECISIONS.md`, C2).
- `track.truth_particle_index`: resolved links have the truth particle near the track; report how many are unresolved and why.
- `vertex.track_index` is resolved for the hard-scatter vertex.
- `truth_jet.constituent_index`: the vector sum of constituents reproduces the truth jet pT. Report the closure.

Reader behaviour:

- Chunks concatenate to the same arrays as one big step, including all link columns.
- One link resolution for a sample of objects matches a brute-force loop over the raw members and the key map.

## Out of scope

Links not in the table (flow element → lepton, muon → truth): leave them under `ignore` with a reason.
