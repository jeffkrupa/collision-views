# T21: CMS secondary vertices in the jet lists, every stored tagger in the jet record

**Goal.** The lead's decision (2026-11-17, `DECISIONS.md`, D32), before the `prod10M` run: each CMS jet carries the secondary vertices within ΔR < 0.4,
and each reco jet carries every tagger output its format stores, in the jet view (T11) and the h5 export (T12). Codes that mean "no value" become NaN
(D14), and `_valid` flags in the export (D27).

Base: `main` at the commit that adds this spec.

## 1. CMS tagger scores become canonical jet fields (`schemas/cms_nano.yaml`, `sources/cms_nano.py`)

Add to `jet` (all float32, unit none), so they leave `raw`:

| Canonical field | Branch | "No value" code in the file | Test seed: jets with the code, of 770 |
|---|---|---|---|
| `btag_csv_v2` | `btagCSVV2` | −10 | 155 |
| `btag_deep_b` | `btagDeepB` | −1 | 192 |
| `btag_deep_cvb` | `btagDeepCvB` | −1 | 192 (the same jets) |
| `btag_deep_cvl` | `btagDeepCvL` | −1 | 192 (the same jets) |
| `btag_deep_flav_b` | `btagDeepFlavB` | none | 0 |
| `btag_deep_flav_cvb` | `btagDeepFlavCvB` | none | 0 |
| `btag_deep_flav_cvl` | `btagDeepFlavCvL` | none | 0 |
| `btag_deep_flav_qg` | `btagDeepFlavQG` | none | 0 |
| `qgl` | `qgl` | −1 | 167 |
| `pu_id_disc` | `puIdDisc` | −2 | 0 (seen in 18 of 15,586 jets of 20 `prod_v2` tt̄ seeds; the real range is [−1, 1]) |

Where a field equals its code, it is NaN; any other value stays. This is a different case from `_NO_VALUE` in `cms_nano.py` (a negative flag field
blanks other fields): here the field holds its own code. Declare it where the other experiment knowledge of this kind lives, documented as the
existing cases are, with the code in the schema comment.

## 2. ATLAS jet fields (`schemas/atlas_physlite.yaml`, `sources/atlas_physlite.py`)

Add to `jet`, leaving `raw`: `f_jvt` (`DFCommonJets_fJvt`, float32, no code: 0 in 787 of 862 test-seed jets is its value for central jets, kept),
`qg_n_tracks` (`DFCommonJets_QGTagger_NTracks`, int32), `qg_tracks_width` and `qg_tracks_c1` (`DFCommonJets_QGTagger_TracksWidth`, `_TracksC1`,
float32). The file stores −1 in both for exactly the 128 test-seed jets with `NTracks == 0`, and no other negative value: those become NaN, keyed on
`qg_n_tracks == 0` (the D14 case of a flag field), not on the value.

## 3. CMS `sv` list (`views/jets.yaml`)

`cms_nano.lists.sv: {}`: ΔR members only, by the vertex's own `eta`, `phi`, like `track` and `pf_cluster_*`. Members get `delta_eta`, `delta_phi`,
`log_pt`, `log_energy` and the flags as every list does (energy from pt, eta, mass, as `_pt_and_energy` already does for a collection without `energy`).
No code change is expected in `views/jets.py`; if one is needed, it must not name SVs or CMS.

## 4. Export (`views/jets_export.yaml`, `writers/h5.py`)

- `cms_nano.jet` adds `pu_id` and the ten fields of §1; the side's `nullable` (which covers jet features) lists `btag_csv_v2`, `btag_deep_b`,
  `btag_deep_cvb`, `btag_deep_cvl`, `qgl`, `pu_id_disc`.
- `atlas_physlite.jet` adds `f_jvt`, `qg_n_tracks`, `qg_tracks_width`, `qg_tracks_c1`; `nullable` lists `qg_tracks_width`, `qg_tracks_c1`.
- `cms_nano.lists.sv`: `max_members: 20` (largest on the test seed 4, by the file's rule: 10, plus 50 %, rounded up; 12 is the largest in 20 seeds of
  QCD 1800–2400), features `delta_eta, delta_phi, log_pt, log_energy, mass, charge, dlen, dlen_sig, dxy, dxy_sig, p_angle, chi2, ndof, n_tracks`, and
  `shifted` `x_wrt_pv`, `y_wrt_pv`, `z_wrt_pv`: the vertex position minus the row's `event.reco_vertex_{x,y,z}`, all in mm.
- `shifted` today requires `add`. Make it optional (absent means nothing is added), in `writers/h5.py`, the file's header comment and its test.

No other list or feature changes.

## 5. Docs

`docs/DESIGN.md`: wherever it lists jet-record fields, list members or export features, add these. `DESIGN_NOTE_M1.md` is history; leave it.

## Acceptance tests

On the test seed, in the existing test files of each module (`test_source_cms_nano.py`, `test_source_atlas_physlite.py`, `test_jets_test_seed.py`,
`test_export_jets_test_seed.py`, `test_writers_h5.py`), asserting these counts exactly:

1. CMS source: per field of §1, the NaN count is the table's; the DeepCSV NaNs are the same jets for the three fields; no remaining value of
   `btag_csv_v2`, `btag_deep_*`, `qgl` is negative; the four DeepJet fields lie in [0, 1]; `pu_id_disc` lies in [−1, 1]; none of the ten is in `raw`.
2. ATLAS source: `qg_tracks_width` and `qg_tracks_c1` are NaN in exactly the 128 jets with `qg_n_tracks == 0`, nowhere else, and non-negative
   elsewhere; `f_jvt` has no NaN and is 0 in 787 jets; none of the four is in `raw`.
3. Jet view, CMS: over the 770 jets of the source with the cone rule, SVs per jet are {0: 595, 1: 149, 2: 21, 3: 4, 4: 1}; one SV is within
   ΔR < 0.4 of two jets and is a member of both. Each view row's `sv` list equals that jet's set from the source, and every member has
   `associated_by_link` false.
4. Export: `cms_nano/sv/*` exists with shape (n_rows, 20), `n_total` equal to the view's list lengths, `x_wrt_pv` equal to `x − reco_vertex_x` of the
   row; the new jet features exist with `_valid` companions exactly for the nullable ones, `_valid` false where the source had NaN.
5. Synthetic (`test_writers_h5.py`): a `shifted` entry without `add` gives value − event field.
6. The full suite passes on lxplus (`specs/README.md`), with the count above today's by the new tests only.

If a count here disagrees with what you measure, stop and report: these are one-off counts by the lead's session, not reviewed code.

## Out of scope

`prod10M`'s sample config and the batch delivery check (T22), rebuilding the existing productions, ATLAS secondary vertices, `isJvtHS`, `JVFCorr`,
the b/c-jet energy regressions.
