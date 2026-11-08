# T12: padded h5 export of the jet table

**Goal.** Fixed-size arrays with masks, for training, from the Parquet jet table (T11). Parquet stays the store (D18); this
file is derived from it. One layout serves both paired and unpaired use (D20): the pairing ablation is a slice or a
permutation, not a second dataset.

## Files

- `pyproject.toml`: add `h5py==3.13.0` (already in the venv; the version LCG_110 ships)
- `src/colviews/writers/h5.py`, `src/colviews/views/jets_export.yaml`
- `src/colviews/cli.py`: the `export jets` subcommand
- `tests/test_writers_h5.py` (synthetic), `tests/test_export_jets_test_seed.py` (data)

`writers/h5.py` knows no experiment; everything specific sits in the YAML.

## Layout

One file per seed, `<out>/<sample>/export/jets/seed<N>.h5`:

```
/<side>/key/{seed, event_number, pair_id, jet_index}     shape (n_rows,)
/<side>/jet/<feature>                                    shape (n_rows,)
/<side>/event/<feature>                                  shape (n_rows,)      reco sides only
/<side>/<list>/<feature>                                 shape (n_rows, max_members)
/<side>/<list>/mask                                      bool, shape (n_rows, max_members); True where a member is present
/<side>/<list>/n_total                                   int32, shape (n_rows,); members before truncation
```

`side` is `truth` or a reco source name. Root attributes: the provenance keys of `docs/DESIGN.md`, and `n_paired` (int64).

**Row order is the pairing.** On every side the first `n_paired` rows are the complete triplets (truth jet with a partner on every
reco side), and row `i < n_paired` of every side is the same triplet, ordered by (event_number, pair_id). After them come each
side's remaining rows, ordered by (event_number, jet_index). So `[:n_paired]` is the paired dataset, `[:]` of one side is
single-detector use, and permuting one side's first `n_paired` rows is the shuffled-partner ablation.

## Conventions

- Members sorted by decreasing pT (`log_pt`, NaN last, ties by original position), then truncated to `max_members` of the list.
  `n_total` records what was there before, so truncation is never silent.
- Padding is 0 for numbers and False for bools.
- A feature that can legitimately have no value (D14) is declared `nullable` in the YAML. Its NaNs become 0, and it gets a companion
  `<feature>_valid` bool array of the same shape. A NaN in a feature not declared nullable raises `ValueError` naming side, list and
  feature: a surprise must be loud.
- Types are kept from the Parquet (float32, int32, int8, bool). Datasets are gzip-compressed (level 4, shuffle) and chunked along the
  first axis.
- Writing is atomic (`atomic_output` in `writers/parquet.py`) and contains no timestamps; two runs are byte-identical. Check that
  h5py is not storing dataset times.

## `views/jets_export.yaml`

```yaml
truth:
  jet: [pt, eta, phi, mass, hadron_flavour_ghost, hadron_flavour_cone, n_b_hadrons_ghost, n_c_hadrons_ghost]
  lists:
    particle: {max_members: N, features: [delta_eta, delta_phi, log_pt, log_energy, pdg_id]}
atlas_physlite:
  jet: [pt, eta, phi, mass, constit_scale_pt, jvt_pass, truth_flavour_ghost, truth_flavour_cone,
        raw.HadronConeExclTruthLabelID, raw.PartonTruthLabelID,
        btagging.gn2v00_pb, btagging.gn2v00_pc, btagging.gn2v00_pu, btagging.dl1dv01_pb, btagging.dl1dv01_pc, btagging.dl1dv01_pu]
  event: [reco_vertex_x, reco_vertex_y, reco_vertex_z, truth_vertex_x, truth_vertex_y, truth_vertex_z, n_vertices, rho, mu]
  lists:
    flow_element_charged:
      max_members: N
      features: [delta_eta, delta_phi, log_pt, log_energy, charge, is_constituent, chsg_matched_to_pv, pflow_weight]
    flow_element_neutral:
      max_members: N
      features: [delta_eta, delta_phi, log_pt, log_energy, is_constituent, cssk_cs_weight, cssk_soft_killer_weight]
    track:
      max_members: N
      features: [delta_eta, delta_phi, log_pt, charge, q_over_p, d0, z0, chi_squared, number_dof, n_pixel_hits, n_sct_hits,
                 n_trt_hits, n_innermost_pixel_layer_hits, is_ghost_associated, is_constituent]
      shifted:                    # z0 is measured from the beam position; CMS dz is already from the primary vertex
        z0_wrt_pv: {value: z0, add: vz, subtract_event: reco_vertex_z}
      significances:
        d0_significance: {value: d0, variance: raw.definingParametersCovMatrixDiag, position: 0}
        z0_significance: {value: z0_wrt_pv, variance: raw.definingParametersCovMatrixDiag, position: 1}
    topo_cluster:
      max_members: N
      features: [delta_eta, delta_phi, log_pt, log_energy, is_constituent, raw.CENTER_LAMBDA, raw.SECOND_LAMBDA, raw.SECOND_R,
                 raw.EM_PROBABILITY, raw.ISOLATION]
cms_nano:
  jet: [pt, eta, phi, mass, raw_factor, area, n_constituents, jet_id, hadron_flavour, parton_flavour, truth_flavour_ghost,
        truth_flavour_cone]
  event: [reco_vertex_x, reco_vertex_y, reco_vertex_z, truth_vertex_x, truth_vertex_y, truth_vertex_z, n_vertices, rho, mu]
  lists:
    pf_candidate:
      max_members: N
      nullable: [d0, dz, d0_significance, dz_significance, trk_chi2]
      features: [delta_eta, delta_phi, log_pt, log_energy, charge, pdg_id, is_constituent, puppi_weight, d0, dz, pv_assoc_quality,
                 trk_chi2, number_of_hits, number_of_pixel_hits, lost_inner_hits, trk_high_purity]
      significances:
        d0_significance: {value: d0, error: d0_err}
        dz_significance: {value: dz, error: dz_err}
    track:
      max_members: N
      features: [delta_eta, delta_phi, log_pt, charge, dxy, dz, chi2, ndof, n_valid_hits, n_pixel_hits, high_purity]
      significances:
        dxy_significance: {value: dxy, error: dxy_err}
        dz_significance: {value: dz, error: dz_err}
    pf_cluster_ecal: {max_members: N, features: [delta_eta, delta_phi, log_pt, log_energy, layer, depth, size]}
    pf_cluster_hcal: {max_members: N, features: [delta_eta, delta_phi, log_pt, log_energy, layer, depth, size]}
    pf_cluster_hf:   {max_members: N, features: [delta_eta, delta_phi, log_pt, log_energy, layer, depth, size]}
    pf_cluster_ho:   {max_members: N, features: [delta_eta, delta_phi, log_pt, log_energy, layer, depth, size]}
```

- A dotted name is a path into nested records. In the file, the feature's name replaces the dots with underscores.
- `shifted` adds float32 features: value + `add` − the jet row's `event.<subtract_event>`, and is computed before `significances`, which
  can use it as `value`. (Corrected after review: this spec first asked for z0 / σ(z0), which measures the vertex position, not
  track compatibility.)
- `significances` adds float32 features: value / error, or value / sqrt(variance[position]) where the raw column is a per-object
  vector. The stored error units must match the value's: check them against the source schema and `docs/DESIGN.md`, which says
  values in `raw` keep native units (this is why the ATLAS covariance needs care: both d0 and its variance are in mm, and z0 too).
  A zero or non-finite error gives NaN.
- Each `max_members` is your measurement: the smallest multiple of 10 that truncates no jet on the test seed, plus 50 %, rounded up
  to a multiple of 10. Report the values and the largest count seen.
- The YAML above is a starting point: if a named field does not exist or a NaN appears in a non-nullable feature, do not silently
  drop or relabel it. Fix what is a plain typo against the schema, and report every change you make.

## Public interface

```python
@dataclass(frozen=True)
class JetExportConfig: ...       # what views/jets_export.yaml declares

def load_jet_export_config() -> JetExportConfig: ...

def write_jet_export(rows: Mapping[str, ak.Array], config: JetExportConfig, path: Path, metadata: Mapping[str, str]) -> int:
    """Write the padded file for one seed and return n_paired. rows: side -> the jet rows of T11's `build_jet_view`."""
```

## CLI

```
colviews export jets <sample config name> --out DIR
```

Reads `<out>/<sample>/views/jets/<side>/seed<N>.parquet`, writes `<out>/<sample>/export/jets/seed<N>.h5`, carries over the provenance,
and skips an existing output as `convert` does. It says which command to run if the jet view is missing.

## Acceptance tests

Synthetic:

- Row order: complete triplets first and aligned across sides; a jet with one partner only is after `n_paired` on its side and absent
  from the other; order by the stated keys; a `pair_id` of -1 is never in the paired part.
- Padding, mask and `n_total`; truncation keeps the highest-pT members; NaN `log_pt` sorts last.
- Nullable: NaN becomes 0 and `_valid` False. A NaN in a non-nullable feature raises naming side, list and feature.
- Significances for both forms, including zero error.
- Dotted names in nested records. A null `btagging` record is handled by the feature being nullable, or raises.
- Empty side: datasets exist with shape (0, ...) and the right types.

On the test seed:

- Round trip: for every side and list, the unpadded file contents equal the Parquet rows' values for each feature, under the sort order
  and with no truncation.
- `n_paired` equals the number of truth jets with a partner on both reco sides, counted independently from the Parquet.
- Row `i < n_paired` has the same (seed, event_number, pair_id) on all three sides.
- ATLAS d0 significance is d0 over the square root of the first covariance entry, recomputed from the raw branch for several tracks.
- Two runs byte-identical; provenance attributes present; rerun skips.

## Report back

`n_paired`, rows per side; h5 size per event; each `max_members` and the largest count; share of jets truncated (should be 0 on the
test seed); seconds per seed.

## Out of scope

The PyTorch `Dataset` (M3), a merge of seeds into one file.
