# collision-views: design note at M1

Generated from the schemas on `main`. The contract between modules is `DESIGN.md`; the reasons are in `DECISIONS.md`.

## Flow

```
seed<N>/{gen,atlas,cms}/…  → colviews convert → <out>/<config>/<source>/seed<N>.parquet
                           → colviews pair    → manifest.parquet, pairing_report.json   key: (seed, event_number)
                           → colviews build events → views/events/seed<N>.parquet
                           → colviews validate
```

A new sample is one YAML in `samples/`. A new file type is one YAML in `schemas/` and one `read_events` in `sources/`.

## Schema rules

- One row per event: `seed`, `event_number`, `entry`, an `event` record, and one `var * record` per collection.
- GeV, mm, rad; floats float32; indices int32; target codes int8. A float with no value is NaN.
- `raw`: every other numeric branch of a declared collection, under its experiment name and in native units.
- Every input branch is mapped, in `raw`, or ignored with a stated reason. A test fails otherwise.
- Provenance in the Parquet metadata: production, generation commit, uncommitted changes, sample, seed, input file, version.

## Links: integer columns, -1 unresolved

| Owner | Column | Target | Source |
|---|---|---|---|
| ATLAS `jet` | `constituent_index`, `constituent_target` | `flow_element_charged`, `flow_element_neutral` (via CHSG) | ElementLink |
| ATLAS `jet` | `ghost_track_index`, `btagging_index` | `track`, `btagging` | ElementLink |
| ATLAS `flow_element_charged`, `flow_element_neutral` | `track_index`, `topo_cluster_index` | `track`, `topo_cluster` | ElementLink [0] |
| ATLAS `track` | `truth_particle_index` | `truth_particle` | ElementLink |
| ATLAS `vertex`, `truth_jet` | `track_index`, `constituent_index` | `track`, `truth_particle` | ElementLink |
| CMS `jet`, `gen_jet` | `constituent_index` | `pf_candidate`, `gen_cand` | index table |
| HepMC `particle` | `production_vertex_index`, `end_vertex_index` | `vertex` | id translation |

Common `event` names for both reco sources: `reco_vertex_x/y/z`, `truth_vertex_x/y/z`, `n_vertices`, `rho`, `mu`, `met_<variant>_pt/phi`.

## Canonical fields (* derived in the reader)

### hepmc3

| Collection | Fields |
|---|---|
| `event` | `weight` |
| `particle` | `pdg_id status px py pz energy mass pt* eta* phi*` |
| `vertex` | `x y z t` |

### atlas_physlite (MeV → GeV)

| Collection (container) | Fields |
|---|---|
| `event` (EventInfo) | `mu mu_average lumi_block`, `rho* n_vertices* reco_vertex_x/y/z* truth_vertex_x/y/z*`, `met_truth_* met_truth_int_* met_truth_int_out_* met_truth_int_muons_* met_soft_clus_* met_soft_trk_*` (pt, phi) |
| `flow_element_charged` (GlobalCharged…) | `pt eta phi mass charge chsg_pt chsg_eta chsg_phi chsg_mass chsg_matched_to_pv pflow_weight*` |
| `flow_element_neutral` (GlobalNeutral…) | `pt eta phi mass charge chsg_pt chsg_eta chsg_phi chsg_mass cssk_pt cssk_eta cssk_phi cssk_mass cssk_cs_weight cssk_soft_killer_weight` |
| `track` (InDetTrackParticles) | `pt* eta* charge* phi theta q_over_p d0 z0 vz chi_squared number_dof n_pixel_hits n_sct_hits n_trt_hits n_innermost_pixel_layer_hits` |
| `topo_cluster` (CaloCalTopoClusters) | `energy eta phi mass` (calibrated; `rawE/rawEta/rawPhi` in `raw`) |
| `jet` (AnalysisJets) | `pt eta phi mass constit_scale_pt jvt_pass` |
| `large_r_jet`, `truth_jet`, `photon` | `pt eta phi mass` |
| `electron`, `tau` | `pt eta phi mass charge` |
| `muon` | `pt eta phi charge` |
| `btagging` (BTagging_AntiKt4EMPFlow) | `gn2v00_pb/pc/pu dl1dv01_pb/pc/pu` |
| `vertex` (PrimaryVertices) | `x y z vertex_type` |
| `truth_particle` (TruthParticles) | `pdg_id status barcode px py pz energy mass` |
| `truth_vertex`, `truth_primary_vertex` | `x y z t` |

### cms_nano (cm → mm)

| Collection (container) | Fields |
|---|---|
| `event` | `run luminosity_block reco_vertex_x/y/z truth_vertex_x/y/z n_vertices n_good_vertices rho rho_central rho_central_calo rho_central_charged_pile_up rho_central_neutral mu n_pileup gen_weight`; `met_<v>_pt/phi` for `pf puppi raw_pf raw_puppi calo chs tk deep_resolution deep_response gen fiducial_gen` |
| `pf_candidate` (PFCands) | `pt eta phi mass pdg_id charge puppi_weight puppi_weight_no_lep d0 d0_err dz dz_err pv_assoc_quality trk_pt trk_eta trk_phi trk_p trk_chi2 vtx_chi2 trk_algo trk_high_purity trk_quality number_of_hits number_of_pixel_hits lost_inner_hits lost_outer_hits` |
| `jet` (Jet) | `pt eta phi mass raw_factor area n_constituents jet_id pu_id hadron_flavour parton_flavour` |
| `fat_jet`, `sub_jet` | kinematics, `raw_factor hadron_flavour`; `fat_jet` adds `msoftdrop area n_constituents jet_id` |
| `gen_jet`, `gen_jet_ak8` | `pt eta phi mass hadron_flavour parton_flavour` |
| `gen_cand`, `gen_part` | `pt eta phi mass pdg_id`; `charge` / `status status_flags` |
| `gen_vis_tau`, `gen_dressed_lepton`, `gen_isolated_photon`, `sub_gen_jet_ak8` | kinematics, `charge status` / `pdg_id` where stored |
| `track` (Track) | `pt eta phi charge pt_err dxy dxy_err dz dz_err vx vy vz chi2 ndof algo high_purity quality_mask n_valid_hits n_pixel_hits n_pixel_layers n_strip_layers n_lost_inner_hits` |
| `pf_cluster_ecal/hcal/hf/ho` | `energy corrected_energy eta phi x y z layer depth size` |
| `other_pv`, `sv` | `z`; `pt eta phi mass charge x y z dlen dlen_sig dxy dxy_sig p_angle chi2 ndof n_tracks` |
| `electron`, `low_pt_electron`, `muon` | kinematics, `charge pdg_id dxy dxy_err dz dz_err`; `ip3d` / `conv_vtx_radius` / `dxy_bs ip3d` |
| `photon`, `tau`, `boosted_tau`, `iso_track`, `fsr_photon`, `soft_activity_jet`, `corr_t1_met_jet` | kinematics and the identification fields in the schema |

## Event view

One row per paired event: `seed`, `event_number`; per reco source a record with the canonical `event` fields and the jet, lepton, photon, tau and vertex lists (canonical fields only); `truth` with `n_particles`, `n_status_1`, `weight`. Common truth (jets, flavour, MET, hard process) arrives in M2.
