# Decisions

Newest last. Each entry: what, why, and what would change it.

## Made during M1 planning (2026-11-08)

**D1. The event key is `(seed, event_number)`, not `event_number`.**
Event numbers restart at 1 in every seed: 1–100 in seeds 1000501, 1000502 and 1001341, on both ATLAS and CMS. Joining a
sample on `event_number` alone would silently pair unrelated events. The brief's equality (HepMC = ATLAS = CMS) holds
within one seed. Within a seed, row order still differs between sources (both ATLAS and CMS are out of order), so the join
is always on the key.

**D2. Pins are the exact versions in LCG_110 (x86_64-el9-gcc14-opt, Python 3.13).**
uproot 5.7.1, awkward 2.9.0, vector 1.8.0, numpy 2.4.4, pyarrow 24.0.0, particle 0.26.0, PyYAML 6.0.2, fsspec-xrootd 0.5.5,
pytest 9.0.3. A plain venv and the LCG view then run the same code. LCG_110 lacks two packages: it ships the upstream
`pyHepMC3` bindings instead of scikit-hep `pyhepmc`, and has no scikit-hep `fastjet`. Those two (pyhepmc 2.16.1, fastjet
3.5.2.0) are layered on top of the view. PyYAML and fsspec-xrootd are not in the brief's dependency list but are implied by
"YAML schema" and by reading EOS through fsspec-xrootd. Each milestone declares only what it imports: M1 has no `vector`,
`fastjet`, `particle` or `torch`.

**D3. Source readers are functions (`read_events`), not classes.**
They hold no state beyond one call. The brief's "at most one reader class" is met by "at most one reader".

**D4. Source-level collections map one-to-one to raw containers.**
ATLAS charged and neutral flow elements stay separate at source level, and a link into both carries a target code. The
single candidate table per experiment that the brief asks for is a particle-level view (M2).

**D5. CHSG and CSSK copies become columns of the Global-based flow-element collections.**
They are index-aligned shallow copies. The reader applies the rule from `multidetector-dataset/docs/ATLAS.md`: if a
shallow-copy variable is absent, or its vector is empty while the Global container has elements, the value is the Global
one. Links that point at a CHSG container resolve to the flow-element collection.

**D6. The `raw.*` namespace is a nested `raw` record on each collection.**
A literal dot in a Parquet column name collides with nested-path selection. `raw` holds every numeric branch of a declared
collection that has no canonical name, under the experiment's own name and in native units. Every branch in the input
must be mapped, passed through `raw`, or matched by an `ignore` entry with a stated reason, and a test enforces that. A
new production that adds a collection therefore fails loudly instead of being dropped.

**D7. One Parquet file per input file, in input entry order.**
A seed is the unit of work, so outputs are deterministic and resumable per seed. Reading still streams in chunks, written
as row groups. The manifest does the join; rows are not re-sorted.

**D8. Provisional storage choices until the lead decides.**
M1 keeps all candidates and stores floats as float32 (the sources' native precision for almost everything). Both are the
lead's decisions; the M1 report gives the size of the alternatives so the choice can be made on numbers.

**D9. Test data lives at `$COLVIEWS_TESTDATA`, outside git, and tests fail when it is missing.**
Skipping would make a run with no data look green. Staged copy at NERSC:
`/pscratch/sd/j/jkrupa/collision-views/testdata/prod100k_v1/ttbar_13TeV/seed1001341` (scratch is purged; re-stage with the
production's read-only fetch script). Sizes match the EOS listing and the HepMC checksum matches `gen/SHA256SUMS`.

**D10. Worktrees are created by hand under `.worktrees/`.**
The session is rooted in the read-only `multidetector-dataset`, so automatic agent worktree isolation would create a
worktree of the wrong repository. For the same reason every shell command names its directory explicitly.

**D11. Nothing is pushed.**
The brief asks for merges and commits, not for pushes. The commits stay local until the lead asks.

**D12. `unit` is mandatory in the YAML schemas, with an explicit `none`.**
From the T0 review. With an optional `unit`, a forgotten one means a factor of 1, so MeV values are written as GeV. Most
verified facts are ΔR or ratios, which a consistent scale error does not change, so the tests would stay green. The loader
also rejects a link target whose raw container does not belong to the target collection, and one raw branch feeding two
canonical fields, for the same reason: both produce valid-looking output.

**D13. `pandas==2.2.3` is added to the dependencies, beyond the brief's list.**
`ak.from_parquet` and `ak.from_arrow` raise `ModuleNotFoundError: pandas` in a plain venv with the pinned versions; writing
works. awkward needs it to read Parquet at all, and the alternatives are worse (converting Arrow to awkward by hand).
LCG_110 ships this exact version. Added in T7, the first task that reads Parquet.

**D14. A canonical float with no value is NaN.**
From the T5 review. CMS stores -1 cm for `d0`, `dz` and their errors when a PF candidate has no track details: 76 % of
candidates, 37 % of charged ones. After conversion that is -10 mm, inside the real distribution, and `d0/d0_err` is exactly
+1. Later views would have to know a CMS code, which the standards forbid, and a model would read it as a measurement.
NaN makes the absence explicit; a loader can turn it into a value and a mask. `links.delta_r_match` already uses NaN the
same way. Each affected field has a single code, so NaN carries the same information and the code needs no copy in `raw`.
Integer fields keep their codes.

Three refinements from the reviews. CMS `GenPart` stores ROOT's flag ±(22756 + |pz|) as η when pT = 0, for the 205 incoming
partons of the test seed, so `gen_part.eta` and `phi` are NaN there; this flag is not a single value, but the pz it carries
is in HepMC exactly. HepMC derives η itself, so its pT = 0 particles keep ±inf, the correct limit. The rule covers explicit
codes and structural absence, not inferred patterns: ATLAS's GN2 scores stay as stored, although 118 of 862 jets on the test
seed share one identical triple (99 of them have no ghost tracks), because they are the tagger's own output.

**D15. In an LCG view, pyarrow also comes from the wheel, because LCG_110's build has no zstd.**
The suite first failed 24 tests and errored on 27 in LCG_110 with `Support for codec 'zstd' not built`, which the brief's
output format requires. The official `pyarrow==24.0.0` wheel is the same version with the codec. With it and `pyhepmc`
overlaid, all 532 tests on `main` pass in LCG_110 (Python 3.13.11, EL9 image). `LD_LIBRARY_PATH` must put the wheel's
libraries first, or LCG's `libarrow` is loaded anyway:

```
source /cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc14-opt/setup.sh
python3 -m pip install --no-deps --target $OVERLAY pyhepmc==2.16.1 pyarrow==24.0.0
export PYTHONPATH=<repo>/src:$OVERLAY:$PYTHONPATH LD_LIBRARY_PATH=$OVERLAY/pyarrow:$LD_LIBRARY_PATH
```

So two packages are layered on the view in M1 (`fastjet` joins them in M2), not one as D2 expected.

## Corrections to the brief

The brief stays verbatim. Where a check showed one of its statements to be wrong, the correction is recorded here and
reported to the lead.

**C1. EventFormat layout: all four vectors have the 6-byte header, including the first.**
The brief says "each vector after the first". Found by T1 and confirmed independently by its reviewer, who decompressed
the basket from disk: the header at byte 0 has a bytecount ending exactly at the end of the names vector and version 9,
like the other three. The 509 entries and all seven hashes are as the brief says.

**C2. Neutral flow element → topo-cluster median ΔR: the brief's 0.0013 is not reproduced by any definition tried.**
Measured by T2: 0.00074 against `calEta`/`calPhi`; 0.00124 with flow-element pT > 1 GeV; 0.00000 against
`rawEta`/`rawPhi`, which confirms the link points at the right cluster. Lead's decision (2026-11-08): the test asserts the
brief's limit, median < 0.01 against `calEta`/`calPhi`, and also 0.00000 against `rawEta`/`rawPhi` as the strict link check.

**C3. CMS Σ constituent pT / jet pT median of 0.96 depends on the definition.**
Measured by T2: scalar sum over all 770 jets 0.9695; vector sum 0.9638; scalar sum with `Jet_pt` > 20 GeV 0.9635. Lead's
decision (2026-11-08): the test pins the vector sum over all jets, which is also the quantity that
`Jet_pt × (1 − rawFactor)` closes against.

**C4. HepMC mean status-1 count per event is 540, not 570.**
The brief's size table says 570. Measured 539.66 by T4 and confirmed by counting particle lines in the HepMC text
directly (median 544, range 209–1037). 570 is event 1's count, which the brief also states separately and which holds; no
other event has it. Lead's decision (2026-11-08): assert 540.

**C5. Charged PUPPI weights strictly between 0 and 1: 5 %, not 4 %.**
The brief says about 4 %. Measured by T5 and recomputed from the raw branches: 4.91 % of 56,457 charged candidates
(`charge != 0`); no definition tried gives 4 %. The "about 15 % exactly 1" part reproduces at 15.28 %. Lead's decision
(2026-11-08): assert 5 %.

**C6. Overshoot with Global charged pT: p99 is 1.64 over all jets, not 1.73.**
Measured by T6b: 1.641 over all 862 jets (maximum 3.10), for the Global charged plus CHSG neutral vector sum over
`JetConstitScaleMomentum_pt`. The brief's 1.73 appears only under a jet pT cut it does not state (1.734 at constit-scale
pT > 20 GeV, 1.725 at jet pT > 25 GeV). Lead's decision (2026-11-08): the test pins 1.64 with no selection.

**C7. CMS GenCands: the limit is |y| < 6, not |η| < 5.**
The brief says GenCands = HepMC status-1 with |η| < 5, with 94 % matched and the rest at |η| > 5. Measured by T8: 94.56 %
of HepMC status-1 particles have a GenCands partner, and 99.96 % of GenCands have a HepMC partner, so the brief's acceptance
limit of at least 94 % is met by the HepMC → GenCands direction. |η| < 5 would select only 86.8 % of status-1. Of the 2,935
unmatched HepMC particles, 2,915 are at |η| ≥ 6 and none between 5 and 6, matching the `PATPackedGenParticleProducer`
maxRapidity documented in `multidetector-dataset/scripts/compare_events.py`. The other 20 are photons below 60 keV whose pT
and η did not survive the packing.

**"rms 46 mm" (no correction needed).** It is the standard deviation about the mean, 46.36 mm, which is ROOT's RMS and the
same definition as the σz values in that sentence. The root mean square about zero would be 46.96 mm.

## Open questions for the lead (full list goes in the M1 report)

**Q1. The low-pT muon fix cannot be reproduced from this production as it stands.**
The fix in `compare_truthmatch.py` reads the AOD `Muons` container through `atlas_aod_dump.py`. In `prod100k_v1` the
delivered seed has no AOD (`keep: min`), PHYSLITE has no `Muons` or `JetETMiss*` container, and `AnalysisMuons` has no muon
below 3 GeV (test seed minimum 3.19 GeV). The brief's five "decisions to bring to the lead" include how to handle the
missing leptons; this is an input to that decision.

**Q2. CI needs a home for the test files.**
The brief says tests run on the four files in CI, but GitHub runners cannot read them without an EOS token as a secret
or a copy elsewhere (35 MB in total).

**Production μ (answer to the brief's check).** ATLAS μ is fixed per lumi block in all 200 of the ttbar seeds sampled. 194
seeds have two lumi blocks of 50 events each, 6 have one of 100; the sample's μ runs from 0.5 to 56.5. Over all 4,000 NERSC
seeds, the earlier production report (`pu_report_final.txt`) gives ⟨μ⟩ = 23.63, following the run-284500 MC20a profile.

## Made after the M1 report (2026-11-08)

The numbers here are one-off counts on the test seed (100 events), not from reviewed code. ATLAS
`AntiKt4TruthDressedWZJets` stand in for the common HepMC truth jets, which do not exist yet, so the matching numbers will
move a little.

**D16. The jet level comes first.** Lead's decision; collaborators are not being polled. The paired-jet table is built next
and the particle-level tables follow it, so the brief's three levels all stand. With the contents of D17 the jet table takes
48 kB/event as built (24 GB per 500k; T11, truth 4.8, ATLAS 27.1, CMS 16.2) against 272 kB (136 GB) for the per-event files, which
stay as the input. The first estimate of 34 kB left out the derived member columns (10 kB) and the full HepMC record. Only 14 %
of ATLAS flow elements and 8 % of CMS PF candidates are in those jets, so event-wide studies need the per-event files.

**D17. What a jet carries, and the storage choices left open by D8.** Lead accepted the recommendations.
- Links wherever they exist: ATLAS constituents, ghost tracks, flow element → track and → topo-cluster; CMS `JetPFCands`.
- Everything else within ΔR < 0.4 of the jet axis, with an `is_constituent` flag. The links already exclude pile-up-suppressed
  particles (100 % of ATLAS charged constituents are PV-matched; CMS jets are CHS). Keeping them adds 3–4 particles per jet and
  8 % in size. The per-event files keep the full lists.
- CMS `Track` and `PFCluster` by ΔR < 0.4 (about 15 of each per jet), marked as ΔR-associated because ATLAS's are links.
- float32. At this size nothing forces float16, which zeroed 88,115 non-zero values on the test seed.
- AK4 only. Above 200 GeV there are about 0.23 large jets per event; ATLAS large-R and CMS AK8 have different radii and stored
  thresholds (100 and 172 GeV), and CMS has no AK8 constituent table. Boosted jets would be reclustered at one radius later.

**D18. Parquet stays the store; the padded h5 export of the jet table moves forward from M3.** Lead's decision.

**D19. Selection: truth jet pT > 20 GeV, no cut on the reco partner.** Lead's decision. A reco threshold would otherwise shape
the paired sample. There is no η cut.

**D20. One row per jet per side, joined by `pair_id`.** Lead confirmed. `pair_id` is the position of the truth jet in the
event's truth-jet list, so (seed, event_number, pair_id) is the join key. A jet with a partner on only one side keeps its row.
Paired loading and the paired h5 use complete triplets only; single-detector use takes every row. Reco jets above 20 GeV with no
selected truth partner are kept with `pair_id = -1` (ATLAS 0.58, CMS 0.67 per event); those below 20 GeV are not kept. Matching
is one-to-one, closest pair first. With the common truth jets (T11), of 592 truth jets on the test seed 559 have both partners, 15
ATLAS only, 18 CMS only, 0 neither, so paired training loses 5.6 %. The ATLAS-only jets are soft hadronic ones (median truth pT
23 GeV; ATLAS stores jets from 9.7 GeV, CMS from 15). 17 of the 18 CMS-only jets are led by a muon from a W or τ decay (share of
the jet pT 0.66–1.00, truth pT 35–427 GeV): D21 keeps muons in the truth jets, CMS clusters them, and ATLAS jet inputs contain
none. Whether such jets should be truth jets at all is an open question for the lead.

**D21. Common truth jets: the definitions the brief leaves open.**
- Visible means status 1 except neutrinos (|pdgId| 12, 14, 16). Muons are visible.
- A weakly decaying B (C) hadron is a hadron containing a bottom (charm) quark with no hadron of the same flavour among its
  direct children. Quarkonia (J/ψ, χc, h_c, Υ and other mesons of a heavy quark and its own antiquark) are excluded, because
  they do not decay weakly; `T9`'s review found them counted by the first wording of this rule (3 of 557 hadrons on the test
  seed). Only hadrons with pT > 5 GeV count.
  Excluding them changes one label on the test seed, a 24.9 GeV jet whose only heavy hadron is a J/ψ: 0 here, 4 in both
  experiments' own labels.
- A jet's label is 5 if it has at least one such B hadron, otherwise 4 if it has a C hadron, otherwise 0.
- Ghost label: the hadrons enter the clustering with momentum scaled by 1e-18. Cone label: each hadron goes to its nearest stored
  truth jet if that is within ΔR < 0.3, as in ATLAS's `HadronConeExclTruthLabelID`.
- Truth jets are stored above 20 GeV (D19), sorted by decreasing pT. R = 1.0 is not built, since M2 is AK4 only (D17).

**D22. `h5py==3.13.0` is added for the h5 export.** It is not in the brief's dependency list but is implied by the brief's
"HDF5", as PyYAML is by "YAML". LCG_110 ships this version.

**Q3. Closure: the CMS matched-jet response of 1.017 appears only under nearest matching (for the lead).** Five of the brief's six
numbers reproduce on the jet table (T13): ATLAS response 0.9693, constituents 17.887 / 21.385 / 18.299, leading-jet correlation
0.9513. The CMS response is 1.0148 on the table's one-to-one pairs against the brief's 1.017. Nearest matching gives 1.0166, because
one 83.4 GeV CMS jet in event 15 serves truth jets of 50.5 and 46.4 GeV, adding a row with response 1.80; that row is the whole gap.
No one-to-one definition among 22,680 tried gives both 0.969 and 1.017. The test asserts the nearest route and says so.
The brief's "truth 18.3" is the mean over all 425 selected truth jets, not over matched ones.

**Q4. Should jets led by a prompt muon be truth jets (for the lead)?** See D20. Keeping muons follows the brief's "visible" and agrees
exactly with CMS GenJets, and the brief's 18.3 constituents reproduces with them, but 2.9 % of the truth jets are such jets, with a CMS
partner and no ATLAS one. T13's truth jets rebuilt without muons give responses of 0.992 and 1.028, so the brief's numbers keep them.

**Q5. An event with no primary vertex stops the h5 export (for the lead, before a production run).** `reco_vertex_x/y/z` are NaN there
(the reader documents it) and are not declared nullable, so `export jets` raises and later seeds are not attempted. The test seed has
none. Declaring those features and `z0_wrt_pv`, `z0_significance` nullable in `views/jets_export.yaml` needs no code change.

**D23. In an LCG view, fastjet's wheel libraries must also come first.** Otherwise LCG_110's own `libfastjetplugins.so` is loaded and
the import fails on an undefined gfortran symbol. With `$OVERLAY/fastjet/lib64` first in `LD_LIBRARY_PATH`, ahead of the pyarrow entry of
D15, all 838 tests on `main` pass in LCG_110. `h5py` 3.13.0 and `particle` 0.26.0 come from the view.

**The `max_members` limits of the h5 export come from one seed of 100 events.** That seed has no jet above 500 GeV, and member counts
roughly double from the lowest to the highest pT bin. Re-derive them on a larger sample before production. `n_total` records any
truncation.

**One unexplained hang, for M4.** Throwaway read-only scripts pinned to one CPU with `taskset` printed their output and did not exit, even
one importing only awkward. No real command reproduces it: `build truth`, `build jets`, `pair` and `build events` exit normally when
pinned. Check it under real Slurm binding.

## Made after the jet-level report (2026-11-09)

**C8. CMS matched-jet response on the jet table: 1.015, not 1.017.** Lead accepted; closes Q3. The table keeps one-to-one matching. The
brief's 1.017 is the nearest-match number, which counts one CMS jet for two truth jets (Q3).

**D24. Jets led by a prompt muon stay truth jets.** Lead accepted; closes Q4.

**D25. The vertex fields stay non-nullable.** Closes Q5. The lead accepted making them nullable subject to measuring how often it
happens, and it does not happen: over all 400,000 events of the NERSC block (7 processes, every local file) every event has exactly one
ATLAS vertex of `vertexType` 1, and CMS has `PV_npvs` ≥ 1, `PV_npvsGood` ≥ 1 and `PV_ndof` > 0 throughout. No `_valid` flags are added for
them; under D27 one would be written as 0 and counted. The 100,000 S3DF events were not counted.

**D26. Next is the jet level over the production.** Lead accepted. A probe of 37 seeds (all 7 processes, both blocks; copied to
`/pscratch/sd/j/jkrupa/collision-views/tmp/scale-probe`, unmodified CLI, login node) and scans of all 4,000 local NERSC files, one-off
and unreviewed, measured:
- Time per seed, one core, the five stages to the h5 file: 5.7 (Z) to 7.5 s (tt̄). `convert` is 80 % of it. 7.5 core-hours for the NERSC
  block, 9.4 for 5,000 seeds. Peak memory 0.64 GB (`build jets`).
- EOS to Perlmutter with the production's fetch script: about 12 s to list a seed and 9 s per HepMC file, serial; 8 parallel copies scale
  almost linearly (24 seeds in 79 s). The local check copies already hold PHYSLITE and NanoAOD for all 4,000 NERSC seeds, so that block
  needs only its 34 GB of HepMC from EOS. Staging replaces direct `root://` reading for this run.
- Output for the real mix of processes: jet table 16 GB for the NERSC block, 20 GB for 500k (the 24 GB in D16 was tt̄ alone; Z is 9–13
  kB/event, high-pT QCD 66); per-source Parquet 106 GB for the NERSC block.

**What stops the run today (found by the probe; the test seed shows none of them).**
1. A PHYSLITE file whose container is empty in all 100 events has no `AuxDyn` branches for it, and `convert` raises. 128 of the 4,000 NERSC
   seeds, all Z: `AnalysisLargeRJets` in 105, `AnalysisMuons` in 26 (3 have both). A plain reader bug.
2. ATLAS neutral flow elements and topo-clusters can have negative pT or energy (−0.008 to −0.34 GeV; 7 of 249,860 members), so `log_pt`
   or `log_energy` is NaN and the export raises. 6 of the 21 NERSC probe seeds. These are real values and 6 of the 7 are not constituents.
   Under T12's rule the features are `nullable`, which is a config change. Running the real export with each failure relaxed found no
   other feature behind them.
3. `convert` and `export jets` stop the whole sample at the first bad seed, so the batch step must isolate seeds and report them.
4. Padding limits: 4.35 % of truth jets in QCD 1800–2400 exceed `max_members` (90; largest 150), reco lists ≤ 0.4 %. Re-derive them.
5. Only tt̄ has a sample config.

**Q6. The S3DF block (for the lead).** Commit `e7b355d`, before `2af506a`, so its NanoAOD lacks 71 branches (`Track_*`, `PFCluster*`) and
`convert` raises on every S3DF seed (14 of 14 probed). Twelve of its seeds have no `cms/step6_nano.root` (listed on EOS 2026-11-09):
ttbar 1000139, 1000158–1000162, 1000269–1000271, 1000439; zmumu 1020021; qcd470to600 1050015. 1000439 also has no `PROVENANCE`. The operator's
record (S3DF provenance, 2026-11-09) treats them as final unless resubmitted. Seeds 1000367 and 1020008 failed and were recovered: both are complete. Its
final completeness and physics checks are recorded as not done.

**D27. Missing data never stops the run.** Lead's decision, replacing the strict rule of T12.
- A collection absent from a file reads as empty, and the file's provenance names it (T14). The files are not empty: all 128 PHYSLITE files of D26 item 1 have their 100 events.
- An undefined value is written as 0. Where it is expected the feature has a `_valid` flag (ATLAS negative-energy members); otherwise it is counted per file (T15).
- A seed that cannot be processed is skipped and listed, and the others carry on (T16).
- Mistakes in the configuration, such as a feature name that does not exist, still raise.
- Truth particle lists are padded to 120. The lead does not care about members beyond the limits, so the others stay as they are and D26 item 4 is closed.

**D28. How a run reports the seeds it left out (T16).** A failed seed leaves `failed/<stage>/seed<N>.txt`, one file per seed because the batch step runs seeds concurrently. A stage exits 0 when no seed failed, 3 when it finished with some seeds failed, and 1 when there was nothing to do or every seed attempted failed, so a batch job with seeds left out never looks clean and can still be told from a crash. What the configuration alone can show raises before the first seed; a feature, list or `event` block named in the export config but absent from the rows raises as `MissingFeatureError`, since it can only be seen with data. `pair` judges keys rather than seeds, so a seed left out with no rows at all does not change its status; `convert` and `validate` report that seed. An ATLAS file with no tracks or topo-clusters at all would stop on that error; none exists in the 4,000 NERSC files.

**Site.** This work runs on NERSC Perlmutter, where EOS is not mounted, which is the only reason for copying from EOS (D26).

## Made after the failed-seed fixes (2026-11-10)

**D29. The production run happens at CERN, on HTCondor, reading EOS in place.** Lead's decision, replacing staging at NERSC (D26). Every PHYSLITE, NanoAOD and
HepMC file of `prod100k_v1` is under `/eos/project/o/open-collider-sim/run2/prod100k_v1/<card>/seed<N>/`, which lxplus and its batch nodes mount, so nothing is
copied. The work is small (9.4 core-hours for 5,000 seeds, D26); what Perlmutter would add is about 2 h of copying. This session cannot log in to lxplus, so the run is
made by a separate session there (T18) from a handoff, on code pushed to GitHub. HepMC stays an input: the common truth jets and the pairing need the full
list of visible particles, which only HepMC has.

**Q6 settled by D29.** The S3DF block costs nothing extra at CERN, so the job list holds every seed directory found and the S3DF block is in the run; its 12
seeds without NanoAOD and the one without `PROVENANCE` become records (D28). The lead can exclude it.

## Made during the production run (2026-11-12)

**D30. ATLAS MET φ is byte-identical only on one CPU class; the run went ahead with it.** Lead's decision. `sources/atlas_physlite.py` takes `np.arctan2`
of float32 `mpx`, `mpy`, and NumPy's float32 kernel differs by 1 to 2 ulp (at most 4.8e-7 rad) between AVX-512 (`x86_64-v4`) and AVX2 (`x86_64-v3`)
nodes, which HTCondor's pool mixes. Six `event.met_*_phi` fields of the ATLAS source and jet-view Parquet are affected; the h5 export, CMS, HepMC and
truth are not, and the cross-site h5 checksums hold on both classes. In `prod100k_v1`, 4 of 101 chunks ran on `x86_64-v4` (`RUN_prod100k_v1.md`). Taking
`arctan2` in float64 and casting after, as HepMC and truth do, would make reruns byte-identical everywhere, as `DESIGN.md` says they are; it is left to a
later task.

**On lxplus the suite needs a copy of the test seed alone in its directory** (`specs/README.md`), as on Perlmutter: some tests convert every seed in
the test seed's parent directory, which on EOS is the whole production sample.

## Made after the production run (2026-11-12)

**D31. The second production, `prod_v2`, is run the same way, as samples of its own.** Lead's decision. `/eos/project/o/open-collider-sim/run2/prod_v2/`
holds a second production of the same seven cards: 5,000 seeds of 100 events, made at `multidetector-dataset` commit `af607a5` on 2026-11-09 and 10,
with seed numbers continuing those of `prod100k_v1` (tt̄ `seed1002501` to `seed1005000`). On 2026-11-12 every seed had all five inputs, none empty, and
its NanoAOD has the `Track_*` and `PFCluster*` branches. Its samples are `prod_v2_<card>` (T19), so that the outputs record `colviews.production =
prod_v2` and go to `<out>/prod_v2_<card>/`, next to `prod100k_v1`'s in the same `<out>`. The MET φ of D30 stays as it is: 1 to 2 float32 ulp (at most
4.8e-7 rad) is acceptable to the lead.

## Made before the `prod10M` run (2026-11-17)

**D32. CMS secondary vertices join the jet lists, and every tagger the two formats store joins the jet record.** Lead's decision, closing a gap
in D17, which never listed secondary vertices. CMS NanoAOD's `SV` collection (the inclusive vertex finder; on the test seed 219 vertices, 206 within
ΔR < 0.4 of a CMS jet) has no link to jets, so it is a ΔR list like CMS `track` and `PFCluster`, by the vertex's stored η, φ (the direction of its
momentum). ATLAS PHYSLITE has no secondary-vertex container (its `BTagging_AntiKt4EMPFlow` keeps only the GN2v00 and DL1dv01 scores), so ATLAS has
no such list; GN2 itself uses tracks only. The taggers: CMS DeepJet (`btagDeepFlav{B,CvB,CvL,QG}`), DeepCSV (`btagDeep{B,CvB,CvL}`), CSVv2,
the quark-gluon likelihood `qgl` and the pile-up ID (`puIdDisc`, `puId`), which T5 had left in `raw` and T12 out of the export; ATLAS `fJvt` and the
track variables of the quark-gluon tagger (`DFCommonJets_QGTagger_{NTracks,TracksWidth,TracksC1}`), next to GN2, DL1d and NNJvt, already exported.
The codes these fields store for "no value" (CSVv2 −10; DeepCSV and `qgl` −1; `puIdDisc` −2; the ATLAS track width and C1 −1 in jets with no
tracks) become NaN by D14, with `_valid` flags in the export. To be in place before the `prod10M` run; the existing productions keep their files
until the lead asks for a rebuild.

**D33. The third production, `prod10M`, is run the same way, as samples of its own, once its copy to EOS is complete.** Lead's decision. It is
under `/eos/project/o/open-collider-sim/run2/prod10M/<card>/seed<N>/`, tt̄ only so far (`ttbar_13TeV`, seeds from `seed2000001`), made at
`multidetector-dataset` commit `8e75e79` with 100 events per seed and the same five inputs per seed directory. On 2026-11-17 the ATLAS and CMS files
were copied first and `gen/` and `PROVENANCE` followed. Its sample is `prod10M_ttbar_13TeV`, so its outputs record `colviews.production = prod10M`
and go to `<out>/prod10M_ttbar_13TeV/`. The run uses T21's contents (D32).
