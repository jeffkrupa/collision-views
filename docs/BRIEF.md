# Lead's brief (verbatim copy of the task statement, 2026-11-08)

Do not edit: this is the requirement. Decisions and status live in `DECISIONS.md` and `PLAN.md`.

---

# Task: build the reader that turns open-collider-sim files into ML-ready datasets

## Where to work
- This is a new repository, `collision-views` (Python package `colviews`), pip-installable. You start in its root.
- `~/multidetector-dataset` (the generation repo, branch `global-pflow`) is available as an extra directory.
  - It is **read-only reference**: never edit, commit or push there, and never import from it.
  - If you need one of its functions, copy it into `collision-views` with a comment naming the source file and commit.
- Read these in `multidetector-dataset` first. They record the decisions this reader must reproduce:
  - `docs/open_data/FOLLOWUP_2026-10-15.md`;
  - `docs/RECO_DIFFERENCES.md`;
  - the study scripts they build on:
    - `compare_truthmatch.py`: candidate-list assembly and the low-pT muon fix;
    - `atlas_aod_dump.py`;
    - `atlas_metmaker.py`;
    - `cone_energy_study.py`.
- Provenance: every output records the production tag (e.g. `prod100k_v1`) and the `multidetector-dataset` commit it was generated with.

## Your role: organiser, not author
You plan, delegate, review and integrate. **You do not write code yourself**, not even small fixes. You may read code, run commands and tests, and edit planning documents.

For each piece of work:
1. **Plan.**
   - Keep `docs/PLAN.md` current: milestones, the task list with status, and dependencies.
   - Record decisions with their reasons in `docs/DECISIONS.md`.
2. **Specify.** Write a short task spec:
   - the goal;
   - the files to create or change;
   - the public interface (function signatures, schema fields);
   - the acceptance tests;
   - anything out of scope.

   Size tasks so one subagent can finish one in a single pass. Split anything larger.
3. **Implement.** Send the spec to an implementer subagent on its own branch or worktree.
   - Independent tasks run in parallel.
   - Dependent tasks wait for their inputs to merge.
4. **Review.** Send the diff and the spec to a *separate* reviewer subagent that did not write it. The reviewer:
   - runs the tests;
   - checks the code against the spec and the code standards below;
   - returns concrete required changes, or approval.

   Required changes go back to an implementer. Repeat until approved.
5. **Integrate.**
   - Re-run the full test suite yourself.
   - Merge and commit with a message saying what changed and why.
   - Update `docs/PLAN.md`.

If a subagent's result contradicts a verified fact below, or a review keeps failing, stop and bring it to the lead rather than working around it.

## Code standards (give these to every implementer and reviewer)
- **Understandable.**
  - A physicist new to the repo should follow any module in one read.
  - Use names from the experiments' own vocabulary (flow element, PF candidate, topo-cluster, CHSG, PUPPI weight).
  - Every public function has type hints and a docstring stating units and what each index or link refers to.
- **Structured.**
  - One responsibility per module, in the layout of the Architecture section (sources, links, pairing, truth, views, writers, CLI).
  - Experiment-specific details live in config files and source readers, never in views or writers.
- **Minimal.**
  - Write only what the current milestone needs.
  - No speculative options, plugin systems, or abstractions with a single user.
  - No dependencies beyond the listed ones.
  - Delete dead code.
  - Prefer the shorter clear version. The reviewer asks of every diff: what here could be removed?
- **Tested.**
  - Every verified fact below and every link resolution has a test.
  - Every bug fix comes with a test that would have caught it.

## Goal
- Build a reader that takes the three file types of the shared-truth dataset and writes paired, AI-ready datasets at three levels: particle, jet and event.
- Production lives under `/eos/project/o/open-collider-sim/run2/`, for example `prod100k_v1/ttbar_13TeV/seed<N>/`. More processes, generators and fast-simulation (Delphes) versions will follow.
- The design must therefore be modular: a new file type or a new sample is a new config plus, at most, one reader class.

Downstream use determines what the data must carry:
- single-detector flavour tagging (ATLAS only);
- joint ATLAS + CMS training without event linking;
- paired training, including cross-detector retrieval and ATLAS↔CMS translation, evaluated against the target experiment's real reconstruction of the same event;
- detector-transfer studies: train on one detector, then infer on or fine-tune with the other.

Every output must work both paired and unpaired (shuffled), so the pairing ablation is a flag, not a new dataset.

## Inputs
- Start from `prod100k_v1/ttbar_13TeV/seed1001341` (100 events). It is the seed the lead inspected:
  - `step6_nano.root`: CMS NanoAOD with PF candidates.
  - `DAOD_PHYSLITE.out.pool.root`: ATLAS mc20a PHYSLITE.
  - `events.hepmc3.gz`: shared generator input.
  - `pfo_weight.root`: not needed (see below).
- Then move on to the rest of the production.
- If you work from NERSC, read EOS over xrootd (`root://eosproject.cern.ch//eos/project/...`, through uproot + fsspec-xrootd) or stage a few seeds locally. Run the full-production conversion where the data is.

## Verified facts about the files
These were checked on the test files. Write each one as a test.

### Pairing
- HepMC `event_number` = ATLAS `EventInfoAuxDyn.eventNumber` = CMS `event`.
- CMS run and lumi are both 1.
- File order differs (ATLAS is shuffled), so always join on the key.

### Units
- ATLAS: MeV, mm.
- CMS: GeV, cm.
- HepMC: GeV, mm.
- Canonical output units: GeV, mm, rad.

### Vertex smearing is independent per experiment
- HepMC vertices are at the origin.
- ATLAS truth-vertex z minus CMS `GenVtx_z` has an rms of 46 mm; σz is 38 mm for ATLAS and 33 mm for CMS.
- Store each experiment's true and reconstructed hard-scatter vertex.

### Pile-up is independent
- ATLAS `actualInteractionsPerCrossing` and CMS `Pileup_nTrueInt` are separate draws.
- In the ATLAS test file, μ is fixed per lumi block: 15.5 and 31.5, 50 events each. Check what the production gives and report it.

### ATLAS PHYSLITE
Tree `CollectionTree`. Static members are `<C>Aux.<var>`; dynamic ones are `<C>AuxDyn.<var>`.

**ElementLinks**
- Each link is `{m_persKey, m_persIndex}`. `m_persKey` is a StoreGate key hash.
- The authoritative hash → container table is `MetaData/EventFormatStreamDAOD_PHYSLITE` (509 entries).
- uproot cannot stream that object, but its single basket parses directly. The layout is:
  - `vector<string>` keys;
  - `vector<string>` class names;
  - `vector<string>` parent names;
  - `vector<uint32>` hashes.
  - Each vector after the first has a 6-byte bytecount/version header.
- Build the map per file. Never hard-code it. Check it against these known values:

| Container | Key hash |
|---|---|
| InDetTrackParticles | 490246363 |
| CaloCalTopoClusters | 968116916 |
| TruthParticles | 662974859 |
| CHSGChargedParticleFlowObjects | 805826821 |
| CHSGNeutralParticleFlowObjects | 232541402 |
| GlobalCharged | 572203942 |
| GlobalNeutral | 532717177 |

- Single links (e.g. `btaggingLink`, `truthParticleLink`) come back from uproot as grouped `m_persKey` / `m_persIndex` sub-branches.
- `EventInfoAuxDyn.hardScatterVertexLink` is not readable by uproot. Use `PrimaryVertices` `vertexType == 1` instead.

**Links to resolve**
- `AnalysisJets.constituentLinks` points to the **CHSG** charged and neutral shallow copies, which are index-aligned with Global.
  - Summing CHSG constituent pT × `constituentWeights` (all 1) reproduces `JetConstitScaleMomentum_pt` to 1.0000.
  - Using Global charged pT instead overshoots (p99 1.73).
- `AnalysisJets.GhostTrack` → InDetTrackParticles.
- `AnalysisJets.btaggingLink` → `BTagging_AntiKt4EMPFlow` (GN2v00 and DL1dv01 pb/pc/pu).
- `GlobalChargedParticleFlowObjects.chargedObjectLinks[0]` → InDetTrackParticles. Flow-element kinematics equal the track's exactly (ΔR = 0).
- `GlobalNeutralParticleFlowObjects.otherObjectLinks[0]` → CaloCalTopoClusters (median ΔR 0.0013).
- `InDetTrackParticles.truthParticleLink` → TruthParticles.
- `PrimaryVertices.trackParticleLinks` → tracks.
- `AntiKt4TruthDressedWZJets.constituentLinks` → TruthParticles.

**PFlow weight and pile-up flags**
- PFlow weight = CHSG charged pT / Global charged pT. It is identical to `pfo_weight.root`, so drop that file from the pipeline.
- `CHSGCharged.matchedToPV` is the charged pile-up flag.
- `CSSKGNeutral` carries the CS+SK pT plus `CSWeight` and `SoftKillerWeight`.

**Known gaps**
- Identified electron and muon tracks are absent from the Global charged list, and `AnalysisMuons` starts at 3 GeV. Keep the low-pT muon fix from the validation study.
- Charged flow elements stop at 100 GeV; above that, the energy sits in neutral flow elements.
- There is no reco MET without METMaker. Reuse `atlas_metmaker.py` as an optional derived step.

**Truth**
- TruthParticles status-1 generator particles (barcode < 200000) equal HepMC status-1 exactly in pdgId and momentum: 570 = 570 in event 1.
- Barcodes are not HepMC ids, so match on pdgId + momentum.
- Geant4 secondaries have barcode > 200000.

### CMS NanoAOD
Tree `Events`, 1,589 branches. All links are integer index columns.

- `JetPFCands` (`jetIdx` → Jet, `pFCandsIdx` → PFCands) covers every stored AK4 CHS jet.
  - Constituents lie within ΔR 0.57.
  - Σ constituent pT / jet pT has median 0.96, because `Jet_pt` is JEC-corrected (`rawFactor`).
- `GenJetCands` → GenJet / GenCands.
- `PFCands` holds every candidate, including pile-up and HF.
  - Fields: `puppiWeight`, `puppiWeightNoLep`, `d0`/`dz` with errors, track params, hits, `pvAssocQuality`.
  - Charged PUPPI weights are almost all 0 or 1: about 15% are 1 and 4% fall in between.
  - There is no truth link: match by ΔR + charge + pT.
- `GenCands` = HepMC status-1 with |η| < 5 (94% matched by pdgId + pT + η; the rest are at |η| > 5).
- `Track` (~650 per event) and `PFClusterECAL/HCAL/HF/HO` are not linked to PF candidates. Associate them by ΔR if needed.
- `OtherPV` is capped at 3; use `PV_npvs` for the count.

### Mean sizes per event
| Source | Collection | Count |
|---|---|---|
| ATLAS | flow elements | 650 |
| ATLAS | tracks | 315 |
| ATLAS | topo-clusters | 457 |
| ATLAS | TruthParticles | 1640 |
| CMS | PFCands | 1495 |
| CMS | tracks | 646 |
| CMS | clusters | 1300 (incl. 873 HF) |
| HepMC | particles | 1700 (570 status-1) |

- Rough estimate: keeping everything at float32 costs ~0.4 MB/event uncompressed, i.e. ~200 GB per 500k events.
- Measure the real size. Don't trust this estimate.

## Architecture (the lead's requirements; layout is your call)
1. **Sources.** One reader per format (`hepmc3`, `atlas_physlite`, `cms_nano`, later `delphes`, …).
   - Each source has a YAML schema: raw collection → canonical name, fields, unit conversions, links.
   - Readers stream with `uproot.iterate` / `pyhepmc` in chunks and emit awkward arrays in canonical units.
   - Raw experiment names are kept in a `raw.*` namespace, so nothing is lost.
2. **Links.** A resolver turns every link (ElementLink, index table, p4 match, ΔR match) into jagged integer index columns on the source collection, with -1 for unresolved.
   - Truth matching is its own module, with the match method and quality stored per object.
3. **Pairing.** Join sources on the event key and write a manifest per sample: event key → (file, entry) for each source.
   - Report missing and duplicate keys loudly. On the 500k production this is the skipEvents check.
4. **Common truth (owned by the repo, computed from HepMC once):**
   - anti-kt R = 0.4 truth jets with fastjet on visible status-1 particles (R = 1.0 as an option);
   - flavour labels by ghost association of weakly decaying B/C hadrons with pT > 5 GeV, plus the ΔR < 0.3 cone label;
   - truth MET (neutrino sum);
   - the hard-process record (t, W, b, leptons, decay channel).

   Keep each experiment's own labels alongside, but the common label is the default target for cross-detector tasks.
5. **Views.** Each is a function of the resolved sources, so new samples need no changes here.
   - **Particle level:** per event, one candidate table per experiment with features and per-candidate labels (truth index, PV / pile-up flag, PFlow / PUPPI / CS+SK weights, and which reco jet it belongs to).
   - **Jet level:**
     - per reco jet: constituents (Δη, Δφ, log pT, log E, type, track parameters and significances, cluster moments), ghost tracks for ATLAS, and jet features;
     - a `pair_id` linking the ATLAS jet, CMS jet and truth jet through ΔR < 0.3 to the same HepMC truth jet. This is the paired-jet table the retrieval, transfer and translation tasks consume.
   - **Event level:** global features, MET (all variants), ρ, μ, NPV, vertices, the reco-object lists, and the truth summary.

   Store both the reconstructed (detector-frame) η and the vertex positions, so models can correct for the different beam spots.
6. **Writers.**
   - Parquet (pyarrow, zstd), partitioned by sample / source / chunk, is the canonical store.
   - Thin loaders on top: a PyTorch `Dataset` that yields (truth, ATLAS, CMS) for one event or one paired jet, with `paired=False` to shuffle partners; and padded-tensor export (HDF5 or NumPy) with masks for fixed-size models.
7. **CLI and batch.**
   - `colviews convert`, `colviews pair`, `colviews build {particles,jets,events}`, `colviews validate`, `colviews info <file>`.
   - Batch submission for wherever the data sits (HTCondor on lxplus, Slurm at NERSC): one job per input-file group; outputs are deterministic and resumable.
8. **Dependencies.** Open-source only: uproot, awkward, vector, numpy, pyarrow, fastjet, pyhepmc, particle, optional torch.
   - No Athena or CMSSW is needed to read anything.
   - Pin versions and make it run in a plain venv and in an LCG view.

## Validation (pytest, run on the four test files in CI)
Every fact in the "Verified facts" section becomes a test, at minimum:
- the key map reproduces the hashes above;
- CHSG constituent closure is within 1e-4;
- flow element → track ΔR = 0;
- neutral flow element → cluster median ΔR < 0.01;
- CMS constituents lie within ΔR 0.6;
- ATLAS truth status-1 ≡ HepMC status-1;
- CMS GenCands ⊂ HepMC status-1 with ≥ 94% matched;
- 100/100 events paired.

Physics closure, which should reproduce the lead's explorer on the same 100 events:

| Quantity | ATLAS | CMS |
|---|---|---|
| Matched-jet response (truth jet pT > 30 GeV, \|η\| < 2.5) | mean 0.969 | mean 1.017 |
| Mean constituents per matched jet (truth 18.3) | 17.9 | 21.4 |
| Leading-jet pT correlation, ATLAS vs CMS | 0.95 | |

Add round-trip tests: Parquet → loader → the same arrays.

## Milestones (stop and report after M1)
- **M1. Readers, key map, link resolver, pairing manifest, event-level Parquet on the test files; all tests green.**
  Send:
  - a one-page design note with the schema and the canonical field list per source;
  - measured throughput (events/s per core);
  - output size per event, with and without pile-up candidates.
- **M2.** Common truth module, jet-level paired table and particle-level tables.
- **M3.** Loaders (paired and unpaired), tensor export, and docs with a 20-line example that trains nothing but iterates paired jets.
- **M4.** Scale test on the full `prod100k_v1` tt̄ sample, with the size and runtime table.

## Decisions to bring to the lead, not make silently
- Whether to keep full pile-up candidate lists or a PV-associated subset by default (size vs. use for pile-up studies).
- float16 or float32 for features.
- Reco-jet pT threshold and which jet collections to include (large-R? CMS AK8?).
- Whether to resolve CMS `Track` and `PFCluster` to jets by ΔR in the default jet view.
- How to handle the ATLAS leptons missing from the flow-element list in particle-level views: add them from the lepton containers or leave them out.

Use the same report format as before: what was built, test results, numbers, open questions, and commits.
