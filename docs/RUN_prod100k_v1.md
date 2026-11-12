# The jet level over `prod100k_v1` (T18)

Run on CERN HTCondor on 2026-11-12, reading EOS in place (D29), from lxplus with the scripts of `batch/htcondor/` (T17) at commit `812e239`, by
`docs/HANDOFF_LXPLUS.md`. Output: `/eos/project/o/open-collider-sim/run2/colviews/prod100k_v1_<card>/`, with the job list and the submission record in
`<out>/_batch/`. The S3DF block is in (D29). No code was changed.

## What was run

1. **Environment** on lxplus986 (EL9): LCG_110 `x86_64-el9-gcc14-opt` with `make_overlay.sh`. The overlay holds exactly `pyarrow` 24.0.0 (LCG's has no
   zstd), `pyhepmc` 2.16.1 and `fastjet` 3.5.2.0, as on Perlmutter; `env.sh`'s version check passes.
2. **Suite**: see Test results.
3. **Cross-site check**: `job.sh` interactively on ttbar 1000600, 1000100, 1001341 and zmumu 1020400 into local disk.
4. **Job list**: `make_jobs.py --input-root /eos/project/o/open-collider-sim/run2/prod100k_v1` in 6.4 s, 101 lines: ttbar 50, zee 13, zmumu 13,
   qcd80to120 10, 5 each for the other three. Every card's seeds are exactly the ranges of the handoff, 5,000 in all.
5. **Test submission** into `/eos/project/o/open-collider-sim/tests/colviews_2026-11-11/`: `condor_submit -dry-run`, then clusters 4667912 and
   4667913 (a rerun), one job each of ttbar 1000100, 1000139, 1000600; `finish.sh` after each.
6. **The run**: cluster 4667914, 101 jobs, submitted 09:26:49 UTC. 100 jobs started within 2 min. No job was held, evicted or resubmitted.
7. **Finish**: `finish.sh` per sample, 59.6 min in all (ttbar 32.6 min).

## Test results

- **Suite**: `1001 passed in 708.61s (0:11:48)` in LCG_110 with the overlay, `COLVIEWS_TESTDATA` a copy of the test seed's five input files in
  `/tmp/jekrupa/colviews-testdata/prod100k_v1/ttbar_13TeV/seed1001341/` (byte-identical to EOS by `cmp`).
  The handoff's command pointed `COLVIEWS_TESTDATA` at the seed on EOS in place. That does not work: `_convert` in `tests/test_cli_convert_pair.py` and
  one test in `tests/test_failed_seeds.py` convert every seed in the test seed's parent directory, and `tests/test_samples.py` expects it to hold only that
  seed. The first attempt converted the whole ttbar sample into local scratch; it was stopped after 20 h and 61 GB, with 4 fixture errors (the fixture
  expects `convert` to exit 0; over the sample it exits 3). Nothing was written to EOS, and nothing under `prod100k_v1/` has an mtime after
  2026-11-11 13:00. The handoff and `docs/specs/README.md` now give the copy.
- **Cross-site checksums**: all four h5 files are byte-identical to Perlmutter's (sha256 and size) on every machine they were made on: lxplus986
  interactively (AMD EPYC Milan, `x86_64-v3`), the test jobs on Intel AVX-512 nodes (`x86_64-v4`; 1000100, 1000600) and the run on `x86_64-v3` nodes (all four).
- **ATLAS MET φ depends on the CPU at the last bit** (decision D30). Between the interactive run and a test job, the CMS, HepMC and truth Parquet
  and the h5 are byte-identical, but the ATLAS source and ATLAS jet-view Parquet differ in six fields only, `event.met_{truth,truth_int,truth_int_out,
  truth_int_muons,soft_clus,soft_trk}_phi`, by 1 to 2 float32 ulp (at most 4.8e-7 rad), in 8 to 53 % of rows per field. `sources/atlas_physlite.py:202` takes
  `np.arctan2` of float32 `mpx`, `mpy`, and NumPy's float32 kernel for AVX-512 differs from the AVX2 one; the other `arctan2` calls (HepMC, truth jets)
  work in float64 and are cast after, which hides it. In the run, 97 jobs ran on `x86_64-v3` nodes and 4 on `x86_64-v4`: qcd170to300 1040051–1040100,
  qcd470to600 1050001–1050050, zmumu 1020501–1020550 and 1020601–1020625.
- **Test submission checks**, all passed:
  - HTCondor is 25.0.14, not the 24.0.7 of the handoff. The dry run gives one job per line with the whole seed list in `Args`, and the
    "submitted to cluster N." line that `submit.sh` reads.
  - HTCondor transfers `launch.sh` from the clone. It finds the one `code-<commit>.tar.gz`, and the log names `code commit=812e239…`.
  - Submitted from AFS through the default schedd (`bigbird101`), the job writes to `/eos/project/o/open-collider-sim/` through FUSE with the
    credential. `mkdir -p`, the copy to a temporary name and `mv -f` onto existing files (the rerun) work, with no temporary names left. The rerun
    replaced all 20 files, the record included. `finish.sh` replaces `manifest.parquet` on EOS. `finish.sh` took 15 to 20 s over FUSE for 3 seeds.
  - Status 3 with the record for 1000139 (`FileNotFoundError` on `cms/step6_nano.root`). 20 files delivered and no manifest.
  - Stage times 35 / 2 / 3 / 4 / 3 s for 3 seeds, and 67 s of wall time.
  - The `.out` and `.err` files come back to AFS at exit, but the schedd puts the cluster log in its own `/var/spool/userlogs/…`, not in
    `batch/htcondor/logs/`, so `condor_wait` cannot follow it. Follow the jobs with `condor_q` and `condor_history`.
  - `submit.sh` records `<out>` after `realpath`, as `/eos/project-o/…`. That is the same directory through the `/eos/project/o` symlink.

## Numbers

**Per card.** Seeds left out are all `convert` records, exactly the 12 expected: no `cms/step6_nano.root` (`FileNotFoundError`), except 1000439,
whose first line is `ValueError: …/seed1000439/PROVENANCE: provenance file is absent`. No other stage left a seed out. Paired jets are complete
triplets (truth jet > 20 GeV with an ATLAS and a CMS partner, D19, D20). Sizes are bytes on EOS, divided by paired events.

| Card | Seeds | Left out (`convert`) | Paired events | Truth jets | Paired jets | Per-source Parquet | Jet table | h5 |
|---|---|---|---|---|---|---|---|---|
| ttbar | 2,500 | 10: 1000139, 1000158–1000162, 1000269–1000271, 1000439 | 249,000 | 1,474,502 | 1,389,519 (94.2 %) | 65.75 GB, 264 kB/ev | 11.69 GB, 47.0 kB/ev | 6.49 GB |
| zee | 625 | 0 | 62,500 | 132,281 | 128,654 (97.3 %) | 13.55 GB, 217 kB/ev | 0.79 GB, 12.7 kB/ev | 0.70 GB |
| zmumu | 625 | 1: 1020021 | 62,400 | 132,152 | 31,175 (23.6 %) | 13.42 GB, 215 kB/ev | 0.55 GB, 8.8 kB/ev | 0.59 GB |
| qcd80to120 | 500 | 0 | 50,000 | 160,757 | 155,764 (96.9 %) | 12.34 GB, 247 kB/ev | 1.41 GB, 28.2 kB/ev | 0.88 GB |
| qcd170to300 | 250 | 0 | 25,000 | 100,902 | 98,159 (97.3 %) | 6.54 GB, 262 kB/ev | 1.02 GB, 40.9 kB/ev | 0.57 GB |
| qcd470to600 | 250 | 1: 1050015 | 24,900 | 119,704 | 116,860 (97.6 %) | 6.95 GB, 279 kB/ev | 1.42 GB, 56.9 kB/ev | 0.72 GB |
| qcd1800to2400 | 250 | 0 | 25,000 | 122,000 | 119,664 (98.1 %) | 6.93 GB, 277 kB/ev | 1.66 GB, 66.4 kB/ev | 0.82 GB |
| **Total** | **5,000** | **12** | **498,800** | **2,242,298** | **2,039,795 (91.0 %)** | **125.47 GB, 252 kB/ev** | **18.54 GB, 37.2 kB/ev** | **10.77 GB** |

- 499,900 events were read (1000439 has no `PROVENANCE`, so none of its); 498,800 paired, as expected.
- zmumu's low paired fraction is D20, D21 and D24: its truth jets are mostly the two muons, which CMS clusters and ATLAS jet inputs do not contain.
  The jet views show it: zmumu has 66,293 ATLAS jets against 127,578 CMS.
- Over all cards the jet views hold 2,242,298 truth, 2,415,502 ATLAS and 2,472,002 CMS rows.
- **Size per output kind**: `atlas_physlite` 69.87 GB, `cms_nano` 31.68 GB, `hepmc3` 23.92 GB, `truth` 0.14 GB; jet views ATLAS 10.87, CMS 5.77,
  truth 1.90 GB; h5 10.77 GB; manifests and pairing reports 1.1 MB; records 36 kB.
  In all, 154.9 GB in 39,965 files, against the expected 130 + 20 + 11 GB.

**Time per seed per stage**, the mean over the job logs' `[job] stage=` lines (seconds; one core):

| Card | convert | pair | build truth | build jets | export jets | Total |
|---|---|---|---|---|---|---|
| ttbar | 13.87 | 0.16 | 0.31 | 1.24 | 0.73 | 16.31 |
| zee | 13.33 | 0.15 | 0.27 | 1.10 | 0.55 | 15.40 |
| zmumu | 13.53 | 0.16 | 0.29 | 1.09 | 0.56 | 15.64 |
| qcd80to120 | 13.01 | 0.15 | 0.30 | 1.15 | 0.60 | 15.20 |
| qcd170to300 | 13.54 | 0.16 | 0.33 | 1.24 | 0.73 | 15.99 |
| qcd470to600 | 12.37 | 0.14 | 0.29 | 1.14 | 0.70 | 14.64 |
| qcd1800to2400 | 15.57 | 0.16 | 0.37 | 1.50 | 0.90 | 18.49 |
| **All** | **13.67** | **0.16** | **0.31** | **1.20** | **0.68** | **16.01** |

- The stages take 22.2 core-hours over 5,000 seeds, 2.4 times D26's 9.4. `convert` is 85 % of it (Perlmutter 80 %). The jobs' user CPU is 19.7 h,
  so the stages are mostly CPU-bound, which suggests slower batch cores rather than waiting on FUSE. Not investigated.
- **Wall time of the run**: 45 min, from submission (09:26:49 UTC) to the last job's end (10:11:53). The jobs ran from 09:28:06 to 10:11:53.
  `finish.sh` then took 59.6 min, run on lxplus one sample after another.
- **Per job**: wall median 2,502 s, max 2,624 s (73 % of `microcentury`'s 3,600 s). The stages take 732 to 925 s per card on average. The rest, 1,298 to
  1,684 s, is mostly delivery: about 400 files per job, each a `mkdir -p`, `cp` and `mv` through FUSE, with 100 jobs copying at once. That came to about
  10 files per minute per job, 1,200 per minute overall. The test job delivered its 20 files in about 20 s. The summed wall time is 66.2 h.
- **Memory and disk**: HTCondor's `MemoryUsage` peaks at 440 MB, which is a sample and may miss short peaks (Perlmutter 0.64 GB, D26), against 2 GB
  requested. Disk peaks at 2.03 GB against 4 GB.

**`validate --view jets` totals** (`finish.sh`, all seven samples valid; exit 0, or 3 where a record exists):

| | Seeds |
|---|---|
| Unexpectedly missing values, over the h5 files | 0 in every sample |
| CMS `track` and `pf_cluster_{ecal,hcal,hf,ho}` absent | 988: every S3DF seed with NanoAOD (ttbar 490, zee 125, zmumu 124, qcd80to120 100, qcd170to300 50, qcd470to600 49, qcd1800to2400 50) |
| ATLAS `large_r_jet` absent | 128: NERSC 105 (zee 10, zmumu 95), S3DF 23 (zee 1, zmumu 22) |
| ATLAS `muon` absent | 30, all zee: NERSC 26, S3DF 4 |
| Both ATLAS collections absent | 3, all NERSC |

The NERSC block reproduces D26's scan exactly (105, 26, 3 with both). The S3DF counts are new. No ATLAS collection is absent in ttbar or QCD.

## Open questions

1. **ATLAS MET φ is byte-identical only on one CPU class** (D30). `DESIGN.md` says reruns are byte-identical; across HTCondor's mixed pool they are not, in
   six ATLAS fields at the last float32 bit. Taking `arctan2` in float64 and casting after, as HepMC and truth do, would remove it. That is a small task,
   but it changes those bytes in the ATLAS source and jet-view files of every seed.
2. **Delivery takes about two thirds of each job's wall time.** A larger run would bring the longest jobs close to `microcentury`'s hour. Options: fewer
   files per job, a longer flavour, or fewer jobs at once. All are T17 changes.
3. **The tests depend on where the test seed sits.** Passing `--seeds` in the two `convert` calls without it would let `COLVIEWS_TESTDATA` point at EOS in
   place. That is a test change; the docs now give a copy instead.
4. **The 2.4× per-seed time** against Perlmutter is unexplained beyond CPU-bound stages. It matters only for runs much larger than this one.

Minor: `job.sh` run outside HTCondor leaves its `mktemp` scratch directory behind. On lxplus986, the three ttbar files of the interactive run's local
`atlas_physlite/` were deleted at 03:10 by something outside this work, while the other directories were untouched; they were only local copies. The test
directory `/eos/project/o/open-collider-sim/tests/colviews_2026-11-11/` (120 MB) is still there.

## Commits

- The run is at `812e239` (T17's scripts, unchanged). This commit adds this report and D30, sets T18 in `PLAN.md`, and corrects the lxplus test command
  in `HANDOFF_LXPLUS.md` and `docs/specs/README.md`.
