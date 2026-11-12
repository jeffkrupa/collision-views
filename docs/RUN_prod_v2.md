# The jet level over `prod_v2` (T20)

Run on CERN HTCondor on 2026-11-12, reading EOS in place (D29, D31), from lxplus with the scripts of `batch/htcondor/` at commit `967efd2` (T19's
`prod_v2` samples and `make_jobs.py --production`), as T18 was run (`RUN_prod100k_v1.md`). Output: `/eos/project/o/open-collider-sim/run2/colviews/prod_v2_<card>/`,
next to `prod100k_v1`'s, with the job lists and submission records in `<out>/_batch/`. The MET φ of D30 was left as it is (D31).

`prod_v2` is the second production of the same seven cards: 5,000 seeds of 100 events at `multidetector-dataset` commit `af607a5`, made on 2026-11-09
and 10, with seed numbers continuing those of `prod100k_v1` (tt̄ 1002501–1005000, zee 1010626–1011250, zmumu 1020626–1021250, qcd80to120
1030501–1031000, qcd170to300 1040251–1040500, qcd470to600 1050251–1050500, qcd1800to2400 1060251–1060500). Before the run, every seed had all five
inputs, none empty, and its NanoAOD has the `Track_*` and `PFCluster*` branches (1,589 branches, as `prod100k_v1`'s NERSC block).

## What was run

1. **Code** (T19): seven `samples/prod_v2_<card>.yaml` and a required `--production` option of `make_jobs.py`, specified, implemented on its own branch,
   reviewed and approved, merged as `5e77d5c`.
2. **Probe**: before T19, the five stages and `validate` on tt̄ 1002501 and 1004999 into local disk with the `prod100k_v1` config, to see that the
   readers take `af607a5`'s files: exit 0 throughout, 567 and 574 paired jets.
3. **Job list**: `make_jobs.py --production prod_v2 --input-root /eos/project/o/open-collider-sim/run2/prod_v2` in 4.4 s, 101 lines: tt̄ 50, zee 13,
   zmumu 13, qcd80to120 10, 5 each for the other three, 5,000 seeds, each card exactly its range. `<out>/_batch/jobs-prod_v2.txt`.
4. **Dry run** of the whole list: 101 jobs, each with its whole seed list in `Args`.
5. **Test submission** into `/eos/project/o/open-collider-sim/tests/colviews_2026-11-12/`: cluster 4670015, one job of tt̄ 1002501, 1003750, 1005000
   (first, middle, last), submitted 20:12:43 UTC; `finish.sh` after it.
6. **The run**: cluster 4670016, 101 jobs, submitted 20:17:41 UTC. No job was held or evicted.
7. **Finish**: `finish.sh` for the seven samples, run at once on lxplus. tt̄'s found the empty file below (exit 1); its chunk was rerun (cluster 4670046,
   the lead's decision) and tt̄'s `finish.sh` run again: valid, exit 3 for its record. The other six: exit 0, and 3 for qcd1800to2400's record.

## Test results

- **Suite**: `1010 passed in 689.73s` (implementer) and `1010 passed in 680.25s` (reviewer) on T19's branch, in LCG_110 with the overlay and the local
  copy of the test seed: the 1,001 of T18 and 9 new tests.
- **Test job**: exit 0, the commit submitted in its log, stage times 40 / 3 / 3 / 7 / 4 s, 73 s of wall time, 74 MB and 325 MB of disk; 24 files
  delivered with no temporary names left; `colviews.production = prod_v2` and the generation commit `af607a5` in the files; `finish.sh` exit 0 in 13 s.
  The same three seeds run interactively with `job.sh` on lxplus986 give all 24 files byte-identical to the job's. Their h5 sha256:
  1002501 `9eaf12b5…2052`, 1003750 `a11fe6bd…3076`, 1005000 `acc0585c…7988`. There is no Perlmutter reference for `prod_v2`.
- **An empty file delivered by a job that exited 0.** tt̄'s `validate` found `views/jets/truth/seed1004072.parquet` at 0 bytes. The EOS server had it at
  size 0 with status `fuse::needsflush` and a modification time of 1970: the batch node's FUSE client had renamed it into place and the job ended before the
  contents were flushed. `job.sh` checks the `cp` and the `mv`, and both succeeded. A search of all of `<out>` for empty files or files dated 1970 found
  five more, all in `prod_v2` (tt̄ `atlas_physlite/seed1004583`, `truth/seed1004552`; zee `truth/seed1011223`, `views/jets/cms_nano/seed1010852`,
  `views/jets/truth/seed1011050`). Those are `healthy` on the server, read with their full row counts, and are byte-identical to an interactive rebuild of
  their seeds; only the timestamp was lost. `prod100k_v1` has none. The chunk of 1004072 (job 56, tt̄ 1004051–1004100) was resubmitted with `submit.sh`
  (cluster 4670046, exit 0, 400 files replaced), and the file is now 469,318 bytes, `healthy`, and byte-identical to the rebuild.
- **ATLAS MET φ** (D30): this time 67 of the 101 jobs ran on `x86_64-v4` nodes and 34 on `x86_64-v3` (T18: 4 and 97). The rebuild on lxplus986 (v3)
  of three zee seeds whose job ran on a v4 node differs from EOS in five `event.met_*_phi` fields of the ATLAS source and jet-view Parquet only, by at most
  2.4e-7 rad, as D30 says.

## Numbers

**Per card.** The two seeds left out are both `convert` records, on the CMS side: in one event each, `GenJetCands` has rows whose `jetIdx` equals
`nGenJet`, constituents of a gen jet that is not stored in `GenJet` (tt̄ 1003938, event 0: 11 rows with `jetIdx` 7 of 7 jets; qcd1800to2400 1060261,
event 6: 10 rows with `jetIdx` 6 of 6). `links.py` refuses an index outside its owner, and the record's first line is
`ValueError: event position 0: parent index 7 outside [0, 7)`. No such row was seen in the 4,988 seeds of `prod100k_v1`. No other stage left a seed out.
Paired jets and sizes are as in `RUN_prod100k_v1.md`.

| Card | Seeds | Left out (`convert`) | Paired events | Truth jets | Paired jets | Per-source Parquet | Jet table | h5 |
|---|---|---|---|---|---|---|---|---|
| tt̄ | 2,500 | 1: 1003938 | 249,900 | 1,480,207 | 1,395,560 (94.3 %) | 67.94 GB, 272 kB/ev | 12.19 GB, 48.8 kB/ev | 6.77 GB |
| zee | 625 | 0 | 62,500 | 132,680 | 129,042 (97.3 %) | 14.05 GB, 225 kB/ev | 0.82 GB, 13.2 kB/ev | 0.72 GB |
| zmumu | 625 | 0 | 62,500 | 132,272 | 31,316 (23.7 %) | 13.92 GB, 223 kB/ev | 0.58 GB, 9.2 kB/ev | 0.61 GB |
| qcd80to120 | 500 | 0 | 50,000 | 159,919 | 154,883 (96.9 %) | 12.74 GB, 255 kB/ev | 1.45 GB, 29.1 kB/ev | 0.90 GB |
| qcd170to300 | 250 | 0 | 25,000 | 101,052 | 98,301 (97.3 %) | 6.77 GB, 271 kB/ev | 1.06 GB, 42.5 kB/ev | 0.59 GB |
| qcd470to600 | 250 | 0 | 25,000 | 120,150 | 117,215 (97.6 %) | 7.18 GB, 287 kB/ev | 1.48 GB, 59.1 kB/ev | 0.76 GB |
| qcd1800to2400 | 250 | 1: 1060261 | 24,900 | 121,770 | 119,363 (98.0 %) | 7.18 GB, 288 kB/ev | 1.73 GB, 69.3 kB/ev | 0.85 GB |
| **Total** | **5,000** | **2** | **499,800** | **2,248,050** | **2,045,680 (91.0 %)** | **129.77 GB, 260 kB/ev** | **19.31 GB, 38.6 kB/ev** | **11.19 GB** |

- The inputs hold 500,000 events; 499,800 paired, the 100 of each seed left out being unpaired on the CMS side.
- With `prod100k_v1`: 998,600 paired events and 4,085,475 paired jets over 10,000 seeds.
- The jet views hold 2,248,050 truth, 2,424,114 ATLAS and 2,478,754 CMS rows. zmumu again has about half as many ATLAS jets as CMS (66,699 against
  127,672; D20, D21, D24).
- **Size per output kind**: `atlas_physlite` 69.86 GB, `cms_nano` 35.96 GB, `hepmc3` 23.94 GB, `truth` 0.14 GB; jet views ATLAS 10.90, CMS 6.51,
  truth 1.91 GB; h5 11.19 GB; manifests and pairing reports 1.0 MB. In all, 160.4 GB in 40,006 files. CMS is 4.3 GB above `prod100k_v1`'s and its jet
  view 0.7 GB, because every seed now has the track and PF-cluster branches that the S3DF block lacked.

**Time per seed per stage**, the mean over the 101 jobs' `[job] stage=` lines (seconds; one core):

| Card | convert | pair | build truth | build jets | export jets | Total |
|---|---|---|---|---|---|---|
| tt̄ | 15.79 | 0.16 | 0.38 | 1.51 | 0.85 | 18.70 |
| zee | 13.94 | 0.15 | 0.30 | 1.32 | 0.63 | 16.34 |
| zmumu | 14.33 | 0.18 | 0.32 | 1.27 | 0.57 | 16.67 |
| qcd80to120 | 17.01 | 0.20 | 0.44 | 1.77 | 0.95 | 20.37 |
| qcd170to300 | 17.48 | 0.20 | 0.46 | 1.86 | 1.04 | 21.03 |
| qcd470to600 | 17.42 | 0.20 | 0.47 | 1.93 | 1.15 | 21.17 |
| qcd1800to2400 | 18.33 | 0.20 | 0.48 | 1.96 | 1.19 | 22.15 |
| **All** | **15.79** | **0.17** | **0.38** | **1.54** | **0.84** | **18.73** |

- The stages take 26.0 core-hours, 17 % more per seed than T18's 16.01 s; `convert` is 84 % of it. The jobs' user CPU is 24.1 h. Most jobs ran on
  `x86_64-v4` nodes this time, which may account for the difference. Not investigated.
- **Wall time of the run**: 51 min from submission (20:17:41 UTC) to the last job's end (21:09:00); the jobs ran from 20:18:41. The rerun of one chunk took
  19 min more. `finish.sh`, run for the seven samples at once, took 4 to 27 min per sample (tt̄ 1,626 s), and 703 s for tt̄'s second run.
- **Per job**: wall median 2,526 s, max 3,005 s (83 % of `microcentury`'s 3,600 s; T18 2,624 s). Delivery, the wall time beyond the stages, has a
  median of 1,487 s and a maximum of 2,152 s, 63 % of the summed wall time (69.6 h). The rerun's job left the queue 19 min after its submission.
- **Memory and disk**: `MemoryUsage` peaks at 416 MB against 2 GB requested, disk at 2.13 GB against 4 GB.

**`validate --view jets` totals** (`finish.sh`; all seven samples valid after the rerun; exit 0, or 3 where a record exists):

| | Seeds |
|---|---|
| Unexpectedly missing values, over the h5 files | 0 in every sample |
| CMS `track` and `pf_cluster_{ecal,hcal,hf,ho}` absent | 0 |
| ATLAS `large_r_jet` absent | 127: zee 17, zmumu 110 |
| ATLAS `muon` absent | 31, all zee |
| Both ATLAS collections absent | 0 |

No ATLAS collection is absent in tt̄ or QCD, as in `prod100k_v1`.

## Open questions

1. **A delivered file can be empty although its job exits 0.** One of 40,000 files here, none of 40,000 in T18. `job.sh` trusts the `cp` and `mv`
   through FUSE; a check after delivery, such as the server's size of each delivered file against the scratch file's, would turn this into a nonzero exit
   and a resubmission. Until then, the search for empty or 1970-dated files above, run after every run, finds it. A T17 change.
2. **`GenJetCands` rows of a gen jet not in `GenJet`.** Two seeds of 5,000 in `prod_v2`, none in `prod100k_v1`. It may come from `af607a5`'s NanoAOD
   configuration. Either the generating side fixes it, or `cms_nano.py` drops such rows and records it, which is a lead's decision; until then each costs
   its seed.
3. **Delivery is still about two thirds of each job's wall time**, and the longest job reached 83 % of the hour (T18's open question 2).
4. **ATLAS MET φ** differs at the last bit in the two thirds of `prod_v2` that ran on `x86_64-v4` (D30, D31); accepted by the lead.

The test directory `/eos/project/o/open-collider-sim/tests/colviews_2026-11-12/` (100 MB) is still there, as is T18's `colviews_2026-11-11`.

## Commits

- `23d8182`: the spec of T19 and D31. `5e77d5c`: T19 merged. `967efd2`: the plan. The run is at `967efd2`. This commit adds this report and sets T20 in
  `PLAN.md`.
