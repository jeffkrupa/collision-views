# T7: Parquet writer, sample config, pairing manifest, `convert` and `pair`

**Goal.** Turn a seed's three input files into per-source Parquet with provenance, and join the sources into a manifest,
reporting missing and duplicate keys loudly.

## Files

- `pyproject.toml`: add `pandas==2.2.3` (`docs/DECISIONS.md`, D13) and the console script `colviews = "colviews.cli:main"`
- `src/colviews/sources/__init__.py`: `READERS`, source name → `read_events`
- `src/colviews/samples.py`, `src/colviews/samples/prod100k_v1_ttbar_13TeV.yaml`
- `src/colviews/writers/__init__.py` (empty), `src/colviews/writers/parquet.py`
- `src/colviews/pairing.py`
- `src/colviews/cli.py` (subcommands `convert`, `pair`)
- `tests/test_samples.py`, `tests/test_writers_parquet.py`, `tests/test_pairing.py`, `tests/test_cli_convert_pair.py`

## Sample config

```yaml
name: prod100k_v1_ttbar_13TeV    # must equal the file name; names the output directory
sample: ttbar_13TeV
production: prod100k_v1
seed_directory: "seed{seed}"
provenance_file: PROVENANCE
sources:
  hepmc3: gen/events.hepmc3.gz
  atlas_physlite: atlas/DAOD_PHYSLITE.out.pool.root
  cms_nano: cms/step6_nano.root
```

## Public interface

```python
# samples.py
@dataclass(frozen=True)
class SampleConfig:
    name: str; sample: str; production: str; seed_directory: str; provenance_file: str
    sources: dict[str, str]       # source name -> file path relative to a seed directory

def load_sample(name: str) -> SampleConfig: ...
def find_seeds(input_base: Path, config: SampleConfig) -> list[int]:
    """Seeds present under input_base, sorted."""
def read_generation_provenance(seed_directory: Path, config: SampleConfig) -> GenerationProvenance:
    """(commit, uncommitted text) from the seed's PROVENANCE file. Raises ValueError if either is absent."""

# writers/parquet.py
def provenance_metadata(config: SampleConfig, seed: int, generation: GenerationProvenance, input_file: str) -> dict[str, str]:
    """Key-value metadata of docs/DESIGN.md for a per-seed file."""
def manifest_provenance_metadata(config: SampleConfig, converted_files: Sequence[Path]) -> dict[str, str]:
    """Key-value metadata of docs/DESIGN.md for the manifest, from the converted files' own metadata."""
def write_chunks(chunks: Iterable[ak.Array], path: Path, metadata: Mapping[str, str]) -> int:
    """Write one Parquet file (zstd), one row group per chunk, and return its row count. Writes to a temporary name and
    renames, so a file at `path` is always complete."""
def read_file_metadata(path: Path) -> dict[str, str]: ...

# pairing.py
@dataclass(frozen=True)
class PairingReport:
    sources: tuple[str, ...]
    n_events: dict[str, int]                     # per source
    n_paired: int
    missing: dict[str, list[tuple[int, int]]]    # source -> (seed, event_number) present elsewhere but not in it
    duplicates: dict[str, list[tuple[int, int]]] # source -> repeated keys
    @property
    def ok(self) -> bool: ...

def build_manifest(sample_directory: Path, config: SampleConfig) -> tuple[pa.Table, PairingReport]:
    """Join the converted sources on (seed, event_number). One row per key, sorted by key, with columns seed, event_number,
    paired (bool), and for each source <source>_file (path relative to the sample directory) and <source>_entry (row in that
    file, which is the entry in the input file; -1 when absent). A duplicated key is not paired."""
def write_manifest(sample_directory: Path, manifest: pa.Table, report: PairingReport) -> None:
    """Write manifest.parquet and pairing_report.json."""
```

## CLI

```
colviews convert <sample config name> --input-base DIR --out DIR [--seeds N ...] [--step-size N]
colviews pair <sample config name> --out DIR
```

- `convert` writes `<out>/<config name>/<source>/seed<N>.parquet` as in `docs/DESIGN.md`, adding an int64 `seed` field. An
  existing output is skipped and said so, which makes reruns resumable.
- `pair` prints a report with the counts and the first 20 problem keys to stderr, and exits non-zero unless `report.ok`.
- Local paths only for now; reading `root://` directly is M4.

## Acceptance tests

On the test seed (write outputs under `tmp_path`):

- `convert` produces one file per source; each reads back with `ak.from_parquet` equal to the reader's output, for every
  source, including jagged link columns and `raw`, and treating NaN and inf as equal.
- Provenance metadata is present and correct: production `prod100k_v1`, commit from `PROVENANCE`, sample, seed, version.
- Two runs give byte-identical files. A rerun skips existing files.
- `pair`: 100/100 events paired, exit 0, in the verified-fact sense `HepMC event_number = ATLAS eventNumber = CMS event`.
- File order differs: ATLAS entries are not equal to CMS entries for the same keys.

Failures, on small synthetic Parquet files:

- A key missing from one source appears in `report.missing`, is not paired, and the CLI exits non-zero printing it.
- A duplicate key appears in `report.duplicates` and is not paired.
- The same `event_number` in two seeds are different keys (`docs/DECISIONS.md`, D1).
- A missing `PROVENANCE` raises `ValueError`.
- A failed write leaves no file at `path`.

## Out of scope

Views, `build`, `validate`, `info` (T8), batch submission (M4).
