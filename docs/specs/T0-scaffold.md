# T0: scaffold, pins, test fixture, schema loader

**Goal.** A pip-installable empty package, the shared test fixture, and the code that loads and validates the YAML source
schemas described in `docs/DESIGN.md`. Every later task builds on this.

## Files

- `pyproject.toml`, `README.md` (three lines: what it is, how to install, how to run the tests), `.gitignore`
- `src/colviews/__init__.py` (`__version__` only)
- `src/colviews/schema.py`
- `tests/conftest.py`, `tests/test_schema.py`

## pyproject

- Backend setuptools, `src` layout, `requires-python = ">=3.11"`.
- Dependencies pinned exactly, M1 only: `uproot==5.7.1`, `awkward==2.9.0`, `numpy==2.4.4`, `pyarrow==24.0.0`,
  `pyhepmc==2.16.1`, `PyYAML==6.0.2`, `fsspec-xrootd==0.5.5`. Extra `test`: `pytest==9.0.3`.
- Package data: `schemas/*.yaml` and `samples/*.yaml` under `colviews`.
- Console script `colviews = "colviews.cli:main"` is **not** added yet (T7).

## Public interface: `colviews/schema.py`

```python
UNIT_KINDS = ("energy", "length", "inverse_energy")

@dataclass(frozen=True)
class FieldSpec:
    name: str           # canonical name
    branch: str         # raw branch name, relative to the container
    unit: str | None    # one of UNIT_KINDS, or None for dimensionless and angular fields

@dataclass(frozen=True)
class LinkSpec:
    name: str                   # column stem: produces <name>_index and, with several targets, <name>_target
    kind: str                   # element_link | element_link_list | element_link_first | index_table
    targets: dict[str, str]     # raw container -> canonical collection; insertion order defines the target codes
    branch: str | None          # element_link*: raw branch name
    table: str | None           # index_table: raw name of the table collection
    parent: str | None          # index_table: column of the table pointing at this collection
    child: str | None           # index_table: column of the table pointing at the target

@dataclass(frozen=True)
class ShallowCopySpec:
    prefix: str                 # column prefix on the collection, e.g. "chsg"
    container: str              # raw container of the shallow copy
    fields: tuple[FieldSpec, ...]

@dataclass(frozen=True)
class CollectionSpec:
    name: str
    container: str | None       # None only for the event record
    fields: tuple[FieldSpec, ...]
    links: tuple[LinkSpec, ...]
    shallow_copies: tuple[ShallowCopySpec, ...]

@dataclass(frozen=True)
class IgnoreRule:
    pattern: str                # fnmatch pattern on the raw branch name
    reason: str

@dataclass(frozen=True)
class SourceSchema:
    source: str
    tree: str | None            # None for non-ROOT sources
    event_number: str | None    # raw branch; None for non-ROOT sources
    energy_to_gev: float        # multiply a raw energy by this to get GeV
    length_to_mm: float         # multiply a raw length by this to get mm
    event: CollectionSpec
    collections: tuple[CollectionSpec, ...]
    ignore: tuple[IgnoreRule, ...]

    def scale(self, unit: str | None) -> float:
        """Factor converting a raw value of this unit kind to canonical units (1.0 for None)."""

def parse_schema(text: str, origin: str) -> SourceSchema:
    """Parse and validate YAML text. `origin` names it in error messages."""

def load_schema(source: str) -> SourceSchema:
    """Load the packaged schemas/<source>.yaml."""
```

Accepted unit names in the YAML `units` block: energy `MeV`, `GeV`; length `mm`, `cm`.

## Validation in `parse_schema`

Raise `ValueError` naming `origin` and the offending key for: an unknown key at any level (a typo must not pass), an
unknown unit name or unit kind, an unknown link kind, a missing required key, a link target naming a collection the schema
does not declare, duplicate canonical names within a collection.

## Test fixture: `tests/conftest.py`

- Session fixture `testdata -> pathlib.Path`, from the environment variable `COLVIEWS_TESTDATA`.
- When the variable is unset or the directory is missing, `pytest.fail` with a message saying how to set it. Never skip.

## Acceptance tests

- A small YAML string (defined in the test) parses into the expected dataclasses, including one link of each kind and one
  shallow copy.
- `scale`: MeV → energy 1e-3, cm → length 10, MeV → inverse_energy 1000, `None` → 1.0.
- Each invalid case listed above raises `ValueError` whose message names the offending key and the origin.
- Target codes follow YAML insertion order.
- The `testdata` fixture fails (not skips) with the variable unset; use `pytester` or an equivalent subprocess test.
- `pip wheel --no-deps` builds, with output under `/pscratch/sd/j/jkrupa/collision-views/tmp/T0/`. Check this by hand and
  say so in your report; it needs no test.

## Out of scope

Reading any ROOT or HepMC file, the actual source YAML files, the CLI, link resolution.
