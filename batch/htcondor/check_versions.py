"""The version check of env.sh: every dependency pinned in pyproject.toml must import at its pinned version, so that
the outputs of the batch run are made with exactly the versions tested, and pyarrow must have the codec colviews
writes Parquet with.

Prints one line to stderr per pin that fails, naming the package, the version found and the pin, or the missing codec,
and exits 1 if any does. With --pins-to-install it prints only those pins instead, as `<name>==<version>` on stdout,
and exits 0: these are what make_overlay.sh installs.
"""

import argparse
import importlib
import sys
import tomllib
from importlib import metadata
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
# Every Parquet file of colviews is written with zstd (writers/parquet.py, pairing.py). LCG_110's pyarrow is the pinned
# 24.0.0 built without it (docs/DECISIONS.md, D15), which its version does not show.
PARQUET_CODEC = "zstd"


def pinned_versions() -> dict[str, str]:
    """Distribution name -> pinned version, for every requirement of pyproject.toml, the optional ones included.

    Raises ValueError naming a requirement that is not pinned with `==`.
    """
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    optional = project.get("optional-dependencies", {}).values()
    pins = {}
    for requirement in [*project["dependencies"], *(entry for extra in optional for entry in extra)]:
        name, separator, version = requirement.partition("==")
        if not separator:
            raise ValueError(f"{PYPROJECT}: requirement {requirement!r} is not pinned with ==")
        pins[name.strip()] = version.strip()
    return pins


def _public_packages(distribution: metadata.Distribution) -> list[str]:
    """The public top-level packages a distribution installs: the directories of its files that hold an __init__.py,
    without a leading underscore. A private one is no import of colviews: LCG_110's PyYAML, built without libyaml,
    has a `_yaml` that raises ModuleNotFoundError by design, and `yaml` imports at 6.0.2."""
    files = distribution.files or []
    packages = {file.parts[0] for file in files if len(file.parts) == 2 and file.name == "__init__.py"}
    return sorted(package for package in packages if not package.startswith("_"))


def version_problem(name: str, pin: str) -> str | None:
    """Why distribution `name` does not import at version `pin`, or None if it does.

    The distribution found first on sys.path must have version `pin`, and each of its public top-level packages must
    import, with a __version__, where it has one, equal to `pin`. The second test catches a package that shadows the
    distribution's own, which its metadata does not show. pyarrow must also have PARQUET_CODEC.
    """
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return f"{name}: not found, pinned {pin}"
    if distribution.version != pin:
        return f"{name}: found {distribution.version}, pinned {pin}"
    packages = _public_packages(distribution)
    if not packages:
        return f"{name}: found {pin}, but its installed files list no package to import"
    for package in packages:
        try:
            module = importlib.import_module(package)
        except Exception as error:  # an import that fails is a failed check, whatever it raises (D23: a missing symbol)
            return f"{name}: found {pin}, but `import {package}` fails: {type(error).__name__}: {error}"
        version = getattr(module, "__version__", pin)
        if version != pin:
            return f"{name}: found {version} (`import {package}` loads {module.__file__}), pinned {pin}"
    if name == "pyarrow" and not importlib.import_module("pyarrow").Codec.is_available(PARQUET_CODEC):
        return f"pyarrow: found {pin}, but without the {PARQUET_CODEC} codec that colviews writes Parquet with"
    return None


def main() -> int:
    """Run the check; the exit status is 1 when a pin fails, unless --pins-to-install is given."""
    parser = argparse.ArgumentParser(description="Check that every pin of pyproject.toml imports at its version.")
    parser.add_argument("--pins-to-install", action="store_true", help="print the pins that fail, as name==version")
    args = parser.parse_args()

    pins = pinned_versions()
    failing = {name: problem for name in pins if (problem := version_problem(name, pins[name])) is not None}
    if args.pins_to_install:
        for name in failing:
            print(f"{name}=={pins[name]}")
        return 0
    for problem in failing.values():
        print(f"env.sh: {problem}", file=sys.stderr)
    if failing:
        print(f"env.sh: {len(failing)} of {len(pins)} pinned packages fail, with {sys.executable}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
