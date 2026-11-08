"""Tests of the ElementLink key map: the verified facts on the test file, and rejection of corrupted buffers."""

import re
import struct
from pathlib import Path

import numpy as np
import pytest
import uproot

from colviews.sources.atlas_eventformat import _parse_key_map, read_key_map

# docs/BRIEF.md, "ElementLinks", with the two abbreviated names written out in full.
KNOWN_HASHES = {
    490246363: "InDetTrackParticles",
    968116916: "CaloCalTopoClusters",
    662974859: "TruthParticles",
    805826821: "CHSGChargedParticleFlowObjects",
    232541402: "CHSGNeutralParticleFlowObjects",
    572203942: "GlobalChargedParticleFlowObjects",
    532717177: "GlobalNeutralParticleFlowObjects",
}

BRANCH = "EventFormatStreamDAOD_PHYSLITE"
NAMES = ("A", "BB")
CLASSES = ("xAOD::A_v1", "xAOD::B_v1")
PARENTS = ("", "")
HASHES = (7, 4000000000)  # the second needs all 32 bits: the hashes are unsigned


def _vector(count: int, payload: bytes) -> bytes:
    """A serialised vector: bytecount (flag set, counts all that follows it), version, element count, elements."""
    return struct.pack(">IHI", 0x40000000 | (2 + 4 + len(payload)), 9, count) + payload


def _strings(strings: tuple[str, ...]) -> bytes:
    return _vector(len(strings), b"".join(bytes([len(s)]) + s.encode("ascii") for s in strings))


def _hashes(hashes: tuple[int, ...]) -> bytes:
    return _vector(len(hashes), struct.pack(f">{len(hashes)}I", *hashes))


def _event_format(names=NAMES, classes=CLASSES, parents=PARENTS, hashes=HASHES) -> bytes:
    return _strings(names) + _strings(classes) + _strings(parents) + _hashes(hashes)


@pytest.fixture(scope="module")
def key_map(testdata: Path) -> dict[int, str]:
    return read_key_map(str(testdata / "atlas" / "DAOD_PHYSLITE.out.pool.root"))


def test_table_has_509_entries(key_map):
    assert len(key_map) == 509


@pytest.mark.parametrize("key_hash, container", KNOWN_HASHES.items())
def test_known_hash_maps_to_its_container(key_map, key_hash, container):
    assert key_map[key_hash] == container


def test_well_formed_buffer_parses():
    """Positive control: the rejections below fail because of the corruption, not because the builder is wrong."""
    assert _parse_key_map(_event_format()) == {7: "A", 4000000000: "BB"}


@pytest.mark.parametrize(
    "short_vector",
    [{"names": NAMES[:1]}, {"classes": CLASSES[:1]}, {"parents": PARENTS[:1]}, {"hashes": HASHES[:1]}],
    ids=["names", "classes", "parents", "hashes"],
)
def test_vectors_of_different_lengths_are_rejected(short_vector):
    with pytest.raises(ValueError, match="vector lengths differ"):
        _parse_key_map(_event_format(**short_vector))


def test_every_truncation_is_rejected():
    buffer = _event_format()
    for size in range(len(buffer)):
        with pytest.raises(ValueError):
            _parse_key_map(buffer[:size])


def test_trailing_bytes_are_rejected():
    with pytest.raises(ValueError, match="left after the last vector"):
        _parse_key_map(_event_format() + b"\x00")


@pytest.mark.parametrize(
    "vector_start",
    [0, len(_strings(NAMES) + _strings(CLASSES) + _strings(PARENTS))],
    ids=["first_string_vector", "hash_vector"],
)
@pytest.mark.parametrize(
    "corrupt_bytecount",
    [lambda value: value + 1, lambda value: value - 1, lambda value: value & ~0x40000000],
    ids=["too_long", "too_short", "flag_missing"],
)
def test_bytecount_disagreeing_with_the_elements_is_rejected(vector_start, corrupt_bytecount):
    corrupted = bytearray(_event_format())
    bytecount = struct.unpack_from(">I", corrupted, vector_start)[0]
    struct.pack_into(">I", corrupted, vector_start, corrupt_bytecount(bytecount))
    with pytest.raises(ValueError, match="bytecount declares"):
        _parse_key_map(bytes(corrupted))


def test_long_string_form_is_rejected():
    name = "x" * 300
    long_form = _vector(1, b"\xff" + struct.pack(">I", len(name)) + name.encode("ascii"))
    with pytest.raises(ValueError, match="bytecount declares"):
        _parse_key_map(long_form + _strings(("C",)) + _strings(("",)) + _hashes((1,)))


def _write_event_format_branch(path: str, baskets: list[bytes]) -> None:
    """Write a ROOT file whose EventFormat branch holds these bytes, one basket per list element."""
    with uproot.recreate(path) as file:
        file.mktree("MetaData", {BRANCH: "uint8"})
        for basket in baskets:
            file["MetaData"].extend({BRANCH: np.frombuffer(basket, dtype=np.uint8)})


def test_read_key_map_reads_one_basket_from_a_file(tmp_path):
    path = str(tmp_path / "one_basket.root")
    _write_event_format_branch(path, [_event_format()])
    assert read_key_map(path) == {7: "A", 4000000000: "BB"}


def test_read_key_map_names_the_file_when_the_buffer_is_corrupt(tmp_path):
    path = str(tmp_path / "corrupt.root")
    _write_event_format_branch(path, [_event_format()[:-1]])
    with pytest.raises(ValueError, match=re.escape(path)):
        read_key_map(path)


def test_read_key_map_rejects_a_second_basket(tmp_path):
    """The first basket is a valid table on its own, so only the basket count can reject this file."""
    path = str(tmp_path / "two_baskets.root")
    _write_event_format_branch(path, [_event_format(), _event_format()])
    with pytest.raises(ValueError, match=re.escape(path) + ".*2 baskets"):
        read_key_map(path)
