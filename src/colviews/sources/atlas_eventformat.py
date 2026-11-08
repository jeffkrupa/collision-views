"""The ElementLink key map of one ATLAS PHYSLITE file.

An ElementLink is stored as {m_persKey, m_persIndex}. m_persKey is the StoreGate hash of the target container's name,
so resolving a link needs the file's own hash -> name table: MetaData/EventFormatStreamDAOD_PHYSLITE, an
xAOD::EventFormat_v1 object. uproot cannot stream that class, but its single basket is four serialised vectors in a
row, big-endian, with nothing between or after them:

    vector<string>        m_branchNames    container names
    vector<string>        m_classNames     C++ class of each container
    vector<string>        m_parentNames    empty for every entry of the test file
    vector<unsigned int>  m_branchHashes   hash of each name, in the same order

Every vector opens with a uint32 bytecount (flagged with 0x40000000; it counts the bytes after itself), a uint16 version
and a uint32 number of elements. A string is one length byte followed by its characters.
"""

import struct

import uproot

_EVENT_FORMAT = "MetaData/EventFormatStreamDAOD_PHYSLITE"
_VECTOR_HEADER = struct.Struct(">IHI")  # bytecount, version, number of elements
_BYTECOUNT_SIZE = 4
_BYTECOUNT_FLAG = 0x40000000
_HASH_SIZE = 4


def _take(buffer: bytes, start: int, size: int) -> bytes:
    """Return the `size` bytes from `start`. Unlike a slice, running past the end of the buffer is an error."""
    if start + size > len(buffer):
        raise ValueError(f"needed bytes up to {start + size}, but the buffer holds {len(buffer)}")
    return buffer[start : start + size]


def _read_vector_header(buffer: bytes, start: int) -> tuple[int, int, int]:
    """Read the header of the vector at byte `start`. Return (position of its first element, element count, its end)."""
    bytecount, _version, count = _VECTOR_HEADER.unpack(_take(buffer, start, _VECTOR_HEADER.size))
    return start + _VECTOR_HEADER.size, count, start + _BYTECOUNT_SIZE + bytecount - _BYTECOUNT_FLAG


def _check_vector_end(position: int, declared_end: int) -> None:
    """Reject a vector whose elements did not stop where its bytecount says the vector ends."""
    if position != declared_end:
        raise ValueError(f"vector elements stop at byte {position}, but its bytecount declares {declared_end}")


def _read_strings(buffer: bytes, start: int) -> tuple[list[str], int]:
    """Read the vector<string> at byte `start`. Return (the strings, the position just after the vector).

    ROOT's long form for strings of 255 characters or more is not read: no name needs it (the longest in the test file
    has 103), and its length byte of 255 fails the end-of-vector check.
    """
    position, count, end = _read_vector_header(buffer, start)
    strings = []
    for _ in range(count):
        length = _take(buffer, position, 1)[0]
        strings.append(_take(buffer, position + 1, length).decode("ascii"))
        position += 1 + length
    _check_vector_end(position, end)
    return strings, end


def _read_hashes(buffer: bytes, start: int) -> tuple[list[int], int]:
    """Read the vector<unsigned int> at byte `start`. Return (the hashes, the position just after the vector)."""
    position, count, end = _read_vector_header(buffer, start)
    size = _HASH_SIZE * count
    hashes = list(struct.unpack(f">{count}I", _take(buffer, position, size)))
    _check_vector_end(position + size, end)
    return hashes, end


def _parse_key_map(buffer: bytes) -> dict[int, str]:
    """Parse the four vectors of an EventFormat basket into hash -> container name.

    Raises ValueError if a vector is malformed, the vectors differ in length, or they do not fill the buffer exactly.
    """
    names, position = _read_strings(buffer, 0)
    class_names, position = _read_strings(buffer, position)
    parent_names, position = _read_strings(buffer, position)
    hashes, position = _read_hashes(buffer, position)
    if position != len(buffer):
        raise ValueError(f"{len(buffer) - position} bytes are left after the last vector")
    lengths = (len(names), len(class_names), len(parent_names), len(hashes))
    if len(set(lengths)) != 1:
        raise ValueError(f"vector lengths differ (names, classes, parents, hashes): {lengths}")
    return dict(zip(hashes, names))


def read_key_map(path: str) -> dict[int, str]:
    """Hash (the m_persKey of an ElementLink) -> container name, for one PHYSLITE file.

    Read from MetaData/EventFormatStreamDAOD_PHYSLITE. Build it per file; never hard-code it. Hashes are unsigned 32-bit
    integers; names are StoreGate container names as they appear in the file, e.g. "InDetTrackParticles".

    Raises ValueError naming `path` if the object is not in exactly one basket, its vectors differ in length, or the
    buffer is not consumed exactly: a wrong table would silently mis-resolve every link.
    """
    with uproot.open(path) as file:
        branch = file[_EVENT_FORMAT]
        if branch.num_baskets != 1:
            raise ValueError(f"{path}: {_EVENT_FORMAT} has {branch.num_baskets} baskets, expected 1")
        buffer = branch.basket(0).data.tobytes()
    try:
        return _parse_key_map(buffer)
    except ValueError as error:
        raise ValueError(f"{path}: cannot parse {_EVENT_FORMAT}: {error}") from error
