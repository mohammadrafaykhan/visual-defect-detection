"""Download one VisA category without downloading the whole 1.9 GB archive.

The archive is an uncompressed tar whose categories are stored one after another in
alphabetical order, so a binary search over tar headers finds the byte range of a category.
"""

import tarfile
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

ARCHIVE = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
SPLIT = "https://raw.githubusercontent.com/amazon-science/spot-diff/main/split_csv/1cls.csv"
CATEGORIES = (
    *("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1"),
    *("macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"),
)
BLOCK = tarfile.BLOCKSIZE
PROBE = 256 * 1024
Read = Callable[[int, int], bytes]  # (start, end) -> bytes, end exclusive


def headers(chunk: bytes) -> Iterator[tuple[int, int]]:
    """Yield the offset and category rank of every tar header in a block-aligned chunk."""
    for start in range(0, len(chunk) - BLOCK + 1, BLOCK):
        block = chunk[start : start + BLOCK]
        if block[257:262] != b"ustar":
            continue
        try:
            name = tarfile.TarInfo.frombuf(block, "utf-8", "surrogateescape").name
        except tarfile.HeaderError:
            continue  # image bytes that happen to contain the magic
        top = PurePosixPath(name).parts[0]
        yield start, CATEGORIES.index(top) if top in CATEGORIES else len(CATEGORIES)


def next_header(read: Read, size: int, offset: int) -> tuple[int, int] | None:
    """Return the offset and category rank of the first header at or after an offset."""
    while offset < size:
        for start, rank in headers(read(offset, min(offset + PROBE, size))):
            return offset + start, rank
        offset += PROBE
    return None


def first_offset(read: Read, size: int, rank: int) -> int:
    """Return the offset of the first header whose category rank is at least `rank`."""
    low, high, best = 0, size - size % BLOCK, size
    while high - low > PROBE:
        middle = (low + high) // 2 // BLOCK * BLOCK
        found = next_header(read, size, middle)
        if found is None or found[1] >= rank:
            high, best = middle, found[0] if found else size
        else:
            low = found[0] + BLOCK
    if low < high:  # one read settles the last window
        for start, candidate in headers(read(low, high)):
            if candidate >= rank:
                return low + start
    return best


def category_range(read: Read, size: int, category: str) -> tuple[int, int]:
    rank = CATEGORIES.index(category)
    with ThreadPoolExecutor(2) as pool:
        start, end = pool.map(lambda value: first_offset(read, size, value), (rank, rank + 1))
    return start, end


def extract(stream, category: str, root: Path) -> int:
    """Write the regular files of one category from a tar stream; return how many."""
    written = 0
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or parts[0] != category or ".." in parts:
                continue
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            partial.write_bytes(archive.extractfile(member).read())
            partial.replace(target)
            written += 1
    return written


def _open(url: str, start: int | None = None, end: int | None = None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
    response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
    if start is not None and response.status != 206:
        response.close()
        raise RuntimeError("the server ignored the byte range")
    return response


def locate(category: str) -> tuple[int, int]:
    """Return the byte range of a category in the published archive."""
    request = urllib.request.Request(ARCHIVE, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        size = int(response.headers["Content-Length"])

    def read(start: int, end: int) -> bytes:
        with _open(ARCHIVE, start, end) as response:
            return response.read()

    return category_range(read, size, category)


def fetch(category: str, root: Path) -> int:
    start, end = locate(category)
    root.mkdir(parents=True, exist_ok=True)
    with _open(SPLIT) as response:
        (root / "1cls.csv").write_bytes(response.read())
    with _open(ARCHIVE, start, end) as response:
        return extract(response, category, root)
