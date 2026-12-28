import io
import tarfile

import pytest

from defects.fetch import CATEGORIES, category_range, extract


@pytest.fixture(scope="module")
def archive():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for rank, category in enumerate(CATEGORIES):
            folder = tarfile.TarInfo(category)
            folder.type = tarfile.DIRTYPE
            tar.addfile(folder)
            for number in range(3 + rank % 4):
                # Bytes that look like a header must not fool the search.
                body = (b"\0" * 257 + b"ustar" + b"\xff" * 250) * (1 + number)
                member = tarfile.TarInfo(f"{category}/Data/{number}.JPG")
                member.size = len(body)
                tar.addfile(member, io.BytesIO(body))
        tar.addfile(tarfile.TarInfo("split_csv/1cls.csv"))
    return buffer.getvalue()


@pytest.mark.parametrize("category", CATEGORIES)
@pytest.mark.parametrize("probe", [2048, 256 * 1024])
def test_range_holds_exactly_one_category(archive, tmp_path, monkeypatch, category, probe):
    monkeypatch.setattr("defects.fetch.PROBE", probe)  # small probes exercise the search itself
    start, end = category_range(lambda a, b: archive[a:b], len(archive), category)
    written = extract(io.BytesIO(archive[start:end]), category, tmp_path)
    assert written == 3 + CATEGORIES.index(category) % 4
    assert [path.name for path in tmp_path.iterdir()] == [category]


def test_extract_ignores_paths_that_escape(tmp_path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        tar.addfile(tarfile.TarInfo("pcb1/../../evil.txt"))
    buffer.seek(0)
    assert extract(buffer, "pcb1", tmp_path / "root") == 0
    assert not list(tmp_path.rglob("evil.txt"))
