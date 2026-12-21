"""Repeated requests must use exactly the same annotation as a fresh parse."""
import gzip
import hashlib
import importlib
import os
from types import SimpleNamespace

import pytest

chooser = importlib.import_module("aso_agents.transcript_chooser_agent")


def _clear():
    for index in (
        chooser._LOCAL_GTF_GENE_SYMBOL_CACHE,
        chooser._LOCAL_GTF_STABLE_ID_GENE_CACHE,
        chooser._LOCAL_GTF_GENE_PAYLOAD_CACHE,
        chooser._LOCAL_GTF_ID_PAYLOAD_CACHE,
    ):
        index.clear()


def _rows(name):
    return (
        '# header\n'
        '1\tx\texon\t1\t3\t.\t+\t.\tgene_name "ABC"; transcript_id "T.2"; gene_id "B.3";\n'
        f'1\tx\tgene\t4\t9\t.\t-\t.\tgene_id "A.1"; gene_name "{name}"; gene_biotype "coding";\n'
        '1\tx\tgene\t1\t3\t.\t+\t.\tName "abc"; gene_id "B.3";\n'
        '1\tx\tgene\t5\t6\t.\t-\t.\tgene_id "A.2"; gene_name "DEF";\n'
        '1\tx\ttranscript\t5\t6\t.\t-\t.\tgene_id "A"; transcript_id "U"; gene_name "DEF";\n'
        '1\tx\ttranscript\t5\t6\t.\t-\t.\tgene_id "missing"; transcript_id "V"; gene_name "XYZ";\n'
    ).encode()


@pytest.fixture
def local(tmp_path, monkeypatch):
    path = tmp_path / "local.gtf"
    cache = tmp_path / "cache"
    monkeypatch.setattr(chooser, "get_species_config", lambda _: SimpleNamespace(gtf_path=path))
    monkeypatch.setenv("MODAL_ASO_CACHE_DIR", str(cache))
    _clear()
    yield path, cache
    _clear()


def _indices():
    symbols = chooser._load_local_gtf_gene_symbol_index("human")
    stable = chooser._load_local_gtf_stable_id_index("human")
    return symbols, stable


@pytest.mark.parametrize("compressed", [False, True])
def test_second_process_skips_full_parse_and_preserves_ambiguity(local, monkeypatch, compressed):
    path, cache = local
    path.write_bytes(_rows("ABC"))
    if compressed:
        path.with_suffix(".gtf.gz").write_bytes(gzip.compress(path.read_bytes()))
        path.write_bytes(_rows("OLD"))
    expected = _indices()
    symbols, stable = expected
    assert [r["gene_id"] for r in symbols["abc"]] == ["A", "B"]
    assert symbols["abc"][0]["gene_biotype"] == "coding"
    assert list(stable) == ["A", "B", "T", "U"]
    assert stable["A"]["gene_name"] == "DEF"
    assert stable["T"] == stable["B"]
    _clear()
    monkeypatch.setattr(chooser, "_open_gtf_text", lambda *_: pytest.fail("full parse repeated"))
    actual = _indices()
    assert actual == expected
    assert actual[1]["T"] is actual[0]["abc"][1]
    assert actual[1]["U"] is actual[0]["def"][0]
    assert sum(f.is_file() for f in cache.rglob("*")) == 1


@pytest.mark.parametrize("restart", [False, True])
def test_replacing_annotation_even_with_same_size_and_time_invalidates_index(local, restart):
    path, _ = local
    path.write_bytes(_rows("ABC"))
    before = path.stat()
    assert len(_indices()[0]["abc"]) == 2
    if restart:
        _clear()
    replacement = path.with_suffix(".new")
    replacement.write_bytes(_rows("NEW"))
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(path)
    assert len(_indices()[0]["abc"]) == 1
    assert _indices()[0]["new"][0]["gene_id"] == "A"


@pytest.mark.parametrize("damage", ["truncated", "changed", "wrong-source"])
def test_corrupt_or_stale_index_rebuilt_from_source(local, damage):
    path, cache = local
    path.write_bytes(_rows("ABC"))
    expected = _indices()
    index, = (f for f in cache.rglob("*") if f.is_file())
    original = index.read_bytes()
    _clear()
    if damage == "wrong-source":
        path.write_bytes(_rows("XYZ"))
        _indices()
        path.write_bytes(_rows("ABC"))
        _clear()
    else:
        broken = original[:22] if damage == "truncated" else original.replace(b"coding", b"forged")
        assert broken != original
        index.write_bytes(broken)
    assert _indices() == expected
    assert index.read_bytes() == original


def test_unwritable_cache_does_not_disable_local_lookup(local):
    path, cache = local
    path.write_bytes(_rows("ABC"))
    cache.write_text("occupied")
    assert _indices()[1]["U"]["gene_id"] == "A"
    assert cache.read_text() == "occupied"


def test_unreadable_annotation_never_falls_back_to_old_index(local):
    path, _ = local
    path.write_bytes(_rows("ABC"))
    assert _indices()[1]
    _clear()
    path.unlink()
    assert _indices() == ({}, {})


@pytest.mark.parametrize("data", [b"[]", b'[["not-a-gene"],{}]', b'[[],{"G":42}]', b'[{},{}]'])
def test_invalid_index_shape_rebuilt_even_when_payload_digest_matches(local, data):
    path, cache = local
    path.write_bytes(_rows("ABC"))
    expected = _indices()
    index, = (f for f in cache.rglob("*") if f.is_file())
    header = index.read_bytes().split(b"\n", 1)[0].rsplit(b" ", 1)[0]
    index.write_bytes(header + b" " + hashlib.sha256(data).hexdigest().encode() + b"\n" + data)
    _clear()
    assert _indices() == expected


def test_source_change_during_parse_is_never_saved(local, monkeypatch):
    path, cache = local
    path.write_bytes(_rows("ABC"))
    parse = chooser._parse_local_gtf_index

    def replace_after_read(source):
        result = parse(source)
        path.write_bytes(_rows("DIFFERENT"))
        return result

    monkeypatch.setattr(chooser, "_parse_local_gtf_index", replace_after_read)
    with pytest.raises(OSError, match="changed while reading"):
        _indices()
    assert not list(cache.rglob("*.index"))
    monkeypatch.setattr(chooser, "_parse_local_gtf_index", parse)
    assert "different" in _indices()[0]


def test_failed_publish_leaves_previous_file_intact(local, monkeypatch):
    path, cache = local
    path.write_bytes(_rows("ABC"))
    _indices()
    index, = cache.rglob("*.index")
    saved = index.read_bytes()
    _clear()
    path.write_bytes(_rows("REVISED"))

    def no_space(*args, **kwargs):
        raise OSError("No space")

    monkeypatch.setattr(type(index), "replace", no_space)
    assert "revised" in _indices()[0]
    assert index.read_bytes() == saved
    assert list(index.parent.iterdir()) == [index]
