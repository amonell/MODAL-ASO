"""Only compare listed SNVs with a single resolved genomic interval."""
import gzip
import hashlib
import json

import pytest

from aso_agents.supplied_snv import SuppliedSNVs


HEADER = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
ROW = "1\t11\tsite\tA\tC,T\t.\tPASS\t.\n"
BED = dict(Chrom="chr1", Start=10, End=11)


def calls(tmp_path, text=HEADER + ROW):
    path = tmp_path / "calls.vcf"
    path.write_text(text)
    return SuppliedSNVs({"vcf_path": path})


@pytest.mark.parametrize(("query", "source"), [("1", "chr1"), ("chr1", "1"), ("chrX","X"), ("Y","chrY")])
def test_prefix_difference_does_not_erase_a_listed_variant(tmp_path, query, source):
    result = calls(tmp_path, HEADER + ROW.replace("1\t11", f"{source}\t11")).annotate(dict(BED, Chrom=query))
    assert result["status"] == "assessed_against_listed_snvs"
    assert [hit["alt"] for hit in result["matches"]] == ["C", "T"]
    assert {hit["chrom"] for hit in result["matches"]} == {source}
    assert result["source_sha256"] == hashlib.sha256((tmp_path/"calls.vcf").read_bytes()).hexdigest()


def test_duplicate_chromosome_conventions_are_not_merged(tmp_path):
    data = calls(tmp_path, HEADER + ROW + "chr1\t12\t.\tA\tG\t.\tPASS\t.\n")
    for chrom in ("1", "chr1"):
        result = data.annotate(dict(BED, Chrom=chrom))
        assert result["matches"] is None
        assert result["status"] == "ambiguous_chromosome_labels"
    assert data.annotate(dict(BED, Chrom="chr2"))["matches"] == []


def test_unrelated_contig_names_are_not_interchangeable(tmp_path):
    snvs = calls(tmp_path, HEADER + ROW.replace("1\t11", "clone\t11"))
    assert snvs.annotate(dict(BED, Chrom="chrclone"))["matches"] == []
    assert len(snvs.annotate(dict(BED, Chrom="clone"))["matches"]) == 2


def test_contiguous_site_uses_declared_coordinates_and_both_ends(tmp_path):
    snvs = calls(tmp_path, HEADER + "".join(
        f"chr1\t{i}\t.\tA\tC\t.\tPASS\t.\n" for i in (10, 11, 12, 13)))
    for row in (
        dict(BED, End=12),
        dict(BED, End=12, coordinate_system="bed0_half_open"),
        dict(BED, Start=11, End=12, coordinate_system="1based_inclusive"),
        dict(BED, Start=11, End=12, genomic_coordinate_system="genomic_1based_inclusive"),
        dict(binding_intervals_bed0_half_open=[["chr1",10,12]]),
        dict(Genomic_segments=json.dumps([dict(chrom="chr1", start=11, end=12)])),
    ):
        assert [v["pos_1based"] for v in snvs.annotate(row)["matches"]] == [11,12]
    single = snvs.annotate(dict(BED, Start=11, coordinate_system="1based_inclusive"))
    assert [v["pos_1based"] for v in single["matches"]] == [11]


@pytest.mark.parametrize("extra", [
    {"coordinate_system": "transcript_local"},
    {"coordinate_system": "1based_inclusive", "genomic_coordinate_system": "bed0_half_open"},
    {"binding_intervals_bed0_half_open": [["1", 4, 7], ["1", 20, 22]]},
    {"binding_intervals_bed0_half_open": [["1", -1, 12]]},
    {"binding_intervals_bed0_half_open": "not JSON"},
    {"Genomic_segments": [dict(chrom="1",start=4,end=7), dict(chrom="1",start=20,end=22)]},
    {"Genomic_segments": "[]"},
    {"Genomic_chrom_2": "1", "Genomic_start_2": 20, "Genomic_end_2": 22},
    {"Chrom": True}, {"Start": 10.2}, {"Start": "10_0"}, {"chrom": "2"},
])
def test_unknown_or_split_coordinates_do_not_use_an_enclosing_span(tmp_path, extra):
    result = calls(tmp_path).annotate({**BED, "Chrom":"1","Start":4,"End":22, **extra})
    assert result["matches"] is None
    assert result["status"] == "tile_interval_unavailable"


@pytest.mark.parametrize("broken", [
    HEADER.replace("FILTER","OTHER") + ROW, HEADER + ROW + HEADER,
    HEADER + ROW + "1\t..\t.\tC\tT\t.\tPASS\t.\n",
    HEADER + ROW.replace("1\t11", ".\t11"), HEADER + ROW.replace("1\t11", "1\t1_1"),
    HEADER + ROW + "bad record", HEADER + ROW.replace("PASS\t.", "PASS"),
])
def test_invalid_sources_do_not_report_an_empty_or_partial_scan(tmp_path, broken):
    result = calls(tmp_path, broken).annotate(BED)
    assert result["status"] == "supplied_variant_calls_unreadable"
    assert result["matches"] is None


def test_supplied_calls_keep_the_filter_and_report_only_single_base_changes(tmp_path):
    text = HEADER + ROW + ROW.replace("PASS", "filtered").replace("C,T","G")
    text += ROW.replace("PASS", ".").replace("C,T","AC").replace("site", "other")
    text += ROW.replace("PASS", ".").replace("C,T","G,*").replace("site","pass2")
    path = tmp_path / "small.vcf.gz"
    path.write_bytes(gzip.compress(text.encode()))
    record = SuppliedSNVs({"vcf_path":path}).annotate(dict(BED, Chrom="1"))
    assert [(m["id"],m["alt"]) for m in record["matches"]] == [("site","C"),("pass2","G"),("site","T")]
    path.write_bytes(path.read_bytes()[:-2])
    assert SuppliedSNVs({"vcf_path":path}).annotate(BED)["matches"] is None
    assert SuppliedSNVs({"vcf_path":True}).annotate(BED)["matches"] is None
    assert SuppliedSNVs({"vcf_path":"missing.vcf"}).annotate(BED)["matches"] is None
