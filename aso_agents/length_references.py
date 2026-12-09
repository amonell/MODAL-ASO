"""Reviewed GENCODE v42 MANE Select transcripts on the primary GRCh38 assembly.

Intervals are BED0 on the forward genome. Hashes cover uppercase forward genomic
bases and oriented mature transcript bases, respectively.
"""

from dataclasses import dataclass
from hashlib import sha256

from .species_config import get_species_config, normalize_species


POLICY = "reviewed_references_v1"


@dataclass(frozen=True)
class LengthReference:
    gene: str
    transcript: str
    chrom: str
    start: int
    end: int
    strand: str
    genomic_sha256: str
    cdna_sha256: str


REFERENCES = tuple(LengthReference(*row) for row in (
    ("ANGPTL3", "ENST00000371129.4", "1", 62597519, 62606313, "+", "d40233a105adc12d3028dcc9504c03883a97b54b578bd491ae86fe8ea5c640f9", "917606e9d570eb357f001e62ccdf8f2396c7144513cbb0083fd43c97adf08d16"),
    ("APOC3", "ENST00000227667.8", "11", 116829906, 116833072, "+", "df3912a507a3eda1bb02e55cc83bf0db444a1bfe2a7cf2e01219d2fa1df0183b", "79c2dc07b17f569accf8c089f0eca4b55be0005a2be3483c897a988e24b4101b"),
    ("CIDEB", "ENST00000554411.6", "14", 24305186, 24307977, "-", "bec7bf9a77964d15a848bb93cf7472837601c3e811cba16c948d8b61c5da4920", "62686cdd4f9dd46bb789663024ec94edb6d319ce519a5f206aaed1c1d8b9018a"),
    ("HAO1", "ENST00000378789.4", "20", 7882984, 7940458, "-", "eab7835d762e0daba1103e206f02612a492edf068d55d8de57aa2e8c730e28d9", "cfdbbbd1bd5d4431f040579d8d6762aa7f98073cf6be8d92bd1e3846c057003d"),
    ("HSD17B13", "ENST00000328546.5", "4", 87303793, 87322882, "-", "d71367d25036f01a3fc8f313d657cd78df19abacc9172c9f97e78e6199962c5c", "2f6683a772ee0fb33a9a37e407f0ad05486417226b95b4537501067d938b02cb"),
    ("LPA", "ENST00000316300.10", "6", 160531481, 160664275, "-", "bda12c6565da52b4a2f783d15f9452669ebdac717aeb39d863a4320135589eb4", "9d226d1c1bc4f3d685afcb688ee543d89ad898d482e7dea69ebc1804147cab03"),
    ("MAPT", "ENST00000262410.10", "17", 45894553, 46028334, "+", "a32b26e198d9d3a20cd38ace9ab585e38012b3577c205b94333828131efea93e", "1ac894a1c4cad1a1f3e47c84eeaf1fd3f6c7631b1a87cf5e6e398896f57b26f7"),
    ("NPC1L1", "ENST00000381160.8", "7", 44512534, 44541330, "-", "9082e233511e254a3443480496391de4481ad55ca4f655d5bc4948238531caa4", "16e13fc2307d8f2c35dd0b5c5625a2ee0695b03dd93ed014c1fde0ed6a053d02"),
    ("PCSK9", "ENST00000302118.5", "1", 55039547, 55064852, "+", "fa1d58abf61ffef7fd047ab5ceb8ec9f45908793f24950eb4162fa82a4ef8835", "87ba41a2a7b921629d602f690ac0a08959d10782c700faeb6cfd6b3b562eba2d"),
    ("TTR", "ENST00000237014.8", "18", 31591876, 31598821, "+", "98ae293dcb491a603c1d8d25d42d6e2c31955473c0af45f28500146f3d81964d", "beadda1977a48b6a4e3ffc11b93d13a1d4f57ca49309c53169a94f4f4b15072f"),
))


def resolved_reference(goal, entry):
    if not isinstance(entry, dict):
        return None
    metadata = entry.get("metadata") or {}
    if normalize_species(goal.get("species")) != "human" or any(goal.get(field) for field in (
        "patient_reference", "patient_variant", "cross_species_targets", "cross_species_required",
    )):
        return None
    identifiers = {str(value) for source in (entry, metadata)
                   for key in ("transcript_id", "id", "versioned_id") if (value := source.get(key))}
    for reference in REFERENCES:
        if not identifiers or not identifiers.issubset({reference.transcript, reference.transcript.split(".")[0]}):
            continue
        if goal.get("gene_symbol") and str(goal["gene_symbol"]).upper() != reference.gene:
            continue
        for source in (entry, metadata):
            if (source.get("species") and normalize_species(source["species"]) != "human"
                    or source.get("assembly_name") and source["assembly_name"] != "GRCh38"
                    or source.get("gene_symbol") and str(source["gene_symbol"]).upper() != reference.gene
                    or source.get("source") == "snapgene"
                    or source.get("version") and str(source["version"]) != reference.transcript.split(".")[1]):
                return None
        return reference
    return None


def exact_cdna(reference, sequence):
    return bool(sequence and sha256(str(sequence).upper().encode("ascii")).hexdigest() == reference.cdna_sha256)


def genomic_reference_matches(reference, job):
    """Check the actual tiler input intervals, strand and sequence on disk."""
    if reference.gene == "MAPT" or not job.get("region_rows") or job.get("allow_full_copy"):
        return False
    for row in [*job["region_rows"], *(job.get("tile_filter_rows") or [])]:
        if (len(row) < 6 or str(row[0]).removeprefix("chr") != reference.chrom
                or row[5] != reference.strand or not reference.start <= row[1] < row[2] <= reference.end):
            return False
    from pyfaidx import Fasta, FastaIndexingError
    try:
        with Fasta(str(get_species_config("human").genome_fasta), build_index=False, rebuild=False) as genome:
            for chrom in {str(row[0]) for row in job["region_rows"]}:
                bases = str(genome[chrom][reference.start:reference.end]).upper()
                if sha256(bases.encode("ascii")).hexdigest() != reference.genomic_sha256:
                    return False
    except (OSError, KeyError, ValueError, FastaIndexingError):
        return False
    return True
