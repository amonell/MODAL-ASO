"""Read a local list of substitutions named as input by the user.

The list annotates saved intervals. It supplies neither a sequence
reference nor a genotype. Only overlapping calls enter the interval
record, and no call from this check is an input to the predictor.
"""
from copy import copy
from pathlib import Path
import re

from .supplied_snv import SuppliedSNVs


# Require a literal local filename, including quotes around spaces. Do not
# scan parts of links, variables, wildcards or longer file extensions.
_PATH = re.compile(
    r"""(?:^|(?<=[\s(]))"""
    r"""(?:(?P<quote>["'\x60])(?P<quoted>[^"'\x60\r\n:?#$*<>|]+?\.vcf(?:\.(?:gz|bgz|bgzf))?)(?P=quote)"""
    r"""|(?P<plain>[^\s"'()\x60:;,#?$*<>|]+?\.vcf(?:\.(?:gz|bgz|bgzf))?))"""
    r"""(?=$|[\s,;:)]|\.(?:\s|$))""", re.IGNORECASE)
_INPUT = re.compile(
    r"\b(?:use|read|load|check|consult|compare (?:with|against)|check (?:with|against)|"
    r"(?:recorded|provided|listed|stored|given|reported|found|supplied) in|"
    r"(?:variants?|substitutions?|calls?|genotypes?|vcf)(?: file)? (?:in|from|against)|"
    r"(?:input |supplied )?vcf(?: file)?\s*[:=])\s*$", re.IGNORECASE)
_NEGATIVE = re.compile(
    r"\b(?:no|not|never|ignore|exclude|skip|avoid|without|don['’]?t|cannot|can['’]t|"
    r"shouldn['’]t|won['’]t|mustn['’]t|example|illustration|hypothetical)\b", re.IGNORECASE)
_DISALLOWED = re.compile(
    r"^\s*(?:(?:is|should|must|may|can|will|do|please|but|,)\s*)*(?:not|never|only an example)\b",
    re.IGNORECASE)


def _named_paths(text):
    found = []
    declared = False
    for match in _PATH.finditer(text):
        name = match['quoted'] or match['plain']
        if name.startswith('//'):
            continue
        prefix = re.split(r"[\r\n;!?]|\.\s", text[:match.start()])[-1]
        if _NEGATIVE.search(prefix) or _DISALLOWED.search(text[match.end():]):
            continue
        found.append(name)
        declared |= bool(_INPUT.search(prefix))
    return list(dict.fromkeys(found)) if declared else []


class RequestVariants(SuppliedSNVs):
    """Do not propagate a source path, row identifier or sample field to a report."""

    def __init__(self, paths, goal):
        from .coordinate_conversion import assembly_name
        from .species_config import get_species_config

        path = None
        if len(paths) == 1:
            try:
                path = Path(paths[0]).expanduser()
            except (OSError, RuntimeError, ValueError):
                pass
        super().__init__({"vcf_path": path})
        self.assembly = None
        if len(paths) != 1:
            self.status = "multiple_request_variant_files"
            return
        if path is None:
            self.status = "supplied_variant_calls_unreadable"
        if self.status != "assessed_against_listed_snvs":
            return
        supplied = {assembly_name(v) for v in self.references}
        variant = goal.get("patient_variant")
        variant = variant if isinstance(variant, dict) else {}
        mapping = variant.get("resolution")
        mapped = mapping.get("assembly_name") if isinstance(mapping, dict) else None
        reference = goal.get("patient_reference")
        builds = [goal.get("genome_build"), goal.get("assembly_name"), variant.get("genome_build"), mapped]
        if isinstance(reference, dict):
            builds.extend(reference.get(key) for key in ("genome_build", "assembly", "assembly_name"))
        expected = {assembly_name(v) for v in builds if v}
        if isinstance(goal.get("species"), str) and goal["species"].strip():
            species_build = get_species_config(goal["species"]).ensembl_assembly
            if species_build:
                expected.add(assembly_name(species_build))
        if not expected or not supplied or None in supplied:
            self.status = "request_variant_assembly_unverified"
        elif len(expected | supplied) != 1:
            self.status = "request_variant_assembly_conflict"
        else:
            self.assembly, = supplied

    def identity(self):
        return {"source_kind": "request_vcf", "source_sha256": self.digest,
                "status": self.status, "assembly": self.assembly}

    def for_binding(self, binding):
        """A supplied panel can contain transcripts from several reference genomes."""
        if not self.assembly or not binding:
            return self
        from .coordinate_conversion import assembly_name
        from .species_config import get_species_config
        local = {assembly_name(binding["assembly"])} if binding.get("assembly") else set()
        if binding.get("species"):
            default = get_species_config(binding["species"]).ensembl_assembly
            if default:
                local.add(assembly_name(default))
        if local == {self.assembly}:
            return self
        other = copy(self)
        other.assembly = None
        other.status = "request_variant_assembly_conflict" if local else "request_variant_assembly_unverified"
        return other

    def annotate(self, row):
        result = {**self.identity(), **super().annotate(row)}
        if result.get("matches"):
            unique = {}
            for hit in result["matches"]:
                hit.pop("id", None)
                unique[(hit["chrom"], hit["pos_1based"], hit["ref"], hit["alt"])] = hit
            result["matches"] = list(unique.values())
        return result


def from_user_request(text, goal):
    """Only the original user text is eligible. Never inspect inferred task text for paths."""
    paths = _named_paths(text) if isinstance(text, str) else []
    return RequestVariants(paths, goal) if paths else None
