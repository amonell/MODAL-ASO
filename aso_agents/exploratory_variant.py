"""Compare automatically planned search windows to a resolved, supplied position.

A supplied variant can describe context. It does not impose an overlap
requirement, identify a splice site, or authorize a change to the reference.
"""
import re

from .coordinate_conversion import assembly_name


def variant_window_check(goal):
    """Return a distance only when chromosome, build and region origins agree."""
    if not isinstance(goal, dict):
        return None
    variant = goal.get("patient_variant")
    plan = goal.get("steric_exploration_plan")
    programs = goal.get("design_programs")
    if (not isinstance(variant, dict) or not isinstance(plan, dict) or plan.get("status") != "derived"
            or not isinstance(programs, list) or len(programs) != 1):
        return None
    program = programs[0]
    resolved = variant.get("resolution")
    if (not isinstance(program, dict) or program.get("targeting_policy") != "exploratory_derived"
            or program.get("intent") != "splice_modulation"
            or not isinstance(resolved, dict) or resolved.get("status") != "resolved"):
        return None
    chrom, pos = variant.get("chr"), variant.get("pos")
    build = assembly_name(variant.get("genome_build"))
    gene = goal.get("gene_symbol")
    if (not isinstance(chrom, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]+", chrom)
            or type(pos) is not int or pos < 1 or not build or not gene
            or not re.fullmatch(r"[a-zA-Z0-9_.-]+", build)
            or (chrom, pos, build, gene) != (resolved.get("chrom"), resolved.get("pos"),
                                            assembly_name(resolved.get("assembly_name")),
                                            resolved.get("gene_symbol"))
            or type(resolved["pos"]) is not int
            or any(assembly_name(source.get(key)) not in (None, build)
                   for source in (goal, program) for key in ("assembly", "genome_assembly", "genome_build"))):
        return None
    regions = program.get("region_rows")
    if not isinstance(regions, list) or not regions:
        return None
    distances = []
    for row in regions:
        if (not isinstance(row, (list, tuple)) or len(row) < 3 or row[0] != chrom
                or type(row[1]) is not int or type(row[2]) is not int or not 0 <= row[1] < row[2]):
            return None
        # Search windows are BED. A position one base before start1 or after
        # end1 has distance one. Do not compare one-based positions to start0.
        distances.append(max(0, row[1] + 1 - pos, pos - row[2]))
    return {"chrom": chrom, "position1": pos, "assembly": build, "windows": len(regions),
            "covering_windows": distances.count(0), "nearest_bp": min(distances)}


def variant_window_note(goal):
    check = variant_window_check(goal)
    if not check or check["covering_windows"]:
        return []
    return [f"The supplied variant at {check['assembly']} {check['chrom']}:{check['position1']:,} "
            f"lies outside all {check['windows']} automatic search windows. The nearest window is "
            f"{check['nearest_bp']:,} bp away. This search cannot assess direct binding at the variant. "
            "If overlap is required, specify a binding interval that includes it."]
