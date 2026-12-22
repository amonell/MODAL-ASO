"""Load optional dependencies and declare shared transcript and reference services."""

from typing import Optional
from aso_agents.llm_provider import provider_credentials_available  # noqa: F401
from aso_agents.run_layout import resolve_run_path  # noqa: F401
from aso_agents.species_config import get_species_config  # noqa: F401
from aso_agents.transcript_chooser_agent import (  # noqa: F401
    auto_match_isoform_transcript, get_gene_transcript_structures, list_transcripts, lookup_gene_by_id,
    lookup_gene_id, resolve_external_transcript_accession,
)


_GENBANK_EXPORT_IMPORT_ERROR: Optional[BaseException] = None

try:
    from aso_agents.genbank_export import export_to_genbank as _export_asos_to_genbank
except Exception as exc:  # pragma: no cover - missing optional dependency
    _export_asos_to_genbank = None
    _GENBANK_EXPORT_IMPORT_ERROR = exc

try:
    from snapgene_reader import snapgene_file_to_seqrecord as _snapgene_file_to_seqrecord
except Exception:  # pragma: no cover - optional dependency
    _snapgene_file_to_seqrecord = None

try:
    from aso_agents.encode_rbp_peaks import select_best_dataset as _select_encode_rbp_dataset
except Exception:  # pragma: no cover - optional dependency
    _select_encode_rbp_dataset = None

try:
    import RNA as _vienna_rna
except Exception:  # pragma: no cover - optional dependency
    _vienna_rna = None
