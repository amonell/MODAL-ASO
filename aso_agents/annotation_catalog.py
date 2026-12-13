"""Check explicit transcript IDs against a supplied multi-record annotation."""
import hashlib
import json
from pathlib import Path
import re


class AnnotationCatalogError(ValueError):
    """A supplied annotation and the resolved reference must agree."""

    def __init__(self, reason):
        super().__init__("The supplied transcript catalog " + reason)


def catalog_path(record, goal):
    """A path alone identifies neither the file format nor a particular transcript."""
    path = record.get('artifact_ref_path')
    if (not isinstance(path, str) or not path.lower().endswith('.json')
            or not str(record.get('transcript_id') or '').strip()
            or record.get('snapgene_path') or record.get('source') == 'snapgene'):
        return None
    types = [set(re.findall('[a-z]+', str(ref.get('artifact_type') or '').lower()))
             for ref in goal.get('artifact_refs') or []
             if isinstance(ref, dict) and ref.get('path') == path]
    if types and all(words & {'transcript', 'transcripts'} and
                     words & {'model', 'models', 'catalog', 'catalogue', 'annotation', 'annotations'}
                     for words in types):
        return path
    return None


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise AnnotationCatalogError('contains duplicate keys. Provide one record per identifier.')
    return result


def _load(path):
    try:
        file = Path(path).expanduser()
        if not file.is_file():
            raise AnnotationCatalogError('is unavailable. Check the declared file path.')
        data = file.read_bytes()
        catalog = json.loads(data, object_pairs_hook=_unique)
    except AnnotationCatalogError:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        raise AnnotationCatalogError('could not be read. Check the file and JSON format.') from exc
    if not isinstance(catalog, dict):
        raise AnnotationCatalogError('must be a JSON object keyed by transcript ID.')
    return catalog, hashlib.sha256(data).hexdigest()


def _match(catalog, requested, entry, goal):
    from .gapmer_selectivity import _aliases, _compatible_identity, _complete_structure, _reference_context_compatible
    requested = requested.casefold()
    stable = requested.partition('.')[0]
    ids = [key for key in catalog if key.casefold() == requested or
           ('.' not in requested and key.casefold().partition('.')[0] == stable)]
    if len(ids) != 1 or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*(?:\.[0-9]+)?', ids[0]):
        raise AnnotationCatalogError('needs one matching record per declared ID. Check the ID and version.')
    key = ids[0]
    row = catalog[key]
    if not isinstance(row, dict) or not isinstance(entry, dict):
        raise AnnotationCatalogError('could not be matched to a resolved transcript. Check its ID and annotation.')
    if not isinstance(row.get('metadata', {}), dict) or not isinstance(entry.get('metadata', {}), dict):
        raise AnnotationCatalogError('has invalid reference metadata.')
    if any(k in fields for fields in (row, row.get('metadata', {}))
           for k in ('sequence', 'variants', 'edits', 'junction_changes')):
        raise AnnotationCatalogError('contains sequence or edit fields. Supply the defining sequence separately.')
    aliases = _aliases('', entry, include_accessions=False)
    declared = _aliases(key, row, include_accessions=False) | {requested}
    for record in (row, row.get('metadata', {})):
        if 'version' in record:
            declared.add(f"{stable}.{record['version']}")
    if (not entry.get('transcript_id')
            or any(v.partition('.')[0] != stable for v in declared | aliases)
            or not _compatible_identity(aliases, declared)
            or any('.' in v and v not in aliases for v in declared)):
        raise AnnotationCatalogError('and resolved reference give different transcript IDs or versions.')
    gene = str(goal.get('gene_symbol') or '').casefold()
    if (not gene or any(str(record[k]).casefold() != gene for record in (row, row.get('metadata', {}))
                        for k in ('gene', 'gene_symbol') if k in record)
            or not _reference_context_compatible(row, entry) or not _reference_context_compatible(row, goal)):
        raise AnnotationCatalogError('and the reference disagree on the gene, species or genome assembly.')
    exons = row.get('exons')
    if not isinstance(exons, list) or not all(isinstance(pair, list) and len(pair) == 2 for pair in exons):
        raise AnnotationCatalogError('needs exon intervals in transcript order for each requested ID.')
    supplied = _complete_structure({'chrom': row.get('chrom'), 'strand': row.get('strand'),
                                    'exons_tx': [{'start': a, 'end': b} for a, b in exons]})
    if type(row.get('strand')) is bool or not supplied or supplied != _complete_structure(entry):
        raise AnnotationCatalogError('and the reference disagree on chromosome, strand, or ordered exon boundaries.')
    return key, len(exons)


def verify_catalogs(goal, objectives, entries):
    """Check all bound rows before recording any receipts, including for a cached selection."""
    files, updates = {}, []
    for obj in objectives:
        path = catalog_path(obj, goal) if isinstance(obj, dict) else None
        if not path:
            continue
        if path not in files:
            files[path] = _load(path)
        catalog, digest = files[path]
        entry = entries.get(str(obj.get('isoform_label') or '').strip())
        key, count = _match(catalog, str(obj['transcript_id']).strip(), entry, goal)
        updates.append((entry, {'path': path, 'sha256': digest, 'transcript_id': key, 'exons_checked': count}))
    for entry, record in updates:
        entry.setdefault('metadata', {})['annotation_catalog'] = record
