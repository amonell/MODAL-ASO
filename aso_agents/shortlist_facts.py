"""Source-backed phrases for exact quantities in a recommendation."""
import json
import re

from .shortlist_evidence import _leaves, fact_value


INLINE_CITATION_CHARACTERS = 512


_SITE_SOURCE = re.compile(
    r'/contexts/[0-9]+/(?:site_label|route_label|'
    r'(?:selected_effect_evidence|safeguard_report|candidate_assessment/splice_safeguards/reports)/[0-9]+/label|'
    r'source_annotations/splice_site_deltas/[0-9]+/(?:canonical_label|display_label))')
_SITE_TOKEN = re.compile(r"(?:^|(?<=[\s(\[\"']))(donor|acceptor)@([1-9][0-9]*)(?=$|\s|[.,;:!?\"')\]](?!\w))")


def recorded_site_labels(entry):
    """Use only the exact named sites supplied in this molecule's source fields."""
    return {value for path, value in entry['facts'].items()
            if isinstance(value, str) and '@' in value and _SITE_TOKEN.fullmatch(value)
            and _SITE_SOURCE.fullmatch(path)}


def display_site_labels(text, labels, limit):
    """Format standalone recorded labels in prose. Leave unrecognized forms for review."""
    if not labels or '@' not in text:
        return text
    def replace(match):
        if match.group() not in labels:
            return match.group()
        return f'{match[1]} (position {match[2]})'
    rendered = _SITE_TOKEN.sub(replace, text)
    return rendered if len(rendered) <= limit else text


def _canonical_handles(text):
    """Treat a missing outer bracket pair as the same reference, never infer an ID."""
    return re.sub(r'(?<!\[)\[(F[1-9][0-9]*)\](?!\])', r'[[\1]]', text)


def has_fact_marker(text):
    """Markers cannot survive in published prose, including in a source label."""
    return ('[[' in text or ']]' in text or
            bool(re.search(r'\[\s*[Ff]\s*[0-9]+(?:\s*\]|[.,;:!?]?\s*$)|\bF[0-9]+\]', text)))


def binding_sources(row, geometry, context):
    """Identify the original inputs used by the coordinate exporter."""
    from .report_explorer_data import collection, source_row
    source = source_row(row)
    prefix = f'/contexts/{context}/'
    if len(geometry.get('binding_intervals_1based') or []) != 1 or geometry.get('strand') not in ('+', '-'):
        return []
    def source_path(name):
        return prefix + ('' if name in row else 'source_annotations/') + name
    strand = next(name for name in ('strand', 'Strand', 'Genomic_strand') if source.get(name))
    paths = [source_path(strand)]
    if isinstance(collection(row.get('binding_intervals_bed0_half_open')), list):
        return paths + [prefix + 'binding_intervals_bed0_half_open']
    convention = next((name for name in ('coordinate_system', 'genomic_coordinate_system') if source.get(name)), None)
    if convention:
        paths.append(source_path(convention))
    segments = next((name for name in ('Genomic_segments', 'genomic_segments') if source.get(name)), None)
    if segments and isinstance(collection(source[segments]), list) and convention and source[convention] in (
            '1based_inclusive', 'genomic_1based_inclusive'):
        return paths + [source_path(segments) + suffix for suffix, _ in _leaves(source[segments])]
    for primary, alternate in [('Chrom', 'chrom'), ('Start', 'start'), ('End', 'end')]:
        name = primary if (source.get(primary) if primary == 'Chrom' else primary in source) else alternate
        paths.append(source_path(name))
    return paths


def _whole_count(value):
    return (type(value) is int or (type(value) is float and value.is_integer())) and value >= 0


def audit_row_context(entry):
    """Link the saved row and its reference fields across independent page reviews."""
    from .shortlist_evidence import panel_binding_geometry

    identity = entry.get('identity') or []
    if not identity or len(entry.get('row_indices', [])) != 1:
        return {}
    key, facts = entry['id'], entry['facts']
    geometry = panel_binding_geometry({key: entry}, [key]).get(key, {})
    source = geometry.get('source_coordinates')
    if not source:
        return {}
    root = '/contexts/0/'
    ref = root + 'candidate_assessment/duplex_reference/'
    if (facts.get(ref + 'status') != 'unmodified_reference_proxy'
            or facts.get(root + 'sequence_role') != 'transcript_oriented_target_binding_site'
            or facts.get(root + 'sequence_direction') != '5prime_to_3prime'):
        return {}
    width = source['width_bp']
    target = facts.get(root + 'target_binding_sequence')
    antisense = facts.get(root + 'synthesized_antisense_sequence')
    recorded_rna = facts.get(ref + 'complementary_reference_rna_5to3')
    if (not all(isinstance(s, str) and len(s) == width for s in (target, antisense, recorded_rna))
            or identity[0] != antisense or facts.get(ref + 'reference_antisense_dna_5to3') != antisense
            or target != recorded_rna.replace('U', 'T')
            or facts.get(root + 'sequence') != target
            or facts.get(root + 'reverse_complement_sequence') != antisense
            or str(facts.get(root + 'length')) != str(width)):
        return {}
    for name, value in (('Sequence', target), ('Reverse_complement_sequence', antisense),
                        ('Synthesis', antisense), ('Length', width)):
        for alias in (name, name.lower()):
            path = root + 'source_annotations/' + alias
            if path in facts and str(facts[path]) != str(value):
                return {}
    return {'saved_row_identity': {
        'context': 0, 'chrom': geometry['chrom'], 'strand': geometry['strand'],
        'interval_1based_inclusive': geometry['binding_interval_1based_inclusive'],
        'length_nt': width, 'same_antisense_as_duplex_reference': True,
        'same_target_as_duplex_reference_after_u_t_normalization': True,
    }}


def saved_weighted_score(facts, root, field, assessed=None):
    """Return the value and its source path only when the recorded aliases agree."""
    from .splice_recommendations import finite_number

    paths = [root + prefix + key for prefix in ("source_annotations/", "")
             for key in (field, field.lower())]
    if assessed:
        paths.append(root + "candidate_assessment/off_target/" + assessed)
    numbers = {}
    for path in paths:
        value = facts.get(path)
        if value is None:
            continue
        number = finite_number(value)
        if number is None or number < 0:
            return "unresolved", None
        numbers.setdefault(value if type(value) is int else number, path)
    if len(numbers) > 1:
        return "unresolved", None
    return next(iter(numbers.items()), (None, None))


def weighted_score_context(entries):
    """Keep the two legacy 'risk' fields separate on each saved row."""
    guide = {}
    for entry in entries:
        for index in range(len(entry.get('row_indices', []))):
            root = f'/contexts/{index}/'
            matches, _ = saved_weighted_score(entry['facts'], root, 'Off_target_weighted_risk_score')
            expression, _ = saved_weighted_score(entry['facts'], root, 'Off_target_expression_weighted_risk', 'expression_weighted_risk')
            if matches is not None or expression is not None:
                guide.setdefault(entry['id'], []).append({
                    'context': index, 'weighted_match_score': matches, 'expression_weighted_score': expression})
    return {'weighted_score_context': guide} if guide else {}


def match_count_context(entries):
    """Distinguish counted locations from listed IDs without estimating gene coverage."""
    guide = {}
    for entry in entries:
        facts = entry['facts']
        for index in range(len(entry.get('row_indices', []))):
            root = f'/contexts/{index}/'
            screen = root + 'candidate_assessment/off_target/'
            budget = facts.get(screen + 'mismatch_budget')
            counts = facts.get(screen + 'counts_by_mismatch')
            if (facts.get(screen + 'unit') != 'loci'
                    or facts.get(screen + 'status') != 'complete_within_declared_scope'
                    or facts.get(screen + 'search_status') != 'complete'
                    or facts.get(screen + 'incomplete_reasons')
                    or type(budget) is not int or budget not in range(4)
                    or not isinstance(counts, list)):
                continue
            for n, count in enumerate(counts[:budget + 1]):
                if not _whole_count(count) or not count:
                    continue
                ids = facts.get(root + f'source_annotations/Off_target_gene_ids_by_mismatch/{n}mm')
                if not isinstance(ids, list) or not ids or any(
                        not isinstance(v, str) or v.strip().lower() in
                        ('', '.', 'na', 'n/a', 'nan', 'none', 'null', 'unknown') for v in ids):
                    continue
                listed = len({v.strip() for v in ids})
                if listed != count:
                    guide.setdefault(entry['id'], []).append({
                        'context': index, 'mismatches': n, 'reported_loci': int(count),
                        'distinct_listed_gene_ids': listed})
    return {'match_count_context': guide} if guide else {}


def flat_binding_coordinates(entry, chrom, strand, start, end):
    """Relate a single source row to the inclusive interval actually exported.

    The native tile columns use BED0 unless explicitly declared otherwise.
    Do not infer a convention from the sequence length or an apparent offset.
    """
    sources = entry.get('binding_sources', [])
    if len(sources) != 1 or len(sources[0]) not in (4, 5):
        return None
    facts = entry['facts']
    prefix = '/contexts/0/'
    roots = (prefix, prefix + 'source_annotations/')
    if not all(path in facts and path.rpartition('/')[0] + '/' in roots for path in sources[0]):
        return None
    chrom_path, left, right = sources[0][-3:]
    names = tuple(path.rsplit('/', 1)[-1] for path in (chrom_path, left, right))
    if tuple(name.lower() for name in names) != ('chrom', 'start', 'end'):
        return None

    def recorded(*names):
        for root in roots:
            for name in names:
                if root + name in facts:
                    yield facts[root + name]

    systems = list(recorded('coordinate_system', 'genomic_coordinate_system'))
    if systems and all(s in ('1based_inclusive', 'genomic_1based_inclusive') for s in systems):
        label, lo = 'one_based_inclusive', start
    elif (all(s in ('bed0_half_open', '0based_half_open', 'genomic_0based_half_open') for s in systems)
          and (systems or names == ('Chrom', 'Start', 'End'))):
        label, lo = 'bed0_half_open', start - 1
    else:
        return None

    def matches(value, expected):
        if isinstance(value, str):
            return value.strip() == str(expected)
        return _whole_count(value) and value == expected

    if (any(value != chrom for value in recorded('Chrom', 'chrom'))
            or any(value != strand for value in recorded('Strand', 'strand', 'Genomic_strand'))
            or any(not matches(value, lo) for value in recorded('Start', 'start'))
            or any(not matches(value, end) for value in recorded('End', 'end'))):
        return None
    return {'fields': [left.removeprefix(prefix), right.removeprefix(prefix)],
            label: [lo, end], 'width_bp': end - start + 1}


def _genomic_counts(entry, screen, prefix):
    """Keep all measured bins and the exact limits of one genomic search together."""
    budget, counts = screen['mismatch_budget'], screen.get('counts_by_mismatch')
    if (screen.get('unit') != 'loci' or budget not in range(4)
            or not isinstance(counts, list) or len(counts) <= budget
            or not all(_whole_count(v) for v in counts[:budget+1])
            or any(v is not None for v in counts[budget+1:])):
        return None
    facts = entry['facts']
    ref = prefix + 'references_by_species/'
    species = {p[len(ref):].partition('/')[0] for p in facts if p.startswith(ref)}
    if len(species) != 1:
        return None
    name, = species
    ref += name + '/'
    assembly = facts.get(ref + 'assembly')
    if not isinstance(assembly, str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,39}', assembly):
        return None
    # Use the original assessment even when only a subset of its fields fit
    # the comparison packet. Never infer search method or exclusions from unit.
    required = {
        prefix+'status': 'complete_within_declared_scope', prefix+'unit': 'loci',
        prefix+'search_status': 'complete', prefix+'mismatch_budget': budget,
        prefix+'species_statuses/'+name: 'complete',
        ref+'species': name, ref+'assembly': assembly, ref+'mismatch_budget': budget,
        ref+'mapping_mode': 'Bowtie ungapped genomic placements, both strands',
        ref+'count_unit': 'genomic_loci', ref+'target_exclusion': 'intended genomic placement only',
        ref+'junction_search': 'not performed by genomic tiling',
    }
    if (any(facts.get(p) != v or type(facts.get(p)) is not type(v) for p, v in required.items())
            or facts.get(prefix+'incomplete_reasons')
            or any(p.startswith(prefix+'species_statuses/') and p not in required for p in facts)
            or facts.get(prefix+'counts_by_mismatch') != counts):
        return None
    quantities = [int(x) for x in counts[:budget+1]]
    unit = 'locus' if quantities[0] == 1 else 'loci'
    bins = [f'{quantities[0]} {unit} with an exact match']
    bins.extend(f'{value} with {label}' for value, label in zip(
        quantities[1:], ('one mismatch', 'two mismatches', 'three mismatches')))
    series = bins[0] if len(bins) == 1 else ', '.join(bins[:-1]) + ' and ' + bins[-1]
    phrase = (f'excluding the intended site, Bowtie found {series} '
              f'(ungapped search of both strands of {assembly}, exon junctions were not searched)')
    return phrase, [prefix+f'counts_by_mismatch/{i}' for i in range(budget+1)] + list(required)


def _interval_phrase(entry, placement):
    """Only quote a single exported interval that still agrees with its original columns."""
    note = placement.get('source_coordinates')
    bounds = placement.get('binding_interval_1based_inclusive')
    chrom, strand = placement.get('chrom'), placement.get('strand')
    if (not isinstance(note, dict) or not isinstance(bounds, list) or len(bounds) != 2
            or any(type(v) is not int for v in bounds) or not 1 <= bounds[0] <= bounds[1]
            or not isinstance(chrom, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,39}', chrom)
            or strand not in ('+', '-')):
        return None
    start, end = bounds
    expected = flat_binding_coordinates(entry, chrom, strand, start, end)
    if (expected != note or type(note.get('width_bp')) is not int
            or any(type(v) is not int for k, pair in note.items()
                   if k not in ('fields', 'width_bp') for v in pair)):
        return None
    width = end - start + 1
    span = f'bases {start:,}–{end:,}' if width > 1 else f'base {start:,}'
    unit = 'bases' if width > 1 else 'base'
    return f'covers {chrom} {span} ({width:,} {unit}, one-based inclusive)'


def verified_phrases(catalog, ids, geometry):
    """Only offer phrases whose underlying values resolve on the original rows."""
    ids = tuple(ids)
    phrases = {}
    def add(owner, text, refs):
        if not refs:
            return
        try:
            for key, path in refs:
                fact_value(catalog[key], path)
        except KeyError:
            return
        token = '[[F' + str(len(phrases) + 1) + ']]'
        phrases[token] = {'candidate_id': owner, 'text': text,
                          'sources': [{'candidate_id': key, 'path': path} for key, path in dict.fromkeys(refs)]}
    for key in ids:
        entry = catalog[key]
        sources = entry.get('binding_sources', [])
        # The complete geometry still goes to the reviewer. Bound optional
        # writing aids for molecules with many overlapping target definitions.
        for observation in entry.get('coordinate_observations', [])[:6]:
            ctx = observation['context']
            if ctx >= len(sources) or not sources[ctx]:
                continue
            member = f"/contexts/{ctx}/source_annotations/binding_site_membership/{observation['source_membership_index']}/"
            label = next((member + name for name in ('label', 'constraint_label')
                          if entry['facts'].get(member + name) == observation['target_label']
                          and isinstance(observation['target_label'], str) and observation['target_label'].strip()
                          and len(observation['target_label']) <= 100
                          and not has_fact_marker(observation['target_label'])), None)
            target = observation['target_label'] if label else 'the target'
            refs = [(key, path) for path in [*sources[ctx], member + 'genomic_segments_bed0_half_open']]
            if label:
                refs.append((key, label))
            first, last = observation['target_bases_covered_1based_in_RNA_order']
            covered = f'base {first}' if first == last else f'bases {first}–{last}'
            add(key, f'covers {covered} of {target} in RNA order', refs)
            upstream = observation['bases_beyond_target_upstream_in_RNA']
            downstream = observation['bases_beyond_target_downstream_in_RNA']
            extensions = [f'{size} nt {side}' for size, side in ((upstream, 'upstream'), (downstream, 'downstream')) if size]
            if extensions:
                add(key, 'extends ' + ' and '.join(extensions) + ' beyond ' + target, refs)
        placement = geometry.get(key, {})
        anchor = placement.get('relative_to_candidate_id')
        if anchor in catalog and anchor != key and sources and sources[0]:
            anchor_sources = catalog[anchor].get('binding_sources', [])
            if anchor_sources and anchor_sources[0]:
                refs = [(key, path) for path in sources[0]] + [(anchor, path) for path in anchor_sources[0]]
                shift = placement['start_shift_genomic_bp']
                if shift:
                    add(key, f"starts {abs(shift):,} bp {placement['start_direction_from_anchor']} of ASO {placement['relative_to_panel_order']} on the genome", refs)
        # Multiple contexts can contain different searches for one molecule.
        # Leave those original scoped records in the evidence packet.
        if len(entry.get('overview', [])) != 1:
            continue
        screen = entry['overview'][0].get('off_target') or {}
        budget = screen.get('mismatch_budget')
        units = {'loci': ('locus', 'loci'), 'genes': ('gene', 'genes'), 'sites': ('site', 'sites'),
                 'transcripts': ('transcript', 'transcripts')}.get(screen.get('unit'))
        if screen.get('status') != 'complete_within_declared_scope' or type(budget) is not int or not units:
            continue
        prefix = '/contexts/0/candidate_assessment/off_target/'
        scoped = _genomic_counts(entry, screen, prefix)
        if scoped:
            text, paths = scoped
            add(key, text, [(key, path) for path in paths])
            continue
        for mismatch, count in enumerate(screen.get('counts_by_mismatch') or []):
            if mismatch > budget or not _whole_count(count):
                continue
            how = ('with an exact sequence match' if mismatch == 0 else
                   'with exactly one mismatch' if mismatch == 1 else f'with exactly {mismatch} mismatches')
            add(key, f"the screen found {int(count)} {units[count != 1]} {how}", [(key, prefix + suffix) for suffix in
                (f'counts_by_mismatch/{mismatch}', 'mismatch_budget', 'unit', 'status')])
    # Append the additional phrases after all existing handles. Earlier
    # handles can already be referenced in a partially written explanation.
    for key in ids:
        text = _interval_phrase(catalog[key], geometry.get(key, {}))
        if text:
            add(key, text, [(key, path) for path in catalog[key]['binding_sources'][0]])
    return phrases


FIELD_LIMIT = 450
_EXPLANATION_FIELDS = ('why_chosen', 'tradeoff', 'panel_role')
_FACT_HANDLE = re.compile(r'\[\[F[1-9][0-9]*\]\]')
_VERIFIED_INTERVAL = re.compile(
    r'covers [A-Za-z0-9][A-Za-z0-9_.-]{0,39} bases? [\d,]+(?:–[\d,]+)? '
    r'\([\d,]+ bases?, one-based inclusive\)')
_NEEDS_LOCATION = re.compile(r'\b(?:at|covers|covering|spans|spanning)\s+$', re.IGNORECASE)
_PLACEMENT_OBJECT = re.compile(
    r'\b(?:adds?|includes?|samples?|binds? (?:in|within)) (?:the|an?) '
    r'(?:[\w@-]+ ){0,5}(?:window|interval|region|segment)\s+$', re.IGNORECASE)


def _initial_capital(text):
    return text[0].upper() + text[1:]


def _phrase_in_context(phrase, preceding, first):
    """Inflect only a verified interval. Keep the complete location and units verbatim."""
    if first and not preceding.strip():
        return _initial_capital(phrase)
    if phrase.startswith('covers ') and _VERIFIED_INTERVAL.fullmatch(phrase):
        if _NEEDS_LOCATION.search(preceding):
            return phrase[len('covers '):]
        if _PLACEMENT_OBJECT.search(preceding):
            return 'at ' + phrase[len('covers '):]
    return phrase


def _proposed_fields(response):
    """Read fields as submitted, before checking the reply against its schema."""
    if not isinstance(response, dict):
        return
    for key in ('issues', 'recommendations'):
        items = response.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            owner = item.get('candidate_id')
            if key == 'issues':
                yield owner, item.get('field'), item.get('replacement')
            else:
                for field in _EXPLANATION_FIELDS:
                    yield owner, field, item.get(field)


def _shared_edit_sentences(payload, over_limit):
    """Find wording common to the draft and every proposed edit of the same field."""
    if payload.get('repair_mode') != 'evidence':
        return []
    affected = {(r['candidate_id'], r['field']) for r in over_limit
                if r['source'] == 'review_corrections'}
    if not affected:
        return []
    edits = payload.get('review_corrections')
    if not isinstance(edits, list):
        return []

    def sentences(text):
        if not isinstance(text, str) or has_fact_marker(text):
            return []
        return [part for part in re.split(r'(?<=[.!?])\s+', text.strip()) if part.endswith(('.', '!', '?'))]

    result = []
    for owner, field, previous in _proposed_fields(payload.get('previous_draft')):
        if not isinstance(owner, str) or not isinstance(field, str) or (owner, field) not in affected:
            continue
        if not isinstance(previous, str) or len(previous) > FIELD_LIMIT:
            continue
        changes = [issue for issue in edits if isinstance(issue, dict)
                   and issue.get('candidate_id') == owner and issue.get('field') == field]
        if not changes or any(issue.get('selection_impact') != 'text_only' for issue in changes):
            continue
        shared = sentences(previous)
        for issue in changes:
            proposed = set(sentences(issue.get('replacement')))
            shared = [line for line in shared if line in proposed]
            if not shared:
                break
        text = ' '.join(shared)
        if text and len(text) < FIELD_LIMIT - 1:
            result.append({'candidate_id': owner, 'field': field, 'text': text,
                           'other_characters_if_kept': FIELD_LIMIT - len(text) - 1})
    return result


def phrase_space(payload):
    """Advise writers about displayed lengths. Never alter or approve their evidence."""
    phrases = payload.get('verified_phrases') or {}
    sizes = {handle: len(fact['text']) for handle, fact in phrases.items()}
    result = {'field_limit': FIELD_LIMIT, 'characters_by_handle': sizes}

    def own(owner, handles):
        return handles and all(h in phrases and phrases[h]['candidate_id'] == owner for h in handles)

    # Report combinations only where the source checker actually requires them.
    room = {}
    for owner, fields in payload.get('required_count_handles', {}).items():
        for field, handles in fields.items():
            if own(owner, handles):
                room.setdefault(owner, {})[field] = FIELD_LIMIT - sum(sizes[h] for h in handles)
    if room:
        result['remaining_after_required'] = room

    # Count a repeated marker every time. Avoid constructing an expanded copy
    # of an untrusted draft, even for a long string of repeated markers.
    proposals = (('review_corrections', {'issues': payload.get('review_corrections')}),
                 ('previous_response', payload.get('previous_response')))
    for source, response in proposals:
        for owner, field, value in _proposed_fields(response):
            if not isinstance(owner, str) or not owner or field not in _EXPLANATION_FIELDS or not isinstance(value, str):
                continue
            text = _canonical_handles(value)
            handles = _FACT_HANDLE.findall(text)
            if (handles and not own(owner, handles)) or has_fact_marker(_FACT_HANDLE.sub('', text)):
                continue
            used = end = 0
            for match in _FACT_HANDLE.finditer(text):
                before = text[end:match.start()]
                used += len(_phrase_in_context(phrases[match[0]]['text'], before, end == 0))
                end = match.end()
            length = len(text) - sum(map(len, handles)) + used
            if length > FIELD_LIMIT:
                result.setdefault('over_limit', []).append({
                    'source': source, 'candidate_id': owner, 'field': field,
                    'expanded_characters': length, 'shorten_by': length - FIELD_LIMIT,
                    'remaining_for_other_text': FIELD_LIMIT - used})
    shared = _shared_edit_sentences(payload, result.get('over_limit', []))
    if shared:
        result['shared_sentences'] = shared
    return result if phrases or result.get('over_limit') else {}


def render_phrases(item, phrases):
    """Expand only this molecule's handles and retain exact comparison citations."""
    errors = []
    owner = item['candidate_id']
    # Failed expansions go back to the model for correction. Keep the exact
    # rejected sentence and avoid leaking partially added citations into it.
    rendered = {}
    evidence = list(item['evidence_paths'])
    comparisons = list(item['comparison_evidence'])
    for field in _EXPLANATION_FIELDS:
        location = f'{owner}/{field}'
        value = _canonical_handles(item[field])
        parts = value.split('[[')
        if ']]' in parts[0]:
            errors.append(f'{location} contains an unmatched closing fact marker.')
        output = [parts[0]]
        for part in parts[1:]:
            token, end, tail = part.partition(']]')
            handle = '[[' + token + ']]'
            fact = phrases.get(handle)
            if not end or ']]' in tail or not fact:
                errors.append(f'{location} requires an exact handle from verified_phrases for this candidate.')
                continue
            if fact['candidate_id'] != owner:
                errors.append(
                    f"{location} uses {handle} from {fact['candidate_id']}. Remove that handle. "
                    "For a comparison, name the other ASO in plain prose and cite its candidate_id "
                    "and exact source path in comparison_evidence. Use only this entry's own handles."
                )
                continue
            phrase = _phrase_in_context(fact['text'], output[-1], len(output) == 1)
            output.extend((phrase, tail))
            for ref in fact['sources']:
                if ref['candidate_id'] == owner:
                    evidence.append(ref['path'])
                elif ref not in comparisons:
                    comparisons.append(dict(ref))
        rendered[field] = ''.join(output)
        if has_fact_marker(rendered[field]):
            errors.append(f'{location} contains an unresolved fact marker. Use an exact verified phrase or plain prose.')
        length = len(rendered[field])
        if length > FIELD_LIMIT:
            errors.append(f'{location} expands to {length} characters. Shorten it to {FIELD_LIMIT} or fewer. '
                          f'Remove at least {length - FIELD_LIMIT} characters after expanding the supplied phrases.')
    if not errors:
        item.update(rendered, evidence_paths=evidence, comparison_evidence=comparisons)
    return errors


def repair_scope(issues, field_reviews):
    """Keep both explicit findings and rejected fields, including across audit parts."""
    targets = {}
    for issue in issues:
        targets.setdefault(issue['candidate_id'], set()).add(issue.get('field'))
    for row in field_reviews:
        if not row['supported'] and row['candidate_id'] in targets:
            targets[row['candidate_id']].add(row['field'])

    result = {}
    for key, flagged in sorted(targets.items()):
        allowed = ['summary', 'size_reason'] if key == 'panel' else ['why_chosen', 'tradeoff', 'panel_role']
        # An older issue may name only its owner. Fall back to that owner's
        # editable prose if neither the issue nor the checklist names a field.
        result[key] = [field for field in allowed if field in flagged] or allowed
    return result


def wording_draft(previous):
    """Keep the original evidence visible and outside a prose editor's output."""
    from copy import deepcopy

    text = deepcopy(previous)
    sources = []
    for item in text['recommendations']:
        sources.append({'candidate_id': item['candidate_id'],
                        'evidence_paths': item.pop('evidence_paths'),
                        'comparison_evidence': item.pop('comparison_evidence')})
    return {'previous_draft': text, 'fixed_citations': sources}


def focus_repair(request):
    """Narrow a retry only if all reported problems belong to specific requested entries."""
    errors = request.get('corrections_needed')
    previous = request.get('previous_response')
    if not errors or not isinstance(previous, dict):
        return None
    ids = request.get('repair_candidate_ids') or []
    fields = request.get('repair_fields') or {}
    affected = {error.partition('/')[0] for error in errors if '/' in error}
    if (any('/' not in error for error in errors) or not affected or not affected < set(ids)
            or not affected.issubset(fields)):
        return None
    entries = previous.get('recommendations') or []
    if (not isinstance(entries, list) or len(entries) != len(ids)
            or not all(isinstance(row, dict) and isinstance(row.get('candidate_id'), str) for row in entries)
            or {row['candidate_id'] for row in entries} != set(ids)):
        return None
    return {**request, 'repair_candidate_ids': [key for key in ids if key in affected],
            'repair_fields': {key: fields[key] for key in ids if key in affected},
            **({'required_count_handles': {k:v for k,v in request['required_count_handles'].items()
                                           if k in affected}} if request.get('required_count_handles') else {}),
            'repair_panel': False,
            'previous_response': {'summary': None, 'size_reason': None,
                'recommendations': [row for row in entries if row['candidate_id'] in affected]},
            'retry_scope': 'Return only the listed repair_candidate_ids with null panel fields. '
                           'The other entries remain fixed. The complete draft will be checked again.'}


def repeats_panel_text(revision, *drafts):
    """Allow null or an exact echo of fixed text. Never use the echo as an edit."""
    return all(revision[field] is None or any(draft and revision[field] == draft.get(field)
                                              for draft in drafts)
               for field in ('summary', 'size_reason'))


def merge_repair(previous, revision, requested, *, previous_draft=None):
    """Validate the identity of replacements before rechecking the complete response."""
    from copy import deepcopy

    entries = revision['recommendations']
    updates = {row['candidate_id']: row for row in entries}
    if len(updates) != len(entries) or set(updates) != set(requested):
        raise ValueError('Return each requested repair_candidate_id exactly once and no others.')
    if not repeats_panel_text(revision, previous, previous_draft):
        raise ValueError('A targeted correction requires null panel fields.')
    return deepcopy({**previous, 'recommendations': [
        updates.get(row['candidate_id'], row) for row in previous['recommendations']]})


def reference_error(catalog, candidate_id, pointer, reference_ids):
    """Distinguish a sparse column from an unknown source. Do not echo model-authored paths."""
    if candidate_id not in catalog:
        return 'Use a candidate_id listed in evidence.ids.'
    try:
        value = fact_value(catalog[candidate_id], pointer)
    except KeyError:
        if pointer not in reference_ids:
            return (f'Use the exact supplied path or short citation ID for {candidate_id}. '
                    'Keys in candidate_overviews can differ from the original paths. '
                    'Cite the saved evidence for a limitation and omit references to missing values. '
                    'For an array, cite a recorded index.')
    else:
        if value is not None:
            # The planner can suggest transcript groups before annotation lookup.
            # Resolve the provenance flag in this exact context, including nested
            # safeguard records and citations to an individual array element.
            root, marker, tail = pointer.rpartition('/selected_transcript_context/')
            if (marker and tail.split('/', 1)[0] not in {'scope', 'reference_verified', 'interpretation'}
                    and catalog[candidate_id]['facts'].get(root + marker + 'reference_verified') is not True):
                return ('This planner annotation is unverified. Cite checked reference scope for the '
                        'annotated splice site. A claim about the full binding interval in mature RNA '
                        'requires separate evidence for that interval.')
            return None
    handle = reference_ids.get(pointer)
    label = f'Cell {handle}' if handle else 'This cell'
    return (f'{label} is unavailable for {candidate_id}. Omit this reference. '
            'Limit numerical comparisons to candidates with recorded values. '
            'You can explain the gap in the supplied evidence without citing a missing measurement.')


def _exact_match_sources(entry, paths):
    """Show which genes the original screen annotated alongside each cited exact count.

    A locus can overlap multiple genes. Copy only the same row's own annotation,
    never infer a name or a number of genes from the count or another panel member.
    Keep the paths in the draft so the evidence audit sees the added sources too.
    """
    facts = entry['facts']
    for path in paths:
        match = re.fullmatch(r'(/contexts/[0-9]+/)candidate_assessment/off_target/counts_by_mismatch(?:/0)?', path)
        if not match:
            continue
        root = match[1]
        screen = root + 'candidate_assessment/off_target/'
        counts = facts.get(screen + 'counts_by_mismatch')
        if (not isinstance(counts, list) or not counts or not _whole_count(counts[0]) or not counts[0]
                or facts.get(screen + 'status') != 'complete_within_declared_scope'
                or facts.get(screen + 'search_status') != 'complete' or facts.get(screen + 'incomplete_reasons')):
            continue
        direct = root + 'source_annotations/Off_target_0mm_genes'
        grouped = root + 'source_annotations/Off_target_genes_by_mismatch/0mm'
        if direct in paths or grouped in paths:
            continue
        # Some imports retain the original comma-delimited export and the
        # array. If both are present they must describe the same annotations.
        sources = {}
        for source in (direct, grouped):
            value = facts.get(source)
            if value is None:
                continue
            names = value.split(',') if isinstance(value, str) else value
            if (not isinstance(names, list) or not names or any(
                    not isinstance(n, str) or n.strip().lower() in ('', '.', 'na', 'n/a', 'nan', 'none', 'null', 'unknown')
                    for n in names)):
                break
            sources[source] = frozenset(n.strip() for n in names)
        else:
            if len(set(sources.values())) == 1:
                yield next(iter(sources))


def screening_context(entries):
    """Attach the exact bin's own labels to its count, never to a neighboring candidate."""
    entries = list(entries)
    result = {**match_count_context(entries), **weighted_score_context(entries)}
    for entry in entries:
        facts = entry['facts']
        for index in range(len(entry.get('row_indices', []))):
            screen = f'/contexts/{index}/candidate_assessment/off_target/'
            if facts.get(screen + 'unit') != 'loci':
                continue
            counts = screen + 'counts_by_mismatch'
            source = next(_exact_match_sources(entry, [counts]), None)
            if not source:
                continue
            item = {'context': index, 'reported_loci': int(facts[counts][0]), 'source': source}
            # Keep the citation for long lists without repeating them on every page.
            value = facts[source]
            labels = value.split(',') if isinstance(value, str) else value
            if len(json.dumps(labels)) <= INLINE_CITATION_CHARACTERS:
                item['listed_labels'] = [label.strip() for label in labels]
            result.setdefault('exact_match_annotations', {}).setdefault(entry['id'], []).append(item)
    return result


def resolve_citations(item, catalog, expand_reference, reference_ids, *, overview_links=None):
    """Expand all exact references together, or leave the unaccepted entry untouched."""
    owner = item['candidate_id']
    if owner not in catalog:
        return ['Use a selected candidate_id for every recommendation.']
    errors, evidence, comparisons = [], [], []
    for index, raw in enumerate(item['evidence_paths']):
        pointer = expand_reference((overview_links or {}).get(owner, {}).get(raw, raw))
        problem = reference_error(catalog, owner, pointer, reference_ids)
        if problem:
            errors.append(f'{owner}/evidence_paths/{index}: {problem}')
        evidence.append(pointer)
    for index, ref in enumerate(item['comparison_evidence']):
        source = (overview_links or {}).get(ref['candidate_id'], {}).get(ref['path'], ref['path'])
        pointer = expand_reference(source)
        problem = reference_error(catalog, ref['candidate_id'], pointer, reference_ids)
        if problem:
            errors.append(f'{owner}/comparison_evidence/{index}: {problem}')
        comparisons.append({**ref, 'path': pointer})
    if not errors:
        matched = _exact_match_sources(catalog[owner], evidence)
        item.update(evidence_paths=list(dict.fromkeys([*evidence, *matched])), comparison_evidence=comparisons)
    return errors


def audit_reference_errors(corrections, catalog, expand_reference, reference_ids):
    """Identify bad proposed sources before a repair copies them from the audit."""
    errors = []
    for i, correction in enumerate(corrections):
        for j, ref in enumerate(correction.get('sources') or []):
            problem = reference_error(catalog, ref['candidate_id'], expand_reference(ref['path']), reference_ids)
            if problem:
                errors.append(f'review_corrections/{i}/sources/{j}: {problem}')
    return errors


def count_edit_requirements(draft, corrections, phrases, expand_reference):
    """Bind a proposed change to a count to its own recorded value and unit."""
    existing = {item['candidate_id']: item for item in draft['recommendations']}
    indexed = {(fact['candidate_id'], ref['path']): handle
               for handle, fact in phrases.items() for ref in fact['sources']
               if ref['candidate_id'] == fact['candidate_id']
               and '/counts_by_mismatch/' in ref['path']}
    required = {}
    for edit in corrections:
        owner, field = edit.get('candidate_id'), edit.get('field')
        replacement = edit.get('replacement')
        if (owner not in existing or not replacement or edit.get('selection_impact') != 'text_only'
                or field not in ('why_chosen', 'tradeoff', 'panel_role')
                or existing[owner][field] == replacement):
            continue
        for ref in edit.get('sources') or []:
            if ref['candidate_id'] != owner:
                continue
            handle = indexed.get((owner, expand_reference(ref['path'])))
            if handle:
                handles = required.setdefault(owner, {}).setdefault(field, [])
                if handle not in handles:
                    handles.append(handle)
    return required


def missing_count_handles(items, required):
    errors = []
    for item in items:
        owner = item['candidate_id']
        for field, handles in required.get(owner, {}).items():
            value = _canonical_handles(item[field])
            invalid = [h for h in handles if value.count(h) != 1]
            if invalid:
                errors.append(f'{owner}/{field}: use the verified count handles {", ".join(invalid)} exactly once '
                              'instead of retyping the numbers in the proposed correction.')
    return errors


def sourced_audit_edit(draft, audit, catalog, expand_reference, *, attach_panel_sources=False):
    """Apply only unanimous, source-resolved wording edits to explicitly rejected fields."""
    from copy import deepcopy
    if not audit['issues'] or any(finding.get('selection_impact') != 'text_only' for finding in audit['issues']):
        return None
    rejected = {(row['candidate_id'], row['field']) for row in audit['field_reviews'] if not row['supported']}
    approved = {(row['candidate_id'], row['field']) for row in audit['field_reviews'] if row['supported']}
    edits = {}
    for finding in audit['issues']:
        owner, field = finding['candidate_id'], finding.get('field')
        key = (owner, field)
        text = finding.get('replacement')
        if (key not in rejected or key in approved or not isinstance(text, str) or not text.strip()
                or len(text) > (900 if field == 'summary' else 500 if field == 'size_reason' else 450)
                or not finding.get('sources')):
            return None
        def references(name):
            result = set()
            for ref in finding.get(name) or []:
                candidate, path = ref['candidate_id'], expand_reference(ref['path'])
                if fact_value(catalog[candidate], path) is None:
                    raise KeyError(path)
                result.add((candidate, path))
            return result
        try:
            added, removed = references('sources'), references('superseded_sources')
        except (KeyError, ValueError):
            return None
        edit = (text.strip(), added, removed)
        if added & removed or (key in edits and edits[key] != edit):
            return None
        edits[key] = edit
    if set(edits) != rejected:
        return None
    result = deepcopy(draft)
    by_id = {item['candidate_id']: item for item in result['recommendations']}
    additions, removals = {}, {}
    for (owner, field), (text, added, removed) in edits.items():
        if owner == 'panel':
            cited = {(key, p) for key, item in by_id.items() for p in item['evidence_paths']}
            cited.update((ref['candidate_id'], ref['path']) for item in by_id.values() for ref in item['comparison_evidence'])
            if field not in ('summary', 'size_reason') or removed:
                return None
            # Panel text shares the recommendations' citations. A terminal
            # repair may add a verified fact to the member it actually describes.
            for candidate, path in sorted(added - cited):
                if not attach_panel_sources or candidate not in by_id:
                    return None
                additions.setdefault(candidate, set()).add((candidate, path))
            result[field] = text
        else:
            if owner not in by_id or field not in ('why_chosen', 'tradeoff', 'panel_role'):
                return None
            by_id[owner][field] = text
            additions.setdefault(owner, set()).update(added)
            removals.setdefault(owner, set()).update(removed)
    for key, added in additions.items():
        item, removed = by_id[key], removals.get(key, set())
        current = [(key, path) for path in item['evidence_paths']]
        current.extend((ref['candidate_id'], ref['path']) for ref in item['comparison_evidence'])
        if not removed <= set(current) or removed & added:
            return None
        updated = dict.fromkeys([*(ref for ref in current if ref not in removed), *sorted(added)])
        item['evidence_paths'] = [path for owner, path in updated if owner == key]
        item['comparison_evidence'] = [{'candidate_id': owner, 'path': path} for owner, path in updated if owner != key]
        if not item['evidence_paths']:
            return None
    return result if result != draft else None


def mismatch_citation_findings(draft, claims, catalog):
    """Check the unit-specific bin named by the auditor against the cited original source."""
    by_id = {item['candidate_id']: item for item in draft['recommendations']}
    issues = []
    for claim in claims:
        owner, field = claim['candidate_id'], claim['field']
        source, ctx, mismatch = claim['source_candidate_id'], claim['context'], claim['mismatches']
        item = by_id[owner]
        entry = catalog[source]
        prefix = f'/contexts/{ctx}/'
        counts = prefix + 'candidate_assessment/off_target/counts_by_mismatch'
        indexed = counts + '/' + str(mismatch)
        native = 'Off_target_' + ('exact' if mismatch == 0 else str(mismatch) + 'mm') + '_count'
        possible = [indexed, prefix + native, prefix + 'source_annotations/' + native]
        matching, observed = [], set()
        for path in possible:
            try:
                value = fact_value(entry, path)
            except KeyError:
                continue
            if type(value) in (int, float):
                observed.add(value)
                if value == claim['count']:
                    matching.append(path)
        if len(observed) > 1:
            matching = []
        refs = item['evidence_paths'] if source == owner else [
            ref['path'] for ref in item['comparison_evidence'] if ref['candidate_id'] == source]
        if any(path in refs for path in matching) or (indexed in matching and counts in refs):
            continue
        correct = [{'candidate_id': source, 'path': path} for path in matching[:1]]
        problem = (f"The {mismatch}-mismatch count of {claim['count']} needs the original citation for that "
                   f"bin and molecule in context {ctx}.") if correct else (
                   f"The original {mismatch}-mismatch records for context {ctx} do not support the stated count of {claim['count']}.")
        issues.append({'candidate_id': owner, 'field': field, 'problem': problem,
                       'selection_impact': 'text_only' if correct else 'uncertain',
                       'replacement': item[field] if correct else None, 'sources': correct, 'superseded_sources': []})
    return issues


def apply_mismatch_findings(audit, findings, expand_reference):
    """Merge verified bin citations into the reviewer's edits, also on receipt replay."""
    if not findings:
        return
    # Earlier validations can have attached several missing bin references to
    # one citation-only repair. Rebuild those exact repairs from the claims.
    # Independently supplied replacements, extra evidence and objections stay.
    verified_sources = {}
    for issue in findings:
        verified_sources.setdefault((issue['candidate_id'], issue['field']), []).extend(issue['sources'])
    def generated_repair(edit):
        if edit.get('selection_impact') != 'text_only' or not edit.get('sources'):
            return False
        known = verified_sources.get((edit['candidate_id'], edit.get('field')), [])
        return all(ref in known for ref in edit['sources']) and any(
            {**edit, 'sources': issue['sources']} == issue for issue in findings)
    audit['issues'] = [edit for edit in audit['issues'] if not generated_repair(edit)]
    for issue in findings:
        wording_edits = [edit for edit in audit['issues']
            if issue['selection_impact'] == edit.get('selection_impact') == 'text_only'
            and (edit['candidate_id'], edit.get('field')) == (issue['candidate_id'], issue['field'])
            and edit.get('replacement')]
        combined = [list({(ref['candidate_id'], expand_reference(ref['path'])): ref
            for ref in (edit.get('sources') or []) + issue['sources']}.values()) for edit in wording_edits]
        if wording_edits and all(len(refs) <= 8 for refs in combined):
            for edit, refs in zip(wording_edits, combined):
                edit['sources'] = refs
        elif issue not in audit['issues']:
            audit['issues'].append(dict(issue))
        for field in audit['field_reviews']:
            if (field['candidate_id'], field['field']) == (issue['candidate_id'], issue['field']):
                field.update(supported=False, evidence_statement=issue['problem'])
