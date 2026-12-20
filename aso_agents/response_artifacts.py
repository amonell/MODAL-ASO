"""Run-local, complete report provenance and reuse of accepted components."""
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
import uuid

from .workflow_sources import workflow_sources


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


@lru_cache(maxsize=1)
def implementation_identity():
    directory = Path(__file__).parent
    names = ('response_artifacts.py', 'response_contracts.py',
             'response_context.py', 'response_records.py', 'response_assembly.py', 'evaluation_response_audit.py',
             'evaluation_evidence.py', 'evaluation_report.py', 'workbench_response_agent.py',
             'splice_prediction_records.py', 'splice_method_report.py', 'splice_coverage.py',
             'supplied_splice_results.py',
             'llm_provider.py', 'report_recovery.py')
    files = {name: directory / name for name in names}
    files.update(workflow_sources())
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}


def report_configuration(agents):
    from .llm_provider import get_provider_config
    config = get_provider_config()
    # Explicit allowlist: credentials and request headers are never serialized.
    provider = {key: getattr(config, key) for key in (
        'name', 'base_url', 'continuation_mode', 'provider_preferences',
        'model_override', 'reasoning_effort_override', 'max_output_tokens_cap',
        'structured_output_mode')}
    configurations = []
    for agent in agents:
        settings = agent.model_settings
        configurations.append({'name': agent.name, 'model': str(agent.model),
            'resolved_model': config.resolve_model(str(agent.model)),
            'instructions': agent.instructions,
            'model_settings': asdict(settings) if is_dataclass(settings) else vars(settings)})
    return {'provider': provider, 'agents': configurations, 'implementation': implementation_identity()}


def evaluation_report_configuration():
    """Use one ordered identity for report generation, draft review and assembly recovery."""
    from .workbench_response_agent import (
        workbench_response_agent, evaluation_evidence_audit_agent, orientation_evidence_audit_agent,
        panel_comparison_audit_agent, splice_metric_audit_agent, evaluation_evidence_repair_agent,
        chemical_position_audit_agent,
    )
    return report_configuration((
        workbench_response_agent, evaluation_evidence_audit_agent, orientation_evidence_audit_agent,
        panel_comparison_audit_agent, splice_metric_audit_agent, evaluation_evidence_repair_agent,
        chemical_position_audit_agent,
    ))


@contextmanager
def preserve_interrupted_review(archive, draft, *, first_pass):
    """Never carry a partial correction or an accepted review into a fresh audit."""
    from .provider_recovery import INTERRUPTION_SIGNALS, ProviderInterruption

    try:
        yield
    except INTERRUPTION_SIGNALS as pause:
        if archive is not None and first_pass:
            try:
                archive.pause_first_review(draft)
            except OSError as exc:
                cause = pause if isinstance(pause, ProviderInterruption) else pause.args[0]
                cause.add_note(f'Could not preserve the draft for review: {exc}')
        raise


class ResponseArtifacts:
    def __init__(self, root, payload, configuration):
        self.key = digest({'payload': payload, 'configuration': configuration})
        self.root = Path(root) / 'components' / self.key
        self.attempt = self.root / ('attempt-' + str(time.time_ns()) + '-' + uuid.uuid4().hex[:8])
        self.attempt.mkdir(parents=True)
        self.record('source', payload)
        self.record('configuration', configuration)

    def record(self, name, value):
        write_json(self.attempt / (name + '.json'), value)

    def pause_first_review(self, draft):
        """A first audit stopped. The draft still needs all validation and review."""
        self.record('pending-review', {'component_key': self.key, 'draft_sha256': digest(draft)})

    def interrupted_draft(self):
        """Use only the immediately preceding interrupted attempt for this exact component."""
        previous = max((p for p in self.root.glob('attempt-*') if p.name < self.attempt.name),
                       default=None)
        if previous is None or not (previous / 'pending-review.json').is_file():
            return None
        receipt = json.loads((previous / 'pending-review.json').read_text())
        draft = json.loads((previous / 'round-1-audited-draft.json').read_text())
        prior_key = digest({'payload': json.loads((previous / 'source.json').read_text()),
                            'configuration': json.loads((previous / 'configuration.json').read_text())})
        if (prior_key != self.key or not isinstance(draft, dict)
                or receipt != {'component_key': self.key, 'draft_sha256': digest(draft)}
                or any((previous / name).exists() for name in
                       ('accepted-response.json', 'failure.json', 'round-1-audit.json', 'round-1-validation.json'))):
            raise ValueError('Interrupted report draft has invalid provenance: ' + str(previous))
        self.record('resumed-review', {**receipt, 'attempt': previous.name})
        return draft

    def accepted(self):
        path = self.root / 'accepted.json'
        if not path.is_file():
            return None
        saved = json.loads(path.read_text())
        if saved.get('component_key') != self.key or digest(saved.get('response')) != saved.get('response_sha256'):
            raise ValueError('Accepted report component has invalid provenance: ' + str(path))
        self.record('reused', {'accepted_path': str(path), 'response_sha256': saved['response_sha256']})
        return saved['response']

    def accept(self, response):
        self.record('accepted-response', response)
        write_json(self.root / 'accepted.json', {'component_key': self.key, 'response': response,
            'response_sha256': digest(response), 'attempt_path': str(self.attempt)})
