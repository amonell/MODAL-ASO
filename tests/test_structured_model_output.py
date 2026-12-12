"""Handle a single fenced response without searching free text for a plausible decision."""
import json
import pytest


@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "\r\n```JSON\r\n{}\r\n```\n", "```\n{}\n```"])
def test_json_envelope_preserves_quoted_backticks_and_spaces(wrapper):
    from aso_agents.structured_model_output import load_model_json
    value = {"quoted": "  ```\n{}\n```  ", "rows": [None, 0, True]}
    assert load_model_json(wrapper.format(json.dumps(value))) == value


@pytest.mark.parametrize("answer", [
    'Here is my answer: {"choice":"a"}',
    '```json\n{}\n```\nCorrection: {"choice":"b"}',
    '```json\n{}\n```\n```json\n{}\n```',
    '```json\n{}',
    '```javascript\n{}\n```',
    '{"choice":"a","choice":"b"}',
    '{"scores":[{"x":1,"x":0}]}',
    '{"score":NaN}',
    '{"score":Infinity}',
    '{} {}',
    '',
])
def test_model_envelopes_reject_ambiguity_or_invalid_syntax(answer):
    from aso_agents.structured_model_output import load_model_json
    with pytest.raises(ValueError):
        load_model_json(answer)
