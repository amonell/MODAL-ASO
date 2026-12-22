"""Python 3.11 rejects a nested string that reuses the enclosing f-string quote."""
import json
from pathlib import Path

import pytest

from aso_agents.analysis_execution import execute_analysis_program
from aso_agents.analysis_repair import normalize_fstring_quotes


@pytest.mark.parametrize("quote", ["'", '"'])
def test_separator_and_mapping_access_keep_their_values(quote):
    other = '"' if quote == "'" else "'"
    source = ("names = ['a', 'b']\n"
              "row = {'id': 0}\n"
              "notes = [\n"
              "    f'Entries {len(names)} ({', '.join(names)})',\n"
              "    f'ID {row['id']}',\n"
              "]")
    source = source.replace("'", quote)
    repaired, changed = normalize_fstring_quotes(source)
    assert changed == [4, 5]
    assert repaired == source.replace(quote+', '+quote+'.join', other+', '+other+'.join').replace(
        '['+quote+'id'+quote+']', '['+other+'id'+other+']')
    values = {}
    exec(repaired, values)
    assert values['notes'] == ['Entries 2 (a, b)', 'ID 0']
    assert normalize_fstring_quotes(repaired) == (repaired, [])


@pytest.mark.parametrize("source", [
    '''print(f"List {', '.join(rows)}")''',
    "print(f'{bad')",
    "print(f'{', '.join(rows)}')\nif ???",
    "print(f'{', '.join(rows)}')\ner elif x:",
    "print(f'{row['missing'}')",
    "print(f'{a', 'b}')",
    "print(f'{a' + 'b}')",
    "print(f'{', '.join(rows)}')  # comment\nprint(')",
    "'bad\nprint(f'{', '.join(rows)}')",
    "label = \"f'{', '.join(names)}'\"",
    "print(f'{foo('x')}')",
    "print(f'{', '.join(names)}' + f'{x')",
    "print(f'{', '.join(names)}' # comment",
    "print(f'{',' or '.join(names)}')",
    "print(f'{row['a\\nb']}')",
    "print(f'{row['a\"b']}')",
    "print(f'{row['{bad}']}')",
])
def test_no_change_to_valid_or_ambiguous_syntax(source):
    assert normalize_fstring_quotes(source) == (source, [])


def test_single_generation_preserves_raw_program_and_reviewer_sees_executed_source(tmp_path):
    raw = """from pathlib import Path
rows = ['0', 'missing']
text = f'Rows {', '.join(rows)}'
Path('sandbox_result.json').write_text('{}')
Path('sandbox_summary.md').write_text(text)
"""
    plan = {'python_code': raw, 'analysis_plan': 'Print all values'}
    calls, reviewed = [], []

    def generate(request):
        calls.append(request)
        return plan

    def review(request):
        reviewed.append(request['program'])
        return {}

    result = execute_analysis_program(directory=tmp_path, payload={}, generate=generate,
        review_program=review, required_outputs=[], max_attempts=1)
    assert result['ok'] and len(calls) == 1
    assert result['summary'] == 'Rows 0, missing'
    receipt, = result['attempts']
    conversion = receipt['python_compatibility']
    assert conversion['fstring_quote_lines'] == [3]
    assert json.loads(Path(conversion['original_plan_path']).read_text()) == plan
    assert plan['python_code'] == raw
    assert reviewed == [Path(receipt['program_path']).read_text()] == [result['plan']['python_code']]
    assert json.loads(Path(receipt['plan_path']).read_text()) == result['plan']
