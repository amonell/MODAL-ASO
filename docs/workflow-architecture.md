# Where to change a workflow

A request enters through `run_goal_intake.main`. The command line and browser pass
the same arguments and callbacks to `aso_agents/intake/cli.py`. The runner in
`aso_agents/agentic_runner.py` loads saved state, chooses the next action and
looks up its callable by name in `aso_agents/pipeline_tools.py`.

Keep these two entry modules small. They expose established imports to callers.
Put new behavior beside the stage that owns it and import dependencies explicitly.
A stage can import a sibling module at the call site when a top-level import would
create a cycle. Avoid importing either entry module from a stage.

## Follow one request

The paths below are relative to `aso_agents/`.

| When you need to change | Start here |
| --- | --- |
| CLI arguments, prompts or GUI callbacks | `intake/cli.py` and `intake/terminal.py` |
| Request parsing, questions or validation | `pipeline/request_intake.py`, `pipeline/clarifications.py`, `pipeline/contracts.py` and `intake/intake.py` |
| The plan, tool order or transitions | `pipeline/planning.py`, `pipeline/controller_policy.py` and `pipeline/controller.py` |
| Saving, resuming or recovering from interruption | `pipeline/state.py`, `pipeline/checkpoints.py` and `pipeline/stage.py` |
| Input records and references | `intake/catalog.py`, `intake/resolution.py`, `intake/features.py` and `pipeline/references.py` |
| Job creation, execution or evaluation | `pipeline/jobs.py`, `pipeline/regions.py`, `pipeline/tiling.py`, `pipeline/evaluation.py` and `pipeline/scoring.py` |
| Evidence and recommendation review | `pipeline/recommendations.py`, `pipeline/review_agents.py` and `shortlist_review.py` |
| Generating or recovering output files | `pipeline/report_payload.py`, `pipeline/report_tools.py`, `pipeline/exports.py` and `report_recovery.py` |

Both request parsing and execution use `goal_values.py` for common normalization.
`intake/runtime.py` exposes the operations shared by execution and reference readers.
`intake/services.py` holds optional library and external service bindings. In tests,
replace a service where its caller reads it. For example, a test that simulates the
runner dispatching a tool replaces that name on `pipeline_tools`. A test that
simulates a reference service replaces the binding used by the stage.

## Where file previews come from

Intake takes a single preview of files named in the current request and
the caller’s answers. The planner and both clarification checks use that
same snapshot. The clarification reviewer receives the file data once,
separately from the request, with the preview limits and omitted file count.
A path inside a table, generated question or previous draft
cannot add an attachment. A reference supplied to support one answer stays
with that answer. After a reply, intake reads the current files again.
The executor still needs the original files.

## Asking for missing files

During the initial request, a draft or a revision may depend entirely on
unavailable files. The clarification reviewer can confirm one question
asking for them. Both the request and the question must identify every
missing source. With no other supplied files to inspect, intake saves the
question and discards the proposed plan. A revision that adds a confirmed
question can pause even if the plan itself was rejected earlier. No tasks
can run at this point.

After the user replies, intake checks the files again and builds a new plan.
The usual scope and coverage reviews still apply before execution. A separate
runnable task, an ambiguous file name or a second question keeps the original
review sequence. See `tests/test_unavailable_input_pause.py` for the pause,
saved state, reply and subsequent reviews.

## Change a tool

1. Locate the registered name in `pipeline_controller_agent.py` and follow its
   import through `pipeline_tools.py`. Implement the change in the stage module.
2. For a new tool, register the function, export its name, and check eligible
   transitions and automatic dispatch. Keep saved action names, argument schemas
   and result fields readable by existing runs. Add a migration test for any
   intentional format change.
3. Test a fresh request, a saved request and failure recovery. Check that a
   missing value stays distinguishable from a measured zero and that regenerated
   files reproduce the saved order and evidence.
4. When introducing another package of stages, add it to `workflow_sources.py`
   so report reuse and accepted reviews track its installed source files. Agent
   discovery already searches the package recursively.

Run the focused checks from the checkout with the [development environment](../CONTRIBUTING.md#development-checks)
active.

```bash
pytest -q tests/test_workflow_boundaries.py tests/test_workflow_sources.py \
  tests/test_agentic_runner.py tests/test_declared_tool_registry.py \
  tests/test_controller_clarification_handoff.py tests/test_report_regeneration.py
python ci/code_health.py
```

The [real-run guide](../evals/README.md) describes the combined release check.

## Read the maintenance report

The release job runs `ci/code_health.py` against the checkout and compares sizes
with the first parent. On a pull request this is the base of the proposed merge.
For a local comparison, pass `--baseline /path/to/earlier/checkout`.

* The package total counts physical lines in the modules declared in
  `pyproject.toml` and Python files under `aso_agents/`. Repository scripts have a
  separate total. The report shows the ten largest packaged modules.
* A private function appears when its name occurs only at its definition in the
  Python files scanned. A quoted name or comment can hide an unused function.
  Generated names and external imports can make a used function look unused.
* The report flags later copies of blocks of at least twelve nonblank lines.
  It ignores indentation and full-line comments. It counts each matched line in
  the later copy once. Use `--minimum` to examine shorter or longer matches.

Findings are advisory. Before consolidating code, check defaults, side effects,
error messages and environment requirements. Some standalone workers run with
a different interpreter. Keep those commands usable outside the source checkout.
