# MODAL-ASO consistency test

From the repository root in the existing MODAL-ASO Python environment inside WSL2:

```sh
python consistency_sandbox/run_batch.py --prompt consistency_sandbox/prompts --dry-run
.venv/bin/python consistency_sandbox/run_batch.py --prompt consistency_sandbox/prompts --case pcsk9 --trials 5 --require-cuda
```

`--prompt` is required. Pass a prompt file, a case folder containing `full_prompt.txt`, or a folder containing flat `.txt` prompts or case subdirectories with `full_prompt.txt` files. Directory discovery skips `*_reply.txt` files. If a flat prompt and a case subdirectory share a name, the subdirectory takes precedence. Use `--trials` to set the number of runs per prompt. It defaults to five, and `--repeats` is an alias. You can use `--case pcsk9` to select a case from a folder or `--data-dir /path/to/data` to select an existing runtime data directory. For absolute paths to Windows files from WSL2, use the mounted form, such as `/mnt/c/Users/karen/...`.

The command below runs all discovered prompts five times and stops the batch at the first pause or failure.

```sh
python consistency_sandbox/run_batch.py --prompt consistency_sandbox/prompts --stop-on-incomplete
```

Each attempt starts in a fresh process and writes to `captures/<batch-id>/<case>/repeat_<nn>/`. The batch saves the exact prompt bytes, their SHA-256 hashes, the Git revision and dirty-tree status, the Python environment details, execution flags, and model and routing overrides. Runs are sequential and share the configured runtime assets and caches. The starting prompt rotates each round.

The batch waits for each repeat to exit. Each `capture.json` records the UTC start and finish times and `elapsed_seconds`, including for repeats interrupted with Ctrl+C.

To answer the agent's clarification questions from your WSL terminal, run `python consistency_sandbox/run_batch.py --case smn2_isoform_shift --repeats 1 --interactive`. Interactive mode uses your typed replies for each clarification round and saves them in the repeat's `clarifications.jsonl`. Submit a blank answer to leave the current clarification request unanswered. Reports, console logs, and timing metadata still go into the usual capture directory.

The resource queue uses a shared directory under WSL's `/tmp` by default, even when the captures are on a Windows mount. The batch records the effective `ASO_RESOURCE_LOCK_ROOT` and honors an existing override.

## CUDA 12.8 setup for the RTX 5090

Run this first from the repository root in WSL2, before running a batch. It syncs the locked Python environment with the splice and test dependencies, installs the CUDA 12.8 PyTorch build, checks package compatibility, runs a GPU convolution, checks that OpenSpliceAI selects CUDA, installs the native tools and human reference and splice assets, runs the local smoke tests, and finishes with `modal-aso doctor --species human --require-cuda`.

```sh
bash consistency_sandbox/setup_cuda128.sh && source .venv/bin/activate
```

Use the activated Python or `.venv/bin/python` for subsequent commands. Rerun the setup script after a plain `uv sync` to restore the CUDA 12.8 wheel. Pass `--require-cuda` to batch runs to repeat the CUDA convolution check before any model calls and record the build in `batch.json`.

### Zero-token smoke tests

The setup script runs all three smoke tests automatically after the CUDA preflight. It downloads missing splice model files and installs or reuses the isolated OligoAI runtime. Setup exits if an installation or test fails. The tests use synthetic fixtures and local inference without calling an LLM API. To rerun the splice tests on their own, use these commands from the repository root.

```sh
.venv/bin/python ci/check_splice_install.py && \
ASO_RUN_INSTALLED_SMOKE=1 ASO_RUN_MOUSE_SMOKE=1 .venv/bin/python -m pytest -q \
  tests/integration/test_installed_runtime.py::test_released_splice_model_inference
```

Expect two passes, one for human SpliceTransformer and one for mouse OpenSpliceAI. These tests check that the released models load and return finite scores. CUDA compatibility is checked separately by the setup script. The setup script installs the human reference data for runs such as PCSK9. For real mouse runs, install mouse references separately with `modal-aso setup --species mouse --features references`.

For OligoAI, install its separate pinned runtime once, then run its smoke test. The test asserts that inference ran on CUDA.

```sh
.venv/bin/modal-aso setup --features oligoai && \
ASO_RUN_INSTALLED_SMOKE=1 ASO_RUN_GPU_SMOKE=1 .venv/bin/python -m pytest -q \
  tests/integration/test_installed_runtime.py::test_released_oligoai_inference_and_result_reuse
```

The runner lets the controller handle tool failures and retries. It records tool results in order in `tool_results.jsonl`, including the tool's status and any reported error. A tool's status describes that invocation. A controller `terminal_status` of `fatal`, `failed`, or `error` ends the attempt immediately. The runner also records failures returned by the CLI or indicated by the worker's exit code.

The runner pauses when the runtime requests clarification and the runner has no automatic reply. An attempt interrupted at a tool result retains the state already saved by that tool. The final controller trace may be unavailable because the normal finalization step was skipped.

By default the batch continues with the next scheduled attempt. Pass `--stop-on-incomplete` to stop the entire batch at the first pause or failure and write the partial similarity report. Either mode exits nonzero if an attempt fails or pauses.

When all pending questions ask about an exon specified in the original prompt, the runner replies with the exon number, its transcript numbering reference when identifiable, and any matching exon coordinates it can extract from the prompt. Each repeat can answer one exon clarification request automatically. The runner records the questions and replies in `clarifications.jsonl`. Follow-up requests that still need clarification pause the repeat.

Each attempt keeps its console log, result status, and native output tree. The tree preserves the controller task graph and ordered tool history in `run_state.json`, plus the agent trace, state snapshots, decision log, reports, and candidate exports where emitted. The similarity report lists their relative paths under each attempt.

## Similarity scores

The batch writes `similarity.json`. To score an existing or partial batch again, run:

```sh
python consistency_sandbox/consistency.py consistency_sandbox/captures/<batch-id>
```

The report includes the completion count, all captured repeat pairs, and each metric's mean, minimum, maximum, and number of scored pairs among completed runs. Five attempts give up to ten pairs per prompt. Scores range from 0 to 1. A missing artifact, two empty inputs, or an ambiguous source for an ordered comparison produces `null`. Workflow scores are also available for partial attempts with sufficient controller records.

| Metric | What it compares |
| --- | --- |
| Task types and dependency types | Multiset Jaccard overlap of task types and directed task-type dependencies. This measures graph structure at the task-type level. |
| Tool path | Ordered matching ratio of tool names and recorded statuses, including retries, for runs with one recorded controller history each. |
| Design panel and shortlist sequences | Jaccard overlap of unique, exact 5′→3′ antisense strings, computed separately for the selected panel and recommendation shortlist. Sequence identity excludes chemistry, binding coordinates, and rank. |
| Shortlist top 10 | Jaccard overlap of the first ten distinct sequences in recommendation order when each run has one shortlist. |
| Report wording | Jaccard overlap of three-word phrases in the top-level Markdown reports. For evaluation-only prompts, review the indexed evaluation evidence and reports to check agreement on the conclusions. |

Jaccard similarity is the shared count divided by the combined distinct count. For multisets, the shared count uses the smaller frequency of each item and the combined count uses the larger frequency. These scores measure repeatability. Biological validity and agreement on claims require reviewing the saved evidence.
