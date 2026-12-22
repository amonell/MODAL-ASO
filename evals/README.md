# Real-run regression suite

Run a candidate MODAL-ASO checkout against 62 requests. Each request has a versioned expected output. The live runner calls the production CLI controller in a fresh process, using the selected provider, configured tools and installed references. The offline grader reads the terminal state and delivered files. A separate Codex review compares changed outputs and updates the gold when the candidate is materially better.

## While developing

Group related changes into one release candidate. Start with the offline tests for the code you changed. When possible, replay a saved example that exposed the bug and check an example that already worked. These checks cost no provider credits.

Run `python -m pytest -q tests/test_runtime_sources.py` to check the packaged Python files for missing global names, duplicate functions and unreachable statements. This quick check also covers code paths that only run when a user resumes a request or exports a table.

For an offline batch that covers provider recovery, request preparation, review inputs and reporting, run the following checks together. They use simulated provider traffic and local fixtures. Leave opt-in integration tests disabled.

```bash
python -m pytest -q \
  tests/test_runtime_sources.py tests/test_capacity_accounting.py tests/test_evaluation_cost.py \
  tests/test_provider_interruption_parity.py tests/test_provider_stream_progress.py \
  tests/test_provider_simultaneous_overload.py tests/test_eval_usage.py \
  tests/test_unavailable_input_clarification.py tests/test_intake_attachment_evidence.py \
  tests/test_question_conditions.py tests/test_concise_answer_delivery.py \
  tests/test_research_tools.py tests/test_review_source_paths.py \
  tests/test_shortlist_field_tables.py tests/test_shortlist_wire_context.py \
  tests/test_source_page_compression.py tests/test_response_context.py \
  tests/test_analysis_file_manifest.py tests/test_analysis_python_syntax.py \
  tests/test_analysis_provider_pauses.py tests/test_interrupted_evals.py
```

Large final comparisons can abbreviate repeated source paths when the complete message shrinks by at least 10% in UTF-8. The model receives a key with at most eight prefixes and instructions to expand each source path before citing it. The saved record retains the full paths. The offline tests expand the message and check the source paths, values, missing entries, order and schema. Fewer bytes alone cannot establish lower token charges or better answers.

To check the grader against an existing batch, use `python evals/run.py grade /path/to/saved-batch --json`. This reads saved replies without calling a provider or changing gold. It tests how current code grades those replies. It cannot tell you what the updated agent would generate.

If a fix depends on live model behavior, select just the affected cases. After the provider setup below, a change to missing input handling could use one complete request and one with missing data.

```bash
python evals/run.py list
sample="runs/evals/focused-$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"
python evals/run.py run --out "$sample" --case psi_change --case missing_readings
python evals/run.py grade "$sample" --json
```

Keep the full 62-request run for the combined candidate once the focused checks pass. A subset helps diagnose a change. The push gate still requires all cases on the same tested version and the Codex review. If a check finds a regression, investigate it and group the resulting fixes before testing the next candidate.

## Before pushing a change

Commit the candidate locally and activate the existing MODAL-ASO environment. Use the same installed data and pinned provider/model for comparisons. Set `CODEX_REVIEW_MODEL` to the installed Codex model ID you use for judging. The runner writes under the ignored `runs/` directory in these examples.

Load your API keys from a trusted private file outside the checkout. Select the provider explicitly. The CLI checks for required local commands before the batch starts.

```bash
set -a
source "$HOME/.config/modal-aso/llm-credentials.env"
set +a
export ASO_LLM_PROVIDER=openrouter  # or anthropic for direct Claude
```

Use distinct batch directories for different providers. For comparable trials, fix the available tools, references, provider, model and reasoning settings in advance. The batch records the effective provider configuration. A changed output limit, provider or request requires a new batch. The optional [spending plan](../docs/llm-providers.md#evaluation-spending-plan) reserves funds per attempt, including retries. A spending interruption leaves the trial pending.

On installations with reference and model paths in `~/.config/modal-aso/runtime.env`, source that file in the same shell as well.

Where public exon names and transcript order differ, an unavailable reference can change which clarification appears. To use the same public source files across machines and providers, prepare a directory outside the checkout once. For the current suite, run these commands from the repository root.

```bash
python -m aso_agents.exon_sources snapshot /path/to/snapshot DMD SMN2
python -m aso_agents.exon_sources verify /path/to/snapshot/manifest.json
export MODAL_ASO_EXON_SOURCE_MANIFEST=/path/to/snapshot/manifest.json
```

Keep the directory with its manifest. The runner validates the SHA-256 digests before starting, records the manifest digest in the batch and rechecks it on resume. Each pinned lookup reads only the declared local records. Missing records remain unresolved. Transcript, assembly, strand and coordinate checks and the simulated user's choice still apply. Without the environment setting the software reads the public sources on demand. Prepare a fresh directory when expanding the set of genes.

```bash
python evals/run.py list
batch="runs/evals/$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"
python evals/run.py run --out "$batch"
python evals/run.py review "$batch" --model "$CODEX_REVIEW_MODEL"
git status --short
```

Codex writes a winning reference directly to `evals/gold/CASE.json`. Inspect the diff and commit any promotions on the same branch. When there are no changed gold files, go directly to the gate. The gate reads the live evidence again and checks the current gold.

```bash
python evals/run.py gate "$batch" --revision HEAD && git push origin HEAD
```

A push qualifies when every planned trial passes, every request is present, and each delivered output equals the current gold or has an evidence-backed tie with it. A missing observation, regression, inconclusive comparison or unreviewed difference blocks the gate. The tested product, evaluator, fixtures and requests must match the push commit. A descendant commit containing only reviewed reference updates under `evals/gold/` can reuse the original live batch. A change to product code, a grader, a request or an input requires a fresh batch. This command runs locally and leaves the repository's existing Git hooks in place.

## Working with a batch

- List all cases and validate their answer keys with `python evals/run.py list`. This works offline.
- The default is one trial per request. For a focused check of repeatability, add `--repeats 3` before starting and retain all three results.
- To measure the change against the previous agent, run the same suite on the incumbent revision and pass `--baseline /path/to/incumbent-batch` to `review`. The evaluator pairs case IDs and repeat numbers with the same suite, provider and runtime settings. It records that baseline for subsequent reviews and the gate. A verifier can inspect the old output and its failure when a prior case missed its contract.
- Set `--data-dir /path/to/prepared/runtime` to choose the data installation. DeepSeek and direct Claude have no default trial deadline. Other models default to one hour. Use `--timeout SECONDS` for an explicit trial deadline. Live runs use provider credentials and incur that provider's normal charges. Codex reviews use the configured Codex account. Listing, deterministic grading and running the gate are offline operations.
- To stop after the active request, send the launcher a single `SIGTERM`. It saves the worker's exit record, updates `report.json` and prints the first pending case and repeat before stopping. Untouched requests stay unassessed. The launcher exits with code 143. Use Ctrl+C to cancel the active request immediately.
- The launcher stops the current worker and its local helpers on a trial timeout or Ctrl+C. This includes tools running in separate process groups. A timed-out attempt with a saved `result.json` requires inspection. The runner preserves that answer and blocks automatic resubmission.
- Resume an incomplete batch with `python evals/run.py run --resume --out "$batch"`. This can incur new charges. The runner preserves previous attempts and starts a fresh, isolated attempt only for a missing or verified interrupted observation. It skips completed answers, including poor ones. Use a new batch to evaluate a code change.
- If the launcher disappears, a worker can still be serving the request. Before starting any retry, the runner checks all unfinished slots for a live worker or an answer without an exit record. It checks the affected slot again immediately before resubmitting. If an answer (`result.json`) survives without its exit record (`capture.json`), the runner stops for inspection. Keep both the output and the logs. Restore an authentic exit record if available. Never infer success from the text of the answer or resubmit it to seek a different result.
- `python evals/run.py grade "$batch" --json` gives deterministic results, per-case evidence and failure reasons. `report.json` is the last deterministic report produced by a live batch. `gate --json` adds the current semantic and commit checks.
- Batches contain machine-specific paths and generated reports. Keep them out of Git. Version the small gold records and the evidence for promoting them.

If you set `ASO_ANALYSIS_LAUNCHER`, the runner tests that executable before starting or resuming a live batch. It uses the current interpreter and checkout to copy a disposable input to a delivery file through the configured launcher. This smoke test does not use model credentials. A failed check stops the batch before a paid trial. Check the runtime path and workspace mounts. A saved batch still requires the same launcher digest on resume.

## How Codex updates gold

1. Grade the newly delivered output against the case contract. Wrong arithmetic, missing files, an unexpected pause or a provisional shortlist cannot become a winning output. The input fixtures and the answer key remain outside the agent's request. For table requests the grader reads the actual CSV or Excel file, compares every requested cell and preserves duplicate rows. Blank and zero are distinct.
2. Compare the substantive output to the current versioned reference. Row order is equivalent unless the request encodes order as a column. Numeric formatting and run-local paths are normalized. The answer text, a clarification question or the native report and reviewed panel remain available for semantic comparison. An identical result costs no judge call.
3. For each changed output, invoke Codex with the request, independent source fixtures, output contract and two anonymously ordered responses. The reviewed instructions and verdict schema are checked into this directory. Codex cites both outputs and the evidence supporting its decision. A material gain in correctness, completeness, scope or usability can win. A different valid ranking or smoother prose alone earns a tie. Unsupported scientific claims are inconclusive.
4. A better candidate becomes the reference automatically once the case's trials pass. If a prior live baseline is supplied, the candidate must also hold up against it. Repeated trials must remain equivalent to the selected winner. Promotion stores the actual canonical output, its digest, previous digest, tested commit, provider model, judge model, rationale and evidence. The previous reference remains in Git history. The new record participates in the very next review and gate.
5. A tie keeps the incumbent and records an accepted comparison. A worse or inconclusive result keeps the incumbent and blocks the push. Stale receipts cannot qualify a different case, output, incumbent, contract or rubric. After fixing the agent, run a fresh batch. If an original numerical key or scientific requirement is itself wrong, Codex must verify the correction against an independent source, update the case and its regression evidence, and rerun the changed suite. A winning narrative cannot silently edit a measured fact.

A maintainer or Codex can start the same workflow with `review --case CASE_ID` to inspect one case. Completed pairwise judgments live in the candidate batch under `reviews/CASE_ID/`. The gate only accepts comparisons for the actual delivered output and current reference.

For question answers the required evidence must appear in the delivered Markdown report.
The gate also applies the case's contradiction checks to a separate short summary. Codex sees the report
and any distinct summary. A correct summary cannot rescue an incomplete or incorrect
report. An omitted detail in the summary can be supplied in the report. Historical
receipts retain the answer extraction used when they were recorded.

## What the reviewer can see

The gate sends a single JSON packet to a fresh Codex CLI process for each changed pair. It includes the request, any scripted reply, the contract and its source, two anonymized answers and just the supplied fixtures. Text files are shown inline. Excel files are shown as rows by sheet, including formula strings. A missing file has no contents to cite. Check that every fixture and candidate answer is appropriate to send to the reviewer.

Use a signed-in Codex CLI or set its own `CODEX_API_KEY`. This path was tested with Codex CLI 0.177.3. Each comparison starts in a new temporary directory with only a verdict schema. The runner leaves worker credentials and batch paths out of the judge environment, turns off web search, shell access, apps, plugins, hooks and subagents, and ignores project and user settings. It checks the [non-interactive event stream](https://developers.openai.com/codex/noninteractive/) before accepting an answer. A tool event, an unfamiliar event, an unfinished turn or an incompatible CLI stops review and cannot produce a winning reference. Resolve the incompatibility and resume review on the saved batch. Keep the original trial.

The comparison key includes the review instructions, schema and isolation code. Their versions matter when rechecking a decision. These controls constrain retrieval during the comparison. They cannot rule out information acquired during model training. Scientific comparison studies must separately control the tools and sources available to the agents that generate the answers.

### Checking support for a panel

The panel review includes the displayed answer and the evidence cited for each recommendation. The evaluator checks the assessed pool digest, molecule identity, explanation and citation paths. It then resolves every cited field from the saved rows, including separate records for comparison molecules. The review distinguishes a claim supported by the underlying screen from one the reader can verify in the report itself. Neither establishes a measured effect.

New winning snapshots keep these fields with the output. An older winning panel retains its original text, digest and verdict. Its companion under `panel_sources/` uses that digest as the filename. To prepare one, recover the exact winning attempt, call `output_snapshot(case, attempt)` and remove `cited_evidence` from a copy. Require the remainder to match the entire stored output and its digest. Keep the verified citations, their digest, the winning output digest and the two input file digests in the companion. A missing or inconsistent companion blocks comparison. The original pairwise verdict cannot certify a new comparison with additional evidence.

## Time and provider usage

Inspect a running or archived live batch offline with `python evals/usage.py "$batch"`. Add `--json` for totals and one record per request and repeat. The command uses only the Python standard library. It can read a batch from an earlier revision without loading its fixtures, grading answers or contacting providers.

To check whether a request restarted, use `python evals/usage.py "$batch" --progress`. The summary separates requests that have no attempt yet, attempts without a capture and recorded exits. A request with two planned repeats has two slots. A second attempt within a slot counts as an extra attempt. Retrying a provider call inside an attempt is counted separately. The summary names each request and repeat with another attempt, a provider retry, an unanswered call, an unfinished attempt or a nonzero or unknown exit. It includes recovered retries even when the request finished on its first attempt. Each row shows calls and unanswered calls for the latest attempt. Its retry counts cover all attempts for that request and repeat. Use `--progress --json` to include the same details with the full totals.

For each request and repeat, the progress view counts transport retries across all attempts. It shows any recorded HTTP error status (400–599) and how many transport retries lacked a reported cost. The JSON fields are `retry_http_statuses` and `unpriced_transport_retries`. A reported zero counts as a known cost. Check the provider records for missing charges. HTTP 429 by itself cannot distinguish a shared capacity limit from an account limit.

For a request still awaiting its final result, the progress view shows the last recorded shortlist review step when available. For example, “evidence check 2, group 1 of 3” means the reviewer is checking a revised explanation for the first group a second time. Each group starts its own count. A wording correction can occur before the first evidence check. Earlier runs that recorded only a phase have no check number. The optional `latest_review` object contains only fixed phase names and numeric counters. The display never reproduces the text of the draft.

The cause of a retry and the reason a request stopped can differ. For example, a provider can refuse a call while busy, then the local spending plan can block the retry. The progress view counts shared capacity only when OpenRouter identifies a shared pool on HTTP 429 or Claude identifies overload on HTTP 529. It reports the latest stop separately when exit 75 has a matching saved interruption and a recognized reason. The JSON field `provider_capacity_retries` counts these signals across attempts. The `latest_pause_reason` field is `null` if the latest attempt lacks a verified reason. The display omits messages, account details and file paths. A missing charge still has to be reconciled before releasing its reservation.

One request can finish on its first attempt even if a tool inside it had to start over. The progress view lists these requests separately from provider retries. It counts a restart when the same tool starts again after reporting a retryable error. A second successful call by itself does not count. In JSON, `latest_tool_restarts` counts these events in the most recent attempt’s saved tool history. A missing, unreadable or ambiguous history produces `null`. The history retains up to 400 entries, so earlier events may be absent. This count excludes revisions within a single tool call.

When the journal includes times, the progress view shows the latest dated provider event and the start of the oldest unanswered call for that attempt in UTC. An unanswered call has a start without a matching finish. If any unanswered call lacks a usable start time, the oldest start stays blank. In JSON these fields are `latest_event_utc` and `oldest_pending_utc`. A local tool can still be working while the provider journal is quiet.

A missing capture can mean a worker is still busy or the parent process stopped. Check the worker and its files before resuming. An exit code of zero records process completion. Use `grade` for answer quality and `gate` for release status.

- The table sorts by the sum of recorded attempt durations, including earlier attempts. The timer for an open attempt is unavailable until its capture arrives. A capture records the end of an attempt, regardless of the answer's quality.
- The report matches overlapping starts and finishes by call ID. It separates retries for transport errors, context limits and response length when the client records the reason. An unreturned call has no terminal event yet. Interrupted calls, incomplete responses, missing journals and partial lines remain visible. The reader can skip an unfinished last line in an open journal. Recheck after capture.
- Reported USD sums only explicit charges. `?` in the table and `null` in JSON mean no reported value. The priced-call count gives coverage. A reported subtotal can exclude additional billed calls. Use provider records to reconcile charges and a separate spending guard to control costs.
- The JSON includes recorded token counts and the number of events with each field. Provider adapters can supply zero counts on errors. Reasoning tokens can be included in output tokens. The allowance comparison covers only calls that recorded both the requested and dispatched maximum. A difference alone cannot identify why a response ended.

## Compare saved trials across providers and repeats

Use the offline comparison to see whether two models met the same requirements and how their delivered panels differed. It reads completed live batches with the same versioned suite. It makes no model calls and leaves the saved grades, outputs, reviews and gold files unchanged.

```sh
python evals/compare.py /path/to/openrouter-batch /path/to/claude-batch
python evals/compare.py /path/to/batch-with-repeats --json > agreement.json
```

Two batches pair the same case ID and repeat number. A planned slot present on only one side is unmatched. One batch compares each distinct pair of repeats within a case. Pairs sharing a repeat are dependent observations. Check the settings and revisions reported at the top before attributing differences to a model.

The comparison checks each stored grade against the saved files using the current deterministic grader. A changed grade, unverified inputs or checkout, interruptions, missing attempts and software errors stay outside the assessed denominator. A successful recovery retains the earlier interruption in the history. The JSON includes both grades and the reason for each exclusion.

For two passes the command compares the normalized outputs used for review. Different wording can change an answer digest even when both answers are correct. Tables use the suite's row and numeric normalization. For two completed design panels the command also compares physical molecule identities, including chemistry. It reports shared and unique membership across the two lists, whether membership and order agree, and whether the same candidate was first. These checks describe consistency. They do not establish biological activity or replace the blinded review and push gate.

## Technical interruptions

The batch records the pipeline and review settings, including `ASO_RUN_MAX_AUTO_TILES`. A local pause for review stays pending and carries its own reason. Check the saved plan before retrying. A resume requires the original settings, including whether each override was set. If the problem requires a different search size or time allowance, preserve the original batch and test the new configuration separately.

DeepSeek uses the [provider recovery policy](../docs/llm-providers.md#deepseek-capacity-and-interrupted-runs) before a trial can pause. The parent process binds exit code 75 to the exact provider interruption receipt. An explicit trial timeout is recorded separately. A model's prose about token limits, a valid refusal, an invalid response format and an arbitrary process failure cannot substitute for that evidence.

The deterministic report keeps every planned slot. Only assessable outputs enter the pass and fail counts. A batch pending only technical interruptions returns exit code 75. The gate stays closed until every planned slot has a verified result. A case awaiting a response never goes to Codex for comparison or gold promotion. Pairwise comparisons also require an eligible baseline. Do not infer a win or a loss from a missing response.

When the provider identifies an account credit or key budget block, the runner saves the interrupted attempt and pauses the batch. The same applies when the spending ledger rejects a reservation, a pricing mismatch or a changed plan. The report lists later untouched slots as `deferred`. They have no attempt, grade or charge. A per-request error or a temporary in-flight reservation does not defer the remaining plan.

When a [spending plan](../docs/llm-providers.md#evaluation-spending-plan) is active, `transport_details.reservation` equal to `capacity_refused` means the provider declined an identified call before generation. The runner records the attempt and can reserve funds for a retry. The `--progress` view counts these releases across all attempts, including a final refusal with no retry. A released reservation is a change to the local budget. The provider may supply no cost record for that call. An unanswered call with uncertain charges keeps its full reservation. Both kinds of interruption remain in the logs. Neither supplies a result to grade.

Use `run --resume --out BATCH` once the original account, plan and checkout can serve the request again. The interrupted case receives a new attempt and deferred cases start at attempt one. Previously assessed cases keep their results. If the original plan cannot cover another full reservation, keep the batch incomplete. Record a separately authorized experiment under a new plan and keep its results separate.

Each attempt keeps its prompt, inputs, allowed clarification, console log, model event log, elapsed time, terminal receipt and saved output. The report lists earlier attempts for each slot. Review `provider-events.jsonl` for response IDs, allowances, reported usage and retries. An absent usage value is unknown. Inspect an interrupted run's saved files before resuming. For ordinary interactive work the CLI can resume a saved state. In this regression suite each replacement attempt starts with the original request and clean inputs to avoid carrying partial answers forward.

Keep prospective experiments with fixed first-attempt schedules separate. Preserve their original delivery counts and interrupted records, evaluate any eligible files saved before interruption, and report the number of matched observations used for scientific comparisons. A new recovery policy requires a new comparison under the same conditions in both arms.

## Examples of gold changes

The November 19 missing-file run marked the request completed with no pending question. Its report acknowledged that the CSV was absent, then described counting its rows and computing a mean. The repaired run paused and asked for the file or an accessible path. Codex compared the archived controller state, report and repaired receipt and selected the repaired question as the initial gold. Its record includes both source hashes and the reason for the decision. [Missing-file gold](gold/missing_readings.json)

In the first 62-request live batch, Codex promoted the answer explaining that a blank screen count leaves the result unknown. The previous answer assigned a cause to the blank that the request did not establish. The winning reference includes both outputs’ digests and the blind verdict. [Screen-scope gold](gold/screen_scope.json)

The same batch exposed a grader error. The BED answer correctly mapped index 9 to position 10 and explained the excluded endpoint. After checking the arithmetic and correcting the wording check, we regraded the saved answer and Codex preferred it to the seed. Its reference records the source artifact and the revision of the corrected grader. The original batch keeps its original score. The revised suite needs a fresh live run to qualify for a push. [BED coordinate gold](gold/coordinate_convention.json)

For a request with one verified input, a count may name the file immediately before its value. For example, the three signals in [replacement.csv](inputs/replacement.csv) are 0, 4 and 8. A report giving zero samples above 99 with the filename between the label and the count is correct. The text check considers both the original wording and the label without that exact filename. It checks the report and any separate summary for contradictions. Codex still receives the original wording. This correction leaves the answer key and original grade intact. A fresh batch is required to qualify the revised suite.

## What the collection covers

| Cases | Requests | Source of the expected output |
| --- | ---: | --- |
| Historical question and file regressions | 11 | November 19 independently checked CSV, workbook, PSI, QC, missing-file and saved-rank results |
| Intake and native design | 7 | Two November 5 restoration requests, recorded intake requirements and scoped reporting questions |
| Reviewed panels and evidence | 12 | Fixed row identities, ranks, binding observations and task-local scores |
| Reference and coordinate handling | 9 | Explicit interval maps and two metadata audits derived from the archived MEF2C and ANGPT2 requests |
| Assays and statistics | 9 | Fixed read counts, technical and biological replicates, missing values and declared units |
| Submitted probes and reference mapping | 6 | Artificial reporter sequences and strand-specific coordinate maps with enumerable exact matches |
| Workflow and repeat regressions | 8 | Fixed trial receipts, denominators, continuation states and reviewed panel membership |

The files in `cases/` contain each request, its source and its gold table, example answer, expected clarification or native output contract. The two native design cases grade the requested scope, chemistry, length, count and completed review. A passing result establishes those software properties. Assessing experimental performance requires independent biological evidence.

The restoration case involving two possible exon identities includes one scripted clarification. The simulated user confirms a transcript position only when the question gives the matching transcript version, assembly, both intervals and both ordinals. The script stays outside the first prompt. The grade requires the exchange, agreement between the chosen reference and the final saved scope, and the full original panel and chemistry checks. Earlier runs without this reply retain their original incomplete delivery. A new run with the reply evaluates the assisted workflow.

Four inputs were copied byte-for-byte from `modal-questions-artifacts-20261119/inputs` and matched that campaign's `expected.json`: measurements.csv, plate readout.xlsx, readout_series.csv and oligo_qc.csv. The saved MAPT extract contains the original six recommendation orders and native ranks projected from recommended_shortlist.csv. Its source SHA-256 is `0e9a5dd6bb7eee61c7da7e3dae3bcca3736fe846499834788c4aca9a4e795af5`. The 619-row readout fixture exercises an answer beyond the preview. Original terminal receipts, scores and scientific outputs remain in their source campaigns. The initial PSI and screen-scope text references retain the verified answer summaries and source hashes from the November 19 repaired runs.

To add a request, supply the smallest sufficient input under `inputs/` and an independently computed answer or explicit output contract in the appropriate case group. Use `{input:FILENAME}` and `{output}` for run-local paths. Add a targeted grader regression for a previously accepted wrong output. Run `list`, exercise the case through the public controller, and keep its provenance with the request.
