# Language models

MODAL-ASO defaults to `deepseek/deepseek-v4.1-flash-1017` through OpenRouter for every built-in language-model role, including intake, design, review and reporting. Your provider bills API usage directly. The CLI prints the resolved default model at startup and any separate intake-model override.

## Planning and clarification

When the planner asks twice whether the user needs to supply more information,
MODAL-ASO reuses a clear answer only within the same request. The model, settings,
instructions, plan, file previews and availability checks must match. New questions
receive a fresh review. The checks for missing work and for incorrect task assignments
still run separately.

## Generated analysis programs

Generated programs read `declared_inputs.json` in their working directory. The
`declared_inputs` field lists paths from `artifact_refs` and `provided_input_files`
for this task. Use `requested_output_paths` for files to create and preserve
`readonly_output_paths`. The original top-level records retain the full metadata.
For combined exports, use `task_inputs` to distinguish producers of same-named files.

Python 3.11 rejects a quoted string that reuses the outer quote in an f-string.
For simple joins and key lookups the runner can change just the two inner quote
marks before execution. It checks that the entire program compiles, retains the
original plan in `original_plan.json` and records the changed lines in
`execution.json`. The usual checks and review run on the code that actually ran.

The controller keeps the provider credentials. Generated analysis programs inherit
only the runtime, data, cache, locale and resource settings listed in
`aso_agents/analysis_process.py`. For example, a program can use the configured
temporary directory, but it does not inherit the provider keys or the evaluation
spending plan. This filter applies to the process environment. Generated programs
still run with the local user's filesystem and network permissions. Use a separate
restricted environment when a task requires isolation from private files or the network.

The controller keeps the terminal input for questions. Generated programs,
their launchers and commands that inherit their standard input receive an
immediate end of file. A program can still pass data to a command explicitly
through a file or pipe. This also prevents an unattended analysis from
waiting for a keyboard reply that only the controller can request.

An operator can set `ASO_ANALYSIS_LAUNCHER` to the absolute path of a trusted
executable that starts generated programs in a restricted environment. It receives
the original command and arguments, starting with the Python executable, in the
analysis working directory. MODAL-ASO passes the arguments directly without a
shell. The launcher must expose the interpreter, runtime script, declared inputs
and output directories at their original paths and propagate the exit status.
An invalid launcher stops execution. With the setting unset, execution is local.
The real-run suite records the launcher's path and SHA-256 for reproducibility.

## Following a request

During intake the terminal and the app show which check is running, such as
“Checking the plan against your request.” Redirected terminal output shows
the current check at the next elapsed-time update. Short checks may finish
between updates. The app replaces the status as the work changes.

“Retrying” means an earlier answer did not pass the program's checks. The
program is asking the model to correct it. You can leave the run unattended
while these checks proceed. When the program needs your input it displays a
question separately. The activity label never contains the request, file
names, or the model's response.

## OpenRouter

```bash
export OPENROUTER_API_KEY="your-api-key"
modal-aso "your request"
```

To choose another model, set `OPENROUTER_MODEL` to an exact ID from the [model catalog](https://openrouter.ai/models). This override applies to every agent, including intake, planning, repairs and reporting. Choose a model with tool calling and support for the selected reasoning effort. Without an effort override, each role keeps its configured reasoning effort.

## Claude through Anthropic

From a checkout with the Claude integration, run `uv sync --frozen` with the same extras you use for OpenRouter. With a direct API key available in your shell, select the provider before starting the CLI or browser interface.

```bash
export ASO_LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY="your-api-key"
modal-aso "your request"
```

You can keep credentials in a private file outside the checkout. In Bash, to load a trusted file of shell assignments for one invocation, use a subshell. Only source a file whose contents you control.

```bash
(
  set -a
  source "$HOME/.config/modal-aso/llm-credentials.env"
  set +a
  ASO_LLM_PROVIDER=anthropic modal-aso "your request"
)
```

To use the other key from the same file, change the last command to `ASO_LLM_PROVIDER=openrouter modal-aso "your request"`. Protect the credential file with `chmod 600`. Keep it out of Git and evaluation records.

The default direct model is `claude-sonnet-5-5`. Built-in roles keep their configured output allowances up to the selected model's published maximum. If a role requests more than 8,192 tokens the client checks the model catalog and streams long responses. Signed message blocks needed for tool continuation stay in memory. The local validator checks structured results even when a large schema exceeds hosted grammar limits.

A [paused hosted tool turn](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons) can continue up to three times. An output limit allows one compact regeneration within the retry budget. A refusal remains a refusal. An unresolved transport interruption produces a resumable receipt. Partial tool requests are discarded.

## Common settings

| Variable | Purpose |
| --- | --- |
| `ASO_LLM_PROVIDER` | Choose `openrouter` (default), `anthropic` or `openai`. |
| `OPENROUTER_API_KEY` | OpenRouter credential. |
| `OPENROUTER_MODEL` | Optional exact `provider/model` override for every OpenRouter call. The built-in default is `deepseek/deepseek-v4.1-flash-1017`. |
| `OPENROUTER_REASONING_EFFORT` | Model-supported effort: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. |
| `OPENROUTER_ONLY_PROVIDERS` | Comma-separated serving-provider allowlist. |
| `OPENROUTER_PROVIDER_ORDER` | Preferred serving-provider order. |
| `OPENROUTER_PROVIDER_SORT` | `throughput` (default), `latency`, `price` or `balanced`. |
| `OPENROUTER_ZDR` | Set `true` to request zero-data-retention endpoints. |
| `OPENROUTER_DATA_COLLECTION` | `allow` or `deny`. |
| `ANTHROPIC_API_KEY` | API key for direct Claude Messages. |
| `ANTHROPIC_MODEL` | Direct `claude-…` model ID for all roles. |
| `ANTHROPIC_WORKSPACE_ID` | Optional workspace header for the selected API key. |
| `ANTHROPIC_BASE_URL` | Optional trusted API endpoint. Credentials go to this endpoint. |
| `ANTHROPIC_MAX_OUTPUT_TOKENS` | Optional lower ceiling on individual Claude replies. |
| `ANTHROPIC_TIMEOUT_SECONDS` | Optional SDK timeout in seconds. |
| `ANTHROPIC_MAX_RETRIES` | Application retries for Claude if the shared setting is unset, up to 20. |
| `ASO_LLM_TRANSPORT_RETRIES` | Extra attempts for transient transport issues. DeepSeek and direct Claude normally retry up to three times, with one conditional recovery attempt described below. Other models default to zero at this layer. Setting an explicit count disables the conditional attempt. Use `0` to disable retries. |
| `ASO_EVAL_BUDGET_FILE` | Optional absolute path to a private [evaluation spending plan](#evaluation-spending-plan). |
| `OPENROUTER_MAX_OUTPUT_TOKENS` | Optional maximum for one reply including reasoning. For DeepSeek only explicit operator limits apply. |
| `OPENROUTER_TIMEOUT_SECONDS` | Optional SDK timeout in seconds. Standalone DeepSeek calls outside the pipeline and guarded reviews have no default read deadline. |
| `ASO_RUN_MAX_CALLS` | Positive integer. A pipeline invocation can start 160 model requests by default, including retries and parallel workers. |
| `ASO_RUN_MAX_SECONDS` | Positive seconds. The pipeline starts its clock at the first model request, steric tiling step or splice calculation. It stops starting requests after 2,700 active seconds by default. Time between controller passes, including time spent answering the CLI's questions, is excluded. |
| `ASO_RUN_MAX_AUTO_TILES` | Positive integer. Pause for review before a steric search that includes automatically derived regions exceeds 10,000 possible starts by default. |
| `ASO_RUN_IDLE_SECONDS` | Positive seconds allowed without response progress during a pipeline request. Defaults to 300. |
| `ASO_REVIEW_MAX_CALLS` | Positive integer. Each automatic shortlist and safeguard review can start 64 model requests by default. Research mode allows 128. |
| `ASO_REVIEW_MAX_SECONDS` | Positive seconds from the first model request. New calls stop after 1,200 seconds by default, or 2,700 in research mode. |
| `ASO_REVIEW_IDLE_SECONDS` | Positive SDK inactivity timeout within a guarded review, 300 seconds by default. The shorter of this setting, the stage time allowance and any configured provider timeout applies. A stalled read leaves the turn pending without an automatic retry. |
| `OPENROUTER_MAX_RETRIES` | SDK retries for other models. DeepSeek handles retries in the application and uses this value when the transport retry count is unset, up to 20. |

The CLI and GUI share these controls on OpenRouter and direct Claude.
The whole pipeline and each automatic review have separate allowances. A
request must fit both. The shortest applicable network timeout wins.
The standalone `research` command uses the review settings only.

### Long local calculations

Before starting any steric tiling groups, the controller checks the BED
files it will actually use. It counts the possible starting positions for
each interval and chemistry, before filtering. Overlapping regions may
reduce the number of distinct entries. If the plan includes automatically
selected regions and exceeds the review threshold, the controller pauses
with `automatic_tiling_size`. It leaves every interval and group intact.
This size check does not apply to a wholly user-specified set of intervals.

Review the BED files under `artifacts/design/tiling/*.runtime/inputs/`.
To change the scope, start a request that specifies the intended intervals.
To keep the whole plan, set `ASO_RUN_MAX_AUTO_TILES` to the displayed count
or higher and resume the saved run. Choose the active time allowance
separately. A pause before the search produces no predictions.

The same clock also covers local work when resuming without a new model
request. The controller checks time while waiting for the splice GPU,
between prediction rows and while reading tiling results. External steric
tiling and splice helper processes stop when the remaining time expires.
An in-process calculation can finish its current row before pausing. A
partial table cannot satisfy a completed search. Restarting a paused
local stage may repeat work since its last checkpoint.

Within a controller pass, three identical calls to a state-bound tool
that return the same value without any change to the saved state trigger
a pause before the fourth identical call. A different request, result or
state update resets this count. Check for a missing input or inconsistent
instructions before resuming.

When a limit is reached, the pipeline prints the reason and saved state path
and exits with code 75. Check the last completed step before resuming with
`--agentic-state-path`. An explicit resume starts a fresh allowance. Each
call to the Python function `run_agentic_pipeline` starts a new allowance
unless the caller wraps multiple passes in `aso_agents.review_limits.pipeline_window()`.

The elapsed time includes waits for provider capacity and retry delays.
The controller checks the deadline while waiting for a slot, before
dispatch and as response data arrive. A valid cached review costs no
additional request. These controls leave the output token allowance
unchanged. Use an evaluation spending plan to bound cost.

### When the connection stays open without a reply

During a guarded request, blank packets, server-sent event comments
and ordinary ping events do not reset the inactivity clock. An answer
can take longer than the idle interval while data continue to arrive
within the active time allowance. The controller checks that allowance
on each chunk. A blocked socket can take until its read timeout to close.

If a read stalls, the controller discards the partial reply and pauses.
It does not automatically resend the request. The provider could still
charge for the first request. A spending plan keeps its reservation
until usage can be verified. Check the last saved step before resuming.

`OPENROUTER_BASE_URL` overrides the API endpoint. Credentials are read from the environment.

For individual roles, `ASO_GOAL_INTAKE_MODEL`, `ASO_REQUEST_WORKBENCH_MODEL`, `ASO_WORKBENCH_RESPONSE_MODEL`, `ASO_SANDBOX_ANALYSIS_MODEL` and `ASO_ANSWER_WEB_SEARCH_MODEL` select model IDs. A global `OPENROUTER_MODEL` setting takes precedence.

MODAL-ASO validates structured model responses locally. Reports retain model attribution and evidence from the run.

**How does MODAL-ASO handle an overloaded service?** If the first request and all three default retries receive HTTP 429 or 529, DeepSeek and direct Claude can make one more attempt in either of two circumstances.

* A parallel request in the same process succeeds after the final cooldown. Both requests must share the same account, route settings, model and spending plan.
* All outstanding requests in that group are waiting and every rejection explicitly reported an overloaded upstream service. One request tries again after the final cooldown. If it succeeds, its reply can release one more waiting request. If it fails, the other requests remain interrupted. This rule also applies to a single request.

The software releases the waiting request's slot, respects the remaining retry wait budget and reserves funds again before sending. It keeps all unconfirmed charges reserved. This recovery step never resends a completed response or a partial stream. Any explicit retry count disables it.

## DeepSeek capacity and interrupted runs

For a model resolved to `deepseek/…`, leave the output limit unset for the full available token allowance. The pipeline's inactivity timeout still applies. The client reads the selected gateway's [endpoint catalog](https://openrouter.ai/docs/api/api-reference/endpoints/list-all-endpoints-for-a-model), respects the provider allowlist and uses the largest compatible published completion limit. If a retry excludes a failed endpoint, the client checks the remaining endpoints’ limits again. If the catalog is unavailable the gateway chooses the default. A built-in role suggestion such as 8,192 tokens no longer clips these replies. An explicit operator limit still applies. Very long generations and retries can cost more.

Input, reasoning and the visible answer share a finite [context window](https://openrouter.ai/docs/api_reference/parameters). When the gateway confirms a context rejection and supplies an exact input count, the client can reduce the allowance to the remaining space. It retains the complete input. A generic HTTP 400 has no automatic context adjustment. If the model runs out of output space, the client requests a compact regeneration of that turn at most once. It retains the original instructions, model, reasoning setting and previous tool results. It never executes a partial tool batch. A response that violates a validated schema follows the normal validation process.

In the default JSON mode, the DeepSeek goal audit shares identical fields across object alternatives and defines repeated closed objects once. Each alternative retains its linked operation, path and value constraints. The generated audit input drops indentation only after an exact JSON round trip. The local validator still uses the original schema. This reduces the request size without dropping evidence. It cannot guarantee a completed answer.

Connection failures, rate limits, temporary reservations and [server faults in otherwise successful HTTP replies](https://openrouter.ai/docs/api_reference/errors-and-debugging) can retry within one shared attempt budget. The SDK does no hidden retries for DeepSeek. Backoff observes the provider's retry hints. The default retry wait budget is 900 seconds and does not time out an active generation. Authentication, permanent credit issues and malformed requests require operator attention.

When one worker schedules a retry, other DeepSeek and direct Claude workers using the same route and lock directory check for that pause before sending a new request. They wait before reserving funds. Healthy routes remain available for concurrent work. Set `ASO_RESOURCE_LOCK_ROOT` to the same directory for workers that share a provider limit. An earlier call with unknown billing retains its reservation.

For streamed replies, the client waits for the final event before using any text or tool request. If a direct Claude stream closes before `message_stop`, the client can retry the same turn within the configured allowance. It discards the partial reply. A completed refusal remains a refusal. If you supplied a spending plan, a missing final event leaves the full cost of that attempt reserved because the actual charge is unknown.

An unresolved interruption returns `status=interrupted`, a reason, a state path and CLI exit code 75. After resolving the provider issue, use the path from that receipt to resume the last saved stage.

If the provider pauses before returning a program, no execution attempt is spent.
During a file review the runner moves unfinished exports to the attempt's
`unfinished_exports` folder and restores earlier deliveries. It records the
interruption in `execution.json`. A verified pause on an intact program preserves
the export retry allowance. Program errors and changes to protected files still
count. Resuming can generate and check a new program. A saved draft alone cannot
satisfy the review.

If OpenRouter or Claude stops while the model is choosing the tissue or cell type, the run pauses. The parent process keeps the reason for the interruption, including any instruction to pause the batch. Use the same resume command as for other interrupted model calls.

If the CELLxGENE Census itself is unreachable, the analysis can continue. The report marks off-target expression as unavailable. An unavailable measurement gives no evidence that expression was zero. The console shows a short notice and the run records the exception type without the request URL or a traceback.

During safeguard review, each batch that yields verified decisions writes a checkpoint inside the current run. On resume, the reviewer checks the input, instructions, model, routing settings and reply digest, then validates the decisions again. A partially accepted batch can resume its correction request. The review audit marks reused turns and records a storage error if a checkpoint could not be written. Separate runs start with fresh reviews.

Both providers receive the same [rules for grouped review](reference-scope-and-strategy-report.md). Each shared decision requires explicit agreement for all listed pairs. The audit records the group, the original comparisons and the response. A change to the membership or saved request invalidates that checkpoint. If a model declines a group or cannot validate its answer after one correction, the reviewer receives the original individual comparisons. A provider pause preserves the pending batch.

```bash
modal-aso run --agentic-state-path "/path/to/run_state.json"
```

The desktop interface accepts the same path under Run options. Resuming can repeat unfinished work since the last save. Keep the original run directory and its files. Evaluation traces retain the requested allowance and any reported usage for each attempt, including interruptions.

For a report on a supplied set, a provider pause during the first evidence check can leave a draft in `response_history`. On resume, the report writer checks the source, all seven reviewer and writer configurations, the implementation and the draft digest. A matching draft skips the first writing step and undergoes all checks again. A draft alone never counts as an accepted report. This shortcut excludes corrections already under review. An ordinary validation failure retains its own outcome. Keep the entire history together if you move the run.

## Checking tool requests

During library exploration and its independent challenge, the last reply can supply a decision but has no further queries available. The runner keeps the full conversation and all results. On this reply it requests a message using [OpenRouter tool choice](https://openrouter.ai/docs/api/reference/parameters#tool-choice) or [Claude tool choice](https://platform.claude.com/docs/en/api/messages) set to `none`. If a model still requests an action or returns prose, the existing separate decision step can use the saved observations. The number of allowed query rounds and the subsequent evidence checks stay the same.

The runner waits for the whole reply before executing tools. If the service marks a reply or one of its actions as unfinished, no tool from the batch runs. A pending DeepSeek or Claude turn can resume from the saved state. The evaluation ledger retains the full spending reservation when usage is still provisional.

For a streamed [OpenRouter response](https://openrouter.ai/docs/api/reference/errors-and-debugging), the terminal event must agree with the response status when both are present. A response ID cannot change midstream. DeepSeek replies containing only a provider error follow the same retry rules as explicit failures. A reply carrying both an error and a proposed action cannot authorize the action.

On the direct Claude client, a [tool-use stop](https://platform.claude.com/docs/en/api/handling-stop-reasons) must accompany a client tool request. The runner pauses if either signal is missing. Server tools remain in the conversation history and do not run on the client.

Each call needs a distinct ID so the runner can match every result. Missing or duplicate IDs stop the batch before the first action. For a completed call with invalid arguments, the runner returns an `invalid_tool_arguments` result to the model and emits `tool_call_rejected`. The model can correct that call within the existing turn allowance. Other valid calls keep their results. A no-argument call requires an explicit `{}`. Malformed JSON, repeated keys and non-finite numbers cannot trigger defaults.

## Reading output limits in evaluation traces

For each attempt, `requested_max_output_tokens` records the prepared request. Claude can reduce that number after looking up the model capacity. The terminal event records the actual SDK argument as `dispatched_max_output_tokens` when an explicit allowance was set. For OpenRouter this includes any adjustment following a context rejection. Compare these fields with `usage.output_tokens` to see how much output the provider returned. A missing dispatch field leaves that limit unknown, including in older traces.

For direct Claude calls, `requested_reasoning_effort` records the effort prepared
in the Messages request after translating the role setting. An absent field means
the trace does not establish an explicit value. The setting alone cannot measure
how much reasoning the provider performed.

## Evaluation spending plan

For a bounded experiment, pin the provider, model and endpoint. Set `ASO_EVAL_BUDGET_FILE` to an absolute path on a local disk. The following JSON illustrates the format with **fictional** rates. Replace the route, prices and token bounds with conservative upper bounds for the endpoint in use. Include every resolved model. Check the provider's billing settings before starting.

```json
{
  "maximum_usd": 10,
  "rates": {
    "anthropic/claude-example": {
      "maximum_input_tokens": 1000000,
      "maximum_output_tokens": 128000,
      "input_per_million": 3,
      "output_per_million": 15
    }
  }
}
```

For OpenRouter the route is `openrouter/<provider>/<model>`. Each dispatch reserves the full cost bound in an adjacent `.sqlite3` ledger shared by local workers. A settled call counts the higher of the reported charge and the token estimate. An unknown charge keeps the full reservation, including after a crash, timeout or interrupted stream.

A provider can refuse a request before any generation starts. The runner releases the reservation only when the direct SDK request identifies a specific unserved call. It recognizes an [OpenRouter](https://openrouter.ai/pricing/) 429 with a single unselected endpoint and an explicit shared capacity refusal or a [Claude](https://platform.claude.com/docs/en/api/errors) 529 overload with matching request IDs. A generic rate limit, a custom endpoint or a request that can incur separate charges keeps its reservation. A streaming error after HTTP 200 also keeps it. See [Claude billing for incomplete calls](https://support.claude.com/en/articles/8977456-how-do-i-pay-for-my-claude-api-usage).

The ledger retains the original reservation in `reserved_nusd`. A verified refusal has `accounted_nusd` equal to zero, no response and `settled` equal to zero. The `capacity_refusals` table records the call number, HTTP status and a digest of the request ID. Each ID qualifies once. A retry still has to fit the plan and observe the provider delay and retry limit. Earlier ledgers keep their original amounts.

Workers can make concurrent requests while the plan can cover each full generation. If pending charges are the only obstacle, a worker waits for active requests on that plan to finish and checks the ledger again. It pauses before dispatch if the balance still cannot cover the call. This leaves the output allowance unchanged. Keep the plan, ledger and `.inflight` lock file together. Changing the plan in place stops future dispatches.

Use separate plans for different budget pools. This local estimate depends on the supplied bounds. Use provider-side controls too, particularly for changing prices, SDK-internal retries on other models and separately billed services such as hosted tools.

## Explicit OpenAI configuration

Existing OpenAI users can retain their provider and its GPT-5.2/GPT-5-mini role defaults by selecting it explicitly.

```bash
export ASO_LLM_PROVIDER=openai
export OPENAI_API_KEY="your-api-key"
```

An existing `ASO_LLM_PROVIDER` or model override remains effective. To return to the built-in Flash configuration, clear those overrides before starting a new process. API-key presence alone never changes the selected provider.
