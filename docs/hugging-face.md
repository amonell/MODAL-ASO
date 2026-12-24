# Run a private MODAL-ASO Space

A lab member opens a private browser page, enters a design request, answers any
follow-up questions and downloads a Markdown report. The pilot handles one request
at a time. It uses the normal MODAL-ASO command line on a Linux machine with human
references and SpliceTransformer. The Space hosts the page and relays messages.
The Linux worker contacts the Space over HTTPS, so the lab does not need to expose
a port or upload reference data.

Use this setup with **trusted collaborators and public research data only**.
Requests, attachments and answers pass through Hugging Face and can reach OpenRouter and the
model provider. Keep patient data, confidential sequences and credentials out of
the form. Review the results before using them. This pilot has no file
browser, local artifact downloads, mouse models or GPU services. Use the
[local interface](installation.md#optional-browser-interface) for full run folders.

## Submit a design request

Enter the target and intended RNA outcome in **Design request** (up to 4,000
characters). Each example copies its exact text into the editable field and
keeps your attachment. Use **Undo** to restore your draft. Only **Submit
request** starts a run.

Optionally choose **Attach file** or drop one SnapGene `.dna` file of up to
**5 MiB** into the field. Use **Remove** or **Replace file** before submitting.
The existing reader needs DNA, file metadata and at least one feature whose
name starts with `Exon`. If validation fails, correct the file and resubmit
the same draft. You can also remove it and submit text alone.

The upload endpoint checks the file extension, size, SnapGene header, sequence
and annotation packets. Its JSON body allows the base64 representation of
5 MiB plus the usual 120,000 bytes for request fields. Other browser requests
keep their original 120,000-byte limit. Only the authenticated worker can
claim the bytes. The Space drops them on claim, cancellation or expiry. The
worker checks them again, creates a randomly named file inside the isolated
job folder and passes it to normal file intake. The file is removed with the
folder on success, cancellation, timeout or failure. The demo checks the file
format but does not analyze the attachment.

## Review the plan and choose candidates

**Review before proceeding** is on by default for each browser request.
Clear it before submitting for automatic mode. Either mode pauses for
missing information. The terminal-only command keeps its original workflow.

1. **Review the design plan.** The worker reads the request, resolves the
   reference and asks any necessary questions first. This can use credits.
   Check the target, RNA outcome, transcript accessions, approach and constraints
   shown for this run. Choose **Approve plan** to start preparing the candidate
   list. A changed plan or another design in the same request can require
   another approval.
2. **Choose candidates to evaluate.** All candidates start selected. The map
   uses the displayed reference and one-based positions, including both ends.
   Blue blocks mark annotated exons when available. Hover over a row or focus
   its checkbox to highlight its interval. Dark bars are selected and gray bars
   are excluded. The map shows proposed positions before screening. Supplied
   sequences without mapped sites appear as a list until mapping runs.
3. Search by name or sequence, enter an overlapping position range, or use
   GC percentages when shown. Filters change the view. **Keep only matches**
   selects all matches across pages and clears every other selection in the
   current set. The header checkbox toggles the current page. **Clear filters**
   preserves the selection. **Select all** restores the whole set.
4. Check the count on **Evaluate** before confirming. Selecting fewer rows
   can save time but can also leave too few candidates for the requested
   panel. Later checks can exclude additional rows. The report records how
   many candidates you approved for screening.

At either pause, **Request changes** lets you describe a different approach.
The worker starts a fresh plan with the original request, attachment, earlier
answers and your changes. You review it again. Replanning can spend credits.
**Decline** and then **Decline and stop** ends the request. A reason is
optional and is discarded when the request ends. It is never sent to the model.

The worker presents separate sets for different jobs, references or chemistry
groups. Large sets are split into batches of at most 10,000 rows to fit the
message size limit. Each batch shows how many you retained earlier. A set
needs at least one selected candidate across its batches. Selection applies
only to that set. To change an earlier batch, request a new plan. A previously
approved set may already have been screened.

For gapmers the worker applies region constraints before review and defers
folding, isoform hit counts and later scoring until you approve. For genomic
steric designs it runs the native enumeration step, then sends only approved
records to mapping and folding. Mature RNA designs use their own transcript
coordinates. Supplied ASOs are reviewed before mapping. These controls do
not change the downstream screening criteria.

## Follow a run

**Activity** shows the worker's public terminal messages in order. The dots
mean the worker is processing. They pause for a question, a review or a lost connection.
Scroll up to read older lines and choose **Jump to latest** to follow new ones.
An automatic retry can show an estimated wait if the model service is busy.
The worker keeps the original request. You do not need to submit it again.
You can collapse Activity or open it from the **Activity** button on a phone.
The Space keeps the latest 512 messages per job. Refreshing the same tab
restores that history, pending questions and the current review. Polling
preserves selections and notes. Refreshing resets any unsent edits, including
the selection for the pending batch. The browser keeps the recovery
key and, for local live sessions, the access token in session storage. It
does not save files, drafts, candidate lists, notes or answers there.

Each follow-up has a **Why we’re asking** explanation above the answer field.
Related questions share one introduction. Each field explains how its answer will be used.
Related definitions can go in a single answer. When reading a report, paste
the missing entries in the order requested and mark empty cells explicitly.
Use the marker from the report or write “missing” on its own line. The form
warns when an empty line at either end would be removed on submission.
The browser cannot open a file from a path you type. Check the wording of
each field before answering a later question. It may ask you to correct
just one part of an earlier reply.
A supported transcript suggestion identifies the record and its source.
If the lookup cannot justify a choice, describe the feature or reference
you meant in your own words. No answer is preselected. Polling preserves
typed answers, but refreshing discards unsent edits. Choose **Submit answers**
to continue. Activity remains available with the report until **New request**.

Reports open with headings, lists and tables. On a narrow screen, tables with
four or more columns show each value beside its label. You can scroll within
tables that still need extra space. **View original Markdown** shows exactly what
**Download report** saves. The preview never loads images or runs HTML from
the report. Save a copy before starting a new request.

## Preview without spending credits

Run these commands in a Git checkout. The export reads fourteen files from the current
commit. It excludes uncommitted edits, the worker, local settings, logs and data.

```bash
python3 deployment/prepare_space.py --output ../modal-space-preview
docker build -t modal-space-preview ../modal-space-preview
docker run --rm -p 127.0.0.1:7860:7860 modal-space-preview
```

Open <http://127.0.0.1:7860>. The page says **Worker offline** and disables
submission. Previewing the interface needs no API credentials.

## Prepare the worker

Use an unprivileged account on a dedicated Linux x86-64 host with Python 3.11,
[uv](https://docs.astral.sh/uv/), the [installation prerequisites](installation.md#prerequisites),
and Bubblewrap at `/usr/bin/bwrap`. The kernel must allow nested unprivileged
user namespaces. Keep the checkout, Python installation and environment free of
unrelated files and secrets. Run from the repository root.

```bash
umask 077
export PILOT="$HOME/modal-space-worker"
mkdir -p "$PILOT/state"
uv sync --frozen --extra splice
source .venv/bin/activate
MODAL_ASO_DATA_DIR="$PILOT/data" modal-aso setup --species human --features tools references splice
python deployment/worker/worker.py --data "$PILOT/data" --state "$PILOT/state"
```

The last command runs offline. It verifies the human assets, command-line tools,
model and isolation of a test program, then exits. Resolve any errors before
connecting. Keep all data links inside the data directory. The worker mounts
that directory read-only and creates a separate temporary folder for each run.
The controller has network access for external services. Generated Python runs
in a second namespace without network access, provider keys, reference mounts
or the spending record. These checks complement host resource limits and access
controls. Keep the pilot private.

## Run from a terminal

With the worker environment active, use this shortcut from the checkout.
The browser commands need the Space dependencies in the same environment.
The terminal demo can run without reference files or a key.

```bash
uv pip install -r deployment/space/requirements.txt
pilot() {
  python -B deployment/worker/pilot.py --data "$PILOT/data" --state "$PILOT/state" "$@"
}
pilot ask --demo
```

| Command | What happens |
| --- | --- |
| `pilot ask --demo` | Test one request, follow-up and scripted reply in the terminal. |
| `pilot demo` | Practice plan approval, filtering sample positions and answering a question. The demo repeats a fixed example when you request changes. |
| `pilot check` | Verify the worker offline and exit. |
| `pilot ask` | Enter one live request, answer questions and read the report in the terminal. |
| `pilot live` | Open the private link printed by the terminal for live browser requests on this machine. |
| `pilot serve` | Connect to an existing private Space with the four worker settings below. |
| `pilot logs` | Read the most recent session. |
| `pilot logs -f` | Follow events in a second terminal. Set the same `PILOT` directory and define the shortcut there first. |
| `pilot logs RUN_ID` | Replace `RUN_ID` with the 12-character request or session ID, including after a restart. |

Use **Ctrl+C** to stop. Add `--port 7861` to either browser command if port
7860 is busy. A browser session binds to `127.0.0.1`. Keep its private link
to yourself. A restart creates a new link. Local launches need no Hugging Face
account. Live modes use the same spending plan and isolated worker as the hosted
Space. Set up the dedicated key below before using either live mode. If
`MODAL_PROJECT_OPENROUTER_KEY` is unset, paste the pilot key at the hidden prompt
and press Enter. The terminal shows no characters during entry. An empty entry
cancels before contacting OpenRouter. The pilot leaves the regular
`OPENROUTER_API_KEY` and the CLI credentials file alone. The $50 is a total
spending ceiling. The key check sends no model request.
Leave API keys out of command arguments and request text. Avoid recording the
terminal screen or piping its output to a file. The terminal displays private
links, follow-ups and reports.

### Use your own key locally

Use `pilot live --no-budget` for the local browser or `pilot ask --no-budget`
for the terminal. These commands use `OPENROUTER_API_KEY` from the environment
or the literal assignment in `~/.config/modal-aso/llm-credentials.env` (mode
0600). The worker reads that one setting without running the file. If neither
source has a key, the terminal prompts for it privately.

In this mode the local worker skips the $50 plan and leaves its ledger
untouched. OpenRouter bills submitted requests to your usual account. This
option applies only to the local browser and terminal. The hosted worker
keeps its project spending limit.

### Find a problem after the session ends

Keep the run ID shown in the browser or terminal. For a startup error use
the session ID. Each launch writes a private file under `$PILOT/state/logs/`.
Match the last step before a stop to the next error, interruption or timeout.
An interrupted model step can end before dispatch. A provider event marked
`started` records the start of an attempt, without confirming receipt or a
charge. For billing use the project ledger and provider account.

The timeline includes UTC timestamps, elapsed times, checks, known tool names,
provider retry codes, reported token counts and costs when available, and
delivery status. A failed workflow can also record its attempt, exit code and
a recognized cause such as a missing executable. Delivery confirms receipt of
the final status, including failures. Only a completed run returns a report.
The log omits prompts, answers, upload names and contents, report contents, credentials, raw
error messages and HTTP bodies. Logs persist until the owner removes them.
Browser actions and HTTP failures are recorded by the local browser server.
For the hosted Space the worker sees jobs only after it claims them. A browser
failure before the request reaches the server can leave no log. In that case,
record the approximate time, the button you clicked and the visible error.
Keep logs private. They stay outside the Space export.

## Set the project limit once

Create a dedicated inference key in [OpenRouter](https://openrouter.ai/settings/keys).
Set a **$50 total limit** and **no reset**. Use only this key for the pilot and
only the pilot for this key. Leave automatic credit purchases off. Never reuse
a personal, benchmark or management key. Avoid other routing rules and external
provider keys on this project.

The worker checks [the key limit and balance](https://openrouter.ai/docs/api/reference/limits)
and the published model prices before each job. It uses DeepSeek V4.1 Flash
through Pearl Research at the revision and rates in
[the spending plan](../deployment/worker/budget.py). It reserves about $0.336
before **each model call** and charges the larger of the reported cost and a
conservative token estimate. A single request can include many calls. An
unconfirmed charge keeps its reservation. New calls stop when a full reservation
would exceed the remaining budget. This can leave some credits unused.

Preserve the entire `$PILOT/state/budget` directory across upgrades and restarts.
Back it up when the worker is idle. Changing the plan, replacing the key or
clearing the ledger can invalidate the accounting. No scheduled top-up or
budget reset is included. The $50 covers OpenRouter calls only. Hugging Face
membership, hosting and lab hardware are separate.

## Connect a private Docker Space

1. Create a new **private Docker Space** using the blank template. Check
   [the current plan requirements](https://huggingface.co/docs/hub/spaces-overview)
   before creating it. A protected Space exposes its running app to visitors.
   Use a single replica and one server worker on port 7860.
2. Generate a random token with `openssl rand -hex 32` in a private terminal.
   Save it in your secret manager. Set it as the Space **secret**
   `MODAL_WORKER_TOKEN`. This is the only secret the Space needs.
3. In a separate publishing shell, set `HF_TOKEN` from a fine-grained token with
   write access to this Space. Review the preview, then publish the committed
   files. The command refuses public Spaces, the wrong SDK and unrelated files.
   It checks the remote commit before writing and never deletes files.

   ```bash
   uv run --no-project --with huggingface_hub==1.33.0 python deployment/prepare_space.py --publish OWNER/NAME
   unset HF_TOKEN
   ```

4. Wait for the build to finish. In a clean worker shell, set the following
   variables through a secret manager or a mode-0600 file outside the checkout.
   Keep the worker credentials off Hugging Face.

   | Worker variable | Value |
   | --- | --- |
   | `MODAL_SPACE_ID` | The exact `OWNER/NAME` of the private Space |
   | `MODAL_SPACE_HF_TOKEN` | A separate fine-grained token with read access to this Space |
   | `MODAL_WORKER_TOKEN` | The random token shared with the Space |
   | `MODAL_PROJECT_OPENROUTER_KEY` | The dedicated non-renewing $50 key |

5. Use the same Python environment, data and state directories as in the offline
   check. Upgrade the worker and Space together. Start the worker and confirm that the page shows **Available**.

   ```bash
   python deployment/worker/worker.py --data "$PILOT/data" --state "$PILOT/state" --serve
   ```

Only submission starts a paid analysis. Try a public example first. Keep the
tab open for questions. A refresh in the same tab can recover the active request.
Cancellation stops the job at the next worker exchange. Calls already sent may
still be billed. A request can run for up to one hour, including user input.

Download the report before closing the tab. The Space keeps up to 24 jobs in
memory. Reports become unavailable after an hour, on eviction or on restart.
The worker removes the job folder when it exits normally. After a host crash,
check for abandoned temporary folders before restarting. Preserve the budget.

## Update or recover

Wait for an idle worker before an update. Update the worker and Space together
so both support attachments, activity and question context. A GitHub merge leaves this deployment
unchanged. To change the browser app, rerun the publish command from the
reviewed commit. Hugging Face [rebuilds and restarts](https://huggingface.co/docs/hub/spaces-overview)
the Space on each new commit. To change the harness, stop the worker, update the
checkout and environment, repeat the offline checks and restart with the same
state. For a rollback, repeat these steps from the last working revision.

**Worker offline** means the Space has no recent worker connection. Check the
worker process, private Space visibility, token permissions and network.
**Requests paused** means the worker cannot take a new job. Check the dedicated
key, project balance, price and local reservations. If a request disconnects,
verify the prior charges before resubmitting. The pilot never replays an
interrupted job automatically.

## Test the interface with Codex

The [browser testing guide](browser-testing.md) covers the live Chrome workflow,
interactive decisions and the Codex review queue. Submitting a test request
uses the installed pilot’s real OpenRouter account. Use `--offline` for
scripted checks. The browser environment and evidence stay on the local machine.
