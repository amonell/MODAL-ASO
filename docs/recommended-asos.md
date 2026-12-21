# Recommended ASOs

Design reports include an evidence-reviewed recommendation panel and retain the
full scored candidate library. Each recommendation explains why the ASO was
chosen, its main tradeoff, and what it adds to the panel. Expand a recommendation
to inspect the saved evidence behind those statements.
Adding the recommended panel keeps its order in the basket and downloads. PMO
recommendations retain their physical chemistry even without supplier notation.

### Reading the recorded checks

Each reviewed recommendation can also show checks taken directly from the
selected assessment row. These details appear in the shortlist and the browser
even if the model did not mention them in its explanation.

- A complete, single-reference genomic search shows the count in each measured
  mismatch bin, the assembly, the excluded placement and whether the search
  covered exon junctions. A zero describes only that search. Gene annotations
  describe the exact matches. One locus can overlap several genes.
- A paired exon score describes the two boundaries of one exon. Compare scores
  for the same transcript, objective, method and window. The report gives the
  two simulated changes in the inclusion proxy. It averages them for inclusion
  and reverses the sign for skipping. A positive score favors the request.
  Opposing signs remain visible. These predictions do not establish activity
  in cells. A change at one splice site cannot replace a missing paired score.

The original model review stays in `recommendation_review.json`. For each
entry in `recommended_shortlist.json`, `recommendation_review.report_checks`
holds the added text and `report_evidence_paths` lists its supporting fields.
The corresponding evidence records identify the source rows in
`candidate_assessments.json`. Ambiguous placements and incomplete measurements
cannot supply a verified paired score. Rebuilding a report makes no new
predictions and leaves the original order intact.

For a panel with the same verified objective, window, prediction method and
genome search, each entry shows its paired score alongside the panel range.
It also compares the number of other genomic loci at each mismatch count
where the entries differ. These are separate measures. A lower count in one
group does not establish selectivity or safety. The numbers come from each
entry's own cited records. The comparison is saved as `report_comparison`.
When the source explicitly says that the repeat inventory was unavailable,
the report cites that limitation separately from the genomic search.

### How much of the library was reviewed?

The eligible count includes every ASO the reviewer could search. The individual
comparison count includes each ASO once across all review steps. If the
reviewer checks alternatives to an initial proposal, some of those alternatives
may join the group considered for ranking. For example, a group of 20 and
a group of 8 with 3 ASOs in common account for 25 distinct ASOs.

The reviewer examines the full available record for a subset that includes
the selected ASOs. The record can still lack measurements. Check the shared
gaps and the evidence for each selection before interpreting its ranking.

### Checking a ranking

Open **Values behind the rankings** in the report or the shortlist. For each
numerical comparison the reviewer recorded against a source measurement, this
section shows the group, the values and the direction of the ranking. ASO
numbers identify members of the selected panel. Other row numbers refer to
the zero-based `rows` array in `candidate_assessments.json`. A subset of the
screen can appear in a comparison. A rank applies only to the entries named
there. The first ASO on the list can have a lower score on one measure.

The JSON shortlist retains each original value and its `source_pointer` in
`evidence` or `comparison_evidence`. Follow those pointers to check the
unrounded numbers. Tied values share a rank. Magnitude rankings use absolute
values and display the original signs. The software checks comparisons of
derived positions and panel order separately.

To run candidate generation, screening and reporting without the model-based
shortlist review, add `--skip-shortlist`:

```bash
modal-aso --skip-shortlist --output-dir /path/to/runs "your ASO design request"
```

This skips shortlist evidence paging, model ranking, recommendation writing and
recommendation audits. Other pipeline model calls and scientific screening still
run. The full assessed candidate pool remains available; the native selector
retains an **unreviewed provisional panel**, honoring explicit counts, required
regions and spacing. With no requested count it uses the existing fallback size
of four, adjusted for required minima and available candidates.

The option is saved in run state, inherited by child design tasks and retained
when resuming without repeating the flag. It can also be supplied when resuming
before report generation. It does not automatically rebuild already completed
reports. Exported review status is `skipped`, with a receipt in
`artifacts/candidates/recommendation_review_skipped.json`; any earlier review
receipts remain intact. Normal runs without the flag keep the existing review.

The report stage uses the configured language model, including `OPENROUTER_MODEL`.
The reviewer reads the saved request alongside the structured design objective.
Child runs use their own task wording. When a preference would change the panel,
the reviewer checks the user's stated objective and any named preservation targets.
Large libraries begin with a survey of saved attributes and prediction conditions.
The model can query distributions, apply reversible filters, sort candidates,
compare individual ASOs and inspect original evidence pages. Numeric thresholds,
missing-value handling and aggregation across contexts are explicit. The queries
preserve units, dose, delivery, transcript, species and search scope. Every operation
uses validated structured arguments and exact saved values.

An independent reviewer examines alternatives outside the proposed filters,
including criterion leaders, threshold neighbors, distinct groups and candidates
with missing measurements. Detailed review then reads complete evidence for the
leading candidates and native constraint reserves. Additional candidates required
by the panel contract receive full review before publication. Material contrary
evidence can reopen selection. If the model cannot settle on a list, the
software checks for a reference conflict before expanding to full-library
review. It does this even after the initial screen found promising entries.
The receipt separates the number compared from the number examined in detail.

If reviewers agree that a problem is limited to wording or citations and
the checks support the biological interpretation and tradeoffs, the writer
can repair the explanation directly. A finding that disputes the choice
or leaves it uncertain still goes back for selection review. The revised
explanation must pass the full audit, including the original source pages.

If the first draft cites a measurement that is missing for one candidate,
the writer sees the full panel but revises only entries that relied on the
missing value. Selection, order, panel text and the other entries stay
fixed. The software checks the merged draft against the original evidence
before sending it for independent review. Other errors, including an
unknown source or a discrepancy in panel membership, require a fresh draft.

## When automatic review pauses

By default each automatic shortlist review can start up to 64 model requests
in 20 minutes, measured from the first request. Before a batch or source
audit, the controller checks the minimum number of calls, allowing for
possible reuse of saved replies. Before opening a detailed source review,
it also counts pages across the complete set of candidates in that review.
When the count would exceed the remaining allowance, only matching replies
that pass the current integrity, format and evidence checks reduce the count.
The review pauses before it sends a page if even this minimum cannot fit.
Subsequent reductions, repairs and audits depend on the answers. They can
still cause a pause. The program checks each new request at dispatch.
Calls already in progress may finish and save their work.
The pause leaves the review pending. It never turns the draft into a recommendation.
Inspect the size of the search, the latest saved step and the reason for the
pause before resuming. A resume starts a new allowance and reuses matching
saved replies. To skip the remaining review and retain a provisional panel,
use `--skip-shortlist` when resuming before report generation.

The [review and pipeline settings](llm-providers.md#common-settings) control these limits.
The CLI and GUI also stop starting model requests after 160 calls or 45
active minutes across the full pipeline, including automatic reviews.
An explicit request for all eligible entries or a call to
`recommend_panel(..., review_strategy="exhaustive")` opts out of this automatic
shortlist guard. The pipeline limits still apply inside a pipeline run.
Such reviews can be expensive.

If the model proposes no candidates, first check the review status. A
`reference_conflict` means the RNA to reduce and one to preserve have the
same transcript and exon boundaries in the supplied records. Every proposed
change concerns a shared site. The software checks the current references,
the requested programs and every eligible record before stopping automatic
review for this reason. Inspect the assignments and the feature that separates
the two products. Repeating the review with identical references cannot supply
the missing distinction.

In this case, the report gives the number compared and the number eligible.
The full assessment remains available. No list is ranked and the requested
minimum remains unmet. This outcome says nothing about whether an individual
ASO would work. A request to review all eligible candidates still receives
the full review.

Query exploration applies above 128 eligible molecules or the normal comparison
packet limit. Small libraries and all-eligible panel requests retain direct review.
The full assessed library remains available throughout. Two fresh reviews can
choose different, similarly supported alternatives.

The model supplies the candidate preference order. Existing selectors apply requested
counts, program limits, physical spacing, region coverage, ordered roles and explicit
optimization priorities. Counts use distinct sequence-and-chemistry combinations.
An unspecified count receives a compact panel with a written explanation of its size.
Explicit counts and all-eligible requests retain their original meaning.
The canonical reference identifies the design target. A preference for sparing
other isoforms requires recorded preservation targets. Ranking responses that
introduce that preference receive a correction before panel selection.

When a large library needs several rounds of review, the program measures
the table as the model will receive it before splitting a batch. For example,
several records can share a set of column names. The saved review keeps the
original field names and source paths for every record.

The same off-target names or IDs can appear as a list for one mismatch
count, a text copy of that list, and part of a combined list. When all
three agree, a review page can show those entries once. It records the
positions of entries that occurred earlier in the combined list. The
program verifies the resulting text against each original field. It keeps
different or ambiguous values separate. A partial list cannot establish
that a name or ID is absent.

A separate model pass checks each explanation against the evidence, including
comparisons, biological interpretation, uncertainty and clarity. Candidate identity,
review coverage, structured responses and cited source paths are checked in code.
Numerical ranking claims receive an additional arithmetic check. Repairs preserve
the fields already approved by the reviewer and focus on the cited facts; subsequent
audits retain the full evidence. Panel numbering, signed changes, change magnitudes
and strand-aware binding positions have separate arithmetic checks. Visible internal
site notation and unsupported claims receive focused corrections. The
reviewer has a limited number of attempts to repair invalid responses. Repeatedly
incomplete rankings can be retried in smaller batches.
Provider outages keep their bounded retry limit. The saved scientific scores,
sequences and chemistries remain unchanged.

If the review cannot finish, the report identifies a provisional panel from the
saved analysis and keeps the complete library accessible. If the review finds no
defensible recommendation, it explains the empty panel. Missing measurements stay
visible in the supporting evidence.

When the model drafted a list before its explanation failed review, the report
states whether its first choice matched the provisional first choice and how
the lists overlap. The draft remains unapproved. Only a completed review can
supply a recommendation order or explanation. Reopening a report checks the
saved selection against the current constraints. If those checks fail, the
provisional order is independent of the rejected ranking.

**When a ranking explanation runs long.** A summary can contain up to 900
characters. Before shortening it, the program checks the original ranking or
nomination, including the membership, counts and applicable selection criteria.
If only the length is wrong, the next call receives the original summary and
returns one replacement text field. It cannot change the selected IDs, their
order or the panel size. A rejected rewrite uses another attempt within the same
budget. The next call receives feedback about the problem, including the length
of an overlong rewrite. The program checks the merged decision again. If a
selection criterion fails, the reviewer must revisit the decision itself.
The component receipt identifies each wording attempt with `revision: summary`.

The run retains `recommendation_review.json`, component receipts, and the explained
`recommended_shortlist.json`, `.csv` and `.md`. Accepted components can resume after
an interruption. Changes to input evidence or the configured reviewer trigger a new
review. Reopening the HTML is offline and uses the saved recommendations.
An explicit retry resumes the last audited draft with another bounded correction
pass. Each resumed draft is checked against the complete evidence again. A repair
must change the flagged text or its supporting citations before it can advance.

For a failed component attempt, check `model_metadata` in its receipt under
`recommendation_review/components/`. When a provider returned an ID, you can
match it to the call trace even if the reply was unreadable or incomplete.
The receipt keeps the error type and returned IDs without storing the rejected
raw reply or provider error message. A missing ID leaves the charge unknown.
An ID alone cannot establish that an answer passed review.

Batch requests respect the provider's existing admission limits. With transport
retries enabled, the default OpenRouter admission resource has one slot. Operators
can set `ASO_RESOURCE_LIMIT_LLM_TRANSPORT_OPENROUTER` to a bounded concurrency suited
to their provider quota, or configure `ASO_LLM_CALL_RESOURCE` and its corresponding
`ASO_RESOURCE_LIMIT_<RESOURCE>` setting. All receipts stay inside the run.
Large evidence packets share field paths and repeated values while retaining the
original measurements. Generation that reaches its token allowance receives a
bounded retry with a larger allowance.
Large nomination batches can split when a generation exhausts its allowance.
For the smallest batches, the reviewer increases the allowance within the same
generation cap. Resuming a saved, exhausted small batch uses the next allowance.

Individual molecule records that exceed the comparison capacity are reviewed in
bounded source pages. Query-driven review loads these pages for finalists and
constraint reserves; smaller records reach detailed comparison with all their
original facts. The comparison includes the recorded changes and limits
for selected and monitored sites when the full group fits. This keeps the
direction of each prediction visible even when a check passed. When the
group is too large, the receipt points to the source pages. A passing
check alone cannot show that a transcript was preserved.

The paging format preserves exact values, source paths,
array order and missing values; partial strings and arrays carry explicit ranges.
Related small facts share their source prefixes. The reviewer selects source
records for comparison without generating replacement measurements or prose
summaries. Further reduction is bounded and must make progress. Ordinary-sized
records keep the existing review path.

The final page may contain only a few records. MODAL-ASO can
send it with the preceding page when the two lists together fit within
180,000 characters before sharing and 120,000 characters after sharing.
It measures the records separately from the question and draft. Both pages
keep their original records, identifiers and excerpt boundaries. The reviewer
can select as many records as the two pages previously allowed together.
If that would exceed the limit for one request, the pages stay separate.
When two pages share a request, `source_pages_before_join` gives the original
page count and `source_pages_reviewed` gives the number actually sent.
The final evidence check uses the same groups, including for custom page sizes.

Every original page of each selected large molecule is checked again against its
draft recommendation, including facts omitted from the comparison. Concrete
counterevidence is supplied to the existing explanation-repair loop with its exact
source records. An incomplete page review cannot approve a panel. The
`source_evidence_reviews` section of the review receipt records source hashes,
coverage, nominations and final source-page audits; component receipts retain the
inputs and responses. The original assessment pool remains unchanged, and final
citations resolve to its original values. Paging changes review preparation only;
native generation, scoring, hard filters and panel constraints are unchanged.

Query-driven receipts use version `evidence-reviewed-shortlist/3` and add
`review_coverage`, `selection_process`, `compared_ids`, `fully_reviewed_ids` and
`review_strategy`. Coverage distinguishes the local library index, query matches,
individual comparisons and complete evidence reviews. `ranked_ids` remains a
complete permutation for native selection; its `ordering_scope` describes the
reviewed preference order and the remaining library. Reports explain the actual
criteria under **How these ASOs were chosen** and read legacy receipts as before.
Exploration receipts live under `recommendation_review/exploration/`; they retain
validated queries, rejected query diagnostics, exact result hashes and model usage.
The proposed comparison IDs are separate from query-set provenance, so a broad
filter can supply a compact, explicitly chosen comparison. Ordinary measurement
gaps and objections to the filtering strategy have separate review fields.
The model can select exact slices of a stored, sorted query result by offset and
count. This preserves its chosen ordering and avoids copying long candidate-ID
lists. Final explanation audits use small concurrent batches with the full panel
as comparison context. Selected source-page audits also run concurrently; every
original page still receives its assigned check. The independent reviewer can withdraw
an unsupported filter and replace the comparison from valid queries. The reviewer can request additional evidence and reuses existing query results
when correcting only membership. A replacement can use the combined capacity of
the original comparison and its additional alternatives.

When two queries overlap, the reviewer can specify a cumulative number of
distinct entries with `fill_to_distinct`. For example, requesting totals of
10 and then 15 asks the second query to contribute five new entries. The count
includes any individual picks and fixed-size slices supplied first. Each query
must reach its own total in the saved order. If it falls short, the program
asks for a correction. It never picks substitutes from another query. The
reviewer sees the exact list before approval. A replacement still requires
independent sources and evidence for each individual pick.

If a replacement first falls short on its final slice during correction,
MODAL-ASO checks the complete list of distinct results from the chosen offsets.
The reviewer can approve a smaller comparison only when the same queries, picks
and order still meet every requirement. The reviewer sees the original target,
the number of repeats, the exact list and each entry's source. Approval requires
the precise revised count and a new summary. If the reviewer declines, the
regular correction remains available. The original proposal and count decision
are saved together. This affects the number examined during review. It does
not change the number requested in the final report.

If an interrupted response uses the initial attempt, the first complete decision
can still correct a validation error once using the evidence already available.
When OpenRouter returns a temporary server error during exploration, the reviewer
retries the failed generation once with the same query history. Explicit transport
retry settings govern recovery when configured. The report
lists the filters that supplied the accepted comparison. When the complete
comparison fits in one ordinary evidence packet, one full review establishes
the order. Evidence repairs can cite newly identified facts from the original
packet. Mismatch arrays supply a separate
arithmetic table for each bin, with missing values retained.
Reopening the report stays
offline. New installations generate their own index from their run's evidence.

### How does wording affect the review?

A connector can carry an important qualification. Rephrasing a sentence
can change what the author meant even if the numbers stay the same.
The evidence reviewer receives the exact wording of these sentences.
After the full review passes, optional `style_notes` in the review receipt
identify the affected fields. These notes never trigger a model call,
change a rank or withhold a recommendation.

An unsupported statement, missing citation, internal label, overclaim or
overlong summary still needs a correction. The software limits each repair
to the relevant fields and checks the revised draft against the evidence.
If a provider interrupts the audit, the review stays pending and can resume
from the saved draft.

### How can an editor keep a qualification in a short field?

If a suggested correction is too long, the editor can revise the opening
and keep the closing sentences. This option appears only when the draft
and every suggested text correction for that entry and field end with
exactly the same sentences. The editor sees the remaining character count
and must explicitly choose the ending. It can supply a complete replacement
instead if the evidence calls for one.

The software joins the two parts before checking the full text, citations
and character limit. A shared sentence receives no automatic approval.
When an ending is reused, the component receipt retains the editor's
original submission under `editor_submission` as well as the assembled text.

### Measure review time

Each review invocation that starts work writes a timing receipt under
`recommendation_review/timings/`. From a source checkout, summarize saved runs with
`python scripts/summarize_shortlist_timings.py RUN_DIRECTORY [RUN_DIRECTORY ...]`.
The summary gives completion counts, median end-to-end time for completed reviews,
the slowest completed review and the number completed in under five minutes.

Use `by_input_and_reviewer` to compare repeats of one library with the same
model and settings. The input identifier includes the review implementation,
goal and library. Changing any of these or a reviewer setting starts a new
group. The top-level `groups` combines all supplied directories by attempt
type. A combined median can hide a slower library.

Check `completed` against `attempts` before quoting a median. For instance,
if two of three reviews finished, the median describes those two reviews.
The status counts and the individual receipts retain the third attempt.
The five-minute count includes completed reviews taking less than 300 seconds.
For each stage, `completed_using_stage` gives the number of completed reviews
that contributed to its median. A stage that was never used has no median.

Filtering, independent challenge, ranking, explanation and evidence audits each have
a wall time when used. Overlapping components within a stage count once. Other wall
time includes local preparation and selection outside the measured components.
First attempts, subsequent attempts for the same input and reviewer, and runs with
pre-existing receipts of unknown timing history have separate summaries.
An unfinished receipt retains its starting status. Reading a cached panel creates
no timing attempt.
