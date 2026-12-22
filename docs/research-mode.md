# Research mode

Use `modal-aso research` when you have a single annotated gene, a specific
research question and a fixed panel size, length and chemistry. The model
chooses what to inspect and proposes a ranked list. The controller checks the
submitted sequences against the supplied reference before writing the table.
The default `modal-aso run` workflow still performs the broader screens and
independent reviews. Choose it when those checks are required.

## Prepare the inputs

Use a checkout that includes the research command. For a fresh installation
from the development branch, use the [setup instructions](../README.md#quick-start)
with the following clone command in place of the tagged release.

```bash
git clone --branch main https://github.com/amonell/MODAL-ASO.git
```

Run `modal-aso research --help` to check that the command is installed.
This command is optional. Existing `modal-aso run` requests still use the
full pipeline.

If you already installed human or mouse references with `modal-aso setup`,
use the local gene symbol. No JSON file is needed. The first lookup reads
the local annotation and can take a few seconds. Each run saves the exact
transcript catalog as `transcripts.json` in the new run directory.

```bash
modal-aso research --gene "$GENE_SYMBOL" --species human \
  --output-dir /path/to/new-run "$REQUEST"
```

The lookup requires one unambiguous local gene record and versioned
transcripts. It never substitutes a different release from a remote service.
The request must still state the intended change, constraints, number of
entries, length and chemistry. Use the optional `--vcf` argument for a
supplied substitution.

### Supply your own references

Use a local, indexed genomic FASTA and a JSON object keyed by transcript
accession. Each transcript record must include `gene`, `chrom`, `strand` and
`exons`. The following example uses an artificial chromosome.

```json
{
  "EXAMPLE.2": {
    "gene": "EXAMPLE",
    "chrom": "chrZ",
    "strand": "+",
    "exons": [[1, 40], [101, 180]]
  }
}
```

Use one-based inclusive genomic coordinates for each exon and the chromosome
labels in the FASTA. All records must refer to the same gene, chromosome and
strand. The operator supplies the assembly and annotation labels and is
responsible for using matching files. Include the exact transcript version
for each annotation. An optional `--vcf` file can describe one single-base
substitution. Include the assembly in the `##reference=` header and use the
genomic reference strand. The reader checks the reference base. It makes no
inference about genotype or phase.

## Run a request

Set up [provider credentials](llm-providers.md) first. Include a single
requested count, length and chemistry in the text. Describe the desired
change, what should be preserved and any restrictions on site choice.

```bash
modal-aso research --transcripts /path/to/transcripts.json \
  --assembly "$ASSEMBLY" --annotation "$ANNOTATION" \
  --fasta /path/to/genome.fa --output-dir /path/to/new-run \
  "$REQUEST"
```

The CLI gives the model two read-only tools. One reads the supplied
annotations. The other reads local genomic intervals. It cannot run arbitrary
Python, consult external papers or access the full pipeline's prediction
engines. The request, reference context and tool observations are sent to
the selected model provider. Use only authorized data. Each run needs a new
directory. The original request and saved proposals may contain sensitive data.

## Read the output

* `request.json` records the supplied request, model role, files and reference scope.
* Each `proposal-*.json` preserves one submitted draft and the results of the checks.
* `result.json` distinguishes completion, an unresolved answer and an interruption.
  A provider interruption or local allowance stop leaves the answer pending.
* On completion, open `delivery/report.md` and
  `delivery/candidates/recommended_shortlist.csv`. The report identifies
  the model's reasoning and limitations. The table lists each interval,
  transcript, strand and sequence allele. A split site has separate blocks
  and no single start and end. Blocks are in ascending genomic order on both
  strands. If the whole site lies inside one intron, the controller also
  records the preceding exon and first and last intron positions. Count
  from 1 immediately after the last exonic base in transcript order. On
  the minus strand, that count increases as genomic coordinates decrease.
  `delivery/delivery.json` contains file hashes and paths
  relative to the delivery folder so the files can move together.
* Open `delivery/splice_measurements.csv` to compare the evidence for each
  rank. Filter by rank, then compare the prediction transcript, reference,
  strand, span, window centers, radii and method before comparing values.
  Each site has one row per call and input row. A missing site or unmatched
  footprint has an explanatory row with blank values. Blank means unmeasured.
  Repeated observations stay separate. The shortlist counts scored and
  unscored site records, including repeats. An explanatory row without a
  site contributes to neither count.
* Each `delta_*_deletion` column gives the first simulation, which may be
  an N mask. The `delta_*_replacement` columns give the second simulation.
  The table names the simulations for each call. Use `pair_scope` to check
  whether the two windows refer to one exon, different exons, a shared
  center or a transcript end. A combined score that uses a transcript end cannot establish what
  happens at two splice junctions. Check each internal boundary separately.
  An unresolved annotation leaves the scope uncertain. The original numbers
  remain available at full precision in the table and the evidence file.
* A single prediction linked to a ranked interval counts toward interval coverage.
  The opening paragraph also tells you which nearby splice boundaries have
  site-specific predictions for the first choice. It counts both ends of
  an intron for an intronic site. Elsewhere it counts the nearest internal
  donor and acceptor, including ties. The same position on two transcripts
  counts separately for each transcript. A window can be centered at the
  edge or one base into the intron. A paired score alone cannot fill a gap.
  The text flags values from only one simulation or from separate records.
  The list below the measurement table gives the individual records.
* The `prediction_coverage` column puts the available and missing values
  together. The report repeats this summary for the first choice. It gives
  a paired change only for two distinct centers at the internal edges of
  the same annotated exon or one base into their respective introns.
  The summary identifies nearby intronic centers. For more than six site
  records or more than four matching input rows, it gives counts and points
  to the complete table. It never chooses a subset by score.
* `delivery/evidence.json` records the catalog comparison, the accessions
  containing each exact set of binding blocks as a continuous segment of
  mature RNA, and any predictions captured in the current process. Zero
  mature matches can be expected for an intronic site. These counts do not
  describe precursor RNA exposure, expression or other binding locations.

When the request names two to eight transcripts in the catalog, the
controller compares exon boundaries in RNA order. The comparison includes
terminal exons. An unversioned accession must match just one version in the
catalog. The compact comparison is omitted if any product has more than
24 differing intervals. The model can still inspect the supplied annotation.

The checks cover rank order, distinct sequences, length, a literal chemistry
quote and exact complementarity to the declared binding blocks. For a
multi-part chemistry, keep the whole specification together, for example
as a single clause after `chemistry:`. Split sites
must be contiguous on the named spliced transcript. For a continuous site,
the check uses genomic sequence within the transcript span and allows introns.
It does not establish that an unannotated RNA product exists. A match on the
alternate allele requires the submitted interval to contain the substitution.
The model must correct a discrepancy or leave the panel unresolved. Repeating
the same invalid draft or exhausting four submissions stops the review.
The submission must be a separate call after the model has inspected
the results. A submission sent alongside other tool calls is rejected
without writing a draft. The other tools can still return results.

If the same tool returns the same result three times in succession for
identical arguments, the controller pauses before the fourth identical call.
The result records `repeated_analysis` and the CLI exits with code 75.
Review the three calls and the inputs before starting another investigation.
The controller does not replace the result or retry the run automatically.

Check the extracted count, length and chemistry against the original request.
The quotes alone cannot establish that every requirement was interpreted
correctly. Verify the biological interpretation and any cited calculations.
A successful physical check cannot establish product preservation, selectivity,
activity or clinical suitability. This mode does not commission the default
workflow's independent shortlist review, chemistry audit or off-target screen.

## Register existing tools

A host application can supply its own functions registered with
`agents.function_tool`. Passing `tools` replaces the two CLI readers. The
host controls which files, references and capabilities are available. Keep
untrusted code in an isolated process with its own working directory. Do
not give it write access to the controller's directory, credential files
or reference assets. The library does not provide isolation for arbitrary
Python functions supplied by the host.

```python
from aso_agents.research_agent import run_research_panel

result = run_research_panel(
    request,
    transcripts=transcript_path,
    fasta=fasta_path,
    assembly=assembly,
    annotation=annotation,
    output_dir=fresh_directory,
    tools=registered_scientific_tools,
    tool_guide=description_of_available_files,
    clarification_tool=ask_user,
)
```

Omit `clarification_tool` when no user replies are available. A submission
requires at least one scientific tool to return a result. A clarification,
an empty response or a reported tool failure cannot satisfy that check.

Return a dictionary or JSON object with an explicit top-level `error`,
`ok: false`, `success: false`, failure `status`, nonzero `exit_code` or
`returncode` when the tool fails. A numeric HTTP `status` or `status_code`
must indicate success. For HTTP and process results, supply the response data,
a nonempty body, standard output or an explicit nonnegative integer count.
A pending job, HTTP 202 response, process ID or numeric byte length alone
cannot confirm that the data reached the agent. Use `bytes` for actual
content and `content_length` for its size. Return a pending status until
the tool has collected its result. A tool that takes code can report a
timeout through its top-level status. The same timeout recovery applies
as when it raises a process timeout.

Keep diagnostics in separate fields. The checker ignores `warning`,
`warnings`, `stderr`, `progress`, `elapsed` and `duration` when looking for
data. It also ignores elapsed times and durations with an `_ms` or
`_seconds` suffix. For example, `{"exit_code": 0, "warning": "no data"}`
leaves the request open. A completed search can return a count of zero
alongside a warning. Plain text is treated as output, so a tool should
report failures and warning-only replies using the structured fields.

When a process wrapper supplies `exit_code` or `returncode`, the checker also
reads a single JSON object printed to `stdout`. A process that exits normally
and prints only a failure or a pending status supplies no evidence. This
check stops at the printed object. It leaves individual observations,
including rows with a missing measurement, available for review.

For a command that prints a one-line JSON object or Python dictionary
before a text report, the checker reads the first record. For example,
a first line of \`{'count': 0}\` still records a result if the last line
of the report ends in braces. A first line reporting a failure still
blocks the check. For multiple records, return one object containing
a list of observations so that the process status is unambiguous.

A process wrapper can append a final line such as
`[exit 1]` after its diagnostic text. Research mode reads the last such
line only when it ends the response. Use a result like `{"count": 0}` for a
successful search with no matches. The tool log records `returned` and
digests of the arguments and results. Keep the original analysis files
for inspection. The controller cannot check the correctness of arbitrary
tool output or reliably recognize errors described only in prose.

Both the CLI and the library use the same [review limits](llm-providers.md#common-settings).

Research mode checks the `code` argument of registered Python tools for
literal recursive searches from the filesystem root. A rejected search
returns a request to use a narrower path. This catches common expensive
mistakes. Continue to isolate tools and enforce a time limit in the host.

If an analysis takes 30 seconds or longer and reads a FASTA sequentially
with Biopython, a later script that scans the same file can trigger
`repeated_file_scan`. The controller checks the submitted Python syntax
and the previous call's elapsed time. It never opens a path named by the
script. The warning asks the agent to use an index or combine related reads.
If a full pass is necessary, the agent can submit the same script once more.
Each registered tool keeps its own history. A timeout still blocks the
identical calculation. Dynamic paths and other file readers can escape
this check.

Starting a program that loads an index for every input can take much
longer than submitting the inputs together. Research mode looks for
common subprocess calls inside loops. It warns before the first attempt
when it recognizes an indexed command, including one at the start of a
literal shell command, or a literal loop of at least 32 items. It also
warns about sending variable input to a new process for each position in
a loop over the length of a collection. The check only reads Python syntax.
It cannot detect every expensive loop. Small explicit
loops of up to four items pass. If separate invocations are necessary,
the tool can accept the same bounded calculation on a second submission.

For a tool with a `code` argument, the host can report a local calculation
timeout with `{"error": "analysis_timeout"}`, a matching interruption, or
`subprocess.TimeoutExpired`. The host must terminate its child processes
and isolate incomplete files. The controller records the timeout, discards
the partial reply and refuses to send that exact code to that tool again.
The model can reduce the work or report the missing result. A second
calculation timeout across tools pauses the run with reason
`analysis_timeout`. Check `tool_calls` in `result.json` for each failed
attempt. The run and provider limits still apply throughout recovery.
An interrupted model call never counts as a local calculation timeout.

When an in-process splice prediction was attempted, the first valid
proposal receives one check of the evidence for its top entry, provided
another submission remains. The model sees which nearby boundaries have
recorded changes, the distance to each boundary, and up to two examples per
boundary for up to 16 boundaries. It can inspect the complete output,
perform a focused check or submit the same answer again. The check never
changes a rank or assigns a value to an unmeasured site. The proposal
file records the check. The final report retains all matching site data.

At the same step, the model compares its first choice with its strongest
alternative. It sees the coverage of every rank for panels of up to eight
entries. If these summaries exceed 3,600 characters or span more than
eight calls, it receives counts for every rank. For larger panels it is
directed to the original results. These prompts add no automatic predictor
or review calls. Coverage counts describe what was examined. When comparing
predictions, check the original genome, transcript, evaluation span, site
windows and simulation settings. The allele used to check a binding
sequence cannot verify which input genome another tool used.

The software checks each rank for a specific source of misleading claims.
A calculation can record an acceptor score at an annotated donor or a
donor score at an annotated acceptor. The report and the table's
`boundary_check` column flag such observations at the checked edges
and give up to four references to the original calls and rows. A shared
window center can be used to inspect one site. Only the score for the
annotated type counts at that site. The software never exchanges labels.

Before accepting a panel, the controller checks each preservation
explanation for decimal or scientific notation near splice-site language.
It requests a correction if a nonzero number matches the opposite score
at the printed precision and no correctly labeled change at a checked edge
could account for it. A number alone cannot identify its source. This check
can miss paraphrases, ambiguous numbers and predictions made outside the
registered tools. Read the original record before interpreting the claim.

## Read the exon counts

The report and the table's `exon_overlap` column divide the supplied
transcripts into four groups. The groups count transcripts.

* **Exact** means the submitted blocks form one continuous segment
  after splicing, with the same genomic endpoints and junctions.
* **Partial** means some of the submitted bases occur in exons.
* **Another arrangement** means all submitted bases occur in exons
  but the blocks do not form the same continuous segment.
* **No exon overlap** includes intronic sites as well as sites outside the
  transcript's span. The evidence file lists accessions outside the span
  separately as a subset. It also gives the number of overlapping bases
  for every partial match.

These are coordinate checks within the catalog. They say nothing about
RNA abundance, binding or whether the intervention spares other products.

## Check a splice prediction

When a registered tool calls `evaluate_splice_shifts_on_tiles` in the same
process and context, research mode records the returned site data before
the tool abbreviates its response. It never runs another prediction for
the report. The CLI readers alone do not run a predictor. Calculations
in separate processes or custom scripts require separate evidence.

Match the rank in the report to the table. The report lists all recorded
evaluations for the exact chromosome, interval and strand used by the
predictor. Use the target RNA strand for the input row. SpliceTransformer
computes changes on the transcript strand. Its raw output row also retains
the submitted strand, which can differ if the input describes the oligo.
OpenSpliceAI uses the submitted row strand to orient the input. The evidence
file retains both fields. The report gives the input row number within each
call. If the row and predictor use different strands, the report names both
and states which one matched the ranked target RNA. It excludes predictions
made on the strand opposite the ranked target RNA. Inconsistent site coordinates are
flagged and excluded from the displayed scores. A split site
cannot match a single genomic interval. Each call identifies its predictor,
transcript, reference scope and two simulations in order. A different
genome path is labeled unverified. A matching span alone cannot establish
that the prediction used the requested allele. Check the underlying input
files for variant-dependent claims.

### Check the sequence field separately from the location

Two input rows can refer to the same position and strand and contain different
text. In `splice_measurements.csv`, `input_sequence_check` compares the original
input field with the ranked entry. It ignores case and surrounding whitespace
and treats U and T as equivalent.

- **Same or different antisense text** refers to a field labeled as antisense.
- **Same or different text, role unspecified** compares a generic sequence
  field as written. This field might describe the opposite strand.
- **Target field only** means the supplied field describes the target strand.
- **Unverified** means the text could not be compared. A blank cell means no
  input row was linked to this rank.

A warning counts differing input rows once, even if each row has many sites.
Use the call and input row numbers to inspect the original data. These
predictors use the genomic interval and the genome file. Text agreement
cannot verify that the genome contained a requested variant. A difference
keeps the original site values, scores and row order visible.

### Check the span

The span column shows the genomic region evaluated for that row. It comes
from the stored bounds for both simulations. It stays blank when the
bounds are missing or inconsistent. Asking the same predictor to report an
extra site can change this region, even if the original site window is
unchanged. Check the full span as well as the predictor, transcript,
allele, strand, site windows and reference before comparing values.

The boundary table is independent of the predictions. It compares the
submitted binding blocks with internal exon edges in the binding transcript
and each transcript in the annotation comparison. Each intron contributes
one donor and one acceptor. A genomic distance of 0 bp means the ASO covers
the exonic base at that edge. The table includes all ties. For a split
site the intervening genomic region is excluded from the binding blocks.
These distances do not measure changes in splicing, the extent of a protein
binding site or the effects of an intervention on other RNA products.

For rank one, the report checks both ends of the intron if the entire site
falls in one intron. These can differ from the nearest edges in the table.
For other sites it uses the nearest internal donor and acceptor. It lists
which calls returned an individual change at each boundary on that
exact transcript. It distinguishes
windows centered on the exon edge from windows centered on the adjacent
intronic base. A combined score for a pair, a score for another transcript,
or a score for the opposite boundary cannot supply a missing value.

For the first choice, the text also shows the site change for each recorded
window at a boundary, in the simulation order printed above the table. The
call and row numbers point to the exact span and method. A dash marks a
missing value. If a boundary has more than four observations, the text gives
the count and directs you to the complete table. No value is selected as
representative. The report cannot establish preservation of a whole RNA
product from evidence about individual boundaries.

When calling `evaluate_splice_shifts_on_tiles`, each item in an explicit
`splice_sites_json` list must specify both an acceptor and a donor, each
with a positive one-based position. An empty list or a malformed item
returns an error before inference. The caller can correct the input.
Omitting the argument permits the default exon selection. A row-level
summary from that fallback cannot establish which named sites were scored.

Positions are the actual centers of prediction windows. The report compares
them with annotated boundaries in the prediction transcript, which may differ
from the binding transcript. It identifies transcript ends, exact exon edges
and adjacent intronic bases. The controller never shifts a window or assigns
the overall score for a candidate to a different site. Missing site scores
remain blank in the evidence and appear as dashes in the report.

The paired change is the change in the geometric mean of the two boundary
scores. It is a model prediction. Each reported value is displayed with up
to four significant digits. A dash denotes missing evidence. A numerical
zero is shown only when recorded as zero. The site coordinates, window
radii, original field names, full numerical precision and any reason for
skipping the row are in `evidence.json`. The run and row numbers refer to
observed calls and the original one-based input order. The file includes
SHA-256 digests of the input row list and returned JSON object. Compare
them with `aso_agents.artifact_io.json_sha256` on the parsed values.
