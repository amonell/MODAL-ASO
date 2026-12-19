# Research mode

Use `modal-aso research` when you have a single annotated gene, a specific
research question and a fixed panel size, length and chemistry. The model
chooses what to inspect and proposes a ranked list. The controller checks the
submitted sequences against the supplied reference before writing the table.
The default `modal-aso run` workflow still performs the broader screens and
independent reviews. Choose it when those checks are required.

## Prepare the inputs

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
  strands. `delivery/delivery.json` contains file hashes and paths
  relative to the delivery folder so the two files can move together.

The checks cover rank order, distinct sequences, length, a literal chemistry
quote and exact complementarity to the declared binding blocks. Split sites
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

Omit `clarification_tool` when no user replies are available. A clarification
alone cannot satisfy the scientific tool check. The log records tool names
and digests of the arguments and results. The host is responsible for keeping
the original analysis files. A tool returning text does not prove its
calculations were correct. Both the CLI and the library use the same
[review limits](llm-providers.md#common-settings).
