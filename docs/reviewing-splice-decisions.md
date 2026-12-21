# Audit a saved splice table offline

Use this walkthrough to check how explicit criteria affect a set of existing scores. The example uses four fictional row IDs and two invented labels. All operations run locally with an installed `modal-aso` command. You can skip provider setup and reference downloads. The plan reads existing scores. It cannot generate candidates, choose the right biological objective or establish an effect in cells.

## Try the built-in example

Start in an empty directory after [installing the software](installation.md). Each command that writes a file requires a new name. No request goes to a model.

```bash
modal-aso plan example --out scored.json
modal-aso plan inspect scored.json
modal-aso plan export scored.json --site event --direction increase --minimum-delta 0.10 --protect protected 0.05 --out plan.json
modal-aso plan validate plan.json --coverage
modal-aso plan run plan.json --out result.json
```

The inspection shows four input rows. Three have a measurement for `event` and two have a measurement for `protected`. The plan asks whether a change reaches +0.10 at `event` and stays within ±0.05 at `protected`. Those numbers illustrate the interface. Choose criteria for your own analysis separately.

Look at `measurement_coverage` in the validation output. Two rows have all the
measurements this plan needs. Only one passes the criteria. You can check coverage
before writing a result file or read the same counts in `result.json`.

Open `result.json` and find `decisions`. Each entry refers to the original one-based input row. Follow the two recorded values in each column below, in deletion and replacement order.

| Input | Event | Protected | Included | Reason |
|---|---|---|---|---|
| row-A | +0.21, +0.19 | −0.32, −0.20 | No | The change at the protected site exceeds the bound. |
| row-B | +0.12, +0.12 | +0.01, +0.01 | Yes | The primary and protection criteria both pass. |
| row-C | +0.23, +0.22 | Missing | No | Required evidence is unavailable. |
| row-D | Missing | Missing | No | The upstream step skipped this row. |

Copy `plan.json` to `edited.json`. Open the copy in a text editor and set `"minimum_delta"` to `0.15`. Keep the scanned table, its digest and the two labels intact. Run the following commands.

```bash
modal-aso plan validate edited.json
modal-aso plan run edited.json --out second.json
```

The second result still counts three rows with a measured primary site. It contains zero selected rows because row-B now falls below the requested cutoff. A run with no primary measurements reports `unmeasured`. A measured zero remains a number in the decision record.

## Review an existing run

1. Confirm the intended RNA change, species, assembly, transcript accession and version, strand and site labels in the original report. Check which predictor and perturbation produced each recorded value. A site label alone cannot establish these details.
2. Run `modal-aso plan inspect /path/to/scored_tiles.json` on the saved JSON table with a `rows` array. Choose labels exactly as listed. The command reports how many rows have at least one finite value at each site. The reader streams one row at a time. A run keeps the smaller decision records in memory and stages the selected rows on disk. Allow disk space for the output.
3. Export a new plan with the file path, primary label, `increase` or `decrease`, and the desired minimum. Repeat `--protect LABEL BOUND` for each required preservation check. Omitting `--protect` requests no additional site checks. The minimum defaults to 0.02 if omitted.
4. Check the file with `modal-aso plan validate plan.json --coverage`. The plan refers to the scored table relative to the plan's directory and records its SHA-256 digest. After editing the table, export a new plan. The output of `plan run` includes the plan, its digest, row decisions and the original qualifying rows in input order.
5. Compare the result with the original report and resolve any differences before drawing conclusions. The command evaluates the explicit criteria and the saved shared-context check. It does not reconstruct the controller's adaptive threshold search, ranking, chemistry checks or later review.

## Can one row support all the checks?

A valid plan can have zero rows with all the required measurements. For example,
one row might have measurements only at the primary site and another only at the
protected site. Changing the thresholds cannot supply those missing observations.

`measured_rows_by_site` counts a row if either value at the site is available.
`measurement_coverage.rows_with_required_values_by_site` uses the plan's rules.
It requires at least one value at the primary site and both at each protected site.
`rows_with_all_required_values` counts rows meeting those requirements together.
A recorded zero counts as a value. Skipped rows supply no values.

| Coverage status | Meaning |
|---|---|
| `complete` | Every row has the required measurements. |
| `partial` | Some rows have every required measurement. |
| `no_joint_measurements` | Each site has the required measurements somewhere, but no row has them all. |
| `missing_site_measurements` | At least one site never has the required measurements. See `sites_missing_required_values`. |

Coverage describes what the table contains. The separate row decisions apply the
thresholds and shared context check. Omit `--coverage` to keep the original
validation output.

## How to read the checks

- At the primary site, at least one measured value must reach the stated minimum in the requested direction. The minimum is a positive fraction at most one. A large value in one row cannot raise the threshold for other rows.
- Each protected site requires both recorded values. Both must be within the absolute bound between zero and one, inclusive. The route check allows a numerical tolerance of 10⁻⁹. A missing measurement cannot pass. An observed violation is reported even if the other value is missing.
- When `shared_context_blocked` is true, see `shared_context` in that decision for the saved label and values. The standard check excludes an absolute change of at least 0.2 or a decrease beyond 0.05 at a shared acceptor covering all contexts. Naming a site as primary or protected applies its explicit rule instead.
- A skipped or failed observation cannot qualify through a leftover number. Where the table includes identified source measurements, the parser uses them before rounded display values. Conflicting or unavailable source records can leave a value unknown.

[Output guide](outputs.md) · [Reference setup](references.md)

## Can a check pass when two objectives share a site?

Yes. A pass applies to the bounds that were checked. It cannot tell you what
happened in a direction that had no bound, or whether a whole transcript was
preserved. Compare the site named in each check with the site selected in the
report. A shared site can be monitored separately from the selected site.

For a large record, MODAL-ASO reads the evidence in pages. During comparison
it keeps the original site labels, shared-site flags, check results and
unbounded directions together. It also distinguishes weighted match counts
from expression measurements. Look under `source_page_reviews` in the saved
comparison input. In `comparison_context`, `included` means the displayed
group retains the recorded fields. If the full group could not be repeated,
`see_source_pages` directs you to the paged evidence. Missing data cannot
establish preservation.

## Did the researcher choose a design transcript?

A transcript accession in a variant description identifies the reference used to write the coordinate. A researcher can choose a separate design transcript. To specify one, name the transcript and version separately in the request. When the request contains only the variant notation, MODAL-ASO keeps the variant reference with the variant. The accession alone does not assign a design transcript to every requested RNA product.

Check `patient_variant` in the saved goal for the original notation, reference accession, resolved transcript and supporting record. Check `transcript_lock` for a separate design choice. If a variant mapping fails, the program reports the unresolved mapping. Choosing another design transcript cannot repair that mapping. If the reference service returns an Ensembl ID without a version, the coordinate record distinguishes an ID match from version verification.

When the user names a product and gives a variant, MODAL-ASO checks the product name against the transcript annotations. An accession copied solely from the variant cannot bypass that check. A separately identified transcript, a supplied record or a confirmed choice can define a product directly.

Compare the transcript identifiers and exon boundaries of each product. Two product names can point to the same underlying record. Scores for shared sites cannot establish which product would respond. In that case, check the product definitions before interpreting the ranking.

## Who chose the site?

The request, the proposed search and the ranked responses are separate records. If a researcher asks MODAL-ASO to choose an intervention site, the initial plan may still favor one junction. The intake audit records the instruction under `request_obligation_audit.delegated_site_choice` in `goal_intake.json`. Check the quotation against the saved request. The auditor interprets the instruction. The software checks the literal passage and the request digest.

For a single unrestricted exploratory program, the software can keep both boundaries of one exon open when the initial plan suggested just one. The two boundaries must already be in the directional plan, match the same reference transcript and exon, and agree with the requested change. The check cannot add a new site from a nearby measurement, override an explicit interval, combine separate programs or remove a preservation requirement. With a clarification history or incomplete evidence, the original scope stays in force.

When this check changes the plan, `steric_exploration_plan.derivations` records the initial preference and the two reference positions in `delegated_site_comparison`. The report distinguishes the planned search from the choices that reached ranking. A single eligible response cannot establish which of two sites is better. If a model ranks several responses, the saved input includes the original request or the current child task separately from the plan.

## What to confirm in the original report

1. Read the request, any clarification and the resolved gene, species, transcript accession/version, assembly, strand, coordinate convention, and exon definition in the intake artifacts. A canonical or MANE selection is an annotation policy. Tissue relevance requires independent sample-specific evidence. An underdetermined transcript choice should be resolved with the researcher.
2. Inspect the proposed target and every required preservation boundary in the route artifacts. Record the rationale for selecting a disease gene, an RNA event, a junction and an individual candidate separately. A user can supply some of these decisions. A nearby required constitutive site with missing data cannot establish preservation.
3. Open the delivered scored tiles. `splice_eval_status`, `splice_eval_skip_reason`, `splice_site_deltas`, reference scope, model and perturbation describe the measurement. Human SpliceTransformer compares a deletion with output-coordinate padding and a length-preserving replacement. Mouse OpenSpliceAI uses a length-preserving N-mask and replacement. Model context and species differ. Inspect `perturbation_model` before comparing numbers. A numeric zero is an observation. NA denotes missing measurement.
4. Export a plan using the exact site labels from that scored table. Add each required preservation constraint with `--protect`. The audit checks the stated criteria against existing predictions. Intake, transcript discovery, upstream scoring, and starting a new design run remain available through the normal CLI.
5. Read the mismatch limit and searched reference in the saved results. In this version, MODAL-ASO asks Bowtie to allow up to two mismatches unless the request specifies another setting. The supported range is zero through three. Older runs can differ. Neither a reference search nor a supplied patient sequence covers all population variants. The scored rows identify the reference and say whether the predictor checked population variants.

## Check predictions for a supplied list

Use the input row numbers in the report to distinguish entries with the same name. The software links the result to its original `input_row_id`. For older results without this field, the name must identify a single row. A sequence match alone establishes no prediction.

The **Prediction methods by input row** section identifies the predictor and the two sequence changes recorded by the scoring run. The first column corresponds to fields ending in `_deletion`. Check the method before interpreting this legacy label. It can mean a length-preserving N mask. The second column corresponds to `_replacement`. A missing method stays unspecified.

The **Parameter filter** section shows which rows appeared in the filtered table. If you need the original measurements, inspect `scored_tiles.json` for the relevant transcript. The software retains these measurements for every submitted row, including rows excluded from `scored_tiles.constraint_filtered.json`. A retained row can still lack a usable prediction. If the tables disagree or cannot be reconciled, the report leaves filter membership unknown. The full evidence file preserves the source records.

For each human SpliceTransformer run, deletion and replacement can request the same reference prediction. MODAL-ASO keeps up to four recent predictions in memory for the loaded model. Reuse requires identical encoded input, including the sequence context. Each row still goes through its own alignment, site measurements and checks. The software discards these predictions when the run ends.

## When a plan cannot check both protected sites

For human SpliceTransformer runs, MODAL-ASO requests predictions at sites within 2,000 bases of each ASO midpoint. If two required sites in the same job lie more than 4,000 bases apart, no midpoint can reach both. At exactly 4,000 bases, one midpoint could reach both. Whether the program evaluates a candidate there depends on the rest of the plan.

Before generating candidates, MODAL-ASO checks that each of the two sites has one matching position, chromosome and strand in the reference and prediction inputs. If their windows cannot overlap, the program warns the user and saves the two site labels and the distance in `artifacts/design/preservation_windows.json`. It keeps the requested protections in place. A final report with no qualifying candidates can explain this conflict when the recorded checks confirm that every candidate meeting the requested splice effect lacked a required prediction.

Check that the selected transcripts and the sites to preserve match the request. If they do, the current run cannot establish preservation at both sites. Missing predictions do not tell you how an ASO affects either transcript. A plan without this warning can still lack some predictions.

## Follow a long review

When the program checks proposed protections in several batches, the terminal
shows separate totals for shared rules and individual pairs of splice sites.
It reports progress when a batch finishes after at least two minutes since the
last update, and again when the last batch finishes. A retry counts once.
The totals include reused decisions from earlier attempts.

If all batches finish, check how many decisions were available. A batch can
finish with unanswered questions. A decision on a shared rule can also call
for individual checks. These counts track the work, separate from how many
candidates met the requirements.

## Check that every input received a result

The splice tool reads the `rows` array in `tiles.json`. Each row needs `chrom`, `start` (zero-based), `end` (exclusive), `strand` and a sequence spanning the interval. You can also supply a `name`. Native tables may record the target strand in `Sequence`. Use `antisense`, `aso_sequence` or `five_prime_antisense` for the 5′ to 3′ antisense strand.

When both strands appear, `sequence_role` can identify the native column as `target_site_sequence` or `antisense_oligo_sequence`. Without a role, the tool accepts identical strings or exact reverse complements for checking length. Multiple antisense columns must agree. A separate `target_sequence` field may include extra context and cannot replace the sequence spanning the interval.

For a returned table, `count` is the number of inputs. It equals `evaluated_count` plus `skipped_count`. Check `row_index` against the original order, starting at 1. For skipped rows, read `splice_eval_skip_reason`. A missing result and an empty set of model values both remain unmeasured. A measured zero counts as a prediction. For a partially scored row, check each site's `evaluation_status` before interpreting the result.

A directional ranking or exact match is a computational observation. For a proposed disease strategy, record inheritance, residual function, desired dosage, tissue evidence and the functional endpoint that would establish its relevance. An increase in productive RNA alone cannot verify clinical rescue. The final report links the candidate tables and records missing measurements.

[Installation](installation.md) · [Run artifacts](outputs.md) · [Transcript and exon names](exon-nomenclature.md)

## What does a listed variant mean?

In the browser, look under the displayed position and open the ASO details for
**Listed variants**. The selection CSV gives this information in
`supplied_variant_check`. For the file digest and raw values, open the scored
table for a steric design and find `supplied_variant_overlap`. The
software compares each continuous genomic interval with single-base substitutions
in the run’s variant file (VCF). It uses rows marked PASS or unfiltered. Each match
gives the chromosome label in the file, the one-based position, and the reference
and alternate bases. The source digest identifies the exact file checked.

To check a local file without building a personalized sequence reference,
name the input in the original request. For example, write
`Check the variants in "/data/study calls.vcf.gz".` Use quotes around spaces.
The file must be readable on the machine running MODAL-ASO. The check accepts
a single local VCF, plain or gzip compressed. Its `##reference` header must
identify the same genome assembly as the run, for example `##reference=GRCh38`.
The check does not download links. If the file is unreadable, multiple inputs
are named or the assemblies cannot be matched, look for **Check unavailable**.

The named list takes precedence over a list attached to the sequence reference
for this interval check. It leaves the sequence used for prediction unchanged.
The saved field `splice_reference_scope` says which sequence was used.
The check ignores sample genotypes and counts each distinct substitution once.
Sample names and record identifiers are omitted from this annotation.

| Result | Interpretation |
| --- | --- |
| A list of matches | These substitutions appear in the file inside the recorded interval. |
| An empty list | This file lists no qualifying substitution in that interval. |
| Null matches | The software could not make the comparison. Check the status for absent calls, an unreadable file, ambiguous chromosome labels or a missing or split interval. |

The check uses the same assembly as the supplied reference. It accounts for the
optional `chr` prefix on numbered chromosomes, X and Y when the label is
unambiguous. It does not convert between assemblies. Native intervals start at
zero and exclude the end. For example, the interval [10, 20) includes VCF
positions 11 through 20. A one-based inclusive interval includes both endpoints.
The check does not search a population database or estimate clinical significance.

When MODAL-ASO constructs a reference from a sequence difference, it writes the
site without a sample genotype. Older generated files could say `1/1` for every
site. That placeholder does not establish the number of copies carrying a variant.
The report accepts an explicit copy count or an unambiguous matching call in a
small, single-sample file stored in the run. It omits inferred copy counts for
recognized older generated files.
