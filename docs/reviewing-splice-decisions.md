# Review a splice decision before interpreting a panel

A researcher can inspect a saved route with a local MODAL-ASO installation. The tutorial needs no model key or genome download. Fresh natural-language design uses a configured provider and the species- and feature-specific assets described in the installation guide. The local browser interface is available with `modal-aso gui`. Interpreting the biological objective, transcript, tissue and assay still requires domain knowledge.

## Replay the tutorial

Start in the repository root. The example is a four-row scored table with two fictional junction labels. The requested change is an increase at `event`; the absolute change at `protected` must be at most 0.05. The threshold applies to model readouts.

```bash
modal-aso plan export docs/assets/tutorial/scored.json --site event --direction increase --protect protected 0.05 --minimum-delta 0.10 --out example-plan.json
modal-aso plan validate example-plan.json
modal-aso plan run example-plan.json --out example-result.json
```

Inspect `example-result.json`. It reports three primary measurements among four inputs. Only row B passes. Row A exceeds the preservation bound, row C lacks a preservation measurement, and row D lacks a primary measurement. Open the plan in a text editor, change `minimum_delta` from 0.10 to 0.15, save it, and run again with a new output filename. The same three rows have measurements and zero rows qualify. The input digest is verified at validation and execution. A saved plan remains inspectable when the live provider is unavailable.

## Review a real run

1. Read the request, any clarification and the resolved gene, species, transcript accession/version, assembly, strand, coordinate convention, and exon definition in the intake artifacts. A canonical or MANE selection is an annotation policy. Tissue relevance requires independent sample-specific evidence. An underdetermined transcript choice should be resolved with the researcher.
2. Inspect the proposed target and every required preservation boundary in the route artifacts. Record the rationale for selecting a disease gene, an RNA event, a junction and an individual candidate separately. A user can supply some of these decisions. A nearby required constitutive site with missing data cannot establish preservation.
3. Open the delivered scored tiles. `splice_eval_status`, `splice_eval_skip_reason`, `splice_site_deltas`, reference scope, model and perturbation describe the measurement. Human SpliceTransformer compares a deletion with output-coordinate padding and a length-preserving replacement. Mouse OpenSpliceAI uses a length-preserving N-mask and replacement. Model context and species differ. Inspect `perturbation_model` before comparing numbers. A numeric zero is an observation. NA denotes missing measurement.
4. Export a plan using the exact site labels from that scored table. Add each required preservation constraint with `--protect`. This interface replays a named route on existing predictions. Intake, transcript discovery, upstream scoring, and starting a new design run remain available through the normal CLI.
5. Read the mismatch budget and searched reference before interpreting off-target counts. One mismatch is the usual Bowtie default here and the implementation supports up to three. The threshold is a configurable search setting. Reference mapping or a supplied patient sequence does not enumerate population variants. New scored rows name the reference scope and distinguish population screening as unassessed by the splice predictor.

A directional ranking or exact match is a computational observation. For a proposed disease strategy, record inheritance, residual function, desired dosage, tissue evidence and the functional endpoint that would establish its relevance. An increase in productive RNA alone cannot verify clinical rescue. The final report links the candidate tables and records missing measurements.

[Installation](installation.md) · [Run artifacts](outputs.md) · [Transcript and exon names](exon-nomenclature.md)

New scored steric tiles also carry `supplied_variant_overlap`. When MODAL-ASO derives a VCF from the supplied record, the annotation compares the tile's zero-based half-open genomic interval with one-based SNV positions on the same reference contig. The result records the supplied VCF digest and alternate bases listed in passing or unfiltered records. An empty match list describes only that VCF. Missing calls, unreadable VCFs and unavailable tile coordinates have explicit status and null matches. The annotation does not estimate frequencies or clinical significance.
