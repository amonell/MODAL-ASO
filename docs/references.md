# References and storage

## Choose the data directory

```bash
modal-aso setup --data-dir ~/modal-aso-data --species human --features tools references splice
```

This saves the location for future sessions. Use a persistent drive with room for genomes, conservation tracks, indexes and models.

Defaults:

| Location | Linux / WSL2 | macOS |
| --- | --- | --- |
| Data | `~/.local/share/modal-aso` | `~/Library/Application Support/MODAL-ASO` |
| Cache | `~/.cache/modal-aso` | `~/Library/Caches/MODAL-ASO` |
| Run outputs | `./runs` | `./runs` |

`MODAL_ASO_DATA_DIR` overrides the saved data location. `MODAL_ASO_CACHE_DIR` selects a cache directory. `ASO_REFERENCE_DATA_ROOT` selects a separate reference directory. Linux also honors `XDG_DATA_HOME`, `XDG_CACHE_HOME` and `XDG_CONFIG_HOME`.

## Install references

```bash
modal-aso setup --species human mouse --features tools references splice
```

| Species | Assembly | Annotation | Conservation |
| --- | --- | --- | --- |
| Human | GRCh38 no-alt | GENCODE v42 | UCSC 30-way |
| Mouse | GRCm39 | GENCODE vM35 | UCSC 35-way |

Static references use pinned checksums; verified mirrors support interrupted transfers. Downloads receive integrity records. Extraction and Bowtie indexing happen once. Repeated setup verifies and reuses completed assets. Incomplete transfers remain separate from ready files.

Other species use Ensembl reference retrieval during the relevant workflow. Splice prediction requires a compatible species model; [model configuration](llm-providers.md) describes language-model settings separately.

Before isoform resolution, design runs check for the local transcript annotation
and genome sequence for the requested species. Missing files produce a visible
terminal warning with the expected paths and configuration instructions. The
check is recorded in `run_state.json` under `reference_setup`.

Without a local annotation, transcript lookup uses Ensembl. For a versioned
accession, a stable-ID lookup can supply the structure only when Ensembl reports
the requested version. Exact local annotation records take precedence. The later
reference preflight checks the additional files needed for design and screening.

If your references already exist, load their configuration in the same terminal
as your API credentials, or set `ASO_REFERENCE_DATA_ROOT` to the reference folder.
API credentials and reference locations are separate settings.

## Missing bases during off-target screening

The human alignment reference masks some chromosome Y sequence. Gene-level off-target screening checks every annotated exon for missing bases, including exon interiors. When needed, MODAL-ASO automatically downloads the matching GENCODE transcript FASTA: v42 for human or vM35 for mouse. These checksum-pinned reference files use about 79 MiB or 54 MiB, respectively, in `MODAL_ASO_CACHE_DIR/reference_transcripts`. They stay outside report bundles. Users do not need previous run outputs or a supplied evidence cache.

Recovery requires matching transcript and gene versions, matching exon lengths, and agreement with every available genomic base. The recovered exon windows and adjacent exon junctions are searched at the requested mismatch budget. Remaining unknown bases are checked against each ASO: a gap affects completeness only when it could conceal a match within that budget. This also applies to exact-match searches.

A failed download or inconsistent reference leaves the affected search incomplete. Complete counts stay unavailable until the missing check is resolved; observed matches and the failure reason remain in the result. Other annotations retain this behavior when a matching transcript reference is unavailable.

A design can finish with incomplete off-target screening. Reports retain the screening status, missing counts and reference details for each requested species, and the completion record includes screening warnings. Child designs carry these details into composite reports. Missing counts remain unknown. Evaluation tasks that explicitly disable off-target screening retain that scope.

Genomic tiling automatically repeats searches that exceed the initial 2,000-match limit. Recovery requests every placement, counts distinct loci on disk and searches duplicate sequences once. Each original query retains its own intended-site exclusion. Counts and gene annotations cover the full search; location previews show up to 100 matches per mismatch group. Recovery receipts record the query digest, reference index, search command, alignment-stream digest and completion status. If recovery fails, the design still finishes with the affected screening counts marked unknown.

## Import existing references

```bash
modal-aso assets import --species human /path/to/existing/reference-directory
```

The directory should contain the matching FASTA, GTF, chromosome sizes, conservation tracks and RefSeq mapping files. Run `modal-aso assets list --species human` to see the expected filenames.

Import verifies the assembly and annotation, then links files into the managed data directory. Existing Bowtie indexes are checked against the genome before reuse. A missing index is built once.

The source directory can be read-only. It must remain accessible while the links are in use. Keep the managed data directory writable for indexes, locks and installation records.

## Which transcript did the program use?

If you describe a transcript, MODAL-ASO can select an accession by checking the reference annotations. The summary identifies the transcript and lists the fields it checked. The saved selection basis is `requested_description`. A transcript ID in the completed plan can therefore come from the software. If you also ask to use that transcript’s exon numbering, the software carries the verified reference through design and evaluation for the exons you named. A separate accession or a conflicting exon location still needs its own check.

For an exploratory splice request that leaves the transcript open, the default lookup first checks for an eligible **MANE Select** transcript, then a transcript marked **canonical**. If neither flag is available, it uses the longest recorded genomic span, including introns. A tie goes to the first matching entry in the reference list. With no usable lengths or flags it starts with the first eligible transcript. If the first record lacks usable exon data, the report identifies the alternative used.

Check the reference ID, version and selection reason in the design summary. The structured record stores the reason in `isoform_transcripts` under `match_info.selection_basis`. This rule describes annotation priority. Tissue abundance needs evidence for the specific transcript or junction.

When you specify an Ensembl or RefSeq accession, include the version when it matters. The program checks the request against the available annotation. If a version cannot be verified, check the reference release or provide the corresponding annotation. A transcript that appears only in a variant description identifies the coordinate system. Specify the product to study separately.

## Checking assignments for several products

When you name two products of the same gene and request different outcomes, the transcript mapper sees which product you want to increase, decrease or preserve. It distinguishes a proposed match from one already assigned. Each search and keyword check uses the details of the product being looked up.

If the mapper proposes the same accession for products with different requested outcomes, check the confirmation message. A common parent transcript can be appropriate. The accession alone does not tell the products apart. Verify the feature that distinguishes them, or supply the relevant transcript records. Approving a reference does not establish a selective effect.

## Supplied isoform files

Name the requested isoform and provide its SnapGene or GenBank path in the request. Quote paths containing spaces. Each requested isoform outcome retains its own file binding; a file listed as an attachment alone does not replace that biological objective. Structured requests use `artifact_ref_path` on the corresponding isoform objective and primary-outcome target.

Whether the supplied sequence also defines a patient genetic background is a separate choice. The harness asks for clarification when that role is unresolved. Missing files or unresolved annotations stop reference preparation instead of silently removing the requested outcome.

A quoted instruction about increasing or decreasing an isoform does not choose its genetic background. Free-text requests need explicit background or annotation-only intent; a model-inferred Boolean is insufficient. Ambiguous or negated quotes trigger the per-file question. A later clear answer is bound to the file's sequence identity, and a changed sequence requires a new choice.

Verified external accessions retain their mapping provenance when joined to the physical sequence catalog. The resolved transcript version and exon structure must agree; matching a stable accession alone does not erase a version conflict.

### Check several transcript IDs against one annotation file

A JSON transcript catalog can describe several products. In a structured request, declare the file in `artifact_refs` with `artifact_type` set to `transcript_models`. Give each product its own `isoform_label` and `transcript_id`. Use the same `artifact_ref_path` for entries that refer to the same catalog. Each entry keeps its own requested direction.

Key the JSON object by transcript ID. Each record needs `chrom`, `strand` and `exons`. Give the exons in transcript order as pairs of 1-based inclusive genomic bounds. Use a versioned ID if the catalog contains several versions of the same transcript. MODAL-ASO checks the selected record against the reference annotation. When the records disagree, the question identifies which information to check.

For each verified entry, `metadata.annotation_catalog` stores the file path, SHA-256 digest, transcript ID and number of checked exons. An agreement verifies record identity and structure. Tissue relevance and expression require separate evidence. Supply any custom sequence or edits explicitly.

## Reusing the local annotation index

The first lookup of a gene name or transcript ID reads the installed GTF and
saves its lookup tables under `annotation-index` in the MODAL-ASO cache.
Set `MODAL_ASO_CACHE_DIR` to choose a different cache directory. Each new
worker checks the annotation and index contents before reusing those tables.
It reads transcript details from the original annotation.

Removing the index is safe. The next lookup rebuilds it. A damaged index or
a read-only cache can make startup slower. If the annotation changes while
the index is being built, let the reference update finish and retry the lookup.

## Check stored files

```bash
modal-aso assets list --species human mouse
modal-aso assets verify --species human mouse --models
```

`verify` recomputes file hashes. Normal setup uses stored hashes and file metadata to avoid repeatedly reading large files.

## Choose where runs go

```bash
modal-aso --output-dir ~/aso-results "your request"
```

Each request receives its own run directory. API calls and online database queries may still need network access after asset setup.
