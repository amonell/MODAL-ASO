# Example requests

Specify the target, species, desired effect and any constraints. For designs, include
the tissue or cell type, or ask MODAL-ASO to use a broad baseline context. Missing
required inputs are collected before detailed design planning.

**Gapmer design**

```bash
modal-aso "Design 10 RNase H-active gapmer ASOs targeting human PCSK9 mRNA."
```

With no requested length, new runs can compare the starting length with candidates two nucleotides
shorter and longer. The reviewer chooses from the assessed molecules within the requested panel count.
This applies to the human MANE Select references for ANGPTL3, APOC3, CIDEB, HAO1, HSD17B13, LPA,
NPC1L1, PCSK9 and TTR, plus mature-transcript MAPT gapmer designs. Exact lengths, requested ranges
and fixed architectures keep their specified lengths. A reference mismatch, insufficient binding
evidence or a skipped review keeps the chemistry baseline. [Reference annotation](https://www.gencodegenes.org/human/release_42.html)

**Splice modulation**

```bash
modal-aso "Design steric splice-switching ASOs to increase exon 7 inclusion in human SMN2."
```

**Regulatory blocking**

```bash
modal-aso "Design steric ASOs to block translation initiation at the annotated start codon of human BCL2 mRNA."
```

**Evaluate supplied candidates**

```bash
modal-aso "Evaluate the ASOs in candidates.csv against human PCSK9. Include their target matches, chemistry and off-target evidence."
```

**Compare existing results**

```bash
modal-aso "Compare the candidate panels in run_a and run_b. Explain the main differences using their saved evidence."
```

Use paths to your own files or run directories. For an exact transcript, add its accession and version to the request.
