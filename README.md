<div align="center">

# MODAL-ASO

**Multi-mechanism Orchestration and Design by an Agentic LLM for ASOs**

Design and evaluate antisense oligonucleotides from a natural-language request.

[Quick start](#quick-start) · [GUI](#optional-browser-gui) · [Installation](docs/installation.md) · [Examples](docs/examples.md) · [Outputs](docs/outputs.md)

[Release 1.1.1](https://github.com/amonell/MODAL-ASO/releases/tag/v1.1.1) · [Changes](CHANGELOG.md) · [Report an issue](https://github.com/amonell/MODAL-ASO/issues/new/choose)

![Python 3.11](https://img.shields.io/badge/Python-3.11-164A79?style=flat-square)
![License GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-0FA3BE?style=flat-square)

<picture>
<source media="(max-width: 640px)" srcset="docs/assets/mechanisms-mobile.png">
<img src="docs/assets/mechanisms.png" alt="ASO mechanisms: RNase H-mediated RNA degradation, splice modulation, and steric blocking of regulatory interactions." width="100%">
</picture>

</div>

| Workflow | What it does |
| :--- | :--- |
| **Gapmer design** | Design RNase H-active candidates with optional OligoAI predictions. |
| **Splice modulation** | Design splice-switching ASOs and assess predicted junction effects. |
| **Steric blocking** | Target translation initiation and other RNA regulatory interactions. |
| **ASO evaluation** | Assess supplied sequences, compare candidates and inspect existing results. |

## Quick start

Use Linux, Windows with WSL2, or Apple silicon macOS. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and the [platform prerequisites](docs/installation.md#prerequisites).

```bash
git clone --branch v1.1.1 https://github.com/amonell/MODAL-ASO.git
cd MODAL-ASO
uv sync --frozen --extra splice
source .venv/bin/activate
modal-aso setup --species human --features tools references splice
modal-aso doctor
```

Set your OpenRouter API key and enter a request.

```bash
export OPENROUTER_API_KEY="your-api-key"
modal-aso "Design 10 RNase H-active gapmer ASOs targeting human PCSK9 mRNA."
```

## Optional browser GUI

From the same checkout, start the browser interface and open the local URL printed in the terminal.

```bash
uv run --frozen --extra splice --extra gui modal-aso gui
```

For an offline preview, append `--test`. [GUI setup](docs/installation.md#optional-browser-interface)

## Output files

Open `report.html` at the path printed when the run finishes. The run folder also contains a Markdown report, candidate tables and supporting evidence. [Output guide](docs/outputs.md) · [How to read report fields](docs/outputs.md#how-to-read-report-fields)

To see why a row meets or misses a stated cutoff, try the [offline walkthrough](docs/reviewing-splice-decisions.md). It includes a four-row example, an editable plan and a decision for every row. After installation it needs no API key or reference download.

On the development branch, use [research mode](docs/research-mode.md) to explore a single gene with a fixed panel size, length and chemistry. It can read installed human or mouse annotations, compare named transcripts and verify the ranked sequences and coordinates. It preserves each draft and any corrections. The full pipeline remains the default for screening and independent review.

## More

[Provider settings](docs/llm-providers.md) · [Reference setup](docs/references.md) · [Optional models](docs/installation.md#models) · [Troubleshooting](docs/installation.md#troubleshooting) · [Contributing](CONTRIBUTING.md)

MODAL-ASO is research software. Candidate predictions require experimental validation.

Licensed under [GPL-3.0](LICENSE). See [third-party acknowledgments](THIRD_PARTY_NOTICES.md) and [citation information](CITATION.cff).
