# MODAL-ASO agent changes

Batch related fixes before running all 62 live requests. During development, start with focused offline tests and replay saved examples. Use a small selection of live cases only when the change needs a real provider. Reserve the full suite for the combined candidate you intend to push.

Before pushing a change to agent behavior, follow the real-run workflow in [evals/README.md](evals/README.md). Use the versioned requests and input fixtures against the candidate commit, then run the Codex comparison and full pre-push gate.

When a changed output is demonstrably better, Codex promotes that output into the case's versioned gold and records the supporting evidence. Commit the resulting gold update with the change. Keep an equivalent incumbent. A regression or inconclusive judgment requires investigation before pushing. Independent source facts govern any correction to an expected result.

Retain provider interruptions as pending observations. Never score them as losses or use them for gold promotion. A complete gate requires every case, including interrupted cases after recovery. Preserve earlier attempts and never replay completed failures to choose a better answer.

## Browser testing

For Space UI testing, follow [the Codex browser review guide](docs/browser-testing.md). Use the offline `next` command for persistent sessions. Inspect the actual screenshots, explanations and report before recording a verdict. The automatic browser checks are separate from the 62-case scientific comparison. Browser testing does not authorize provider spending.
