# MODAL-ASO agent changes

Before pushing a change to agent behavior, follow the real-run workflow in [evals/README.md](evals/README.md). Use the versioned requests and input fixtures against the candidate commit, then run the Codex comparison and full pre-push gate.

When a changed output is demonstrably better, Codex promotes that output into the case's versioned gold and records the supporting evidence. Commit the resulting gold update with the change. Keep an equivalent incumbent. A regression or inconclusive judgment requires investigation before pushing. Independent source facts govern any correction to an expected result.

Retain provider interruptions as pending observations. Never score them as losses or use them for gold promotion. A complete gate requires every case, including interrupted cases after recovery. Preserve earlier attempts and never replay completed failures to choose a better answer.
