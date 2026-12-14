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
