# LRRK2 and LRRK2 medium capture summary

These are the two Dec 11, 2026 UTC batches represented by the post-fix task graphs. **Six of ten repeats exported reports.** Four hit the batch runner's then-active 20-minute limit. All ten finished splice scoring and routing. The timeouts landed during recommendation review or at the handoff to report writing.

## LRRK2

**Four of five repeats exported reports.** The four completed repeats averaged **16m 27s**. None asked for clarification.

| Repeat | Captured elapsed | Route summary to payload readiness or stop | Outcome |
|---|---:|---:|---|
| 01 | 19m 40s | 5m 08s to stop | Timed out inside `tool_build_report_payload` while validating evidence and rationale for six proposed recommendations. Goal parsing had already taken 5m 42s. |
| 02 | 15m 20s | 4m 21s to payload | Exported a report with six recommendations after reviewing 49 candidates. |
| 03 | 18m 03s | 6m 32s to payload | Exported a report with six recommendations after reviewing 49 candidates. |
| 04 | 15m 02s | 3m 38s to payload | Exported a report with four recommendations after reviewing 49 candidates. |
| 05 | 17m 23s | 5m 29s to payload | Exported a report with six recommendations after reviewing 49 candidates. |

The controller recorded the same 78 tool-history entries in the same order for repeats 02–05. Repeat 01 matched the first 64, through route summarization and its output checks. Inside recommendation review, repeats differed in screening, how many candidates they compared on the second pass, and how many evidence checks they ran. All five processed the donor route before the acceptor route, with 22 and 27 route rows respectively.

[Task graph](lrrk2.png) · [Source captures](../../captures/20261211T163417407087Z/lrrk2)

## LRRK2 medium

**Two of five repeats exported reports.** Their average captured elapsed time was **17m 14s**. Repeats 01 and 03 asked which physical exon the user meant by exon 27 on `ENST00000298910.12`. Both resumed after receiving the recorded answer, “Exon 27, using ENST00000298910 for exon numbering.” The controller submitted the answer, applied it, and restarted intake. Repeats 02, 04, and 05 continued without a clarification request.

| Repeat | Captured elapsed | Route summary to payload readiness or stop | Outcome |
|---|---:|---:|---|
| 01 | 19m 12s | 6m 56s to payload | Review reconsidered the panel and finished with zero recommendations. `tool_build_report_payload` succeeded. The timeout came before report writing was recorded. |
| 02 | 15m 50s | 4m 06s to payload | Exported a report with two recommendations after reviewing 37 candidates. |
| 03 | 19m 09s | 7m 28s to stop | Timed out inside `tool_build_report_payload` while validating one proposed ASO. The console logged three drafts and seven evidence-check starts. |
| 04 | 19m 06s | 6m 16s to stop | Review logged six recommendations after reviewing 37 candidates. The timeout came before the controller recorded `tool_build_report_payload` as successful. |
| 05 | 18m 37s | 6m 48s to payload | Exported a report with six recommendations after reviewing 32 candidates. |

All five processed the donor route before the acceptor route, with 19 and 18 route rows respectively. Repeats 01 and 03 diverged at intake, then rejoined the shared scoring and routing path. Recommendation review also varied. Repeat 01 returned to comparing all 37 candidates after reconsidering its first draft. Repeats 03–05 made multiple drafting or validation passes.

[Task graph](lrrk2_medium.png) · [Source captures](../../captures/20261211T215153140815Z/lrrk2_medium)

## How to read the timings

**Captured elapsed** is the difference between the start and finish timestamps in `capture.json`. The four timeout labels come from `result.json`, which reports a 1,200-second limit even though the captured timestamp differences are shorter. These artifacts therefore show two different values for the timed-out attempts. The route-to-payload or stop column uses the successful route-summary timestamp in `run_state.json`, so it includes controller overhead as well as time spent in review.
