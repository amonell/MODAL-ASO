# SMN2 integrity review

[Capture](captures/20261217T192023779808Z/smn2_isoform_shift/repeat_01/capture.json) · [Saved goal](captures/20261217T192023779808Z/smn2_isoform_shift/repeat_01/output/goal_1797535254_SMN2/artifacts/intake/structured_goal.json) · [Result](captures/20261217T192023779808Z/smn2_isoform_shift/repeat_01/result.json)

The saved goal resolved biological label 7 to transcript ordinal 8 but recorded zero conversion bindings. The validator requires evidence of the conversion as well as the exon identity. Both response sites therefore rejected every row before checking its site.

## Task graph

Green tasks have evidence. The replay followed branch I. Branch H does not apply to this capture.

The patched resolver recorded the conversion with the cached identity intact. Replaying `region_minimum_delivery` on the saved goal and 90 generated rows cleared `requested_exon_event_reference_unresolved`. The original result lists 90 candidate rows and 90 total delivered records. The replay used no additional binding sets.

| Site | Original verified count | Replay verified count | Minimum | Shortfall |
| --- | ---: | ---: | ---: | ---: |
| Acceptor | 0 | 18 | 30 | 12 |
| Donor | 0 | 72 | 30 | 0 |

The remaining blocker is `requested_per_site_candidate_count_not_delivered`. No full batch was rerun. The structural binding, clarification and curated nomenclature suites passed 130 tests.

```mermaid
flowchart TD
 A["A · Verify saved goal and fatal status"] --> B["B · Reproduce missing binding"]
 A --> C["C · Audit candidate pools and counting rules"]
 B --> D["D · Review resolver and conflict handling"]
 D --> E["E · Test cached and uncached resolution"]
 E --> F["F · Replay delivery counts on saved inputs"]
 C --> F
 F --> G{"Both sites verified and each has 30 or more distinct eligible molecules?"}
 G -->|Yes| H["H · Verify successful finalization"]
 G -->|No| I["I · Document remaining blockers by site"]
 classDef done fill:#d6f5df,stroke:#187443,color:#123c26
 class A,B,C,D,E,F,G,I done
```

## Review checklist

- [x] **A** Confirm the saved execution identity, empty `exon_conversion_bindings`, two unverified groups and fatal exit code 1.
- [x] **B** Replay the extracted ordinal resolver with `bind_requested_exon_events` and `requested_response_minimums` on the saved goal. With the stored identity, zero bindings and both sites false. Removing only execution identities in memory produced one binding and both sites true. This isolated test did not rerun the controller or finalizer.
- [x] **C** Identify which rows count under [candidate_minimums.py](../aso_agents/candidate_minimums.py#L267). Compare the selected panel and binding sets, including eligibility, program scope and distinct molecule IDs. The CSV has 18 acceptor and 72 donor predictions. Those are row counts only.
- [x] **D** Review the [early return](../run_goal_intake.py#L13597) and [binding collector](../aso_agents/design_event_consistency.py#L279). Require matching structural evidence before recording a conversion. Preserve conflict detection and explicit user choices. A cached ordinal alone cannot establish a verified conversion.
- [x] **E** Test matching cached and uncached identities, conflicting ordinals, non-conversion requests and repeat calls. Matching evidence should give identical bindings without duplicates. Unresolved or conflicting evidence must remain blocked.
- [x] **F** Replay [site matching](../aso_agents/design_event_consistency.py#L432) and delivery on copies. Record verified status, distinct eligible counts and exclusions for each site. Keep the original capture unchanged.
- [x] **I** Compare the result with both original errors. Only mark delivery complete if both checks pass. Otherwise distinguish missing evidence from an actual count shortfall.

The recorded revision was `a43b4ee` with local edits. The isolated replay used the current working tree at that revision. The capture lists modified paths but does not establish byte-for-byte equivalence.
