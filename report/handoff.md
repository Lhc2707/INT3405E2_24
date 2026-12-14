# INT3405E2_24 course report handoff

The English [PDF](final_report.pdf), [LaTeX source](final_report.tex), [Markdown copy](final_report.md), and [Overleaf archive](overleaf.zip) reflect the same course report. The title page lists both authors and their affiliations. The Overleaf archive contains the exact LaTeX source and the [unmodified NeurIPS 2026 style](neurips_2026.sty). Set the main file to final_report.tex. Keep [controller.svg](controller.svg) and [phoenix.svg](phoenix.svg) beside the Markdown copy.

| Stage | Output and completed checks |
|---|---|
| Evidence Auditor | [Ledger](evidence_ledger.md), [sources](sources.md), [audit script](audit.py) and [research track checks](audit_tracks.py). Hash checks, exact cell and checkpoint matches, paired local measurements and source-specific limits. |
| Paper Architect | [Outline](outline.md). Question and claim map, display choices and page plan. |
| Section Writer | [Draft manifest](drafts/handoff.md). The [tagged revision](drafts/revision.md) supersedes the first six drafts. Figure 1 follows T06 and Figure 2 follows A10. |
| Reviewer | [Review](review.md). Independent decimal recalculation, model checks, uncertainty and attribution. |
| Final Integrator | Resolved R01–R04 from the current [review](review.md). Checked editor compilation, exported PDF text and layout, embedded fonts, and exact Overleaf source match. |

The course PDF has nine main-text pages and 14 pages total, with 11 tables, two figures, six scientific references, and Appendices A–C. The manuscript identifies the submitted CMA-ES-Calibrated Geometry-Aware Heat-Balance Control by strategy. The [submission log](submissions.csv) links its confirmed 0.00931 score to the submitted notebook, and the [evidence ledger](evidence_ledger.md) retains the checkpoint mapping.

## What the team can confirm

1. **Kaggle records.** The manuscript uses the confirmed leaderboard scores of 0.00938, 0.00939 and 0.00931. Submission IDs and leaderboard splits can be added to the archive when available.
2. **[TODO: SOURCE]** Supply the original Cloud `RUN_v8` command and stdout with `[VAL-REF]`, validation windows, generation history and checkpoint-selection records. Supply the equivalent Local records for a paired calibration claim. Appendix B documents the archived launcher settings. Per-step Cloud traces would strengthen the monthly pairing check. A matched untuned 30-day run is needed to isolate calibration at that horizon. Exact timing sweep settings, benchmark hardware and a nonzero PPO return would clarify the prototype results.
3. **[TODO: SOURCE]** Supply the official course grading rubric or assignment instructions and confirm the nmindui public notebook URL, version and reuse license. The [previously shared Google Docs link](https://docs.google.com/document/d/1b9iR-gDtfwjwuuPK61qdzuwmSKjpUIRXtKGzsGpABv4/edit?tab=t.0#heading=h.5x42u6aykwz7) is a project-report reference. Course-specific sections, page limits, cover details and disclosure requirements remain unverified.
4. **[TODO: MEMBER]** Confirm any contribution, AI assistance, funding, or conflict disclosures required by the course. The author names and student IDs are present in the report. [Git contributions](contributions.md) are provisional.

The original notebooks, checkpoints and raw measurements were left intact. No new simulation, training, Kaggle submission or external document publication was performed. The local comparisons are descriptive and their signs depend on panel composition.
