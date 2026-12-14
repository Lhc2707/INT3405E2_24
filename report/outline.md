# Final Report plan

Course preprint following the official NeurIPS 2026 shell. Project byline, no personal metadata. Target six to eight body pages, maximum nine. Place credits before references, technical appendix after references. No conference checklist for this course deliverable. [TODO: SOURCE] S01 rubric export could change these choices.

**Thesis.** Notebook ver 9 (V8-Cloud) embeds calibration in a stateful heat-balance controller inherited from nmindui. Small local changes depend on the scenario set. A better predictor can leave reward unchanged.

1. RQ1 asks how delayed observations become feasible commands and where graph correction and optimization enter. Inspect wrapper, decoded parameters, release rules and dispatch, B01–B02, F01–F03, M01–M05. This establishes implementation only.
2. RQ2 asks whether better prediction or a different occupancy and dispatch package reduces monthly penalty. Compare V6 with its residual MLP and V6 combined with notebook ver 8 (V7-GraphExact), A06–A08. Conditional prediction and package effects stay separate.
3. RQ3 asks how sensitive calibrated control is to climate composition. Contrast the V6 gain control with four jointly selected changes and V8-Cloud with Cloud-based V8.5-Core, A03–A05. Retain opposite signs and omission diagnostics. Training validation overlaps the eight-case local panel.

| Section and assignment | Question and evidence IDs | Display or comparison | Open issue |
|---|---|---|---|
| drafts/01_intro_related.md, pp. 1–2 | RQ1–3, B01–B02, A02, A06–A08, S01 | Public origin and three questions | B01 version |
| drafts/02_method.md, pp. 2–3 | RQ1, M01–M05, F01, F03, A02 | Graph and decoder equations, deployed flags | Training history |
| drafts/03_experiments.md, pp. 3–6 | RQ2–3, A01–A08, V07, V10, V12, C07, F02 | Tables below, separate preview and attributed score paragraphs | Receipts, seeds, row traces |
| drafts/04_discussion_appendix.md, pp. 6–7 and appendix | All RQs, M04–M05, F01–F03, A01–A08 | Weighting, sensitivity, reproducing scores and identity | Human disclosures |
| drafts/05_summary.md and drafts/06_references.md | Provisional abstract and conclusion after tables, F01–F03, A02–A07, S01 | Integrator finalizes both summaries after review | Limit conclusions to local panels |

Use numeric citations with natbib. Use z for zone, i for scenario, t for 300 s step, ζ for latent vector. R_i is total reward (higher), J_i = |R_i/T_i|, J is equal-case mean penalty per step (lower), ΔJ candidate minus reference and percent relative to reference. Name units USD, K, W and weighted penalty separately. Prefix short IDs with building_train_. V8-Local, V8.5 and internal contextual V9 remain distinct. Use V6 for the viet notebook ver 6 family only.

| Label and caption scope | Evidence and boundaries |
|---|---|
| tab:graph, GraphExact against V6 combined, five local pairs | A06, per-step penalty and percentage, lower, 8,640 steps |
| tab:screen, V6 bundle against gain only, four screen holdouts | A05, same units and length |
| tab:cloud, V8.5-Core against V8-Cloud, eight validation pairs | A03, same units and length, summary rows |
| tab:params, selected decoded constants by payload | F03, M03–M04, descriptive, no ranking |

Tables give exact scenario identifiers and signs. No plot needed. The appendix owns checkpoint, protocol and file locators. The main text owns the control logic and comparisons.

**Architect handoff.** Output outline.md. Checked all display labels against IDs, resolved horizons and notation, budgeted references and appendix separately. [TODO: LB] F02 prevents a leaderboard claim. [TODO: SOURCE] F03 limits validation interpretation. [TODO: MEMBER] use only the project label pending confirmation.


**Display amendment after first render.** A10 and A05 support fig:phoenix in Discussion. Plot the cumulative paired V6 bundle minus gain-only reward over 30 consecutive 288-step days on 7/Phoenix 3. Use a single line with direct annotation and reward units. Source and caption belong to drafts/04_discussion_appendix.md.


## Revision plan superseding the original display order

Course preprint with extended body allowed. Use descriptive controller names, a project byline, credits before research-only references and appendices A–D. The working copy is drafts/revision.md, with paragraph and table IDs. The older drafts remain the record of the first release.

| Track and owner in revision.md | Evidence | Comparison and display |
|---|---|---|
| Introduction, literature and experimental setup | S02, B01–B02, A01, T01–T06 | Define objective, panels and distinctions between selection and evaluation |
| Heat-balance dispatch and diagnostics | B01, T01–T02 | tab:loss, supervisory weighted components and time shares, four monthly episodes |
| Residual thermal learning | T03–T04, A07–A09 | tab:forecast, open-loop pooled MAE in K, three five-day cases. Separate PPO checks. |
| Climate-aware HVAC scheduling | T05, A05–A06 | Risk vs fixed heating, margin, combined schedule and gain-only holdout |
| Geometry-aware control and CMA-ES calibration | M04–M05, T06, F03 | fig:flow, online and offline paths, calibrated controller and extension |
| Results and limitations | A01–A10, T01–T06 | tab:monthly and tab:negative, lower J and candidate-minus-reference percentages. fig:phoenix cumulative reward, higher is better. |
| Appendix A and B | F03, M05, T06 | tab:parameters, all 20 coordinates and units. Evaluation and reproduction. |
| Appendix C and D | T01–T05, A03–A07, F01–F03, S02 | Overlap, model and climate rows, electricity and gas in USD, comfort penalty and traceable artifact mapping |

All monthly comparisons use 8,640 steps with pair IDs in text or appendix. The 1,440-step residual screen and 2,880-step scheduling sweep stay separate. Both calibration and scheduling receipts remain pending. Use course rules in the earlier handoff wherever unchanged.
