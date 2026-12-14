# Source materials for the Smart Buildings final report

This workspace covers `INT3405E2_24`, snapshots `viet@e8e0aad1` and `origin/cuong@fe2f8c35`, local results, and three attachments. The role workflow, evidence ledger, and submission log draw on [the ML_SBC example](https://github.com/tuandq2056/ML_SBC/commit/9f6ed499360df40b5a8f7a91bbd9a0807c785e55). The underlying research claims and scores come from this project's evidence.

**The selected artifact is `new-version-9.ipynb`. Its four code cells match V8-Cloud on `cuong`.** The team confirms 0.00931 for the selected notebook. The submission record is still needed to verify the scored version and leaderboard split. [Evidence ledger](evidence_ledger.md#artifact-cuối-và-định-danh-phiên-bản) · [Submission log](submissions.csv)

| File | Use |
|---|---|
| [Shared rules](AGENTS.md) | Mandatory evidence, metrics, attribution, and handoff rules for every role |
| [Academic style](academic_style.md) | NeurIPS 2026 format, English prose, tables, citations, and rendered-PDF checks |
| [Role index](roles.md) | Assignment prompt and five separate role specifications |
| [Evidence ledger](evidence_ledger.md) | Provenance, method, matched comparisons, and limitations |
| [Evidence inventory](evidence_inventory.csv) and [Rollout metrics](rollout_metrics.csv) | Paths, hashes, step counts, and data checks |
| [Sources](sources.md) | Public baseline attribution and primary references |
| [Contributions](contributions.md) | Commit evidence and author information for team confirmation |
| [Outline](outline.md) | Research questions and section plan |

Start with [the role index](roles.md). Use its assignment prompt and follow the assigned role's mandatory checks before handing off the work. The workflow documents are in English. Source summaries and the current working outline can retain their original language.

## Evidence to confirm before release

1. **Kaggle receipt for the selected artifact.** Supply the notebook URL and version, submission ID, score, split, and time so the reported 0.00931 can be matched to the submitted code.
2. **Course rubric.** Provide the official grading rubric or assignment instructions. The previously shared Google Docs link is a project-report reference, and the course requirements have yet to be checked. [Google Docs report reference](https://docs.google.com/document/d/1b9iR-gDtfwjwuuPK61qdzuwmSKjpUIRXtKGzsGpABv4/edit?tab=t.0#heading=h.5x42u6aykwz7)
3. **CMA-ES provenance.** If the report needs a reconstruction of the two training runs, provide their actual fitness and validation histories, launch settings, seeds, and selected checkpoints. The existing trainer and notebook payloads already support the method description and inference identity.
4. **Attribution.** Confirm team identities and contributions, and provide the public URL and version of the nmindui notebook if available.

Both result directories contain Git-ignored working data. This workspace keeps an index and summary measurements for a clone on another machine. For a deeper audit, retrieve the original logs from the machine that ran them and match their hashes to the inventory.
