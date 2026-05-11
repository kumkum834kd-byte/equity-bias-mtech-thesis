# Bias in Equity Decision Systems — M.Tech Thesis Workspace

> **DISCLAIMER:** This work is academic research, not investment advice. See `ETHICS_AND_DISCLAIMERS.md`.

## What this project is

An M.Tech thesis on **detecting and mitigating bias in machine-learning-based equity decision systems** — research screens, signal generation, portfolio construction, risk controls.

The deliverables:
- A Python diagnostic package that detects 7 specific bias types in equity-ML pipelines.
- A bias-aware mitigation pipeline (time-aware CV + diverse ensemble + per-sector conformal calibration + audit trail).
- Three case studies (US large-cap, India large-cap, small-cap).
- A thesis.

## Quick links for Claude Code

If you are a Claude Code instance picking up this project, **start with `CLAUDE.md`** which has the full briefing. The reading order is:

1. `CLAUDE.md` — agent briefing, project scope, hard constraints
2. `WORK_PLAN.md` — 12-month month-by-month plan
3. `THESIS_OUTLINE.md` — chapter structure of the final thesis
4. `BIAS_DIAGNOSTICS_SPEC.md` — spec for the 7 diagnostics (main contribution)
5. `MITIGATION_DESIGN.md` — design of the mitigation pipeline
6. `DATASETS.md` — accessible data sources, provenance discipline
7. `LITERATURE_REVIEW.md` — starter reading list
8. `IMPLEMENTATION_GUIDE.md` — code layout, dependencies, conventions
9. `EVALUATION_PROTOCOL.md` — how success is measured per deliverable
10. `ETHICS_AND_DISCLAIMERS.md` — disclaimers, data ethics, authorship

## Quick links for the human reader

If you are the student starting this project:

1. Read `CLAUDE.md` and `WORK_PLAN.md` in full.
2. Set up the environment per `IMPLEMENTATION_GUIDE.md`.
3. Run the Month 1 smoke test: `make smoke` (after running `make data` for a small subset).
4. Begin literature reading (2 papers/week) per `LITERATURE_REVIEW.md`.

## Status

| Phase | Status |
|---|---|
| Project scaffolded | done |
| Month 1: foundations | not started |
| Month 2–4: diagnostics | not started |
| Month 5–7: mitigation | not started |
| Month 8–10: case studies | not started |
| Month 11–12: writing | not started |

Update this table as work progresses.

## Repository structure

```
mtech_project_equity_bias/
├── CLAUDE.md                       ← agent briefing
├── WORK_PLAN.md                    ← master plan
├── THESIS_OUTLINE.md
├── BIAS_DIAGNOSTICS_SPEC.md
├── MITIGATION_DESIGN.md
├── DATASETS.md
├── LITERATURE_REVIEW.md
├── IMPLEMENTATION_GUIDE.md
├── EVALUATION_PROTOCOL.md
├── ETHICS_AND_DISCLAIMERS.md
├── README.md                       ← this file
├── pyproject.toml                  ← (to be created)
├── Makefile                        ← (to be created)
├── equity_bias_diagnostics/        ← (package, to be created)
├── equity_bias_mitigation/         ← (package, to be created)
├── tests/                          ← (to be created)
├── notebooks/                      ← (to be created)
├── case_study_us/                  ← (to be created)
├── case_study_india/               ← (to be created)
├── case_study_smallcap/            ← (to be created)
├── data/                           ← (git-ignored)
└── thesis/                         ← (LaTeX, to be created)
```

The packages, tests, notebooks, and case studies do not exist yet — they are created during the project per `WORK_PLAN.md`.

## Citation

If this project produces a workshop paper or thesis, a `CITATION.cff` will be added before public release. Until then, please cite this repository's URL and access date.

## License

To be decided at the public-release stage (Month 12). Default plan: MIT or Apache-2.0.

## Acknowledgements

- M.Tech program for the problem-statement template (Annexure-I).
- Supervisor's broader research program for methodological patterns adapted in this project (per-group conformal calibration, audit-trail logging, intervention-consistency checks). See `MITIGATION_DESIGN.md` for cross-references.

## Contact

Student: (to be filled by the student)
Supervisor: (to be filled by the student)
