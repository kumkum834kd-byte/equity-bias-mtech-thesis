# Ethics and Disclaimers

## Plain-language disclaimer (mandatory in every public artifact)

> **This work is academic research, not investment advice.**
>
> The bias diagnostics and mitigation pipeline in this repository are research tools. Outputs from these tools, including any backtest performance numbers, signal recommendations, or risk estimates, are produced for academic study under specific assumptions documented in the thesis. They do not constitute investment, financial, legal, or tax advice. Past performance, including simulated past performance, is not indicative of future results. The author and the supervising institution make no representations or warranties about the suitability of this software for any purpose, including investment decisions. Anyone considering use of this software or its outputs in connection with actual trading must consult a qualified, licensed financial professional, conduct their own due diligence, and comply with all applicable laws and regulations of their jurisdiction.

This disclaimer appears in:
- `README.md` (prominent, top of file)
- The thesis (Chapter 1 and Appendix)
- Every notebook (top cell, markdown)
- The repository's `LICENSE` file (alongside the actual license)

## Data ethics

- **Open data only.** All datasets used are public or university-licensed. No paid feeds. No scraped data that violates terms of service.
- **License attribution.** Every dataset has a `PROVENANCE.md` documenting its license. Where attribution is required (e.g., CC-BY), the thesis acknowledges it.
- **No personally identifiable information.** The project uses only aggregate market data and public corporate filings; no individual investor data.
- **No private corporate information.** All filings used are post-public-release.

## Use of LLM assistance

- If LLMs are used during the project (for code drafting, literature search, paraphrasing), this is disclosed in the thesis acknowledgements and in the `NOTES.md` log.
- Specifically: prompts that materially shaped the thesis's structure or methodology are documented.
- LLM-generated text that appears in the thesis is human-reviewed line-by-line before submission.
- No citation fabrication. Every citation has a verifiable source (see `LITERATURE_REVIEW.md`).

## Authorship

The thesis is the student's individual work. The supervisor's role is:
- Framing the project at a high level (selected topic + linkage to broader research themes).
- Reviewing drafts and providing feedback.
- Suggesting reading, methodological patterns, and literature pointers.
- Not: writing code, running experiments, writing thesis text.

The supervisor is co-author *only* on derivative publications (e.g., a workshop paper), if produced, and only with active co-author contributions to those derivative documents.

## Regulatory context

The thesis discusses regulatory motivations for audit trails (MAS FEAT, EBA, SEBI). However:

- **The thesis does not claim regulatory compliance for any system.**
- **The thesis does not provide legal interpretation of regulations.**
- The role of these regulatory references is purely motivational — to establish *why* auditable equity ML matters as an academic problem.

## Reproducibility ethics

A research artifact that cannot be reproduced is, by definition, not science. The project's reproducibility commitments:

- All code is open-sourced with permissive license.
- All experiments run from a single `make all` command on the documented hardware.
- All random seeds are fixed and documented.
- Data acquisition scripts are committed; the resulting data may not be redistributed (license-dependent) but can be re-acquired.
- All numerical claims in the thesis cite the run-output file that produced them.

## Bias-of-the-researcher disclosure

The thesis acknowledges that the researcher is not bias-free either. Sources of researcher bias that should be acknowledged:

- **Confirmation bias.** The researcher may unconsciously favor analyses that support a chosen narrative. Mitigation: hostile-audit checklist before reporting any result.
- **Survivor / selection bias in literature.** The published literature reflects publication bias (positive results). Mitigation: explicit "what doesn't work" subsection in each case study.
- **Hindsight bias in market analysis.** It is easy in retrospect to "explain" market regimes; this should not be confused with predictive power. Mitigation: walk-forward analysis, no in-sample story-fitting.

## What this thesis is NOT

The thesis is sometimes mistaken for things it is not. Be clear:

- **Not a profitable trading system.** Bias-mitigation is the contribution. Alpha is a byproduct, not a goal.
- **Not a market-efficiency claim.** The thesis does not claim markets are efficient or inefficient. It claims that *naive ML pipelines overstate apparent inefficiencies*.
- **Not a fairness-in-ML thesis.** Algorithmic fairness is referenced (Hardt 2016, Mehrabi survey) but the project's "fairness" is coverage-across-buckets, not group-fairness in the protected-class sense.
- **Not a regulatory-compliance toolkit.** Audit trails support auditability; certification is a separate process performed by qualified parties.

## When to refuse / abstain

If during the project an analysis suggests a specific tradeable strategy with apparent strong returns:

- The thesis presents the analysis as bias-mitigation evidence, not as a trading recommendation.
- The thesis does not publish actionable signals.
- If the supervisor and student agree the result is genuinely interesting, the appropriate next step is a follow-up academic study (not deployment).

## When to consult the supervisor

- Any time the work approaches a regulatory or legal question (data licensing, securities laws, public disclosure).
- Any time a result feels "too good to be true."
- Before publishing any artifact that could be construed as investment advice.
- Before integrating with any live-trading API (even paper-trading).
