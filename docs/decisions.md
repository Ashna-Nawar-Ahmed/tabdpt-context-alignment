# Implementation decisions, 2026-11-23

- User confirmed no shared Git repository exists; use the handoff's proposed tree.
- This archive contains Ashna's CPU components and a proposed shared contract.
  It does not create a remote repository, submit jobs, or modify Nawshin's files.
- Train/val/test = 60/20/20, split seed 42; mask seeds 0/1/2; k=5 are explicit
  defaults for review, not newly claimed research findings or paper settings.
- Alignment mask = combined natural + synthetic, saved before imputation.
- No synthetic hiding of naturally missing cells; no all-missing query outputs.
- Dependencies are pinned for this CPU starter, tested under Python 3.12.14.
  The official TabDPT v1.1 environment may need different pins. Nawshin should
  audit compatibility before a shared environment is locked; rerun these tests
  after any dependency changes. Keep development environments separate until then.
- No feature importance learner, backbone, retrieval or M0–M4 implementation is
  added; those await the agreed adapter/integration steps.
- Scope expansion is still pending; do not silently omit the instructor's fourth
  requirement from the final study. Decide after the first working model merge.
- Evidence for related-work distinctions below is the supplied instructor feedback
  and handoff. These sources were not re-audited from full papers in this coding step.
