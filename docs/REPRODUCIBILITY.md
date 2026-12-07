# Reproducibility and Evidence Scope

This release preserves the supplied 2026-12-04 code snapshot. Publication preparation
does not silently change the algorithms used to obtain the archived measurements.

## Scoring

For T1, T2, T4, Reactive and learned evaluations, `success_score` is the recorded
final planar-error threshold outcome (3.5 cm). It does not require independent
measurement of release, final height or stability. T5 requires recorded stage-local
conditions and does not jointly recheck all predicates at the final state.

## Experimental Controls

- S0 hides history from the planner, but the tracker still maintains state.
- S1 and S2 use different prompts/access interfaces. T4 also differs in geometric
  compilation. This is not a fully isolated intervention on indexing alone.
- T5 uses a supplied sequence; both historical variants use event resolution in its
  restoration stage. It cannot establish autonomous decomposition superiority.
- Nominal final layouts are paired by the generator; exact equality of realized
  images, robot states and noise across methods is not established.
- The perturbation comparison uses one parsed query. A changed candidate is distinct
  from a changed retained binding. The result projections include both event IDs.

## Known Implementation Issues

- Reset seeds depend on `abs(hash(run_id))`; the run identifier includes method.
  Python process hash randomization limits deterministic/matched reproduction.
- The hashed-text encoder also needs train/evaluation hash-consistency verification.
  Its features are not a pretrained language model. Input projection dimensions are
  unequal across numerical and text variants.
- The numerical policy comparison uses branch 0, one final training run per variant,
  post-pilot configuration selection and a scripted grasp in the shortened setting.
- Renderer masks and annotated object color assist perception and object selection.
- Only `relocate` events are detected; no general pick/place/stack event taxonomy is
  implemented. Relative goals are translation-only, not anchor-rotation invariant.
- The 12 mm move-start, 3.5 mm settling, and 20 mm minimum-displacement thresholds
  are implementation settings; no documented calibration/optimization record was
  available. A separate synthetic sensitivity diagnostic is provided in
  `data/threshold_sensitivity/`. It is not a replay of original trials and cannot
  establish their missed/spurious-event rates because per-frame tracks were not logged.
- Confidence is not calibrated. Internal stability defaults are not measured stability.
- A recorded preflight has a signed X-motion discrepancy and up to approximately
  1.6 cm planar back-projection error. Correct/verify these before stronger claims.
- Counterfactual diagnostics omit some rollout conditioning fields. Learned wall times
  are placeholders and must not be used as inference-latency measurements.

The original analysis scripts may contain workstation-specific paths and refer to
external demonstration/checkpoint files that are not distributed here. They are
retained as exploratory diagnostics, not claimed portable entry points.

## Provenance

`environment/provenance.json` records code file hashes and original result-log hashes.
The included logs are explicit scalar-field projections, not fabricated trials.
`environment/recorded-freeze.txt` is a historical environment record with local
Conda file-build paths omitted; it is not a cross-platform installation lockfile.

Any future corrected implementation should be tagged separately from this snapshot
and evaluated again before its outputs replace the recorded paper results.
