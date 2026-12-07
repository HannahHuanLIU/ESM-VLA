# ESM-VLA

**Event-Linked Spatial Memory for Hierarchical Robot Manipulation in Simulation**

Research code for an event-linked object-version memory, instruction-conditioned
historical reference resolution, subtask reference binding, and geometric goal
compilation. The implementation includes a shared waypoint executor and a separate,
exploratory diffusion-policy pilot in ManiSkill/SAPIEN.

Authors: Huan Liu, Yuxiao Li, and Xueer Wang.
This repository accompanies a manuscript in preparation; no publication acceptance
or external benchmark ranking is claimed.

## What Is Implemented

- Persistent object tracks and append-only pre/post versions linked by relocation events.
- Structured queries over object, event ordinal, pre/post side and absolute/relative mode.
- Query-time reference binding: after A -> B -> C, a new move C -> E does not silently
  replace the originally selected pre-state B with C.
- Absolute target and translation-relative goal compilation.
- Simulation tasks T1, T2, T4, T5 and a reactive control; T3 is not evaluated.
- A waypoint mechanism study and an exploratory conditional diffusion-policy study.

The implementation is inspired by spatial memory and hierarchical manipulation work.
It does not integrate the complete DAAAM system or reproduce HSC-VLA's bimanual model.

## Recorded Simulation Frames

![Recorded simulator frames: initial and post-execution states for T1, T2, T4, T5 and the reactive control](docs/images/fig4_simulator_frames.png)

**Recorded simulator frames (paper Figure 4).** Initial states are shown above
post-execution states for T1 (initial-state restoration), T2 (event-specific
restoration), T4 (relative spatial relations), T5 (scripted stages), and the
reactive control. These are representative frames from the supplied figure-generation
runs, rather than a matched comparison across methods. T5 uses a supplied stage
sequence; the occlusion/identity task T3 was not run.

## Recorded Results and Scope

| Method | T1 | T2 | T4 | T5 (stage diagnostic) | Reactive |
| --- | --- | --- | --- | --- | --- |
| S0 | 0/10 | 0/40 | 0/40 | 0/15 | 9/10 |
| S1 | 10/10 | 16/40 | 5/40 | 10/15 | 9/10 |
| S2 | 10/10 | 40/40 | 25/40 | 10/15 | 9/10 |

![Recorded final planar endpoint errors for S0, S1 and S2 on T2 and T4](docs/images/fig5_endpoint_errors.png)

**Recorded endpoint errors (paper Figure 5).** Each point is one recorded trial;
each task has 40 trials per method organized into 20 two-branch history groups.
Black bars show medians, and the dashed line marks the 3.5 cm compliance threshold.
The plot includes every recorded endpoint, not only compliant trials; horizontal
jitter only separates overlapping points. These measurements concern planar
endpoints, rather than independently verified stable placement.

Ordinary-task outcomes measure final **planar endpoint compliance at 3.5 cm**, not
independently verified released, stable placement. T5 has separate stage-local
predicates. The binding diagnostic gives 10/12 with retention versus 0/12 with
re-resolution of the same parsed query; no second LLM call is made.

Full-horizon learned variants give 0/20. A reduced-horizon study initialized with
a scripted grasp gives 9/20 for numerical conditioning versus 1/20 for the implemented
hashed-text interface. This is an exploratory single-training-run pilot using branch 0,
not an end-to-end historical-disambiguation benchmark or a general comparison to
pretrained language-conditioned policies.

Important limitations include renderer instance masks and annotated executable-object
selection; differing prompts and retrieval interfaces; method-dependent process-hash
seeding; a text encoder whose process-hash consistency needs checking; and a signed
X-motion preflight check requiring correction. See [the implementation notes](docs/REPRODUCIBILITY.md).

### Event-detector threshold sensitivity

We additionally evaluated the released `EventDetector` on seven labeled synthetic
1-D motion scenarios, with 100 deterministic noise seeds per scenario and a 3x3x3
grid around the manuscript thresholds (move start, settling, minimum displacement).
At 12/3.5/20 mm, it detected 797 of 800 labeled relocations, missed three, and
produced no spurious events in this synthetic suite. Raising the minimum displacement
threshold to 30 mm yielded 143 missed events out of 800. These are module-level
synthetic diagnostics, not error rates on the original simulator trials; the archived
trial logs do not contain per-frame tracked positions. The script and outputs are in
[`analysis/event_threshold_sensitivity.py`](analysis/event_threshold_sensitivity.py)
and [`data/threshold_sensitivity/`](data/threshold_sensitivity/). Reproduce it from
this repository root with:

```bash
python analysis/event_threshold_sensitivity.py --out data/threshold_sensitivity
```

The script uses the released detector implementation under `src/esm_vla/memory/store.py`;
NumPy is required. The CSV contains 18,900 setting/scenario/seed rows.

## Lightweight Setup and Checks

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pytest tests/test_memory.py -q -k "not runtime_never_reads_ground_truth_fields"
python scripts/audit_recorded_results.py
```

The first six contract tests require NumPy. The seventh test imports the simulation
session and requires PyTorch. Neither these checks nor result summarization runs a
GPU simulator or training job.

## GPU Simulation

The supplied experiment snapshot records Linux x86_64, Python 3.12, RTX 4090 24 GB,
PyTorch 2.7.0, torchvision 0.22.0, ManiSkill 3.0.1 and SAPIEN 3.0.3.
Install a compatible CUDA-enabled PyTorch build for the machine first, then:

```bash
python -m pip install -r requirements-sim.txt
python -m pip install --no-deps -e .
python scripts/sim_preflight.py --out runs/sim/preflight
python -m pytest tests/ -q
python scripts/sim_build_conditions.py --out runs/sim/formal/conditions
python scripts/sim_eval.py --tasks T1,T2,T4,T5,Reactive --methods S0,S1,S2 --tag main
```

The live semantic planner requires `DASHSCOPE_API_KEY` in the environment. Use a
service endpoint/model that you are authorized to access; inspect `LLMPlanner` in
`src/esm_vla/planning/planner.py` for configurable arguments. The recorded default
served identifier is an endpoint configuration, not a verified upstream checkpoint.
Never commit API keys or planner caches. Inspect preflight output rather than
assuming that every check has passed.

Example reduced-horizon learning commands (requires collecting demonstrations):

```bash
python scripts/sim_learned.py collect --n 640 --short --study runs/sim/short
python scripts/sim_learned.py train --variant geo --iters 4000 --backbone resnet2 --short --out-suffix _A --study runs/sim/short
python scripts/sim_learned.py eval --variant geo --n 20 --refresh 30 --ta 2 --short --out-suffix _A --study runs/sim/short
```

These commands document the released CLI; a fresh-machine GPU reproduction has
not been performed as part of repository preparation. Initial simulator/model
asset downloads may be required. Model and simulator asset licenses remain separate.

## Repository Layout

```text
src/esm_vla/      memory, planning, perception, policies, protocol and rollout
scripts/         condition generation, evaluation, learning and offline summaries
tests/           memory/resolution/binding/compiler contract tests
analysis/        original exploratory diagnostics, not required for the main CLI
data/results/    eight minimal projections of recorded trial logs
docs/            evidence scope and known reproducibility limitations
environment/     portable portion of the recorded freeze and source provenance
```

The code snapshot is unchanged from the supplied experiment source. The public
result projections retain numeric values and condition identifiers, omitting
prompts, caches and workstation paths. Checkpoints, demonstration arrays, unpublished
paper files and third-party artwork are not included in this initial code release.
The offline summary can be reproduced from the included result projections; training
and simulator results require a separate run and are not guaranteed bitwise identical.

## License

Project code and included numerical projections are released under the [MIT License](LICENSE).
Dependencies, pretrained weights and simulator assets retain their own licenses.
