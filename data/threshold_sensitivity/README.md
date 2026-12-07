# Event detector threshold sensitivity

This is a module-level synthetic diagnostic, not a replay of original simulator trials. It evaluates the released `EventDetector` implementation on seven labeled one-dimensional motion scenarios with 100 deterministic noise seeds per scenario and a 3 x 3 x 3 threshold grid. The CSV contains 18,900 trial-setting rows; `summary.json` aggregates each of the 27 settings.

At the implemented 12/3.5/20 mm setting (move-start / settling / minimum displacement), the detector emitted 797 of 800 labeled relocation events, missed 3, and emitted no spurious events. Median confirmation delay was six observation updates. These counts describe only the generated trajectories. Original experiment logs lack per-frame tracked positions and event-level ground truth, so this analysis cannot estimate missed/spurious-event rates in those trials or validate perception and tracking.

Reproduce from the repository root:

```bash
python analysis/event_threshold_sensitivity.py --out data/threshold_sensitivity
```
