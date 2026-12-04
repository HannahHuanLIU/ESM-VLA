"""Recompute published counts from minimal archived trial-log projections."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data/results'

def rows(name):
    return [json.loads(s) for s in (ROOT/f'{name}.jsonl').read_text().splitlines() if s.strip()]

def summary(values):
    errs = [r['place_err']*100 for r in values if r.get('place_err') is not None]
    return {'compliant':sum(bool(r['success_score']) for r in values),
            'trials':len(values),'median_planar_error_cm':statistics.median(errs) if errs else None}

if __name__ == '__main__':
    grouped = defaultdict(list)
    main = rows('main')
    assert len(main) == 345
    for r in main: grouped[f"{r['method']}/{r['task']}"].append(r)
    result = {'main':{k:summary(v) for k,v in sorted(grouped.items())},
              'note':'T5 uses stage predicates; ordinary outcomes use planar endpoints.'}
    for name in ('heldout','rq2_fixed','rq2_rr','learned_geo','learned_text','learned_geo_A','learned_text_A'):
        subset = rows(name)
        result[name] = summary(subset)
        if name.startswith('rq2_'):
            result[name]['candidate_differs'] = sum(bool(r['candidate_differs']) for r in subset)
            result[name]['actual_binding_changes'] = sum(r['initial_bound_event'] != r['final_bound_event'] for r in subset)
    print(json.dumps(result,indent=2))
