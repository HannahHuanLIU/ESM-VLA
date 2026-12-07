import argparse, csv, itertools, json, random, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve()
REPO=HERE.parents[1]
DEFAULT_SOURCE=REPO/"src"
if not (DEFAULT_SOURCE/"esm_vla"/"memory"/"store.py").exists():
 DEFAULT_SOURCE=REPO.parent/"ESM-VLA_source_20261204"/"src"
DEFAULT_OUT=REPO/"evidence"/"event_threshold_sensitivity"
sys.path.insert(0,str(DEFAULT_SOURCE))
from esm_vla.memory import store as M
from esm_vla.memory.store import EventDetector,MemoryStore
SEEDS=range(100); BASE=(12.0,3.5,20.0); GRID=((6.,12.,18.),(2.,3.5,5.),(10.,20.,30.))
def trace(kind,seed):
 r=random.Random(seed+193*sum(map(ord,kind)))
 c={"static_jitter":(0,[0.]*5+[r.uniform(-.0015,.0015) for _ in range(24)]),"small_relocation":(1,[0.]*5+[.004*i for i in range(1,7)]+[.024]*15),"threshold_relocation":(1,[0.]*5+[.008*i for i in range(1,6)]+[.04]*15),"normal_relocation":(1,[0.]*5+[.016*i for i in range(1,6)]+[.08]*15),"stop_and_go":(2,[0.]*5+[.015,.03,.03,.03,.045,.06,.075]+[.075]*15),"short_pause_then_move":(1,[0.]*5+[.015,.03,.045,.045,.06,.075]+[.075]*15),"repeated_relocations":(2,[0.]*5+[.02,.04,.06]+[.06]*5+[.08,.10,.12]+[.12]*15)}[kind]
 return c[0],[x+(0 if i==0 else r.gauss(0,.0006)) for i,x in enumerate(c[1])]
def detect(path,cfg):
 M.MOVE_START_THR,M.STATIC_EPS,M.SETTLE_MIN_DISP=(x/1000 for x in cfg);s=MemoryStore();d=EventDetector(s);v=s.add_version(0,[path[0],0,0],0)
 for t,x in enumerate(path):
  if t:v=s.add_version(0,[x,0,0],t)
  d.observe(t,{0:np.array([x,0,0])},{0:v})
 return s.events
def main():
 global OUT
 parser=argparse.ArgumentParser()
 parser.add_argument("--source-root",type=Path,default=DEFAULT_SOURCE)
 parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
 args=parser.parse_args()
 OUT=args.out.resolve()
 sys.path.insert(0,str(args.source_root.resolve()))
 OUT.mkdir(parents=True,exist_ok=True); kinds=("static_jitter","small_relocation","threshold_relocation","normal_relocation","stop_and_go","short_pause_then_move","repeated_relocations"); cfgs=sorted(set(itertools.product(*GRID)));rows=[]
 for cfg in cfgs:
  for kind in kinds:
   for seed in SEEDS:
    truth,path=trace(kind,seed);ev=detect(path,cfg);rows.append(dict(move_start_mm=cfg[0],static_eps_mm=cfg[1],settle_min_disp_mm=cfg[2],scenario=kind,seed=seed,true_events=truth,detected_events=len(ev),missed_events=max(0,truth-len(ev)),spurious_events=max(0,len(ev)-truth),confirmation_delay_samples=ev[0].eta-5 if ev else ""))
 with (OUT/"trial_level.csv").open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summ=[]
 for cfg in cfgs:
  g=[x for x in rows if (x["move_start_mm"],x["static_eps_mm"],x["settle_min_disp_mm"])==cfg];n=sum(x["true_events"] for x in g);miss=sum(x["missed_events"] for x in g);delay=[x["confirmation_delay_samples"] for x in g if x["confirmation_delay_samples"]!=""]
  summ.append(dict(move_start_mm=cfg[0],static_eps_mm=cfg[1],settle_min_disp_mm=cfg[2],traces=len(g),true_events=n,detected_events=sum(x["detected_events"] for x in g),missed_events=miss,miss_rate=miss/n if n else None,spurious_events=sum(x["spurious_events"] for x in g),median_confirmation_delay_samples=float(np.median(delay)) if delay else None))
 data=dict(purpose="Synthetic sensitivity diagnostic; not a replay of original T2 trials.",detector="Original ESM-VLA EventDetector implementation.",scenario_count=len(kinds),seeds_per_scenario_setting=len(SEEDS),setting_count=len(cfgs),baseline_mm=BASE,summary=summ)
 (OUT/"summary.json").write_text(json.dumps(data,indent=2),encoding="utf-8");(OUT/"README.md").write_text("# Event detector threshold sensitivity\n\nOriginal detector on seven labeled synthetic 1-D trajectories, 100 deterministic noise seeds each, and a 3x3x3 threshold grid. This module-level stress test is not a replay of original trials and cannot estimate real-trial errors or validate perception/tracking. The original logs lack per-frame tracks.\n",encoding="utf-8")
 print(json.dumps(dict(output=str(OUT),settings=len(cfgs),trial_rows=len(rows),baseline=next(x for x in summ if (x["move_start_mm"],x["static_eps_mm"],x["settle_min_disp_mm"])==BASE)),indent=2))
if __name__=="__main__":main()
