# CEE 181/281 Design Project: Freeway On-Ramp Bottleneck

## Start here

| Read | What it covers |
| --- | --- |
| [docs/00_project_overview.md](docs/00_project_overview.md) | Plain-language overview: the problem, the setting, how cars drive, results so far, key terms |
| [docs/01_progress_report.md](docs/01_progress_report.md) | What has been done, the scenario, how IDM works (with worked examples), first results, next steps |
| [docs/02_experiment_guide.md](docs/02_experiment_guide.md) | Each planned scenario, the theory behind it, predictions, and a question bank for reviews |
| [docs/03_proposal_draft.md](docs/03_proposal_draft.md) | Proposal draft (to be restructured for IR1, due Oct 23) |

**First run:**

```bash
conda create -n cee281 python=3.11 numpy pandas matplotlib pyyaml -y
conda activate cee281
python tests.py
python run.py configs/baseline.yaml      # about 30 s; plots go to outputs/
```

## Revised scenario (after IR1 feedback)

| Config | What it is |
| --- | --- |
| `configs/rev_nobrake.yaml` | 9 km road (merge at 8 km), 1 km ramp, 30-min periods (off-peak / peak / recovery), **no braking** |
| `configs/rev_baseline.yaml` | Same, one right-lane car brakes to a stop **off-peak** (15 min, 5 km) |
| `configs/rev_peak_brake.yaml` | Same, braking **during the peak** (40 min, 5 km) |
| `configs/val_textbook.yaml` | Validation: textbook IDM highway parameters, identical drivers |

```bash
python run_seeds.py configs/rev_nobrake.yaml configs/rev_baseline.yaml configs/rev_peak_brake.yaml --seeds 5
python braking_effect.py --seeds 5          # braking vs same-seed run without braking
python run.py configs/val_textbook.yaml --seed 1
python fd_plot.py outputs/val_textbook_seed1_dt0.1
```
Then open `walkthrough.ipynb` and choose Run All.

**Merge diagnostics** (each run now also writes `merges.csv`: one row per merge with
time, position in the zone, ramp speed, leader and follower speed, follower gap and
follower acceleration):
```bash
python merge_speeds.py --scenario rev_nobrake --seeds 10    # -> outputs/merges/
```

**Gap-seeking merge rule** (`merge.mode: gap_seek`; the `rev_*` configs keep the
original `stop_at_end` rule). Ramp vehicles follow the main-road vehicle ahead from
100 m before the zone and brake for the zone end only when they must.

| Config | What it is |
| --- | --- |
| `configs/gs_nobrake.yaml` | Same as `rev_nobrake`, gap-seeking merge |
| `configs/gs_baseline.yaml`, `gs_peak_brake.yaml` | Braking runs with gap-seeking merge |
| `configs/gs_gap05.yaml`, `gs_gap2.yaml` | Sensitivity: minimum merge gap 0.5 m / 2 m |
| `configs/gs_zip1.yaml`, `gs_zip3.yaml` | Sensitivity: zipper cooldown 1 s / 3 s |

```bash
python run_seeds.py configs/gs_nobrake.yaml --seeds 10
python merge_speeds.py --scenario gs_nobrake --seeds 10
python run_seeds.py configs/gs_baseline.yaml configs/gs_peak_brake.yaml --seeds 10
python braking_effect.py --seeds 10 --prefix gs             # -> outputs/braking_gs/
python run_seeds.py configs/gs_gap05.yaml configs/gs_gap2.yaml configs/gs_zip1.yaml configs/gs_zip3.yaml --seeds 10
```

Code changes: driver parameters are drawn at arrival (same seed = same drivers in every
scenario); `run.py` saves `config_used.yaml` with each run; `summarize.py` reads it and
also writes `outputs/summary_by_scenario.csv`.

---

## Simulator details

Two-lane freeway (no lane changing) with one on-ramp that merges into the
right lane. Human drivers follow IDM with random parameters; arrivals are
random (Poisson). Layers 1-3 of the verification plan, plus detectors and
a braking disturbance.

## Run

```bash
conda activate cee281            # numpy, pandas, matplotlib, pyyaml
python tests.py                  # layer-1 checks: free flow, equilibrium gap, capacity
python run.py configs/baseline.yaml            # about 30 s
python run.py configs/baseline.yaml --seed 2   # another random seed
python run.py configs/baseline.yaml --dt 0.05  # time-step sensitivity
```

Each run prints the conservation and collision checks and writes to
`outputs/<scenario>_seed<n>_dt<dt>/`:

| File | Content |
| --- | --- |
| `time_space.png` | Speed in the time-space plane per lane (main verification plot) |
| `detectors.png` | Flow and speed at D1 and D2, 30 s intervals |
| `boundary_queues.png` | Vehicles waiting to enter (unmet demand) |
| `truth.csv.gz` | Vehicle states every 1 s (simulator truth, evaluation only) |
| `observations.csv` | Detector outputs in the agreed interface format |
| `trips.csv` | Arrival and exit time per vehicle (for delay) |

## Files

| File | Owner (proposed) | What it does |
| --- | --- | --- |
| `configs/baseline.yaml` | both | Every scenario number lives here, not in code |
| `sim/models.py` | A | Car-following models; add a second model with the same signature |
| `sim/simulator.py` | A + B | Lanes, arrivals, insertion, merge, detectors, logging |
| `sim/plots.py` | B | Verification plots |
| `tests.py` | A | Model checks |

## Modelling choices to be able to explain

- **Insertion:** a vehicle enters at the speed of the last vehicle in its lane
  (capped at 25 m/s), only once the gap is at least s0 + v*T. Otherwise it
  waits at the boundary and counts as unmet demand.
- **Merge:** a ramp vehicle in the merge zone joins the right lane when
  both gaps (to its new leader and for its new follower) are at least 1 m,
  and neither it nor the new follower would need to brake harder than
  `b_safe` = 4 m/s^2 (the IDM safety criterion used in MOBIL). Zipper rule:
  each right-lane driver lets in at most one ramp car per 2 s. A ramp car
  that finds no gap brakes firmly (4 m/s^2) for the end of the zone and waits.
  Cooperative yielding exists in the code (`coop_share`) but is off: in tests
  even 15% cooperative drivers tipped the right lane into gridlock.
- **Known behaviour:** with this rule the system alternates between "mainline
  flowing, ramp full" and "ramp emptying, mainline jammed". This is what ramp
  metering is meant to smooth out, and the merge rule is a modelling
  assumption worth a sensitivity test.
- **Disturbance:** the right-lane vehicle nearest 1500 m at t = 600 s brakes
  at 3 m/s^2 to 15 m/s and holds for 5 s.
- **Known limitation:** without lane changes the left lane never congests.

## Gradual lane change (merge.lc_duration_s)

A merge takes `lc_duration_s` seconds (default 0 = instantaneous, the old behaviour,
which reproduces earlier results exactly). When the gap test passes, the car joins the
right lane at once, so the right-lane follower reacts to it, but a "ghost" copy stays in
the ramp lane until the change ends, so the ramp car behind still sees it. During the
change the merging car also follows the ramp car ahead. A change may only start if it
can finish before the zone end (x + v*tau <= merge_end).

    # 10 seeds each (run two at a time on a laptop with little memory)
    for s in 1 2 3 4 5 6 7 8 9 10; do python run.py configs/lcold_nobrake.yaml --seed $s; done
    for s in 1 2 3 4 5 6 7 8 9 10; do python run.py configs/lc_nobrake.yaml --seed $s; done
    python summarize.py

    # animation data for seed 1 (old rule vs gap-seeking, both with 3 s merges)
    python export_anim.py outputs/lcold_nobrake_seed1_dt0.1 outputs/lc_nobrake_seed1_dt0.1

`truth.csv.gz` now has a column `lc_left_s` (lane-change time left, 0 when not merging).
