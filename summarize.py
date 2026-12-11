"""Summarise every run in outputs/ into one table, then average per scenario.

Usage: python summarize.py
Run the scenarios first, for example:
    python run_seeds.py configs/rev_nobrake.yaml configs/rev_baseline.yaml configs/rev_peak_brake.yaml --seeds 5
Writes outputs/summary.csv (one row per run) and outputs/summary_by_scenario.csv
(mean, min and max over seeds for each scenario).
"""
import glob
import os
import re

import pandas as pd
import yaml

SLOW_KMH = 30               # a right-lane car below this speed counts as queued


def settings(run):
    """Peak period and merge end, read from the config saved with the run.
    Older runs (before config_used.yaml existed) used the original 4 km layout."""
    path = os.path.join(run, "config_used.yaml")
    if not os.path.exists(path):
        return (900, 2700), 3250
    with open(path) as f:
        cfg = yaml.safe_load(f)
    periods = cfg["demand"]["periods"]
    peak = max(periods, key=lambda p: p[2] + p[3])          # period with the highest demand
    return (peak[0], peak[1]), cfg["geometry"]["merge_end_m"]


rows = []
for run in sorted(glob.glob("outputs/*/")):
    if not os.path.exists(os.path.join(run, "truth.csv.gz")):
        continue
    peak, merge_end = settings(run)
    truth = pd.read_csv(os.path.join(run, "truth.csv.gz"))
    trips = pd.read_csv(os.path.join(run, "trips.csv"))
    obs = pd.read_csv(os.path.join(run, "observations.csv"))

    queued = truth[(truth.lane_id == "R") & (truth.position_m < merge_end)
                   & (truth.speed_mps < SLOW_KMH / 3.6)].groupby("time_s").size()
    on_ramp = truth[truth.lane_id == "ramp"].groupby("time_s").size()
    d2 = obs[(obs.sensor_id == "D2_R") & (obs.interval_start_s >= peak[0]) & (obs.interval_start_s < peak[1])]
    interval = obs.interval_end_s.iloc[0] - obs.interval_start_s.iloc[0]

    name = os.path.basename(os.path.normpath(run))
    rows.append({
        "run": name,
        "scenario": re.sub(r"_seed\d+_dt[\d.]+$", "", name),
        "mean_travel_time_s": round((trips.exit_s - trips.arrival_s).mean()),
        "max_queued_right_lane": int(queued.max()) if len(queued) else 0,
        "max_on_ramp": int(on_ramp.max()) if len(on_ramp) else 0,
        "D2_right_peak_flow_vph": round(d2["count"].mean() * 3600 / interval),
    })

table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv("outputs/summary.csv", index=False)

metrics = [c for c in table.columns if c not in ("run", "scenario")]
by = table.groupby("scenario")[metrics].agg(["mean", "min", "max"]).round(0)
by.insert(0, ("n_runs", ""), table.groupby("scenario").size())
print("\nPer scenario (mean, min, max over seeds):")
print(by.to_string())
by.to_csv("outputs/summary_by_scenario.csv")
print("\nSaved outputs/summary.csv and outputs/summary_by_scenario.csv")
