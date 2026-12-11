"""Flow-density diagram from the detectors, compared with IDM theory.

Usage: python fd_plot.py outputs/val_textbook_seed1_dt0.1
Each dot is one detector interval in the right lane: flow q = count / interval,
density k = q / mean speed (the usual way to estimate density from point detectors).
The line is the IDM equilibrium (steady-state) curve, Eq. 7 in the report.
Saves fd.png in the run folder.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from sim.models import idm_equilibrium_gap

run = sys.argv[1] if len(sys.argv) > 1 else "outputs/val_textbook_seed1_dt0.1"
with open(os.path.join(run, "config_used.yaml")) as f:
    cfg = yaml.safe_load(f)
obs = pd.read_csv(os.path.join(run, "observations.csv"))
I = cfg["detectors"]["interval_s"]

fig, ax = plt.subplots(figsize=(7, 4.5))
merge = cfg["geometry"]["merge_start_m"]
for st, xd in cfg["detectors"]["stations"].items():
    d = obs[(obs.sensor_id == f"{st}_R") & (obs["count"] > 0)]
    q = d["count"] * 3600 / I                       # veh/h
    k = q / (d.mean_speed_mps * 3.6)                # veh/km
    ax.scatter(k, q, s=10, label=f"{st} ({(xd - merge) / 1000:+.0f} km from merge)")

c = cfg["vehicles"]["car"]
T = (c["T_min"] + c["T_max"]) / 2
v = np.linspace(0.1, c["v0_mean"] - 0.01, 500)
spacing = idm_equilibrium_gap(v, c["v0_mean"], T, c["s0"]) + c["length"]
q_th, k_th = v / spacing * 3600, 1000 / spacing
ax.plot(k_th, q_th, "k-", lw=1.2, label=f"IDM equilibrium (max {q_th.max():.0f} veh/h)")

ax.set_xlabel("Density (veh/km)")
ax.set_ylabel("Flow (veh/h/lane)")
ax.set_title(f"{cfg['scenario_id']}: right lane, {I} s detector data")
ax.set_xlim(0, 150)
ax.legend(fontsize=8)
fig.savefig(os.path.join(run, "fd.png"), dpi=130, bbox_inches="tight")
print(f"Saved {run}/fd.png")
