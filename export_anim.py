"""Export two runs near the merge as compact animation data (anim_data.json).

    python export_anim.py outputs/lcold_nobrake_seed1_dt0.1 outputs/lc_nobrake_seed1_dt0.1

The first folder is drawn as the "old rule" panel, the second as "gap-seeking".
One frame per logged second between --t0 and --t1, vehicles between --x0 and --x1.
Each vehicle is 4 bytes (little-endian):
    uint16  (x - x0) * 10           position in decimetres from the window start
    uint8   speed in km/h
    uint8   bits 0-1 lane (0 = L, 1 = R, 2 = ramp), bit 2 truck,
            bits 4-7 lane-change progress 0..15 (only while merging from the ramp)
"""
import argparse
import base64
import json
import os

import numpy as np
import pandas as pd
import yaml


def load(folder, x0, x1, t0, t1):
    tr = pd.read_csv(os.path.join(folder, "truth.csv.gz"))
    cfg = yaml.safe_load(open(os.path.join(folder, "config_used.yaml")))
    tau = cfg["merge"].get("lc_duration_s", 0.0)
    tr = tr[(tr.time_s >= t0) & (tr.time_s <= t1) & (tr.position_m >= x0) & (tr.position_m < x1)]
    tr = tr[np.isclose(tr.time_s, tr.time_s.round())]
    lane = tr.lane_id.map({"L": 0, "R": 1, "ramp": 2}).to_numpy()
    flag = lane + 4 * (tr.vehicle_type == "truck").to_numpy()
    if tau > 0 and "lc_left_s" in tr:
        prog = np.clip(np.round(15 * (1 - tr.lc_left_s.to_numpy() / tau)), 0, 15).astype(int)
        merging = (lane == 1) & (tr.lc_left_s.to_numpy() > 0)
        flag = flag + 16 * np.where(merging, prog, 15)
    else:
        flag = flag + 16 * 15
    rec = np.zeros(len(tr), dtype=[("x", "<u2"), ("v", "u1"), ("f", "u1")])
    rec["x"] = np.round((tr.position_m.to_numpy() - x0) * 10)
    rec["v"] = np.clip(np.round(tr.speed_mps.to_numpy() * 3.6), 0, 255)
    rec["f"] = flag
    t = tr.time_s.round().astype(int).to_numpy()
    order = np.argsort(t, kind="stable")
    rec, t = rec[order], t[order]
    counts = np.bincount(t - t0, minlength=t1 - t0 + 1).tolist()
    return dict(data=base64.b64encode(rec.tobytes()).decode(), counts=counts), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--x0", type=float, default=6800)
    ap.add_argument("--x1", type=float, default=8700)
    ap.add_argument("--t0", type=int, default=1200)
    ap.add_argument("--t1", type=int, default=5400)
    ap.add_argument("--out", default="outputs/anim_data.json")
    a = ap.parse_args()
    old, cfg = load(a.old, a.x0, a.x1, a.t0, a.t1)
    new, _ = load(a.new, a.x0, a.x1, a.t0, a.t1)
    g = cfg["geometry"]
    meta = dict(x0=a.x0, x1=a.x1, t0=a.t0, t1=a.t1, merge0=g["merge_start_m"], merge1=g["merge_end_m"],
                ramp0=g["merge_start_m"] - g["ramp_storage_m"])
    json.dump(dict(meta=meta, runs=dict(old=old, new=new)), open(a.out, "w"))
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
