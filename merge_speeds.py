"""Diagnose the merge: how fast, and where in the zone, do ramp vehicles merge?

Hypothesis to check: ramp vehicles slow almost to a stop near the end of the
merge zone before they merge, so the new follower on the main road must brake,
which lowers the discharge flow at the merge.

Usage (after running the scenario; runs made before this script existed have
no merges.csv, so rerun them first):
    python merge_speeds.py                              # rev_nobrake, seeds 1-10
    python merge_speeds.py --scenario rev_nobrake --seeds 5

Outputs in outputs/merges/:
    merge_summary.csv       one row per period: counts, speeds, positions, braking
    merge_diagnostics.png   merge speed, merge position, speed gap to the follower
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

SLOW_KMH = 18           # "almost stopped": below 18 km/h (5 m/s)
END_ZONE_M = 30         # "at the end": in the last 30 m of the merge zone
HARD_BRAKE = -2.0       # follower must brake harder than 2 m/s^2


def load(scenario, seeds):
    frames, cfg = [], None
    for seed in range(1, seeds + 1):
        run = f"outputs/{scenario}_seed{seed}_dt0.1"
        path = os.path.join(run, "merges.csv")
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}: rerun  python run.py configs/{scenario}.yaml --seed {seed}")
        df = pd.read_csv(path)
        df["seed"] = seed
        frames.append(df)
        if cfg is None:
            with open(os.path.join(run, "config_used.yaml")) as f:
                cfg = yaml.safe_load(f)
    return pd.concat(frames), cfg


def label_periods(df, cfg):
    periods = cfg["demand"]["periods"]
    peak = max(periods, key=lambda p: p[2] + p[3])
    names = []
    for t in df.time_s:
        if t < peak[0]:
            names.append("1 off-peak")
        elif t < peak[1]:
            names.append("2 peak")
        else:
            names.append("3 recovery")
    df["period"] = names
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="rev_nobrake")
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    os.makedirs("outputs/merges", exist_ok=True)

    df, cfg = load(args.scenario, args.seeds)
    df = label_periods(df, cfg)
    zone = cfg["geometry"]["merge_end_m"] - cfg["geometry"]["merge_start_m"]
    df["ramp_kmh"] = df.ramp_speed_mps * 3.6
    df["follower_minus_ramp_kmh"] = (df.follower_speed_mps - df.ramp_speed_mps) * 3.6

    # --- summary per period ---
    rows = []
    for period, d in df.groupby("period"):
        rows.append({
            "period": period,
            "merges_per_run": round(len(d) / args.seeds),
            "median_merge_speed_kmh": round(d.ramp_kmh.median(), 1),
            "share_below_18kmh_pct": round(100 * (d.ramp_kmh < SLOW_KMH).mean()),
            "share_last_30m_pct": round(100 * (d.pos_in_zone_m > zone - END_ZONE_M).mean()),
            "median_follower_minus_ramp_kmh": round(d.follower_minus_ramp_kmh.median(), 1),
            "share_follower_brakes_hard_pct": round(100 * (d.follower_accel_mps2 < HARD_BRAKE).mean()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv("outputs/merges/merge_summary.csv", index=False)
    print(f"Merges in {args.scenario}, {args.seeds} seeds:")
    print(summary.to_string(index=False))

    # --- figure: three panels ---
    colors = {"1 off-peak": "#2F6FB0", "2 peak": "#D9822B", "3 recovery": "#7A7A7A"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for period, d in df.groupby("period"):
        kw = dict(alpha=0.55, color=colors[period], label=period[2:])
        axes[0].hist(d.ramp_kmh, bins=np.arange(0, 111, 5), density=True, **kw)
        axes[1].hist(d.pos_in_zone_m, bins=np.arange(0, zone + 1, 10), density=True, **kw)
        axes[2].hist(d.follower_minus_ramp_kmh.dropna(), bins=np.arange(-40, 101, 5), density=True, **kw)
    axes[0].axvline(SLOW_KMH, color="k", ls=":", lw=0.8)
    axes[0].set_xlabel("Ramp vehicle speed when it merges (km/h)")
    axes[1].set_xlabel(f"Position in the merge zone (m, 0 = start, {zone} = end)")
    axes[2].set_xlabel("New follower speed minus ramp speed (km/h)")
    for ax in axes:
        ax.set_ylabel("Share of merges (density)")
        ax.legend(fontsize=8)
    fig.suptitle(f"{args.scenario}: how ramp vehicles merge ({args.seeds} seeds)")
    fig.savefig("outputs/merges/merge_diagnostics.png", dpi=130, bbox_inches="tight")
    print("Saved outputs/merges/merge_summary.csv and merge_diagnostics.png")


if __name__ == "__main__":
    main()
