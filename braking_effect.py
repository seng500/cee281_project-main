"""Measure the braking effect locally, by comparing each braking run with
the same seed run WITHOUT braking (rev_nobrake).

Why a paired run: with the same seed both runs have exactly the same
vehicles, drivers and arrival times. Before the braking they are identical,
so any speed difference afterwards is caused by the braking alone, and it
is not hidden by the much larger bottleneck queue.

Usage (after running the three rev_* configs with run_seeds.py):
    python braking_effect.py                 # seeds 1-5
    python braking_effect.py --seeds 10
    python braking_effect.py --seeds 10 --prefix gs   # gap-seeking merge rule

Outputs in outputs/braking/ (outputs/braking_gs/ for --prefix gs):
    braking_effect.csv      speed drop and duration at each distance upstream, per run
    braking_profile.png     speed drop vs distance upstream (does the wave fade or grow?)
    braking_delta_seed1.png where and when speeds changed, for seed 1
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

# scenario names are <prefix>_nobrake, <prefix>_baseline, <prefix>_peak_brake;
# --prefix rev = original merge rule, --prefix gs = gap-seeking merge rule
REFERENCE, CASES = None, None
DX, DT = 100.0, 5.0          # grid cell: 100 m x 5 s
UPSTREAM_M = 4000            # look this far upstream of the braking point
WINDOW_S = 900               # and this long after the braking starts
THRESHOLD_KMH = 5.0          # a cell counts as "affected" if it is this much slower


def speed_grid(run_dir, t_b, x_b):
    """Mean right-lane speed (km/h) in 100 m x 5 s cells around the braking event."""
    truth = pd.read_csv(os.path.join(run_dir, "truth.csv.gz"),
                        usecols=["time_s", "lane_id", "position_m", "speed_mps"])
    d = truth[(truth.lane_id == "R")
              & truth.time_s.between(t_b, t_b + WINDOW_S)
              & truth.position_m.between(x_b - UPSTREAM_M, x_b + 200)].copy()
    d["xb"] = ((d.position_m - (x_b - UPSTREAM_M)) // DX).astype(int)
    d["tb"] = ((d.time_s - t_b) // DT).astype(int)
    g = d.groupby(["xb", "tb"]).speed_mps.mean().unstack() * 3.6
    nx, nt = int((UPSTREAM_M + 200) / DX), int(WINDOW_S / DT) + 1
    return g.reindex(index=range(nx), columns=range(nt))


def analyse(case, seed):
    run = f"outputs/{case}_seed{seed}_dt0.1"
    ref = f"outputs/{REFERENCE}_seed{seed}_dt0.1"
    for r in (run, ref):
        if not os.path.exists(os.path.join(r, "truth.csv.gz")):
            raise SystemExit(f"Missing {r}: run run_seeds.py for {case} and {REFERENCE} first.")
    with open(os.path.join(run, "config_used.yaml")) as f:
        dist = yaml.safe_load(f)["disturbance"]
    t_b, x_b = dist["time_s"], dist["near_position_m"]

    delta = speed_grid(ref, t_b, x_b) - speed_grid(run, t_b, x_b)     # >0: slower because of braking
    x_centre = (x_b - UPSTREAM_M) + (np.arange(len(delta)) + 0.5) * DX
    upstream = x_b - x_centre                                           # distance upstream of braking point
    rows = []
    for i, d_up in enumerate(upstream):
        if d_up < 0:
            continue
        row = delta.iloc[i].to_numpy()
        rows.append({
            "case": case, "seed": seed, "dist_upstream_m": round(d_up),
            "max_speed_drop_kmh": np.nanmax(row) if np.isfinite(row).any() else np.nan,
            "affected_s": np.nansum(row > THRESHOLD_KMH) * DT,
        })
    return pd.DataFrame(rows), delta, (t_b, x_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--prefix", default="rev", help="rev (original merge rule) or gs (gap-seeking)")
    args = ap.parse_args()
    global REFERENCE, CASES
    REFERENCE = f"{args.prefix}_nobrake"
    CASES = {f"{args.prefix}_baseline": "Off-peak braking", f"{args.prefix}_peak_brake": "Peak braking"}
    out = "outputs/braking" if args.prefix == "rev" else f"outputs/braking_{args.prefix}"
    os.makedirs(out, exist_ok=True)

    results, grids = [], {}
    for case in CASES:
        for seed in range(1, args.seeds + 1):
            df, delta, tx = analyse(case, seed)
            results.append(df)
            if seed == 1:
                grids[case] = (delta, tx)
    res = pd.concat(results)
    res.to_csv(f"{out}/braking_effect.csv", index=False)

    # --- profile: speed drop vs distance upstream, mean and range over seeds ---
    fig, ax = plt.subplots(figsize=(8, 4))
    for case, label in CASES.items():
        s = res[res.case == case].groupby("dist_upstream_m").max_speed_drop_kmh
        m, lo, hi = s.mean(), s.min(), s.max()
        ax.plot(m.index / 1000, m.values, label=label)
        ax.fill_between(m.index / 1000, lo.values, hi.values, alpha=0.2)
    ax.axhline(THRESHOLD_KMH, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Distance upstream of the braking point (km)")
    ax.set_ylabel("Largest speed drop (km/h)")
    ax.set_title("Braking effect vs distance upstream (line = mean, band = range over seeds)")
    ax.legend()
    fig.savefig(f"{out}/braking_profile.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # --- seed 1: where and when the speed changed ---
    fig, axes = plt.subplots(1, len(grids), figsize=(12, 4), sharey=True)
    for ax, (case, (delta, (t_b, x_b))) in zip(np.atleast_1d(axes), grids.items()):
        ext = [t_b, t_b + WINDOW_S + DT, x_b - UPSTREAM_M, x_b + 200]
        im = ax.imshow(delta.to_numpy(), origin="lower", aspect="auto", extent=ext,
                       cmap="RdBu_r", vmin=-40, vmax=40)
        ax.axhline(x_b, color="k", lw=0.6, ls=":")
        ax.set_title(f"{CASES[case]} (seed 1)")
        ax.set_xlabel("Time (s)")
    np.atleast_1d(axes)[0].set_ylabel("Position (m)")
    fig.colorbar(im, ax=axes, label="Speed drop caused by braking (km/h)")
    fig.savefig(f"{out}/braking_delta_seed1.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # --- short text summary ---
    print("Braking effect (mean over seeds):")
    for case, label in CASES.items():
        s = res[res.case == case]
        reach = (s[s.max_speed_drop_kmh > THRESHOLD_KMH].groupby("seed").dist_upstream_m.max()
                 .reindex(range(1, args.seeds + 1)).fillna(0))
        near = s[s.dist_upstream_m <= 200].max_speed_drop_kmh.mean()
        far = s[s.dist_upstream_m.between(1800, 2200)].max_speed_drop_kmh.mean()
        print(f"  {label:17s} drop near the braking point {near:5.1f} km/h, 2 km upstream {far:5.1f} km/h; "
              f"felt up to {reach.mean():.0f} m upstream (range {reach.min():.0f}-{reach.max():.0f})")
    print(f"Saved {out}/braking_effect.csv, braking_profile.png, braking_delta_seed1.png")


if __name__ == "__main__":
    main()
