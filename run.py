"""Run one scenario: python run.py configs/baseline.yaml [--seed 3]"""
import argparse
import os
import time

import yaml

from sim.simulator import Simulator
from sim import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dt", type=float, default=None, help="override time step, e.g. 0.05")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.dt is not None:
        cfg["sim"]["dt_s"] = args.dt

    out = os.path.join("outputs", f"{cfg['scenario_id']}_seed{cfg['seed']}_dt{cfg['sim']['dt_s']}")
    os.makedirs(out, exist_ok=True)
    # keep the exact settings next to the results, so analysis scripts
    # (summarize.py, braking_effect.py, fd_plot.py) read geometry and timing from here
    with open(os.path.join(out, "config_used.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    t0 = time.time()
    sim = Simulator(cfg)
    res = sim.run()
    print(f"Simulated {cfg['sim']['duration_s']} s in {time.time() - t0:.1f} s wall time")

    # --- checks that must pass ---
    on_road = res["queues"]["on_road"].iloc[-1]
    print(f"Conservation: entered {sim.n_entered} = exited {sim.n_exited} + on road {on_road}"
          f"  -> {'OK' if sim.n_entered == sim.n_exited + on_road else 'FAIL'}")
    print(f"Collisions (negative gaps): {sim.collisions}  -> {'OK' if sim.collisions == 0 else 'FAIL'}")
    q = res["queues"]
    print("Max vehicles waiting at entries:",
          {c.replace('wait_', ''): int(q[c].max()) for c in q.columns if c.startswith('wait_')})

    # --- outputs ---
    res["truth"].to_csv(os.path.join(out, "truth.csv.gz"), index=False)
    res["observations"].to_csv(os.path.join(out, "observations.csv"), index=False)
    res["trips"].to_csv(os.path.join(out, "trips.csv"), index=False)
    res["merges"].to_csv(os.path.join(out, "merges.csv"), index=False)
    plots.time_space(res["truth"], cfg, os.path.join(out, "time_space.png"))
    plots.detectors(res["observations"], cfg, os.path.join(out, "detectors.png"))
    plots.boundary_queues(res["queues"], cfg, os.path.join(out, "boundary_queues.png"))
    print(f"Outputs written to {out}/")


if __name__ == "__main__":
    main()
