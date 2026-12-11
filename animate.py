"""Export actual simulation states into an interactive animation fragment.

python animate.py configs/baseline.yaml --start 540 --end 720
"""
import argparse
import json
from pathlib import Path
import yaml
from sim.simulator import Simulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--start', type=int, default=540)
    ap.add_argument('--end', type=int, default=720)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if not 0 <= args.start < args.end <= cfg['sim']['duration_s']:
        ap.error('Require 0 <= start < end <= configured duration')
    cfg['sim']['log_every_s'] = 1
    sim = Simulator(cfg)
    frames = []
    for _ in range(round(args.end / sim.dt)):
        sim.step()
        if sim.t >= args.start and abs(sim.t - round(sim.t)) < 1e-6:
            cars = []
            for name, lane in [*sim.lanes.items(), ('ramp', sim.ramp)]:
                d = lane.d
                for i in range(len(lane)):
                    cars.append([int(d['id'][i]), name, round(float(d['x'][i]), 1),
                                 round(float(d['v'][i]), 2), float(d['length'][i])])
            frames.append([sim.t, cars, [len(sim.queue[k]) for k in sim.queue],
                           int(sim.disturb['id']) if sim.disturb['id'] is not None else -1])
        # The animation uses its own compact logs, avoiding a large full-run log.
        sim.truth.clear()
        sim.queue_log.clear()
    payload = dict(frames=frames, geometry=cfg['geometry'], disturbance=cfg['disturbance'],
                   scenario=cfg['scenario_id'])
    template = Path(__file__).with_name('animation-template.html').read_text()
    out = Path(__file__).parent / 'outputs' / 'freeway-animation.html'
    out.parent.mkdir(exist_ok=True)
    out.write_text(template.replace('__SIM_DATA__', json.dumps(payload, separators=(',', ':'))))
    print(f'{out.resolve()} ({out.stat().st_size:,} bytes); negative-gap checks: {sim.collisions}')


if __name__ == '__main__':
    main()
