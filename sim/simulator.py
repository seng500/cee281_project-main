"""Two-lane freeway with one on-ramp (no lane changing).

Coordinates: x = 0 at the mainline entry, increasing downstream.
The ramp shares the mainline coordinate: it starts at
merge_start - ramp_storage and ends at merge_end. Ramp vehicles may
join the right lane anywhere inside [merge_start, merge_end].

Each lane keeps its vehicles in numpy arrays sorted by position,
most downstream first, so vehicle i follows vehicle i-1.

Gradual merge (merge.lc_duration_s > 0): a merge takes lc_duration_s seconds.
When the gap test passes, the vehicle joins the right lane at once (the
right-lane follower reacts to it from the start), but a "ghost" copy stays
in the ramp lane until the lane change is finished, so the ramp car behind
still sees it. During the change the merging vehicle also follows the ramp
vehicle ahead of it, because it is still half in the ramp lane. lc_duration_s
= 0 gives the old instantaneous merge.

Ramp metering (virtual stop bar): if cfg["meter"]["enabled"] is true, ramp
vehicles upstream of meter_x_m are held behind a virtual red light exactly
the way they are already held at the merge-zone end -- the stop bar is
treated as a stationary leader in _leader_terms. One vehicle is released
each release interval (3600 / rate_vph seconds); a released vehicle is
exempt from the bar for the rest of its trip. Two control modes:
  - "fixed": rate_vph stays constant.
  - "alinea": rate_vph is updated every control_interval_s seconds from the
    downstream mainline occupancy at detector station occ_station, using
    r(k) = r(k-1) + K_R * (target_occupancy - o_out(k)), clamped to
    [min_rate_vph, max_rate_vph].
With meter.enabled left false (or the "meter" key absent), every meter
method is a no-op and S0-S4 behave exactly as before.

Mainline speed advisory ("slow down" sign): if cfg["vsl"]["enabled"] is true,
vehicles on one mainline lane (default "R") have their desired speed v0
capped at speed_mps while they are between start_m and end_m, mimicking a
posted/variable speed-limit sign upstream of the merge. It only ever lowers
v0 for that lane, in that zone, and only on a private copy of the IDM
parameters for that step -- it never mutates a vehicle's stored v0, so a car
returns to its normal desired speed as soon as it leaves the zone. With
vsl.enabled left false (or the "vsl" key absent), it is a no-op.
"""
import numpy as np
import pandas as pd

from .models import MODELS

FIELDS = ["id", "x", "v", "acc", "v0", "T", "s0", "a", "b", "length", "vtype", "coop",
          "lc", "ghost"]   # lc: lane-change time left (s); ghost: 1 = ramp copy of a merging car


class Lane:
    def __init__(self, name):
        self.name = name
        self.d = {f: np.empty(0) for f in FIELDS}

    def __len__(self):
        return len(self.d["x"])

    def params(self):
        return {k: self.d[k] for k in ("v0", "T", "s0", "a", "b")}

    def insert(self, idx, rec):
        for f in FIELDS:
            self.d[f] = np.insert(self.d[f], idx, rec[f])

    def pop(self, idx):
        rec = {f: self.d[f][idx] for f in FIELDS}
        for f in FIELDS:
            self.d[f] = np.delete(self.d[f], idx)
        return rec

    def keep(self, mask):
        for f in FIELDS:
            self.d[f] = self.d[f][mask]


class Simulator:
    def __init__(self, cfg, model="idm"):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg["seed"])
        self.accel_fn = MODELS[model]
        g = cfg["geometry"]
        self.L_road = g["length_m"]
        self.x_m0, self.x_m1 = g["merge_start_m"], g["merge_end_m"]
        self.x_ramp0 = self.x_m0 - g["ramp_storage_m"]
        self.lanes = {name: Lane(name) for name in g["lanes"]}
        self.ramp = Lane("ramp")
        self.dt = cfg["sim"]["dt_s"]
        self.t = 0.0
        self.next_id = 0

        # boundary queues hold arrival times of vehicles not yet on the road
        self.queue = {name: [] for name in list(self.lanes) + ["ramp"]}

        # bookkeeping for checks and evaluation
        self.n_entered = 0
        self.n_exited = 0
        self.collisions = 0
        self.arrival_time = {}
        self.trips = []                     # (id, arrival_s, exit_s)
        self.truth = []                     # sampled vehicle states
        self.queue_log = []                 # boundary queue lengths over time
        self.det_raw = []                   # (station, lane, t, speed)
        self.disturb = {"id": None, "phase": "wait", "t_hold": 0.0}
        self.yielded = {}                   # mainline id -> last time it let a ramp car in
        self.merge_log = []                 # one row per successful merge (diagnostics)

        # ramp metering: virtual stop bar on the on-ramp (off unless cfg["meter"]["enabled"])
        mt = cfg.get("meter", {})
        self.meter_on = bool(mt.get("enabled", False))
        self.meter_type = mt.get("type", "fixed")
        self.meter_x = float(mt.get("meter_x_m", self.x_m0 - 50.0))
        self.meter_rate = float(mt.get("rate_vph", 600.0))
        self.meter_min = float(mt.get("min_rate_vph", 240.0))
        self.meter_max = float(mt.get("max_rate_vph", 900.0))
        self.meter_KR = float(mt.get("K_R", 70.0))
        self.meter_occ_target = float(mt.get("target_occupancy", 20.0))
        self.meter_interval = float(mt.get("control_interval_s", 30.0))
        self.meter_zone = float(mt.get("release_zone_m", 15.0))
        self.meter_occ_station = mt.get("occ_station", "D2")
        self.meter_next_green = 0.0
        self.meter_next_control = self.meter_interval
        self.meter_released = set()
        self.occ_time = 0.0
        self.meter_log = []                 # (t, rate_vph) sampled each control interval

        # mainline speed advisory ("slow down" sign) zone upstream of the merge
        vl = cfg.get("vsl", {})
        self.vsl_on = bool(vl.get("enabled", False))
        self.vsl_lane = vl.get("lane", "R")
        self.vsl_start = float(vl.get("start_m", self.x_m0 - 300.0))
        self.vsl_end = float(vl.get("end_m", self.x_m1))
        self.vsl_speed = float(vl.get("speed_mps", 20.0))
        self.vsl_taper = float(vl.get("taper_m", 150.0))

    # ---------------- demand and insertion ----------------
    def _demand_vps(self):
        for t0, t1, q_main, q_ramp in self.cfg["demand"]["periods"]:
            if t0 <= self.t < t1:
                n = len(self.lanes)
                return {**{ln: q_main / n / 3600 for ln in self.lanes}, "ramp": q_ramp / 3600}
        return {**{ln: 0.0 for ln in self.lanes}, "ramp": 0.0}

    def _arrivals(self):
        # Poisson process approximated per time step (q*dt << 1).
        # The driver's parameters are drawn here, at arrival, not at insertion.
        # Then every random number is drawn at a fixed point in time whatever the
        # traffic does, so two runs with the same seed get exactly the same
        # vehicles and drivers (common random numbers), even if one of them has
        # a braking event that delays insertions.
        for stream, q in self._demand_vps().items():
            if self.rng.random() < q * self.dt:
                self.queue[stream].append((self.t, self._draw_driver()))

    def _draw_driver(self):
        c = self.cfg["vehicles"]
        is_truck = self.rng.random() < c["truck_share"]
        if is_truck:
            p = c["truck"]
            rec = dict(v0=p["v0"], T=p["T"], s0=p["s0"], a=p["a"], b=p["b"], length=p["length"], vtype=1)
        else:
            p = c["car"]
            if c["heterogeneous"]:
                v0 = float(np.clip(self.rng.normal(p["v0_mean"], p["v0_sd"]), 22, 38))
                T = float(self.rng.uniform(p["T_min"], p["T_max"]))
            else:
                v0, T = p["v0_mean"], (p["T_min"] + p["T_max"]) / 2
            rec = dict(v0=v0, T=T, s0=p["s0"], a=p["a"], b=p["b"], length=p["length"], vtype=0)
        rec["coop"] = float(self.rng.random() < self.cfg["merge"].get("coop_share", 0.0))
        return rec

    def _try_insert(self, lane, x_entry, v_target, stream):
        if not self.queue[stream]:
            return
        rec = dict(self.queue[stream][0][1])
        rec.update(id=self.next_id, x=x_entry, v=min(v_target, rec["v0"]), acc=0.0, lc=0.0, ghost=0.0)
        self.next_id += 1
        if len(lane):
            last = -1
            gap = lane.d["x"][last] - lane.d["length"][last] - x_entry
            # enter at the leader's speed (capped by the target), and only
            # once the gap is at least the equilibrium gap s0 + v*T for that speed
            v_ins = min(v_target, rec["v0"], lane.d["v"][last])
            if gap < rec["s0"] + v_ins * rec["T"]:
                self.next_id -= 1          # not inserted yet; reuse the id
                return
            rec["v"] = v_ins
        lane.insert(len(lane), rec)
        self.arrival_time[rec["id"]] = self.queue[stream].pop(0)[0]
        self.n_entered += 1

    # ---------------- dynamics ----------------
    def _leader_terms(self, lane, end_obstacle=None):
        """Gap and approach rate to the vehicle ahead in the same lane."""
        d = lane.d
        n = len(lane)
        gap = np.full(n, np.inf)
        dv = np.zeros(n)
        if n > 1:
            gap[1:] = d["x"][:-1] - d["length"][:-1] - d["x"][1:]
            dv[1:] = d["v"][1:] - d["v"][:-1]
        if end_obstacle is not None and n:
            # stopped virtual obstacle at the zone end; it matters for the first
            # real car, which may sit behind a ghost that is already past the end
            g_end = end_obstacle - d["x"]
            use = (d["ghost"] == 0) & (g_end < gap)
            gap[use] = g_end[use]
            dv[use] = d["v"][use]
        return gap, dv

    def _disturbance(self, lane, acc):
        cfg = self.cfg["disturbance"]
        st = self.disturb
        if not cfg["enabled"] or lane.name != cfg["lane"]:
            return acc
        if st["phase"] == "wait" and self.t >= cfg["time_s"] and len(lane):
            i = int(np.argmin(np.abs(lane.d["x"] - cfg["near_position_m"])))
            st.update(id=lane.d["id"][i], phase="brake")
        if st["phase"] in ("brake", "hold"):
            idx = np.where(lane.d["id"] == st["id"])[0]
            if not len(idx):
                st["phase"] = "done"
                return acc
            i = idx[0]
            v = lane.d["v"][i]
            if st["phase"] == "brake":
                acc[i] = min(acc[i], -cfg["decel_mps2"])
                if v <= cfg["target_speed_mps"]:
                    st.update(phase="hold", t_hold=self.t)
            else:
                acc[i] = min(acc[i], (cfg["target_speed_mps"] - v) / self.dt)
                if self.t - st["t_hold"] >= cfg["hold_s"]:
                    st["phase"] = "done"
        return acc

    def _move(self, lane, acc):
        d = lane.d
        v_new = d["v"] + acc * self.dt
        stop = v_new < 0
        dx = np.where(stop, -d["v"] ** 2 / (2 * np.minimum(acc, -1e-9)),
                      d["v"] * self.dt + 0.5 * acc * self.dt ** 2)
        x_old = d["x"].copy()
        d["x"] = d["x"] + dx
        d["v"] = np.maximum(v_new, 0.0)
        d["acc"] = acc
        return x_old

    def _detect(self, lane, x_old):
        for st, xd in self.cfg["detectors"]["stations"].items():
            crossed = (x_old < xd) & (lane.d["x"] >= xd)
            for v in lane.d["v"][crossed]:
                self.det_raw.append((st, lane.name, self.t, v))

    # ---------------- merging ----------------
    def _yield(self, R, acc):
        """Cooperative drivers slow down to open a gap for a stuck ramp vehicle.

        For each ramp vehicle that is nearly stopped near the end of the merge
        zone (it could not find a gap while moving), the first right-lane vehicle
        behind it treats it as a virtual leader if that driver is cooperative,
        within yield_range_m, and has not let someone in during the cooldown.
        The extra braking is capped at b_coop. A driver already closer than
        s0 + 2 m cannot make room any more and simply drives on.
        """
        mc = self.cfg["merge"]
        rng_m, b_coop, cool = mc.get("yield_range_m", 0.0), mc.get("b_coop", 2.0), mc.get("yield_cooldown_s", 0.0)
        used = set()
        for i in range(len(self.ramp)):
            xr = self.ramp.d["x"][i]
            if xr < self.x_m0:
                break
            if self.ramp.d["ghost"][i]:
                continue
            # only a ramp car that is stuck near the end of the zone gets help
            if xr < self.x_m1 - mc.get("urgent_m", 30.0) or self.ramp.d["v"][i] > 5.0:
                continue
            behind = np.where(R.d["x"] < xr)[0]
            if not len(behind):
                continue
            k = behind[0]
            fid = int(R.d["id"][k])
            gap = xr - self.ramp.d["length"][i] - R.d["x"][k]
            if (k in used or not R.d["coop"][k] or not (R.d["s0"][k] + 2.0 < gap < rng_m)
                    or self.t - self.yielded.get(fid, -1e9) < cool):
                continue
            pk = {p: np.array([R.d[p][k]]) for p in ("v0", "T", "s0", "a", "b")}
            # aim to stop a little further back than s0, so the merge gap test
            # (gap >= s0) can actually be met and the two never deadlock
            a_v = self.accel_fn(np.array([R.d["v"][k]]), np.array([max(gap - 2.0, 0.1)]),
                                np.array([R.d["v"][k] - self.ramp.d["v"][i]]), pk)[0]
            acc[k] = min(acc[k], max(a_v, -b_coop))
            used.add(k)
        return acc

    def _gap_seek(self, acc):
        """Merge rule "gap_seek": ramp vehicles drive like drivers on an acceleration lane.

        1. Near the merge zone (from lookahead_m before it), each ramp vehicle also
           follows the right-lane vehicle just ahead of it, as a second leader, so it
           matches the main-road speed and lines up behind a gap. The extra braking
           this asks for is capped at b_seek (a gentle adjustment, not an emergency).
        2. It brakes for the end of the zone only when it must: when stopping at the
           end (s0 before it) needs more than b_stop_trigger. Then it brakes at exactly
           the rate that stops it there. Before that it keeps its speed.
        The merge test itself (gaps, b_safe, zipper) is unchanged.
        """
        mc = self.cfg["merge"]
        look = mc.get("lookahead_m", 100.0)
        b_seek = mc.get("b_seek", 2.0)
        trigger = mc.get("b_stop_trigger", 2.0)
        R, rp = self.lanes["R"], self.ramp
        for i in range(len(rp)):
            xr, vr = rp.d["x"][i], rp.d["v"][i]
            if xr < self.x_m0 - look:
                break                      # vehicles behind are further upstream
            if rp.d["ghost"][i]:
                continue                   # a ghost just mirrors its merging car
            p = {k: np.array([rp.d[k][i]]) for k in ("v0", "T", "s0", "a", "b")}
            # 1. follow the main-road vehicle just ahead (R is sorted, most downstream first)
            ahead = np.where(R.d["x"] > xr)[0]
            if len(ahead):
                k = ahead[-1]
                g = R.d["x"][k] - R.d["length"][k] - xr
                a_main = self.accel_fn(np.array([vr]), np.array([max(g, 0.1)]),
                                       np.array([vr - R.d["v"][k]]), p)[0]
                acc[i] = min(acc[i], max(a_main, -b_seek))
            # 2. brake for the end of the zone only when needed
            room = self.x_m1 - xr - p["s0"][0]
            if room < 0.5:
                acc[i] = min(acc[i], -vr / self.dt)                 # stop at the end
            else:
                need = vr ** 2 / (2 * room)
                if need > trigger:
                    acc[i] = min(acc[i], -need)
        return acc

    def _lc_follow_ramp(self, R, acc):
        """A car in the middle of a lane change is still half in the ramp lane,
        so it also follows the nearest real ramp vehicle ahead of it."""
        rp = self.ramp
        for k in np.where(R.d["lc"] > 0)[0]:
            xk, vk = R.d["x"][k], R.d["v"][k]
            ahead = np.where((rp.d["x"] > xk) & (rp.d["ghost"] == 0))[0]
            if not len(ahead):
                continue
            j = ahead[-1]
            g = rp.d["x"][j] - rp.d["length"][j] - xk
            pk = {p: np.array([R.d[p][k]]) for p in ("v0", "T", "s0", "a", "b")}
            a2 = self.accel_fn(np.array([vk]), np.array([max(g, 0.1)]), np.array([vk - rp.d["v"][j]]), pk)[0]
            acc[k] = min(acc[k], a2)
        return acc

    def _lc_update(self):
        """Count down lane changes; keep each ghost at its car's position; drop finished ghosts."""
        R, rp = self.lanes["R"], self.ramp
        if not (rp.d["ghost"] == 1).any():
            return
        R.d["lc"] = np.maximum(R.d["lc"] - self.dt, 0.0)
        pos = {int(i): n for n, i in enumerate(R.d["id"])}
        keep = np.ones(len(rp), bool)
        for j in np.where(rp.d["ghost"] == 1)[0]:
            n = pos.get(int(rp.d["id"][j]))
            if n is None or R.d["lc"][n] <= 0:
                keep[j] = False
            else:
                rp.d["x"][j], rp.d["v"][j], rp.d["acc"][j] = R.d["x"][n], R.d["v"][n], R.d["acc"][n]
        rp.keep(keep)
        order = np.argsort(-rp.d["x"], kind="stable")
        if (order != np.arange(len(rp))).any():
            for f in FIELDS:
                rp.d[f] = rp.d[f][order]

    def _merge(self):
        R = self.lanes["R"]
        mc = self.cfg["merge"]
        b_safe = mc["b_safe"]
        cool = mc.get("yield_cooldown_s", 0.0)
        gmin = mc.get("min_gap_m", 0.0)
        i = 0
        while i < len(self.ramp):
            xr = self.ramp.d["x"][i]
            if xr < self.x_m0:
                break                      # vehicles behind are not in the zone yet
            if self.ramp.d["ghost"][i]:
                i += 1
                continue
            vr, Lr = self.ramp.d["v"][i], self.ramp.d["length"][i]
            tau = mc.get("lc_duration_s", 0.0)
            if tau > 0 and xr + vr * tau > self.x_m1:
                i += 1                     # no room left to finish a gradual lane change
                continue
            ahead = np.where(R.d["x"] > xr)[0]
            k = ahead[-1] + 1 if len(ahead) else 0     # insertion index in R
            ok = True
            # merging vehicle vs new leader
            if k > 0:
                gap = R.d["x"][k - 1] - R.d["length"][k - 1] - xr
                pr = {p: np.array([self.ramp.d[p][i]]) for p in ("v0", "T", "s0", "a", "b")}
                a_r = self.accel_fn(np.array([vr]), np.array([gap]), np.array([vr - R.d["v"][k - 1]]), pr)[0]
                # gap acceptance: lead gap at least lead_s seconds at own speed
                need = max(gmin, mc.get("lead_s", 0.0) * vr)
                ok &= gap >= need and a_r >= -b_safe
            # new follower vs merging vehicle
            if ok and k < len(R):
                gap = xr - Lr - R.d["x"][k]
                pf = {p: np.array([R.d[p][k]]) for p in ("v0", "T", "s0", "a", "b")}
                a_f = self.accel_fn(np.array([R.d["v"][k]]), np.array([gap]), np.array([R.d["v"][k] - vr]), pf)[0]
                # lag gap: lag_s seconds at the follower's speed, plus the speed
                # difference it must absorb (1 s of closing)
                need = max(gmin, mc.get("lag_s", 0.0) * R.d["v"][k] + max(0.0, R.d["v"][k] - vr))
                ok &= gap >= need and a_f >= -b_safe
                # zipper: a mainline driver lets at most one ramp vehicle in
                # front of them per cooldown period
                fid = int(R.d["id"][k])
                ok &= self.t - self.yielded.get(fid, -1e9) >= cool
            if ok:
                # record the merge: where, how fast, and what it did to the new follower
                has_f = k < len(R)
                self.merge_log.append((
                    self.t, xr - self.x_m0, vr,
                    R.d["v"][k - 1] if k > 0 else np.nan,          # new leader's speed
                    R.d["v"][k] if has_f else np.nan,              # new follower's speed
                    (xr - Lr - R.d["x"][k]) if has_f else np.nan,  # gap left to the follower
                    a_f if has_f else np.nan,                      # follower's IDM accel right after
                ))
                if has_f:
                    self.yielded[int(R.d["id"][k])] = self.t
                rec = self.ramp.pop(i)
                rec["lc"] = tau
                R.insert(k, rec)
                if tau > 0:
                    # the ghost keeps the car's place in the ramp lane until the change ends
                    self.ramp.insert(i, dict(rec, ghost=1.0))
                    i += 1
            else:
                i += 1

    # ---------------- ramp metering (virtual stop bar) ----------------
    def _meter_update(self):
        """ALINEA: once per control interval, update the release rate from D2 occupancy."""
        if not self.meter_on or self.meter_type != "alinea":
            return
        if self.t < self.meter_next_control - 1e-9:
            return
        o_out = 100.0 * self.occ_time / self.meter_interval   # percent time-occupancy
        self.occ_time = 0.0
        self.meter_rate = float(np.clip(
            self.meter_rate + self.meter_KR * (self.meter_occ_target - o_out),
            self.meter_min, self.meter_max))
        self.meter_log.append((self.t, self.meter_rate, o_out))
        self.meter_next_control = self.t + self.meter_interval

    def _meter_release(self):
        """Green: let the head of the queue at the bar pass, then wait one release interval."""
        if not self.meter_on or self.t < self.meter_next_green - 1e-9:
            return
        d = self.ramp.d
        cand = [j for j in range(len(self.ramp))
                if d["ghost"][j] == 0
                and self.meter_x - self.meter_zone <= d["x"][j] < self.meter_x
                and int(d["id"][j]) not in self.meter_released]
        if not cand:
            return
        j = max(cand, key=lambda k: d["x"][k])
        self.meter_released.add(int(d["id"][j]))
        self.meter_next_green = self.t + 3600.0 / self.meter_rate

    def _meter_gap(self, lane, gap, dv):
        """Red: the bar acts as a stopped leader for ramp cars that have not been released."""
        if not self.meter_on or lane is not self.ramp:
            return gap, dv
        d = lane.d
        g_bar = self.meter_x - d["x"]
        released = np.array([int(i) in self.meter_released for i in d["id"]], dtype=bool)
        use = (d["ghost"] == 0) & (d["x"] < self.meter_x) & ~released & (g_bar < gap)
        gap[use] = g_bar[use]
        dv[use] = d["v"][use]
        return gap, dv

    def _meter_occupancy(self, lane):
        """Accumulate seconds in which a mainline vehicle covers the ALINEA detector."""
        if not self.meter_on or lane.name != "R":
            return
        xd = self.cfg["detectors"]["stations"][self.meter_occ_station]
        d = lane.d
        if ((d["x"] >= xd) & (d["x"] - d["length"] <= xd)).any():
            self.occ_time += self.dt

    # ---------------- mainline speed advisory ("slow down" sign) ----------------
    def _vsl_params(self, lane, params):
        """Lower the desired speed v0 for vehicles inside the advisory zone on
        one mainline lane, mimicking a posted/variable speed-limit sign.

        The drop is linearly tapered over `taper_m` immediately ahead of
        start_m, rather than applied as a step at the boundary. IDM's
        free-flow term reacts to v0 directly (not just through car-following),
        so an instantaneous cap from, say, 30 to 20 m/s triggers a hard brake
        from nothing but crossing a line -- a real sign gives drivers warning
        distance to slow down gradually, and that's reproduced here as a
        gradient in the posted speed itself rather than as a new braking rule.
        Returns params unchanged (same arrays, no copy) when nothing applies.
        """
        if not self.vsl_on or lane.name != self.vsl_lane:
            return params
        taper = self.vsl_taper
        x = lane.d["x"]
        mask = (x >= self.vsl_start - taper) & (x <= self.vsl_end)
        if not mask.any():
            return params
        params = {k: v.copy() for k, v in params.items()}
        frac = np.clip((x - (self.vsl_start - taper)) / max(taper, 1e-9), 0.0, 1.0)
        target_v0 = params["v0"] * (1 - frac) + self.vsl_speed * frac
        params["v0"][mask] = np.minimum(params["v0"][mask], target_v0[mask])
        return params

    # ---------------- main loop ----------------
    def step(self):
        dem = self.cfg["demand"]
        self._arrivals()
        for name, lane in self.lanes.items():
            self._try_insert(lane, 0.0, dem["entry_speed_mps"], name)
        self._try_insert(self.ramp, self.x_ramp0, dem["ramp_entry_speed_mps"], "ramp")

        self._meter_update()
        self._meter_release()

        gap_seek = self.cfg["merge"].get("mode", "stop_at_end") == "gap_seek"
        ramp_obstacle = None if gap_seek else self.x_m1
        for lane, obstacle in [*[(ln, None) for ln in self.lanes.values()], (self.ramp, ramp_obstacle)]:
            if not len(lane):
                continue
            gap, dv = self._leader_terms(lane, obstacle)
            gap, dv = self._meter_gap(lane, gap, dv)
            params = lane.params()
            params = self._vsl_params(lane, params)
            if lane is self.ramp and not gap_seek:
                # the first ramp car brakes for the end of the merge zone like a
                # driver who knows it is there: late and firm (b_end), not from 200 m away
                params = {k: v.copy() for k, v in params.items()}
                real = np.where(lane.d["ghost"] == 0)[0]
                if len(real):
                    j = real[0]
                    params["b"][j] = max(params["b"][j], self.cfg["merge"].get("b_end", 1.5))
            acc = self.accel_fn(lane.d["v"], gap, dv, params)
            if lane is self.ramp and gap_seek:
                acc = self._gap_seek(acc)
            acc = self._disturbance(lane, acc)
            if lane.name == "R":
                acc = self._yield(lane, acc)
                acc = self._lc_follow_ramp(lane, acc)
            x_old = self._move(lane, acc)
            if lane is not self.ramp:
                self._detect(lane, x_old)
            self._meter_occupancy(lane)

        self._lc_update()

        # exits
        for lane in self.lanes.values():
            out = lane.d["x"] > self.L_road
            for vid in lane.d["id"][out]:
                self.trips.append((int(vid), self.arrival_time.pop(int(vid)), self.t))
            self.n_exited += int(out.sum())
            lane.keep(~out)

        self._merge()

        # collision check: any negative gap
        for lane in [*self.lanes.values(), self.ramp]:
            g, _ = self._leader_terms(lane)
            self.collisions += int((g[np.isfinite(g)] < 0).sum())

        self.t = round(self.t + self.dt, 6)
        self._log()

    def _log(self):
        every = self.cfg["sim"]["log_every_s"]
        if abs(self.t / every - round(self.t / every)) > 1e-6:
            return
        for lane in [*self.lanes.values(), self.ramp]:
            m = lane.d["ghost"] == 0
            d = {k: v[m] for k, v in lane.d.items()}
            n = int(m.sum())
            if n:
                self.truth.append(np.column_stack([
                    np.full(n, self.t), d["id"], np.full(n, list(self.lanes).index(lane.name) if lane.name in self.lanes else -1),
                    d["x"], d["v"], d["acc"], d["vtype"], d["lc"]]))
        on_road = sum(len(l) for l in self.lanes.values()) + int((self.ramp.d["ghost"] == 0).sum())
        self.queue_log.append((self.t, *[len(self.queue[k]) for k in self.queue], on_road))

    def run(self):
        n_steps = int(round(self.cfg["sim"]["duration_s"] / self.dt))
        for _ in range(n_steps):
            self.step()
        return self.results()

    # ---------------- outputs (interface formats) ----------------
    def results(self):
        lane_names = list(self.lanes)
        truth = pd.DataFrame(np.vstack(self.truth), columns=[
            "time_s", "vehicle_id", "lane_idx", "position_m", "speed_mps", "accel_mps2", "vehicle_type",
            "lc_left_s"])
        truth["lane_id"] = truth["lane_idx"].map({i: n for i, n in enumerate(lane_names)}).fillna("ramp")
        truth["vehicle_type"] = truth["vehicle_type"].map({0: "car", 1: "truck"})
        truth = truth.drop(columns="lane_idx").astype({"vehicle_id": int})

        raw = pd.DataFrame(self.det_raw, columns=["station", "lane_id", "t", "speed"])
        I = self.cfg["detectors"]["interval_s"]
        rows = []
        for st in self.cfg["detectors"]["stations"]:
            for ln in lane_names:
                sub = raw[(raw.station == st) & (raw.lane_id == ln)]
                for t0 in np.arange(0, self.cfg["sim"]["duration_s"], I):
                    s = sub[(sub.t >= t0) & (sub.t < t0 + I)]
                    rows.append(dict(sensor_id=f"{st}_{ln}", lane_id=ln, interval_start_s=t0,
                                     interval_end_s=t0 + I, count=len(s),
                                     mean_speed_mps=s.speed.mean() if len(s) else np.nan, quality_flag=0))
        obs = pd.DataFrame(rows)

        queues = pd.DataFrame(self.queue_log, columns=["time_s", *[f"wait_{k}" for k in self.queue], "on_road"])
        trips = pd.DataFrame(self.trips, columns=["vehicle_id", "arrival_s", "exit_s"])
        merges = pd.DataFrame(self.merge_log, columns=[
            "time_s", "pos_in_zone_m", "ramp_speed_mps", "leader_speed_mps",
            "follower_speed_mps", "follower_gap_m", "follower_accel_mps2"])
        meter = pd.DataFrame(self.meter_log, columns=["time_s", "rate_vph", "occupancy_pct"])
        return dict(truth=truth, observations=obs, queues=queues, trips=trips, merges=merges, meter=meter)
