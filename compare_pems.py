import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Parse Caltrans PeMS 5-min station-aggregated feed (5minagg format)
pems_rows = []
with open("pems_d07.txt", "r") as f:
    header_ts = f.readline().strip()
    for line in f:
        parts = line.strip().split(",")
        if len(parts) < 5:
            continue
        try:
            total_flow_5min = float(parts[1])
            occ = float(parts[2]) if parts[2] != "" else np.nan
            speed_mph = float(parts[3])
        except ValueError:
            continue

        if total_flow_5min > 0 and speed_mph > 2:
            total_flow_vph = total_flow_5min * 12.0
            # Estimate active mainline lane count (2 to 5 lanes) from station total flow & occupancy
            if not np.isnan(occ) and occ > 0.25:
                est_lanes = max(2, min(5, int(round(total_flow_vph / 1100.0))))
            else:
                est_lanes = max(2, min(5, int(round(total_flow_vph / 1450.0))))

            flow_vph_lane = total_flow_vph / est_lanes
            speed_kmh = speed_mph * 1.60934
            density_veh_km = flow_vph_lane / speed_kmh

            if 0 < density_veh_km <= 140 and 0 < flow_vph_lane <= 2200:
                pems_rows.append((density_veh_km, flow_vph_lane))

pems_df = pd.DataFrame(pems_rows, columns=["density", "flow"])

# 2. Load simulation detector data (gs_coop30 right lane: D1_R and D2_R)
sim = pd.read_csv("outputs/gs_coop30_seed1_dt0.1/observations.csv")
sim_r = sim[(sim["lane_id"] == "R") & (sim["count"] > 0)].copy()

dt_h = (sim_r["interval_end_s"] - sim_r["interval_start_s"]) / 3600.0
sim_r["flow_vph"] = sim_r["count"] / dt_h
sim_r["speed_kmh"] = sim_r["mean_speed_mps"] * 3.6
sim_r["density_veh_km"] = sim_r["flow_vph"] / sim_r["speed_kmh"]

d1 = sim_r[sim_r["sensor_id"].str.contains("D1")]
d2 = sim_r[sim_r["sensor_id"].str.contains("D2")]

# 3. Plot Fundamental Diagram comparison
plt.figure(figsize=(9.5, 6))
plt.scatter(pems_df["density"], pems_df["flow"], color="#7f7f7f", alpha=0.35, s=18,
            label=f"Caltrans PeMS D07 Real Stations (n={len(pems_df)})")
plt.scatter(d1["density_veh_km"], d1["flow_vph"], color="#1f77b4", alpha=0.85, s=26,
            label="Sim gs_coop30: D1 Upstream Right Lane")
plt.scatter(d2["density_veh_km"], d2["flow_vph"], color="#ff7f0e", alpha=0.85, s=26,
            label="Sim gs_coop30: D2 Downstream Right Lane")

plt.xlim(0, 140)
plt.ylim(0, 2200)
plt.xlabel("Density (veh/km/lane)")
plt.ylabel("Flow (veh/h/lane)")
plt.title(f"Fundamental Diagram Validation: gs_coop30 vs. Caltrans PeMS ({header_ts})")
plt.legend(loc="upper right")
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig("pems_vs_gs_coop30.png", dpi=200)
print(f"Plotted {len(pems_df)} active PeMS stations -> saved pems_vs_gs_coop30.png")