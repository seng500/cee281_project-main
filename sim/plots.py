import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def time_space(truth, cfg, path):
    """Speed in the time-space plane, one panel per mainline lane."""
    lanes = cfg["geometry"]["lanes"]
    g = cfg["geometry"]
    fig, axes = plt.subplots(len(lanes), 1, figsize=(11, 3.6 * len(lanes)), sharex=True)
    for ax, ln in zip(axes, lanes):
        d = truth[truth.lane_id == ln]
        sc = ax.scatter(d.time_s, d.position_m, c=d.speed_mps * 3.6, s=0.6, cmap="RdYlGn",
                        vmin=0, vmax=110, rasterized=True)
        for y in (g["merge_start_m"], g["merge_end_m"]):
            ax.axhline(y, color="k", lw=0.8, ls="--")
        ax.set_ylabel(f"Position (m)\n{'Left' if ln == 'L' else 'Right'} lane")
        ax.set_ylim(0, g["length_m"])
        if cfg["disturbance"]["enabled"] and cfg["disturbance"]["lane"] == ln:
            ax.axvline(cfg["disturbance"]["time_s"], color="k", lw=0.6, ls=":")
    axes[-1].set_xlabel("Time (s)")
    fig.colorbar(sc, ax=axes, label="Speed (km/h)")
    fig.suptitle(f"{cfg['scenario_id']} (seed {cfg['seed']}): dashed lines = merge zone")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def detectors(obs, cfg, path):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for sensor, d in obs.groupby("sensor_id"):
        axes[0].plot(d.interval_start_s, d["count"] * 3600 / cfg["detectors"]["interval_s"], label=sensor)
        axes[1].plot(d.interval_start_s, d.mean_speed_mps * 3.6, label=sensor)
    axes[0].set_ylabel("Flow (veh/h/lane)")
    axes[1].set_ylabel("Mean speed (km/h)")
    axes[1].set_xlabel("Time (s)")
    axes[0].legend(ncol=4, fontsize=8)
    fig.suptitle(f"{cfg['scenario_id']}: detector outputs, {cfg['detectors']['interval_s']} s intervals")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def boundary_queues(queues, cfg, path):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    for col in [c for c in queues.columns if c.startswith("wait_")]:
        ax.plot(queues.time_s, queues[col], label=col.replace("wait_", "waiting at entry: "))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vehicles not yet on road")
    ax.legend(fontsize=8)
    ax.set_title("Unmet demand at the boundaries (should stay near 0 on the mainline)")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
