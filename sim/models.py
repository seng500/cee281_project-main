"""Car-following models.

Every model has the same signature, so a second model (CEE 281) can be
swapped in through the config without touching the simulator:

    accel = model(v, gap, dv, p)

v   : own speed [m/s] (numpy array)
gap : bumper-to-bumper gap to the leader [m] (np.inf if no leader)
dv  : approach rate v - v_leader [m/s] (positive = closing in)
p   : dict of parameter arrays (v0, T, s0, a, b)
"""
import numpy as np


def idm_desired_gap(v, dv, p):
    """IDM desired gap s* (Treiber, Hennecke & Helbing, 2000)."""
    return p["s0"] + np.maximum(0.0, v * p["T"] + v * dv / (2.0 * np.sqrt(p["a"] * p["b"])))


def idm_accel(v, gap, dv, p, delta=4.0):
    """Intelligent Driver Model acceleration [m/s^2]."""
    free = 1.0 - (v / p["v0"]) ** delta
    s_star = idm_desired_gap(v, dv, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        interaction = np.where(np.isfinite(gap), (s_star / np.maximum(gap, 0.01)) ** 2, 0.0)
    return p["a"] * (free - interaction)


def idm_equilibrium_gap(v, v0, T, s0, delta=4.0):
    """Steady-state gap at speed v (all vehicles at the same speed)."""
    return (s0 + v * T) / np.sqrt(1.0 - (v / v0) ** delta)


MODELS = {"idm": idm_accel}
