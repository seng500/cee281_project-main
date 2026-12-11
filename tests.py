"""Layer-1 checks on the car-following model. Run: python tests.py"""
import numpy as np

from sim.models import idm_accel, idm_equilibrium_gap

P = {k: np.array([v]) for k, v in dict(v0=30.0, T=1.5, s0=2.0, a=1.0, b=1.5).items()}
DT = 0.1


def test_free_flow():
    """A lone vehicle accelerates toward v0 and never exceeds it."""
    v = np.array([15.0])
    for _ in range(int(300 / DT)):
        v = v + idm_accel(v, np.array([np.inf]), np.array([0.0]), P) * DT
        assert v[0] <= 30.0 + 1e-9
    assert v[0] > 29.0, v
    print(f"free flow: speed after 300 s = {v[0]:.2f} m/s (v0 = 30)  OK")


def test_equilibrium_gap():
    """Following a leader at constant 17 m/s, the gap settles at the IDM equilibrium."""
    v_lead, x_lead = 17.0, 200.0
    x, v = np.array([0.0]), np.array([17.0])
    for _ in range(int(600 / DT)):
        gap = np.array([x_lead - 5.0 - x[0]])
        a = idm_accel(v, gap, v - v_lead, P)
        x = x + v * DT + 0.5 * a * DT ** 2
        v = np.maximum(v + a * DT, 0)
        x_lead += v_lead * DT
    sim_gap = x_lead - 5.0 - x[0]
    theory = idm_equilibrium_gap(17.0, 30.0, 1.5, 2.0)
    assert abs(sim_gap - theory) < 0.5, (sim_gap, theory)
    print(f"equilibrium gap at 17 m/s: simulated {sim_gap:.1f} m, theory {theory:.1f} m  OK")


def test_capacity():
    """Capacity implied by the equilibrium relation (about 1800 veh/h/lane)."""
    v = np.linspace(0.5, 29.5, 2000)
    q = v / (idm_equilibrium_gap(v, 30.0, 1.5, 2.0) + 5.0) * 3600
    i = q.argmax()
    print(f"capacity: {q[i]:.0f} veh/h/lane at {v[i]:.1f} m/s ({v[i] * 3.6:.0f} km/h)")


if __name__ == "__main__":
    test_free_flow()
    test_equilibrium_gap()
    test_capacity()
