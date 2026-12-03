# =============================================================================
# quickstart.py - Minimal runnable example (about 2-3 min on a laptop CPU, seconds on a GPU)
#
# Reproduces, on a small flock, the three steps used in the paper:
#   1. one simulation of the heterogeneous Vicsek model (informed + uninformed)
#   2. the order parameter Omega, susceptibility chi and Binder cumulant U4
#   3. Algorithm 1 (Binder-cumulant bisection) for the informed fraction f_c
#
# Needs only NumPy and Matplotlib; uses the GPU automatically if CuPy works.
#   python quickstart.py            -> prints the results, saves quickstart.png
# The full experiments of the paper are listed in Table A1 of the article.
# =============================================================================
import time

import numpy as np

import vicsek_core as vc

N, RHO, R0, V0 = 2000, 2.2, 1.0, 0.4     # modest flock, starling-calibrated density/speed
ETA1, ETA2 = 0.10, 0.50                 # noise of informed / uninformed agents
STEPS, TAIL, SEEDS = 1500, 750, 3      # short runs (the paper uses 3000-6000 steps)

xp, backend = vc.get_backend()
vc.self_test(xp, n=600, L=12.0)
t0 = time.time()


def noise_profile(f):
    eta = np.full(N, ETA2, dtype=np.float32)
    eta[:int(round(f * N))] = ETA1
    return eta


def measure(f):
    runs = [vc.simulate(xp, noise_profile(f), N, RHO, R0, V0, STEPS, seed=s) for s in range(SEEDS)]
    return runs, vc.steady_state_stats(runs, TAIL, N)


# 1-2. two informed fractions on either side of the threshold
print("\nStep 1-2: one flock without and one with informed agents")
series = {}
for f in (0.0, 0.30):
    runs, st = measure(f)
    series[f] = runs[0]
    print(f"  f = {f:.2f}: Omega = {st['Omega_Avg']:.3f}, chi = {st['Chi']:.2f}, U4 = {st['Binder_U4']:.3f}")

# 3. Algorithm 1 (fixed seeds, no adaptive sampling, to keep it short)
print("\nStep 3: Binder-cumulant bisection for the informed fraction (U* = 0.5, tol = 0.02)")
lo, hi, U_STAR, TOL = 0.0, 0.5, 0.5, 0.02
u = {}
for p in (lo, hi):
    u[p] = measure(p)[1]["Binder_U4"]
    print(f"  f = {p:.4f}: U4 = {u[p]:.3f}")
if (u[lo] - U_STAR) * (u[hi] - U_STAR) > 0:
    print("  No crossing in [0, 0.5] for this small flock; try another seed or a larger N.")
else:
    while hi - lo > TOL:
        mid = 0.5 * (lo + hi)
        u[mid] = measure(mid)[1]["Binder_U4"]
        print(f"  f = {mid:.4f}: U4 = {u[mid]:.3f}")
        if (u[mid] - U_STAR) * (u[lo] - U_STAR) > 0:
            lo = mid
        else:
            hi = mid
    f_c = lo + (hi - lo) * (u[lo] - U_STAR) / (u[lo] - u[hi])
    print(f"  -> f_c(N={N}) = {f_c:.3f}  ({len(u)} evaluations)")
    print("     This is the U4 = 1/2 point of a small, short run; the paper's values at")
    print("     N = 3000-8000 (Sections 3.2 and 3.5) differ because of finite-size effects.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for f, s in series.items():
        ax.plot(s, lw=1, label=f"f = {f:.2f}")
    ax.set_xlabel("time step")
    ax.set_ylabel(r"order parameter $\Omega$")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("quickstart.png", dpi=150)
    print("\nFigure -> quickstart.png")
except Exception as exc:  # noqa: BLE001
    print(f"(figure skipped: {exc})")
print(f"Done in {time.time() - t0:.0f} s on {backend}.")
