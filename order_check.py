# =============================================================================
# order_check.py - Is the informed-agent transition continuous or discontinuous?
#                  (Reviewer 1, round 2, comment 2)
#
# A discontinuous (first-order) transition shows phase coexistence near f_c:
# the distribution of Omega becomes BIMODAL (an ordered and a disordered peak)
# and the Binder cumulant U4 dips BELOW 1/3, increasingly so as N grows
# (Gregoire & Chate 2004). A continuous transition gives a single peak that
# moves smoothly from low to high Omega, and U4 stays between 1/3 and 2/3.
#
# This script runs the largest flock of the paper (N = 8000, 6000 steps,
# 3 seeds) at informed fractions around f_c = 0.11 and saves
#   data/order_check_N8000.csv        U4, minimum U4, bimodality per f
#   data/order_check_N8000_tails.npz  steady-state Omega(t) of every run
#   data/order_check_N8000.png/.pdf   histograms of Omega
#
# Usage:   python order_check.py           (about 20-30 min on an RTX 4060)
# =============================================================================
import os
import time

import numpy as np

import vicsek_core as vc

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

N, RHO, R0, V0 = 8000, 2.2, 1.0, 0.4
ETA1, ETA2 = 0.10, 0.50
F_VALUES = [0.06, 0.08, 0.10, 0.12, 0.14]
STEPS, TAIL, SEEDS = 6000, 3000, 3

xp, backend = vc.get_backend()
vc.self_test(xp)


def bimodality_coefficient(x):
    """Sarle's coefficient b = (g^2 + 1) / (k + 3(n-1)^2/((n-2)(n-3))); b > 5/9 suggests two peaks."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    m = x.mean()
    s = x.std()
    g = np.mean((x - m) ** 3) / s ** 3
    k = np.mean((x - m) ** 4) / s ** 4 - 3.0
    return float((g * g + 1.0) / (k + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


rows, tails_all = [], {}
t0 = time.time()
for f in F_VALUES:
    noise = np.full(N, ETA2, dtype=np.float32)
    noise[:int(round(f * N))] = ETA1
    tails = []
    for s in range(SEEDS):
        t1 = time.time()
        om = vc.simulate(xp, noise, N, RHO, R0, V0, STEPS, seed=s)
        tails.append(om[-TAIL:])
        print(f" >> f={f:.2f} seed {s}: <Omega>={tails[-1].mean():.3f} | {time.time()-t1:.0f}s", flush=True)
    st = vc.steady_state_stats(tails, TAIL, N)
    allx = np.concatenate(tails)
    # minimum U4 over single realizations (a dip below 1/3 would signal coexistence)
    u4_runs = [1 - np.mean(t ** 4) / (3 * np.mean(t ** 2) ** 2) for t in tails]
    hist, edges = np.histogram(allx, bins=40, range=(0, 1))
    peaks = int(np.sum((hist[1:-1] > hist[:-2]) & (hist[1:-1] > hist[2:]) & (hist[1:-1] > 0.05 * hist.max())))
    rows.append(dict(f=f, Omega=st["Omega_Avg"], Chi=st["Chi"], U4=st["Binder_U4"],
                     U4_min_run=float(min(u4_runs)), bimodality=bimodality_coefficient(allx),
                     hist_peaks=peaks))
    tails_all[f"f{f:.2f}"] = np.array(tails)
    print(f"f={f:.2f}: U4={st['Binder_U4']:.3f} (min run {min(u4_runs):.3f})  "
          f"bimodality={rows[-1]['bimodality']:.3f}  peaks={peaks}", flush=True)

np.savez_compressed(os.path.join(DATA, "order_check_N8000_tails.npz"), **tails_all)
keys = list(rows[0])
with open(os.path.join(DATA, "order_check_N8000.csv"), "w") as fh:
    fh.write(",".join(keys) + "\n")
    for r in rows:
        fh.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(F_VALUES)))
    for c, f in zip(cols, F_VALUES):
        x = tails_all[f"f{f:.2f}"].ravel()
        ax.hist(x, bins=60, range=(0, 1), density=True, histtype="step", lw=1.6, color=c, label=f"f = {f:.2f}")
    ax.set_xlabel(r"order parameter $\Omega$")
    ax.set_ylabel("probability density")
    ax.set_title(f"N = {N}: distribution of $\\Omega$ near the threshold", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DATA, f"order_check_N8000.{ext}"), dpi=200)
except Exception as exc:  # noqa: BLE001
    print(f"(figure skipped: {exc})")

print(f"\nTotal {time.time()-t0:.0f} s. Results -> data/order_check_N8000.csv\nALL DONE.")
