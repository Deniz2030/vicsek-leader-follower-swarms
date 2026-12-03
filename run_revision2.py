# =============================================================================
# run_revision2.py - Simulations for the second revision (Reviewer 1, round 2)
#
#   Part A  informed-agent threshold f_c over noise pairs (eta1, eta2)    [C3]
#   Part B  f_c under imperfections of real platforms                     [C1]
#           packet loss, heading delay (latency), positioning error
#   Part C  transition-order check at N = 8000 (Omega histograms)        [C2]
#
# Every job saves its own result in data/, so if the run is interrupted,
# starting this script again skips the jobs that are already done.
#
# Usage:   python run_revision2.py              (about 2.5-3.5 h on an RTX 4060)
#          python run_revision2.py --summary    (only rebuild the tables)
#          python run_revision2.py --part A     (only one part: A, B or C)
# =============================================================================
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
BASE = ["--param", "wise", "--lo", "0.0", "--hi", "1.0", "--tol", "0.01"]

# Part A: noise pairs (eta1 = informed, eta2 = uninformed); (0.10, 0.50) is the paper's pair
ETA1 = [0.00, 0.10, 0.20]
ETA2 = [0.45, 0.50, 0.55, 0.60]
PART_A = {f"pair_e1{e1:.2f}_e2{e2:.2f}": ["--eta1", f"{e1}", "--eta2", f"{e2}"]
          for e1 in ETA1 for e2 in ETA2}

# Part B: imperfections at the paper's pair (eta1, eta2) = (0.10, 0.50)
PART_B = {}
for p in (0.2, 0.4, 0.6):
    PART_B[f"loss{p:.1f}"] = ["--loss", f"{p}"]
for d in (2, 5, 10):                      # 1 step ~ 0.1 s -> 0.2, 0.5, 1.0 s
    PART_B[f"delay{d}"] = ["--delay", f"{d}"]
for d in (2, 5, 10):                      # communication latency only (own heading current)
    PART_B[f"commdelay{d}"] = ["--delay", f"{d}", "--delay_mode", "neighbours"]
for s in (0.25, 0.5, 1.0):                # in units of the perception range r0
    PART_B[f"posnoise{s:.2f}"] = ["--pos_noise", f"{s}"]


def json_path(tag):
    return os.path.join(DATA, f"find_critical_wise_test_N3000_{tag}.json")


def run_jobs(jobs):
    for tag, extra in jobs.items():
        if os.path.exists(json_path(tag)):
            print(f"[skip] {tag}: result already in data/")
            continue
        cmd = [sys.executable, os.path.join(HERE, "find_critical.py")] + BASE + extra + ["--tag", tag]
        print("\n" + "=" * 78 + f"\n[run] {tag}: {' '.join(cmd[2:])}\n" + "=" * 78, flush=True)
        subprocess.run(cmd, check=True, cwd=HERE)


def run_part_c():
    if os.path.exists(os.path.join(DATA, "order_check_N8000.csv")):
        print("[skip] Part C: result already in data/")
        return
    cmd = [sys.executable, os.path.join(HERE, "order_check.py")]
    print("\n" + "=" * 78 + "\n[run] Part C: order_check.py\n" + "=" * 78, flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)


def summary():
    rows = []
    for part, jobs in (("A", PART_A), ("B", PART_B)):
        for tag in jobs:
            p = json_path(tag)
            if not os.path.exists(p):
                continue
            with open(p) as fh:
                d = json.load(fh)
            fx, im = d["fixed"], d.get("imperfections", {})
            rows.append(dict(
                part=part, setting=tag, eta1=fx["eta1"], eta2=fx["eta2"],
                loss=im.get("loss", 0.0), delay=im.get("delay", 0),
                delay_mode=im.get("delay_mode", "all" if im.get("delay", 0) else ""), pos_noise=im.get("pos_noise", 0.0),
                f_c="" if d["p_c"] is None else f"{d['p_c']:.4f}",
                f_c_err="" if d["p_c_err"] is None else f"{d['p_c_err']:.4f}",
                no_transition=d.get("no_transition", ""),
                evaluations=d["evaluations"], seeds_used=d["seeds_used"],
                runtime_min=round(d.get("runtime_s", float("nan")) / 60, 1)))
    if not rows:
        print("No results found in data/.")
        return
    keys = list(rows[0])
    out = os.path.join(DATA, "revision2_fc_summary.csv")
    with open(out, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")
    print(f"\n{'part':<4} {'setting':<22} {'eta1':>5} {'eta2':>5} {'loss':>5} {'delay':>5} {'posn':>5} "
          f"{'f_c':>8} {'err':>7} {'evals':>5} {'min':>6}")
    for r in rows:
        fc = r["f_c"] or f"({r['no_transition']})"
        print(f"{r['part']:<4} {r['setting']:<22} {r['eta1']:>5.2f} {r['eta2']:>5.2f} {r['loss']:>5.2f} "
              f"{r['delay']:>5} {r['pos_noise']:>5.2f} {fc:>8} {r['f_c_err']:>7} {r['evaluations']:>5} "
              f"{r['runtime_min']:>6}")
    print(f"\nTable -> {out}\nALL DONE.")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    only = sys.argv[sys.argv.index("--part") + 1].upper() if "--part" in sys.argv else None
    if "--summary" not in sys.argv:
        if only in (None, "A"):
            run_jobs(PART_A)
        if only in (None, "B"):
            run_jobs(PART_B)
        if only in (None, "C"):
            run_part_c()
    summary()
