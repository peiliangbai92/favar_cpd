"""aggregate.py — turn raw MC CSVs into per-cell summaries
(peak-hit rate, MSE, and standard errors) and LaTeX tables.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def _read(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            for k, v in row.items():
                if v in ("", "nan", "NaN", None):
                    row[k] = None
                else:
                    try:
                        row[k] = float(v)
                    except (TypeError, ValueError):
                        pass
            rows.append(row)
    return rows


def _mean_se(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    mu = sum(xs) / n
    if n == 1:
        return mu, float("nan")
    var = sum((x - mu) ** 2 for x in xs) / (n - 1)
    return mu, math.sqrt(var / n)


def aggregate_standard(path: str, tol: int = 4) -> dict:
    """Return {(case, method, N, T, eps) -> {hit, hit_se, mse_t2, mse_t2_se,
                                              eta_mean, eta_std, n}}"""
    rows = _read(path)
    bucket = defaultdict(list)
    for r in rows:
        if r["abs_err_obs"] is None:
            continue
        key = (r["case"], r["method"], int(r["N"]), int(r["T"]),
               float(r["eps"]))
        bucket[key].append(r)
    out = {}
    for key, rs in bucket.items():
        hits = [1.0 if r["abs_err_obs"] <= tol else 0.0 for r in rs]
        T = key[3]
        mse_t2 = [(r["abs_err_obs"]) ** 2 for r in rs]    # already in time units
        eta_hats = [r["eta_hat"] for r in rs]
        hm, hse = _mean_se(hits)
        mm, mse_se = _mean_se(mse_t2)
        em, _ = _mean_se(eta_hats)
        eta_std = math.sqrt(_mean_se([(e - em) ** 2 for e in eta_hats])[0])
        out[key] = {"hit": hm, "hit_se": hse, "mse_t2": mm,
                    "mse_t2_se": mse_se,
                    "eta_mean": em, "eta_std": eta_std, "n": len(rs)}
    return out


def aggregate_vanishing(path: str) -> dict:
    """Return {(method, eps) -> {mse, mse_se, n}}"""
    rows = _read(path)
    bucket = defaultdict(list)
    for r in rows:
        if r["abs_err_obs"] is None:
            continue
        T = r["T"]
        key = (r["method"], float(r["eps"]))
        # eta_hat error in fraction-of-T units: abs_err_obs / T
        bucket[key].append((r["abs_err_obs"] / T) ** 2)
    out = {}
    for key, vals in bucket.items():
        m, se = _mean_se(vals)
        out[key] = {"mse": m, "mse_se": se, "n": len(vals)}
    return out


def aggregate_bs(path: str) -> dict:
    """Return {method -> {pr_n2, gold_rate, d1_mean, d2_mean, n}}"""
    rows = _read(path)
    by_method = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)
    out = {}
    for m, rs in by_method.items():
        n2 = sum(1 for r in rs if r["n_det"] == 2.0)
        gold = sum(1 for r in rs if r["gold_match"] == 1.0)
        d1_vals = [r["d1_obs"] for r in rs
                   if r["d1_obs"] is not None and r["d1_obs"] == r["d1_obs"]]
        d2_vals = [r["d2_obs"] for r in rs
                   if r["d2_obs"] is not None and r["d2_obs"] == r["d2_obs"]]
        d1m, _ = _mean_se(d1_vals) if d1_vals else (float("nan"), float("nan"))
        d2m, _ = _mean_se(d2_vals) if d2_vals else (float("nan"), float("nan"))
        out[m] = {"pr_n2": n2 / len(rs), "n2_count": n2,
                  "gold_rate": gold / len(rs), "gold_count": gold,
                  "d1_mean": d1m, "d2_mean": d2m, "n": len(rs)}
    return out


# ----------------------------------------------------------------------------
# Pretty printers
# ----------------------------------------------------------------------------


def print_standard(agg: dict) -> None:
    print("\n## Standard grid: peak-hit rate Pr(|η̂ − η| · T ≤ 4)\n")
    cells = sorted({(N, T, eps) for (_, _, N, T, eps) in agg})
    cases = sorted({c for (c, _, _, _, _) in agg})
    methods = ("qmle", "lam", "var")
    for (N, T, eps) in cells:
        print(f"### N={N}, T={T}, ε={eps}")
        # header
        print(f"  {'case':>6} | " + " | ".join(f"{m:>16}" for m in methods))
        print(f"  {'-'*6} | " + " | ".join(f"{'-'*16}" for _ in methods))
        for c in cases:
            row = [c]
            for m in methods:
                key = (c, m, N, T, eps)
                if key in agg:
                    a = agg[key]
                    row.append(f"{a['hit']:.2f} (±{a['hit_se']:.2f})")
                else:
                    row.append("--")
            print(f"  {row[0]:>6} | " + " | ".join(f"{v:>16}" for v in row[1:]))
        print()


def print_vanishing(agg: dict) -> None:
    print("\n## Vanishing-break sweep: MSE on Case D\n")
    eps_set = sorted({eps for (_, eps) in agg})
    methods = ("qmle", "lam", "var")
    print(f"  {'eps':>5} | " + " | ".join(f"{m:>18}" for m in methods))
    print(f"  {'-'*5} | " + " | ".join(f"{'-'*18}" for _ in methods))
    for eps in eps_set:
        row = [f"{eps:.2f}"]
        for m in methods:
            key = (m, eps)
            if key in agg:
                a = agg[key]
                row.append(f"{a['mse']:.4f} (±{a['mse_se']:.4f})")
            else:
                row.append("--")
        print(f"  {row[0]:>5} | " + " | ".join(f"{v:>18}" for v in row[1:]))
    print()


def print_bs(agg: dict) -> None:
    print("\n## Binary segmentation: multi-CP\n")
    methods = ("qmle", "lam", "var")
    print(f"  {'method':>6} | {'n=2':>8} | {'gold':>8} | {'avg |Δ1|':>10} | {'avg |Δ2|':>10}")
    print(f"  {'-'*6} | {'-'*8} | {'-'*8} | {'-'*10} | {'-'*10}")
    for m in methods:
        if m not in agg:
            continue
        a = agg[m]
        print(f"  {m:>6} | {a['n2_count']:>2}/{a['n']:<5} | "
              f"{a['gold_count']:>2}/{a['n']:<5} | "
              f"{a['d1_mean']:>10.2f} | {a['d2_mean']:>10.2f}")


# ----------------------------------------------------------------------------
# LaTeX dumpers
# ----------------------------------------------------------------------------


def latex_standard(agg: dict, out: str) -> None:
    """Write a peak-hit table in LaTeX. One row per Case, three columns per (N,T) block."""
    cells = sorted({(N, T, eps) for (_, _, N, T, eps) in agg if eps == 1.0})
    cases = sorted({c for (c, _, _, _, _) in agg})
    methods = ("qmle", "lam", "var")
    L = []
    L.append("% Auto-generated by src/aggregate.py")
    L.append("\\begin{tabular}{l" + "ccc" * len(cells) + "}")
    L.append("\\hline\\hline")
    header = ["Case"]
    for (N, T, _) in cells:
        header.append(f"\\multicolumn{{3}}{{c}}{{$\\Ncross = {N}, T = {T}$}}")
    L.append(" & ".join(header) + " \\\\")
    sub = ["    "] + ["qmle", "lam", "var"] * len(cells)
    L.append(" & ".join(sub) + " \\\\")
    L.append("\\hline")
    case_label = {"A": "A. $\\Lam$-only",
                  "B": "B. $\\Akl{\\cdot}{\\ell}$-only",
                  "C": "C. $\\Gam$-only",
                  "D": "D. Joint",
                  "E": "E. Signed-perm.\\ null"}
    for c in cases:
        cells_row = [case_label.get(c, c)]
        for (N, T, eps) in cells:
            for m in methods:
                key = (c, m, N, T, eps)
                if key in agg:
                    cells_row.append(f"{agg[key]['hit']:.2f}")
                else:
                    cells_row.append("--")
        L.append(" & ".join(cells_row) + " \\\\")
    L.append("\\hline")
    L.append("\\end{tabular}")
    Path(out).write_text("\n".join(L) + "\n")
    print(f"\nWrote LaTeX standard table → {out}")


def latex_vanishing(agg: dict, out: str) -> None:
    eps_set = sorted({eps for (_, eps) in agg})
    methods = ("qmle", "lam", "var")
    L = ["% Auto-generated by src/aggregate.py",
         "\\begin{tabular}{lccc}",
         "\\hline\\hline",
         "$\\epsilon$ & \\textsc{qmle} & \\textsc{lam} & \\textsc{var} \\\\",
         "\\hline"]
    for eps in eps_set:
        row = [f"{eps:.2f}"]
        for m in methods:
            key = (m, eps)
            if key in agg:
                row.append(f"{agg[key]['mse']:.4f}")
            else:
                row.append("--")
        L.append(" & ".join(row) + " \\\\")
    L.append("\\hline")
    L.append("\\end{tabular}")
    Path(out).write_text("\n".join(L) + "\n")
    print(f"Wrote LaTeX vanishing table → {out}")


def latex_bs(agg: dict, out: str) -> None:
    methods = ("qmle", "lam", "var")
    label = {"qmle": "\\textsc{qmle} (ours)",
             "lam":  "\\textsc{lam} (calibration-only)",
             "var":  "\\textsc{var} (VAR-only)"}
    L = ["% Auto-generated by src/aggregate.py",
         "\\begin{tabular}{lcccc}",
         "\\hline\\hline",
         "Method & $\\Pr(n_{\\text{det}} = 2)$ & "
         "Mean $|\\cpest_1 - \\cp_1|\\,T$ & "
         "Mean $|\\cpest_2 - \\cp_2|\\,T$ & "
         "Gold-standard match \\\\",
         "\\hline"]
    for m in methods:
        if m not in agg:
            continue
        a = agg[m]
        L.append(f"{label[m]} & "
                 f"{a['n2_count']}/{a['n']} = {a['pr_n2']:.2f} & "
                 f"{a['d1_mean']:.1f} & {a['d2_mean']:.1f} & "
                 f"{a['gold_count']}/{a['n']} = {a['gold_rate']:.2f} \\\\")
    L.append("\\hline")
    L.append("\\end{tabular}")
    Path(out).write_text("\n".join(L) + "\n")
    print(f"Wrote LaTeX BS table → {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--standard", type=str, default=None)
    p.add_argument("--vanishing", type=str, default=None)
    p.add_argument("--bs", type=str, default=None)
    p.add_argument("--out_dir", type=str, default="../outputs")
    args = p.parse_args()

    if args.standard:
        agg = aggregate_standard(args.standard)
        print_standard(agg)
        latex_standard(agg, f"{args.out_dir}/table_standard.tex")
    if args.vanishing:
        agg = aggregate_vanishing(args.vanishing)
        print_vanishing(agg)
        latex_vanishing(agg, f"{args.out_dir}/table_vanishing.tex")
    if args.bs:
        agg = aggregate_bs(args.bs)
        print_bs(agg)
        latex_bs(agg, f"{args.out_dir}/table_bs.tex")


if __name__ == "__main__":
    main()
