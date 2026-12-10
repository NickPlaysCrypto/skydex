#!/usr/bin/env python3
"""Offline deterministic verification script for Skydex finding (R2-06: asserts G4-G8 end-to-end)."""
import csv
import hashlib
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
report = json.loads((HERE / "dossier.json").read_text(encoding="utf-8"))
m = report["measured"]
inf = report["inferred"]
verdict = report.get("verdict")

plx = float(m["parallax_mas"])
bias = float(m["tentative_parallax_bias_mas"]) if m.get("tentative_parallax_bias_mas") is not None else 0.0
plx_corr = plx - bias
p_yr = float(m["period_d"]) / 365.25
a0 = float(m["semi_major_axis_mas"])
m1 = float(inf["m1_msun"])

f_raw = (a0 / plx) ** 3 / (p_yr ** 2)
f_corr = (a0 / plx_corr) ** 3 / (p_yr ** 2)
amrf_corr = (f_corr / m1) ** (1.0 / 3.0)

lo, hi = 0.0, max(10.0, f_corr * 4.0 + m1 * 4.0)
while (hi ** 3) / ((m1 + hi) ** 2) < f_corr:
    hi *= 2.0
for _ in range(90):
    mid = 0.5 * (lo + hi)
    if (mid ** 3) / ((m1 + mid) ** 2) < f_corr:
        lo = mid
    else:
        hi = mid
m2_corr = 0.5 * (lo + hi)

def assert_close(label: str, actual: float, expected: float, tol: float = 1e-2) -> None:
    if not (math.isfinite(actual) and math.isfinite(expected)) or abs(actual - expected) > tol:
        raise AssertionError(f"Mismatch on {label}: recomputed {actual:.5f} != recorded {expected:.5f} (tol={tol})")

assert_close("mass_function_raw_msun", f_raw, float(inf["mass_function_raw_msun"]), tol=2e-3)
assert_close("mass_function_corr_msun", f_corr, float(inf["mass_function_corr_msun"]), tol=2e-3)
assert_close("amrf_corr", amrf_corr, float(inf["amrf_corr"]), tol=2e-3)
assert_close("m2_dark_corr_msun", m2_corr, float(inf["m2_dark_corr_msun"]), tol=5e-3)

ev = report.get("epoch_evidence")
epoch_csv = HERE / "epoch_astrometry.csv"
if verdict == "STAGED_CANDIDATE":
    if not isinstance(ev, dict):
        raise AssertionError("STAGED_CANDIDATE requires epoch_evidence in dossier.json")
    if not epoch_csv.exists():
        raise AssertionError("STAGED_CANDIDATE requires pinned epoch_astrometry.csv alongside reproduce.py")

if isinstance(ev, dict):
    # Verify decisive G6-G8 acceptance thresholds & distribution invariants directly (R2-06)
    if int(ev.get("source_id") or -1) != int(m["source_id"]):
        raise AssertionError(f"Epoch source_id mismatch: {ev.get('source_id')} != {m['source_id']}")
    if str(ev.get("data_release") or "") != "Gaia DR4":
        raise AssertionError(f"Epoch data_release mismatch: {ev.get('data_release')!r}")
    n_folds = int(ev["n_folds"])
    if n_folds < 5:
        raise AssertionError(f"5-fold CV policy violated: n_folds={n_folds} < 5")
    if float(ev["improvement_vs_5p"]) < 2.0 or float(ev["improvement_vs_scan3"]) < 2.0:
        raise AssertionError(
            f"G6 CV improvement failed threshold: vs_5p={ev['improvement_vs_5p']}, vs_scan3={ev['improvement_vs_scan3']}"
        )
    if not (0.0 < float(ev["reduced_chi2_orbit"]) <= 2.5):
        raise AssertionError(f"G6 reduced_chi2_orbit out of range: {ev['reduced_chi2_orbit']}")
    n_ctrl = int(ev["n_controls"])
    ctrl_vals = [float(x) for x in ev.get("control_delta_chi2s") or []]
    if n_ctrl < 20 or len(ctrl_vals) != n_ctrl:
        raise AssertionError(f"G7 control count mismatch: n_controls={n_ctrl}, len={len(ctrl_vals)}")
    exp_p = (1 + sum(1 for c in ctrl_vals if c >= float(ev["delta_chi2_vs_scan3"]))) / (n_ctrl + 1)
    assert_close("control_p_value_empirical", exp_p, float(ev["control_p_value"]), tol=1e-4)
    if not (0.0 <= float(ev["control_p_value"]) <= 0.05):
        raise AssertionError(f"G7 control p-value failed threshold: {ev['control_p_value']}")
    if not (1.0 <= float(ev["split_half_rms_ratio"]) <= 2.5):
        raise AssertionError(f"G7 split-half RMS ratio failed threshold: {ev['split_half_rms_ratio']}")

    sa = ev["solver_a"]
    sb = ev["solver_b"]
    dp_ab = abs(float(sa["period_d"]) - float(sb["period_d"])) / max(float(sa["period_d"]), 1e-9)
    da_ab = abs(float(sa["semi_major_axis_mas"]) - float(sb["semi_major_axis_mas"])) / max(float(sa["semi_major_axis_mas"]), 1e-9)
    de_ab = abs(float(sa["eccentricity"]) - float(sb["eccentricity"]))
    if dp_ab > 0.05 or da_ab > 0.05 or de_ab > 0.05:
        raise AssertionError(f"G8 Powell vs Nelder-Mead disagreement: dP={dp_ab:.4f}, da0={da_ab:.4f}, de={de_ab:.4f}")

    if not epoch_csv.exists():
        raise AssertionError("epoch_evidence present in dossier.json but epoch_astrometry.csv is missing")
    sha = hashlib.sha256(epoch_csv.read_bytes()).hexdigest()
    if not ev.get("epoch_csv_sha256") or sha != ev["epoch_csv_sha256"]:
        raise AssertionError(f"Epoch CSV SHA-256 mismatch: {sha} != {ev.get('epoch_csv_sha256')}")
    rows = list(csv.DictReader(epoch_csv.open("r", encoding="utf-8")))
    if len(rows) != int(ev["n_transits"]):
        raise AssertionError(f"Epoch row count mismatch: {len(rows)} != {ev['n_transits']}")

    # Pure-stdlib verification of full-data chi2, solver_b chi2, split-half RMS, and 5-fold baseline CV
    def solve_E(M: float, e: float) -> float:
        mw = (M + math.pi) % (2.0 * math.pi) - math.pi
        E = mw + e * math.sin(mw) if e < 0.8 else (0.85 * math.pi if mw > 0 else -0.85 * math.pi)
        for _ in range(30):
            f = E - e * math.sin(E) - mw
            if abs(f) < 1e-12:
                break
            fp = 1.0 - e * math.cos(E)
            E -= f / fp
        return E

    def wls_solve(X_rows, y_vals, s_vals):
        k = len(X_rows[0])
        ata = [[0.0] * k for _ in range(k)]
        aty = [0.0] * k
        for x, y, s in zip(X_rows, y_vals, s_vals):
            inv2 = 1.0 / (s * s)
            for i in range(k):
                aty[i] += x[i] * y * inv2
                for j in range(k):
                    ata[i][j] += x[i] * x[j] * inv2
        aug = [ata[i] + [aty[i]] for i in range(k)]
        for col in range(k):
            piv = max(range(col, k), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            d = aug[col][col]
            for j in range(col, k + 1):
                aug[col][j] /= d
            for r in range(k):
                if r != col:
                    fac = aug[r][col]
                    for j in range(col, k + 1):
                        aug[r][j] -= fac * aug[col][j]
        beta = [aug[i][k] for i in range(k)]
        resids = [y - sum(bi * xi for bi, xi in zip(beta, x)) for x, y in zip(X_rows, y_vals)]
        chi2 = sum((res / s) ** 2 for res, s in zip(resids, s_vals))
        return beta, resids, chi2

    def build_orbit_rows(rows_in, P, ecc, t0):
        out = []
        for r in rows_in:
            t, psi, pf = float(r["t"]), float(r["angle"]), float(r["parallax_factor"])
            tyr = t / 365.25
            sp, cp = math.sin(psi), math.cos(psi)
            E = solve_E((2.0 * math.pi / P) * (t - t0), ecc)
            xo = math.cos(E) - ecc
            yo = math.sqrt(max(0.0, 1.0 - ecc * ecc)) * math.sin(E)
            out.append([sp, cp, pf, tyr * sp, tyr * cp, xo * cp, xo * sp, yo * cp, yo * sp])
        return out

    ts, X5, Xs, ys, ss = [], [], [], [], []
    for r in rows:
        t, psi, pf, al, err = float(r["t"]), float(r["angle"]), float(r["parallax_factor"]), float(r["al"]), float(r["formal_error"])
        tyr = t / 365.25
        sp, cp = math.sin(psi), math.cos(psi)
        row5 = [sp, cp, pf, tyr * sp, tyr * cp]
        ts.append(t)
        X5.append(row5)
        Xs.append(row5 + [math.cos(2 * psi), math.sin(2 * psi), math.cos(3 * psi), math.sin(3 * psi)])
        ys.append(al)
        ss.append(err)

    _, _, chi2_5p = wls_solve(X5, ys, ss)
    _, _, chi2_scan3 = wls_solve(Xs, ys, ss)
    Xo_a = build_orbit_rows(rows, float(sa["period_d"]), float(sa["eccentricity"]), float(sa["t_periastron_d"]))
    _, resid_a, chi2_orb_a = wls_solve(Xo_a, ys, ss)
    Xo_b = build_orbit_rows(rows, float(sb["period_d"]), float(sb["eccentricity"]), float(sb["t_periastron_d"]))
    _, _, chi2_orb_b = wls_solve(Xo_b, ys, ss)
    assert_close("chi2_5p", chi2_5p, float(ev["chi2_5p"]), tol=1.0)
    assert_close("chi2_5p_scan3", chi2_scan3, float(ev["chi2_5p_scan3"]), tol=1.0)
    assert_close("chi2_5p_orbit", chi2_orb_a, float(ev["chi2_5p_orbit"]), tol=1.0)
    assert_close("solver_b_chi2", chi2_orb_b, float(sb["chi2"]), tol=1.0)
    assert_close("delta_chi2_vs_scan3", max(0.0, chi2_scan3 - chi2_orb_a), float(ev["delta_chi2_vs_scan3"]), tol=1.0)

    # Recompute split-half RMS directly from time-ordered orbit residuals
    order = sorted(range(len(ts)), key=lambda i: ts[i])
    half = len(order) // 2
    rms_h1 = math.sqrt(sum(resid_a[i] ** 2 for i in order[:half]) / half)
    rms_h2 = math.sqrt(sum(resid_a[i] ** 2 for i in order[half:]) / (len(order) - half))
    split_ratio = max(rms_h1, rms_h2) / max(min(rms_h1, rms_h2), 1e-9)
    assert_close("split_half_rms_ratio", split_ratio, float(ev["split_half_rms_ratio"]), tol=0.05)

    # Recompute 5-fold baseline CV (5p & 5p+scan3) directly from fold_assignments
    folds = [int(f) for f in ev["fold_assignments"]]
    if len(folds) != len(rows) or len(set(folds)) != n_folds:
        raise AssertionError("Invalid fold_assignments receipt")
    sq5, sqs = 0.0, 0.0
    for f_idx in range(n_folds):
        tr = [i for i, f in enumerate(folds) if f != f_idx]
        va = [i for i, f in enumerate(folds) if f == f_idx]
        b5, _, _ = wls_solve([X5[i] for i in tr], [ys[i] for i in tr], [ss[i] for i in tr])
        bs, _, _ = wls_solve([Xs[i] for i in tr], [ys[i] for i in tr], [ss[i] for i in tr])
        for i in va:
            sq5 += (ys[i] - sum(bi * xi for bi, xi in zip(b5, X5[i]))) ** 2
            sqs += (ys[i] - sum(bi * xi for bi, xi in zip(bs, Xs[i]))) ** 2
    assert_close("rms_5p_mas", math.sqrt(sq5 / len(rows)), float(ev["rms_5p_mas"]), tol=5e-3)
    assert_close("rms_5p_scan3_mas", math.sqrt(sqs / len(rows)), float(ev["rms_5p_scan3_mas"]), tol=5e-3)

    # Mandatory full end-to-end G6-G8 refit (self-contained numpy+scipy, zero private package deps; R2-06 fail-closed)
    try:
        import numpy as np
        from scipy.optimize import minimize
    except ImportError as exc:
        raise RuntimeError(
            "Mandatory full G6-G8 reproduction requires numpy and scipy (cannot certify orbit CV/controls in stdlib-only mode)."
        ) from exc

    DAYS_PER_JULIAN_YEAR = 365.25

    def _solve_kepler_vec(mean_anom, eccentricity):
        m = np.asarray(mean_anom, dtype=np.float64)
        mw = (m + np.pi) % (2.0 * np.pi) - np.pi
        e = float(eccentricity)
        if e == 0.0:
            return mw.copy()
        E = np.where(e < 0.8, mw + e * np.sin(mw), np.sign(mw) * np.pi * 0.85)
        E = np.where(mw == 0.0, 0.0, E)
        for _ in range(30):
            sE, cE = np.sin(E), np.cos(E)
            f = E - e * sE - mw
            if np.max(np.abs(f)) < 1e-12:
                break
            fp = 1.0 - e * cE
            fpp = e * sE
            denom = fp - 0.5 * f * fpp / np.maximum(fp, 1e-15)
            E = E - f / np.where(np.abs(denom) > 1e-15, denom, 1e-15)
        return E

    def _orb_xy(t_arr, period_d, ecc, t0):
        E = _solve_kepler_vec((2.0 * math.pi / period_d) * (t_arr - t0), ecc)
        return np.cos(E) - ecc, math.sqrt(max(0.0, 1.0 - ecc * ecc)) * np.sin(E)

    def _ti_to_a0(A, B, F, G):
        u = 0.5 * (A * A + B * B + F * F + G * G)
        v = A * G - B * F
        return math.sqrt(max(0.0, u + math.sqrt(max(0.0, u * u - v * v))))

    def _X5(t_arr, psi_arr, pf_arr):
        tyr = t_arr / DAYS_PER_JULIAN_YEAR
        s, c = np.sin(psi_arr), np.cos(psi_arr)
        return np.column_stack([s, c, pf_arr, tyr * s, tyr * c])

    def _Xscan3(t_arr, psi_arr, pf_arr):
        return np.hstack([_X5(t_arr, psi_arr, pf_arr), np.column_stack([np.cos(2.0 * psi_arr), np.sin(2.0 * psi_arr), np.cos(3.0 * psi_arr), np.sin(3.0 * psi_arr)])])

    def _Xorb(t_arr, psi_arr, pf_arr, period_d, ecc, t0):
        X, Y = _orb_xy(t_arr, period_d, ecc, t0)
        s, c = np.sin(psi_arr), np.cos(psi_arr)
        return np.hstack([_X5(t_arr, psi_arr, pf_arr), np.column_stack([X * c, X * s, Y * c, Y * s])])

    def _wls_np(X, y, sig):
        w = 1.0 / sig
        beta, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        resid = y - X @ beta
        return beta, resid, float(np.sum((resid * w) ** 2))

    def _scan_grid(t_arr, psi_arr, pf_arr, y_arr, s_arr, pmin, pmax, nper):
        scored = []
        for p in np.geomspace(pmin, pmax, nper):
            pf_val = float(p)
            best = (math.inf, pf_val, 0.1, 0.0)
            for ecc in (0.05, 0.45):
                for ph in (0.0, 0.25, 0.5, 0.75):
                    t0 = ph * pf_val
                    _, _, c2 = _wls_np(_Xorb(t_arr, psi_arr, pf_arr, pf_val, ecc, t0), y_arr, s_arr)
                    if c2 < best[0]:
                        best = (c2, pf_val, ecc, t0)
            scored.append(best)
        scored.sort(key=lambda x: x[0])
        return scored[:5]

    def _fit_orb(t_arr, psi_arr, pf_arr, y_arr, s_arr, method, pmin, pmax, nper, nstarts, maxiter):
        seeds = _scan_grid(t_arr, psi_arr, pf_arr, y_arr, s_arr, pmin, pmax, nper)
        lo_lp, hi_lp = math.log(pmin), math.log(pmax)
        def obj(theta):
            lp, ecc, ph = float(theta[0]), float(theta[1]), float(theta[2])
            if not (lo_lp <= lp <= hi_lp) or not (0.0 <= ecc <= 0.94):
                return 1e18
            p = math.exp(lp)
            _, _, c2 = _wls_np(_Xorb(t_arr, psi_arr, pf_arr, p, ecc, ph * p), y_arr, s_arr)
            return c2
        opts = {"xtol": 1e-4, "ftol": 1e-4, "maxiter": maxiter} if method == "Powell" else {"xatol": 1e-4, "fatol": 1e-4, "maxiter": maxiter}
        best_val, best_p = math.inf, (seeds[0][1], seeds[0][2], seeds[0][3])
        for _, p0, e0, t0 in seeds[:nstarts]:
            res = minimize(obj, x0=np.array([math.log(p0), e0, t0 / p0], dtype=np.float64), method=method, options=opts)
            if res.fun < best_val:
                best_val = float(res.fun)
                pf_fit = math.exp(float(res.x[0]))
                best_p = (pf_fit, max(0.0, min(0.94, float(res.x[1]))), float(res.x[2]) * pf_fit)
        pf_fit, e_fit, t0_fit = best_p
        t0_wrap = ((t0_fit + 0.5 * pf_fit) % pf_fit) - 0.5 * pf_fit
        beta, resid, c2 = _wls_np(_Xorb(t_arr, psi_arr, pf_arr, pf_fit, e_fit, t0_wrap), y_arr, s_arr)
        a0_fit = _ti_to_a0(float(beta[5]), float(beta[6]), float(beta[7]), float(beta[8]))
        dof = max(1, len(t_arr) - 12)
        return {"period_d": pf_fit, "ecc": e_fit, "t0": t0_wrap, "a0": a0_fit, "chi2": c2, "red_chi2": c2 / dof, "resid": resid}

    t_np = np.array(ts, dtype=np.float64)
    psi_np = np.array([float(r["angle"]) for r in rows], dtype=np.float64)
    pf_np = np.array([float(r["parallax_factor"]) for r in rows], dtype=np.float64)
    y_np = np.array(ys, dtype=np.float64)
    s_np = np.array(ss, dtype=np.float64)
    n_obs = len(t_np)

    scfg = ev.get("solver_config") or {}
    pmin = float(scfg.get("period_min_d", 30.0))
    pmax = float(scfg.get("period_max_d", 3500.0))
    nper = int(scfg.get("search_n_periods", 48))
    nstarts = int(scfg.get("search_n_starts", 2))
    seed = int(ev.get("control_seed", 42))

    _, resid_s3_np, chi2_s3_np = _wls_np(_Xscan3(t_np, psi_np, pf_np), y_np, s_np)
    rec_a = _fit_orb(t_np, psi_np, pf_np, y_np, s_np, "Powell", pmin, pmax, nper, nstarts, 400)
    rec_b = _fit_orb(t_np, psi_np, pf_np, y_np, s_np, "Nelder-Mead", pmin, pmax, max(nper + 15, 65), nstarts + 1, 600)

    order_np = np.argsort(t_np)
    f_assign = [0] * n_obs
    for rank, idx in enumerate(order_np):
        f_assign[int(idx)] = int(rank % n_folds)
    X5_all, Xs_all = _X5(t_np, psi_np, pf_np), _Xscan3(t_np, psi_np, pf_np)
    p5_arr, ps_arr, po_arr = np.zeros(n_obs), np.zeros(n_obs), np.zeros(n_obs)
    for f_idx in range(n_folds):
        va = np.array([i for i, fv in enumerate(f_assign) if fv == f_idx], dtype=int)
        tr_m = np.ones(n_obs, dtype=bool)
        tr_m[va] = False
        b5, _, _ = _wls_np(X5_all[tr_m], y_np[tr_m], s_np[tr_m])
        bs, _, _ = _wls_np(Xs_all[tr_m], y_np[tr_m], s_np[tr_m])
        p5_arr[va] = X5_all[va] @ b5
        ps_arr[va] = Xs_all[va] @ bs
        ff = _fit_orb(t_np[tr_m], psi_np[tr_m], pf_np[tr_m], y_np[tr_m], s_np[tr_m], "Powell", pmin, pmax, nper, nstarts, 400)
        bo, _, _ = _wls_np(_Xorb(t_np[tr_m], psi_np[tr_m], pf_np[tr_m], ff["period_d"], ff["ecc"], ff["t0"]), y_np[tr_m], s_np[tr_m])
        po_arr[va] = _Xorb(t_np[va], psi_np[va], pf_np[va], ff["period_d"], ff["ecc"], ff["t0"]) @ bo

    rec_rms_5p = float(np.sqrt(np.mean((y_np - p5_arr) ** 2)))
    rec_rms_s3 = float(np.sqrt(np.mean((y_np - ps_arr) ** 2)))
    rec_rms_orb = float(np.sqrt(np.mean((y_np - po_arr) ** 2)))
    rec_imp_5p = rec_rms_5p / max(rec_rms_orb, 1e-9)
    rec_imp_s3 = rec_rms_s3 / max(rec_rms_orb, 1e-9)

    resid_sorted = rec_a["resid"][order_np]
    h_n = n_obs // 2
    rec_sh = max(float(np.sqrt(np.mean(resid_sorted[:h_n] ** 2))), float(np.sqrt(np.mean(resid_sorted[h_n:] ** 2)))) / max(
        min(float(np.sqrt(np.mean(resid_sorted[:h_n] ** 2))), float(np.sqrt(np.mean(resid_sorted[h_n:] ** 2)))), 1e-9
    )

    real_dc = max(0.0, chi2_s3_np - rec_a["chi2"])
    base_s3 = y_np - resid_s3_np
    z_res = resid_s3_np / s_np
    rng = np.random.default_rng(seed)
    c_deltas = []
    for _ in range(n_ctrl):
        perm = rng.permutation(n_obs)
        y_c = base_s3 + z_res[perm] * s_np
        _, _, c_s3 = _wls_np(Xs_all, y_c, s_np)
        cf = _fit_orb(t_np, psi_np, pf_np, y_c, s_np, "Powell", pmin, pmax, nper, nstarts, 400)
        c_deltas.append(round(max(0.0, c_s3 - cf["chi2"]), 4))
    rec_p = (1.0 + sum(1 for d in c_deltas if d >= real_dc)) / (n_ctrl + 1.0)
    rec_max_c = max(c_deltas) if c_deltas else 0.0

    rec_dp = abs(rec_a["period_d"] - rec_b["period_d"]) / max(rec_a["period_d"], 1e-9)
    rec_da0 = abs(rec_a["a0"] - rec_b["a0"]) / max(rec_a["a0"], 1e-9)
    rec_de = abs(rec_a["ecc"] - rec_b["ecc"])

    # Assert recomputed G6-G8 metrics match recorded receipts AND independently satisfy acceptance criteria
    assert_close("recomputed_rms_5p_orbit_mas", rec_rms_orb, float(ev["rms_5p_orbit_mas"]), tol=0.02)
    assert_close("recomputed_improvement_vs_5p", rec_imp_5p, float(ev["improvement_vs_5p"]), tol=0.25)
    assert_close("recomputed_improvement_vs_scan3", rec_imp_s3, float(ev["improvement_vs_scan3"]), tol=0.25)
    assert_close("recomputed_control_p_value", rec_p, float(ev["control_p_value"]), tol=1e-4)
    assert_close("recomputed_control_max_delta_chi2", rec_max_c, float(ev["control_max_delta_chi2"]), tol=5.0)
    assert_close("recomputed_split_half_rms_ratio", rec_sh, float(ev["split_half_rms_ratio"]), tol=0.05)
    assert_close("recomputed_solver_a_period_d", rec_a["period_d"], float(sa["period_d"]), tol=max(1.0, 0.01 * float(sa["period_d"])))
    assert_close("recomputed_solver_b_period_d", rec_b["period_d"], float(sb["period_d"]), tol=max(1.0, 0.01 * float(sb["period_d"])))
    assert_close("recomputed_solver_a_a0", rec_a["a0"], float(sa["semi_major_axis_mas"]), tol=0.05)

    if rec_imp_5p < 2.0 or rec_imp_s3 < 2.0:
        raise AssertionError(f"Recomputed G6 CV improvement failed: vs_5p={rec_imp_5p:.2f}, vs_scan3={rec_imp_s3:.2f}")
    if not (0.0 < rec_a["red_chi2"] <= 2.5):
        raise AssertionError(f"Recomputed G6 reduced chi2 failed: {rec_a['red_chi2']:.2f}")
    if n_ctrl < 20 or not (0.0 <= rec_p <= 0.05):
        raise AssertionError(f"Recomputed G7 control check failed: N={n_ctrl}, p={rec_p:.4f}")
    if not (1.0 <= rec_sh <= 2.5):
        raise AssertionError(f"Recomputed G7 split-half check failed: ratio={rec_sh:.2f}")
    if rec_dp > 0.05 or rec_da0 > 0.05 or rec_de > 0.05:
        raise AssertionError(f"Recomputed G8 solver agreement failed: dP={rec_dp:.4f}, da0={rec_da0:.4f}, de={rec_de:.4f}")
    print(f"Full end-to-end G6-G8 refit PASSED (5-fold CV={rec_imp_s3:.2f}x, control p={rec_p:.4f}, N={n_ctrl})")

    # Optional independent Gaia DR4 RVS radial-velocity verification (zero-free-orbit test)
    rvs_ev = report.get("rvs_evidence")
    rvs_csv = HERE / "rvs_epochs.csv"
    if isinstance(rvs_ev, dict):
        if not rvs_csv.exists():
            raise AssertionError("rvs_evidence present in dossier.json but rvs_epochs.csv is missing")
        rvs_sha = hashlib.sha256(rvs_csv.read_bytes()).hexdigest()
        if not rvs_ev.get("rvs_csv_sha256") or rvs_sha != rvs_ev["rvs_csv_sha256"]:
            raise AssertionError(f"RVS CSV SHA-256 mismatch: {rvs_sha} != {rvs_ev.get('rvs_csv_sha256')}")
        rvs_rows = list(csv.DictReader(rvs_csv.open("r", encoding="utf-8")))
        if len(rvs_rows) != int(rvs_ev["n_rvs"]):
            raise AssertionError(f"RVS row count mismatch: {len(rvs_rows)} != {rvs_ev['n_rvs']}")
        rt = np.array([float(r["t"]) for r in rvs_rows], dtype=np.float64)
        rv_y = np.array([float(r["radial_velocity_km_s"]) for r in rvs_rows], dtype=np.float64)
        rv_e = np.array([float(r["radial_velocity_error_km_s"]) for r in rvs_rows], dtype=np.float64)
        a1_km = (float(sa["semi_major_axis_mas"]) / float(sa["parallax_mas"])) * 149_597_870.7
        k1_pred = (2.0 * math.pi * a1_km * math.sin(math.radians(float(sa["inclination_deg"])))) / (
            float(sa["period_d"]) * 86400.0 * math.sqrt(max(1e-9, 1.0 - float(sa["eccentricity"]) ** 2))
        )
        E_rv = _solve_kepler_vec((2.0 * math.pi / float(sa["period_d"])) * (rt - float(sa["t_periastron_d"])), float(sa["eccentricity"]))
        nu_rv = 2.0 * np.arctan2(
            math.sqrt(1.0 + float(sa["eccentricity"])) * np.sin(0.5 * E_rv),
            math.sqrt(1.0 - float(sa["eccentricity"])) * np.cos(0.5 * E_rv),
        )
        w_inv = 1.0 / (rv_e ** 2)
        c2_const = float(np.sum(((rv_y - float(np.sum(w_inv * rv_y) / np.sum(w_inv))) / rv_e) ** 2))
        w_rad = math.radians(float(rvs_ev["resolved_omega_deg"]))
        shape = np.cos(nu_rv + w_rad) + float(sa["eccentricity"]) * math.cos(w_rad)
        gam_l = float(np.sum(w_inv * (rv_y - k1_pred * shape)) / np.sum(w_inv))
        c2_locked = float(np.sum(((rv_y - (gam_l + k1_pred * shape)) / rv_e) ** 2))
        Xrv = np.column_stack([np.ones_like(shape), shape])
        b_rv, *_ = np.linalg.lstsq(Xrv / rv_e[:, None], rv_y / rv_e, rcond=None)
        assert_close("rvs_k1_pred_dark_km_s", k1_pred, float(rvs_ev["k1_pred_dark_km_s"]), tol=0.05)
        assert_close("rvs_k1_obs_km_s", float(b_rv[1]), float(rvs_ev["k1_obs_km_s"]), tol=0.05)
        assert_close("rvs_chi2_const", c2_const, float(rvs_ev["chi2_const"]), tol=0.5)
        assert_close("rvs_chi2_locked_k1", c2_locked, float(rvs_ev["chi2_locked_k1"]), tol=0.5)
        print(
            f"Independent Gaia DR4 RVS verification PASSED (N={len(rvs_rows)}, "
            f"K1_obs={b_rv[1]:.2f} vs K1_pred={k1_pred:.2f} km/s, chi2_const={c2_const:.1f} -> chi2_locked={c2_locked:.1f})"
        )

    # Optional offline verification of pinned multi-wavelength SED & ground-based RV phase match
    mw = report.get("multiwavelength_context")
    if isinstance(mw, dict):
        sed = mw.get("sed_ms_triple_test")
        tm = mw.get("tmass")
        if isinstance(sed, dict) and isinstance(tm, dict) and m.get("phot_g_mean_mag") is not None:
            dist_corr = float(inf["distance_corr_pc"])
            dm_calc = 5.0 * math.log10(dist_corr) - 5.0
            mg0_calc = float(m["phot_g_mean_mag"]) - dm_calc - float(sed["a_g_mag"])
            mks0_calc = float(tm["ks_m"]) - dm_calc - float(sed["a_ks_mag"])
            assert_close("sed_M_G_0", mg0_calc, float(sed["m_g_0"]), tol=0.02)
            assert_close("sed_M_Ks_0", mks0_calc, float(sed["m_ks_0"]), tol=0.02)
            print(f"Multi-wavelength SED absolute magnitudes PASSED (M_G,0={mg0_calc:.3f}, M_Ks,0={mks0_calc:.3f} at d={dist_corr:.1f} pc)")

        gspec = mw.get("ground_spectroscopy")
        if isinstance(gspec, dict) and isinstance(rvs_ev, dict) and gspec.get("epochs"):
            mjd_ref = float(gspec.get("gaia_j2017_5_mjd", 57936.375))
            a1_km_g = (float(sa["semi_major_axis_mas"]) / float(sa["parallax_mas"])) * 149_597_870.7
            k1_g = (2.0 * math.pi * a1_km_g * math.sin(math.radians(float(sa["inclination_deg"])))) / (
                float(sa["period_d"]) * 86400.0 * math.sqrt(max(1e-9, 1.0 - float(sa["eccentricity"]) ** 2))
            )
            w_g = math.radians(float(rvs_ev["resolved_omega_deg"]))
            gam_g = float(rvs_ev["gamma_locked_km_s"])
            preds_g = []
            for ep_g in gspec["epochs"]:
                t_rel_g = float(ep_g["mjd"]) - mjd_ref
                E_g = float(_solve_kepler_vec(np.array([(2.0 * math.pi / float(sa["period_d"])) * (t_rel_g - float(sa["t_periastron_d"]))]), float(sa["eccentricity"]))[0])
                nu_g = 2.0 * math.atan2(
                    math.sqrt(1.0 + float(sa["eccentricity"])) * math.sin(0.5 * E_g),
                    math.sqrt(1.0 - float(sa["eccentricity"])) * math.cos(0.5 * E_g),
                )
                rv_p_g = gam_g + k1_g * (math.cos(nu_g + w_g) + float(sa["eccentricity"]) * math.cos(w_g))
                preds_g.append(rv_p_g)
                if ep_g.get("gaia_pred_rv_km_s") is not None:
                    assert_close(f"ground_spec_pred_rv_{ep_g.get('obsid')}", rv_p_g, float(ep_g["gaia_pred_rv_km_s"]), tol=0.6)
            if len(gspec["epochs"]) >= 2 and gspec.get("delta_rv_pred_km_s") is not None:
                pred_drv = preds_g[-1] - preds_g[0]
                obs_drv = float(gspec["epochs"][-1]["rv_km_s"]) - float(gspec["epochs"][0]["rv_km_s"])
                err_drv = math.hypot(float(gspec["epochs"][0]["rv_err_km_s"]), float(gspec["epochs"][-1]["rv_err_km_s"]))
                assert_close("ground_spec_delta_rv_pred", pred_drv, float(gspec["delta_rv_pred_km_s"]), tol=0.6)
                z_drv = abs(obs_drv - pred_drv) / max(err_drv, 1e-6)
                if z_drv > 3.0:
                    raise AssertionError(f"Ground-based delta-RV inconsistent with Gaia orbit: obs={obs_drv:+.2f} vs pred={pred_drv:+.2f} ({z_drv:.2f} sigma)")
                print(
                    f"Independent {gspec.get('survey', 'ground')} RV phase check PASSED "
                    f"(ΔRV_obs={obs_drv:+.2f}±{err_drv:.2f} vs ΔRV_pred={pred_drv:+.2f} km/s, {z_drv:.2f}σ)"
                )

print(f"Target: Gaia DR4 {m['source_id']} ({m.get('nss_table')})")
print(f"Orbit: P = {m['period_d']:.2f} d, e = {m['eccentricity']:.3f}, a0 = {a0:.3f} mas")
print(f"Parallax: raw = {plx:.4f} mas, zp-corrected = {plx_corr:.4f} mas (bias = {bias:+.4f} mas)")
print(f"Mass function: f(M)_raw = {f_raw:.3f} Msun, f(M)_corr = {f_corr:.3f} Msun")
print(f"AMRF (corr, M1={m1:.2f} Msun [{inf['m1_provenance']}]): {amrf_corr:.3f} -> M2_dark = {m2_corr:.2f} Msun")
print("ALL ASSERTIONS PASSED")
