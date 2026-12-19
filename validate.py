"""Validation figure: panel method vs exact Karman-Trefftz flow, boundary layer vs flat-plate theory."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import airfoil as af


def main(out="docs/validation.png"):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))

    # 1) Cp against the exact conformal-map solution
    alpha = 4.0
    nodes, cp_exact, cl_exact = af.karman_trefftz(n=200, alpha_deg=alpha)
    inv = af.solve_inviscid(nodes, alpha)
    a = ax[0]
    a.plot(nodes[:, 0], cp_exact, "k-", lw=1, label=f"exact ($C_l$ = {cl_exact:.4f})")
    a.plot(inv.xc[::3], inv.cp[::3], "o", ms=3.5, mfc="none", color="#c0392b",
           label=f"panel, N = 200 ($C_l$ = {inv.cl:.4f})")
    a.invert_yaxis()
    a.set(xlabel="x/c", ylabel="$C_p$", title=f"Kármán–Trefftz airfoil, α = {alpha:g}°")
    a.legend()
    a.grid(alpha=0.3)

    # 2) lift convergence with panel count
    a = ax[1]
    ns = np.array([20, 40, 80, 160, 320, 640])
    err = []
    for n in ns:
        nodes, _, cl_ex = af.karman_trefftz(n=int(n), alpha_deg=alpha)
        err.append(abs(af.solve_inviscid(nodes, alpha).cl - cl_ex) / cl_ex)
    err = np.array(err)
    p = np.polyfit(np.log(ns), np.log(err), 1)[0]
    a.loglog(ns, err, "o-", color="#2471a3", label=f"observed order ≈ {-p:.1f}")
    a.set(xlabel="number of panels N", ylabel="|$C_l$ − $C_{l,exact}$| / $C_{l,exact}$",
          title="Lift error vs panel count")
    a.set_xticks(ns, [str(n) for n in ns])
    a.minorticks_off()
    a.legend()
    a.grid(alpha=0.3, which="both")

    # 3) flat-plate boundary layer
    a = ax[2]
    s = np.linspace(0, 1, 2001)
    res = np.logspace(5, 8, 13)
    lam = [2 * af.march(s, np.ones_like(s), r).theta[-1] for r in res]
    tur = [2 * af.march(s, np.ones_like(s), r, force_turbulent_at=0.0).theta[-1] for r in res]
    a.loglog(res, lam, "o", mfc="none", color="#c0392b", label="Thwaites, free transition (Michel)")
    a.loglog(res, 1.328 / np.sqrt(res), "k-", lw=1, label="Blasius 1.328/√Re")
    a.loglog(res, tur, "s", mfc="none", color="#1e8449", label="Head, tripped at x = 0")
    a.loglog(res, 0.074 * res ** -0.2, "k--", lw=1, label="Prandtl 0.074 Re$^{-1/5}$")
    a.set(xlabel="$Re_L$", ylabel="$C_D$ (one side) = 2θ(L)/L", title="Flat plate skin-friction drag")
    a.legend(fontsize=8)
    a.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("figure ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/validation.png")
    main(ap.parse_args().out)
