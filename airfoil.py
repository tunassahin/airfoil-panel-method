"""2D airfoil aerodynamics: linear-strength vortex panel method + integral boundary layer.

Inviscid part
    Linear-strength vortex panels (Kuethe & Chow formulation), flow tangency at
    panel midpoints, Kutta condition gamma_TE,lower + gamma_TE,upper = 0.

Viscous part (one-way coupled, no displacement-thickness iteration)
    laminar   : Thwaites' method with Cebeci-Bradshaw closure for H(lambda), l(lambda)
    transition: Michel's criterion, or forced at laminar separation (lambda < -0.09)
    turbulent : Head's entrainment method with the Ludwieg-Tillmann skin friction law
    drag      : Squire-Young formula at the trailing edge, upper + lower surface

All quantities are non-dimensional: chord c = 1, free-stream speed V = 1.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- geometry


def naca4(code: str, n_panels: int = 160) -> np.ndarray:
    """NACA 4-digit coordinates with cosine spacing and a closed trailing edge.

    Points are ordered clockwise: trailing edge -> lower surface -> leading edge
    -> upper surface -> trailing edge. Returns an array of shape (n_panels + 1, 2).
    """
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"expected a 4-digit NACA code, got {code!r}")
    if n_panels % 2:
        raise ValueError("n_panels must be even")
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    if m > 0 and p == 0:
        raise ValueError(f"NACA {code}: camber without a position (second digit 0) is not a valid section")
    if t == 0:
        raise ValueError(f"NACA {code}: zero thickness; the panel method needs a closed body")

    beta = np.linspace(0.0, np.pi, n_panels // 2 + 1)
    x = 0.5 * (1.0 - np.cos(beta))  # cosine spacing clusters points at LE and TE
    # last coefficient -0.1036 (instead of -0.1015) closes the trailing edge
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1036 * x**4)

    yc = np.zeros_like(x)
    dyc = np.zeros_like(x)
    if m > 0:
        fwd = x < p
        yc[fwd] = m / p**2 * (2 * p * x[fwd] - x[fwd] ** 2)
        dyc[fwd] = 2 * m / p**2 * (p - x[fwd])
        yc[~fwd] = m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x[~fwd] - x[~fwd] ** 2)
        dyc[~fwd] = 2 * m / (1 - p) ** 2 * (p - x[~fwd])
    th = np.arctan(dyc)

    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)

    lower = np.column_stack([xl[::-1], yl[::-1]])  # TE -> LE
    upper = np.column_stack([xu[1:], yu[1:]])      # LE -> TE (LE point not repeated)
    return np.vstack([lower, upper])


# --------------------------------------------------------------------------- inviscid


@dataclass
class Inviscid:
    nodes: np.ndarray       # (N+1, 2) panel end points
    xc: np.ndarray          # (N,) control point x
    yc: np.ndarray          # (N,) control point y
    length: np.ndarray      # (N,) panel lengths
    theta: np.ndarray       # (N,) panel angles
    gamma: np.ndarray       # (N+1,) vortex strength at nodes (gamma / V)
    vt: np.ndarray          # (N,) tangential surface velocity at control points (/V)
    cp: np.ndarray          # (N,) pressure coefficient
    alpha_deg: float
    cl: float               # from circulation (Kutta-Joukowski)
    cl_pressure: float      # from integrating Cp (consistency check)
    cm_quarter: float       # pitching moment about x/c = 0.25
    chord: float


def _influence(nodes: np.ndarray):
    """Normal and tangential influence matrices for linear vortex panels."""
    X, Y = nodes[:, 0], nodes[:, 1]
    n = len(X) - 1
    xc = 0.5 * (X[:-1] + X[1:])
    yc = 0.5 * (Y[:-1] + Y[1:])
    dx, dy = np.diff(X), np.diff(Y)
    S = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)

    xi = xc[:, None] - X[None, :-1]
    eta = yc[:, None] - Y[None, :-1]
    thi, thj = th[:, None], th[None, :]
    Sj = S[None, :]

    A = -xi * np.cos(thj) - eta * np.sin(thj)
    B = xi**2 + eta**2
    C = np.sin(thi - thj)
    D = np.cos(thi - thj)
    E = xi * np.sin(thj) - eta * np.cos(thj)
    F = np.log1p((Sj**2 + 2 * A * Sj) / B)
    G = np.arctan2(E * Sj, B + A * Sj)
    P = xi * np.sin(thi - 2 * thj) + eta * np.cos(thi - 2 * thj)
    Q = xi * np.cos(thi - 2 * thj) - eta * np.sin(thi - 2 * thj)

    CN2 = D + 0.5 * Q * F / Sj - (A * C + D * E) * G / Sj
    CN1 = 0.5 * D * F + C * G - CN2
    CT2 = C + 0.5 * P * F / Sj + (A * D - C * E) * G / Sj
    CT1 = 0.5 * C * F - D * G - CT2

    idx = np.arange(n)
    CN1[idx, idx], CN2[idx, idx] = -1.0, 1.0
    CT1[idx, idx], CT2[idx, idx] = 0.5 * np.pi, 0.5 * np.pi

    AN = np.zeros((n + 1, n + 1))
    AT = np.zeros((n, n + 1))
    AN[:n, :n] += CN1
    AN[:n, 1:] += CN2
    AT[:, :n] += CT1
    AT[:, 1:] += CT2
    return AN, AT, xc, yc, S, th


def solve_inviscid(nodes: np.ndarray, alpha_deg: float) -> Inviscid:
    """Solve the potential flow around a closed body at angle of attack alpha."""
    a = np.radians(alpha_deg)
    AN, AT, xc, yc, S, th = _influence(nodes)
    n = len(S)

    rhs = np.zeros(n + 1)
    rhs[:n] = np.sin(th - a)
    AN[n, :] = 0.0
    AN[n, 0] = AN[n, n] = 1.0  # Kutta condition: gamma_1 + gamma_{N+1} = 0

    g = np.linalg.solve(AN, rhs)            # g = gamma / (2 pi V)
    vt = np.cos(th - a) + AT @ g
    cp = 1.0 - vt**2
    gamma = 2 * np.pi * g

    chord = nodes[:, 0].max() - nodes[:, 0].min()
    circulation = np.sum(0.5 * (gamma[:-1] + gamma[1:]) * S)
    cl = 2.0 * circulation / chord

    # pressure force: -cp * n * ds, outward normal for a clockwise contour
    nx, ny = -np.sin(th), np.cos(th)
    fx = np.sum(-cp * nx * S) / chord
    fy = np.sum(-cp * ny * S) / chord
    cl_p = fy * np.cos(a) - fx * np.sin(a)
    x_ref = nodes[:, 0].min() + 0.25 * chord
    cm = np.sum(-cp * S * (-(xc - x_ref) * ny + yc * nx)) / chord**2

    return Inviscid(nodes, xc, yc, S, th, gamma, vt, cp, alpha_deg,
                    cl, cl_p, cm, chord)


# --------------------------------------------------------------------------- boundary layer

LAMINAR_SEP_LAMBDA = -0.09
X_END = 0.99  # boundary layer is evaluated up to this x/c (see analyse)
TURBULENT_SEP_H = 2.4


def _thwaites_closure(lam):
    """Cebeci & Bradshaw fits for shape factor H and shear function l."""
    lam = np.asarray(lam, dtype=float)
    pos = lam >= 0
    H = np.where(pos, 2.61 - 3.75 * lam + 5.24 * lam**2,
                 2.088 + 0.0731 / (lam + 0.14))
    l = np.where(pos, 0.22 + 1.57 * lam - 1.8 * lam**2,
                 0.22 + 1.402 * lam + 0.018 * lam / (lam + 0.107))
    return H, l


def _h1_of_h(H):
    H = np.asarray(H, dtype=float)
    return np.where(H <= 1.6, 3.3 + 0.8234 * (H - 1.1) ** -1.287,
                    3.3 + 1.5501 * (H - 0.6778) ** -3.064)


def _h_of_h1(H1):
    H1 = np.maximum(np.asarray(H1, dtype=float), 3.3 + 1e-6)
    return np.where(H1 >= 5.3, 0.86 * (H1 - 3.3) ** -0.777 + 1.1,
                    1.1538 * (H1 - 3.3) ** -0.326 + 0.6778)


def _cf_ludwieg_tillmann(H, re_theta):
    return 0.246 * 10 ** (-0.678 * H) * np.maximum(re_theta, 1.0) ** -0.268


def michel_transition(re_theta, re_x):
    """True where Michel's criterion predicts transition."""
    return re_theta > 1.174 * (1 + 22400 / np.maximum(re_x, 1.0)) * np.maximum(re_x, 1.0) ** 0.46


@dataclass
class Surface:
    s: np.ndarray        # arc length from stagnation point
    x: np.ndarray
    ue: np.ndarray       # edge velocity
    theta: np.ndarray    # momentum thickness
    H: np.ndarray        # shape factor
    cf: np.ndarray       # skin friction coefficient
    turbulent: np.ndarray
    x_transition: float = np.nan
    x_separation: float = np.nan     # turbulent separation (H > 2.4), NaN if attached
    laminar_bubble: bool = False      # transition forced by laminar separation


def march(s, ue, re, n_crit_x=None, force_turbulent_at=None) -> Surface:
    """March the integral boundary-layer equations along one surface.

    s, ue : arc length and edge velocity, starting at the stagnation point (ue[0] ~ 0).
    re    : chord Reynolds number V c / nu.
    force_turbulent_at : optional arc length at which transition is forced (trip).
    """
    s = np.asarray(s, float)
    ue = np.maximum(np.asarray(ue, float), 1e-8)
    nu = 1.0 / re
    n = len(s)
    due = np.gradient(ue, s)

    theta = np.zeros(n)
    H = np.zeros(n)
    cf = np.zeros(n)
    turb = np.zeros(n, bool)
    out = Surface(s, np.zeros(n), ue, theta, H, cf, turb)

    # --- laminar: Thwaites, theta^2 Ue^6 = 0.45 nu * int Ue^5 ds
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (ue[1:] ** 5 + ue[:-1] ** 5) * np.diff(s))])
    k = 0
    for k in range(n):
        if k == 0:
            if ue[0] > 1e-3 * ue.max():
                continue  # leading edge of a flat plate: theta = 0, cf singular
            # stagnation-point limit: theta^2 = 0.075 nu / (dUe/ds)
            theta[0] = np.sqrt(0.075 * nu / max(due[0], 1e-6))
        else:
            theta[k] = np.sqrt(0.45 * nu * integral[k] / ue[k] ** 6)
        lam = theta[k] ** 2 * due[k] / nu
        Hk, lk = _thwaites_closure(lam)
        H[k] = Hk
        cf[k] = 2 * nu * lk / (ue[k] * theta[k])
        if k == 0:
            continue
        re_theta = ue[k] * theta[k] / nu
        re_x = ue[k] * s[k] / nu
        tripped = force_turbulent_at is not None and s[k] >= force_turbulent_at
        if lam < LAMINAR_SEP_LAMBDA:
            out.laminar_bubble = True
            break
        if michel_transition(re_theta, re_x) or tripped:
            break
    else:
        return out  # laminar all the way to the trailing edge

    out.x_transition = k  # index for now, converted by caller
    # --- turbulent: Head's method, state y = [theta, Ue*theta*H1]
    H[k] = 1.4
    y = np.array([theta[k], ue[k] * theta[k] * _h1_of_h(1.4)])

    def rhs(si, y):
        u = np.interp(si, s, ue)
        du = np.interp(si, s, due)
        th_ = max(y[0], 1e-12)
        h1 = min(y[1] / (u * th_), 1e3)
        h = float(_h_of_h1(h1))
        c = float(_cf_ludwieg_tillmann(h, u * th_ / nu))
        dth = 0.5 * c - (h + 2) * th_ / u * du
        dq = u * 0.0306 * max(h1 - 3.0, 1e-6) ** -0.6169
        return np.array([dth, dq]), h, c

    for j in range(k, n):
        turb[j] = True
        if j > k:
            # RK4 between stations j-1 and j
            s0, ds = s[j - 1], s[j] - s[j - 1]
            k1, _, _ = rhs(s0, y)
            k2, _, _ = rhs(s0 + ds / 2, y + ds / 2 * k1)
            k3, _, _ = rhs(s0 + ds / 2, y + ds / 2 * k2)
            k4, _, _ = rhs(s0 + ds, y + ds * k3)
            y = y + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            y[0] = max(y[0], 1e-12)
        _, h, c = rhs(s[j], y)
        theta[j], H[j], cf[j] = y[0], h, c
        if h > TURBULENT_SEP_H and np.isnan(out.x_separation):
            out.x_separation = j
    return out


# --------------------------------------------------------------------------- full analysis


@dataclass
class Result:
    naca: str
    inviscid: Inviscid
    re: float
    upper: Surface
    lower: Surface
    cd: float
    cd_upper: float
    cd_lower: float
    notes: list = field(default_factory=list)

    @property
    def cl(self):
        return self.inviscid.cl

    @property
    def attached(self) -> bool:
        """False if the turbulent boundary layer separates before x/c = X_END."""
        return np.isnan(self.upper.x_separation) and np.isnan(self.lower.x_separation)

    @property
    def cm(self):
        return self.inviscid.cm_quarter


def _squire_young(surf: Surface) -> float:
    th, u = surf.theta[-1], surf.ue[-1]
    h = min(surf.H[-1], 2.5)  # usual cap: formula is unreliable in separated flow
    return 2.0 * th * u ** ((h + 5.0) / 2.0)


def _split_surfaces(inv: Inviscid):
    """Locate the stagnation point and return (s, ue, x) for upper and lower surfaces."""
    vt = inv.vt
    # control points run TE(lower) -> LE -> TE(upper); stagnation where vt changes sign
    sign_change = np.where(np.diff(np.sign(vt)) > 0)[0]
    if len(sign_change) == 0:
        raise RuntimeError("stagnation point not found")
    # pick the sign change closest to the leading edge
    le = np.argmin(inv.xc)
    i = sign_change[np.argmin(np.abs(sign_change - le))]
    frac = -vt[i] / (vt[i + 1] - vt[i])
    seg = 0.5 * (inv.length[i] + inv.length[i + 1])
    s_cp = np.concatenate([[0.0], np.cumsum(0.5 * (inv.length[:-1] + inv.length[1:]))])
    s_stag = s_cp[i] + frac * seg

    up = slice(i + 1, None)
    lo = slice(i, None, -1)
    upper = (np.concatenate([[0.0], s_cp[up] - s_stag]),
             np.concatenate([[0.0], np.abs(vt[up])]),
             np.concatenate([[np.nan], inv.xc[up]]))
    lower = (np.concatenate([[0.0], s_stag - s_cp[lo]]),
             np.concatenate([[0.0], np.abs(vt[lo])]),
             np.concatenate([[np.nan], inv.xc[lo]]))
    return upper, lower


def analyse(naca: str = "0012", alpha_deg: float = 0.0, re: float = 3e6,
            n_panels: int = 200, trip_x: float | None = None) -> Result:
    """Inviscid lift/moment plus boundary-layer drag for a NACA 4-digit airfoil."""
    nodes = naca4(naca, n_panels)
    inv = solve_inviscid(nodes, alpha_deg)
    notes = []
    surfaces = []
    for (s, ue, x), name in zip(_split_surfaces(inv), ("upper", "lower")):
        x = x.copy()
        x[0] = x[1]
        # The inviscid solution decelerates to a stagnation point at the closed TE;
        # without viscous-inviscid coupling this spike is unphysical, so the boundary
        # layer is marched to x/c = X_END and Squire-Young is applied there.
        keep = np.concatenate([[True], x[1:] <= X_END])
        s, ue, x = s[keep], ue[keep], x[keep]
        trip_s = None
        if trip_x is not None:
            trip_s = s[np.argmax(x >= trip_x)] if np.any(x >= trip_x) else None
        surf = march(s, ue, re, force_turbulent_at=trip_s)
        surf.x = x
        for attr in ("x_transition", "x_separation"):
            v = getattr(surf, attr)
            if not np.isnan(v):
                setattr(surf, attr, float(x[int(v)]))
        if surf.laminar_bubble:
            notes.append(f"{name}: laminar separation at x/c={surf.x_transition:.3f}, "
                         "assumed to reattach turbulent")
        if not np.isnan(surf.x_separation):
            notes.append(f"{name}: turbulent separation at x/c={surf.x_separation:.3f}; "
                         "results outside method validity")
        surfaces.append(surf)
    up, lo = surfaces
    cdu, cdl = _squire_young(up), _squire_young(lo)
    return Result(naca, inv, re, up, lo, cdu + cdl, cdu, cdl, notes)


def polar(naca: str, alphas, re: float = 3e6, **kw):
    """Sweep angle of attack. Returns arrays (alpha, cl, cd, cm, attached)."""
    res = [analyse(naca, a, re, **kw) for a in alphas]
    return (np.asarray(alphas, float), np.array([r.cl for r in res]),
            np.array([r.cd for r in res]), np.array([r.cm for r in res]),
            np.array([r.attached for r in res]))


# --------------------------------------------------------------------------- reference solutions


def thin_airfoil_alpha_l0(naca: str) -> float:
    """Zero-lift angle (deg) of a NACA 4-digit camber line from thin-airfoil theory."""
    m, p = int(naca[0]) / 100, int(naca[1]) / 10
    if m == 0:
        return 0.0
    if p == 0:
        raise ValueError(f"NACA {naca}: camber without a position (second digit 0) is not a valid section")
    t = np.linspace(0, np.pi, 20001)
    x = 0.5 * (1 - np.cos(t))
    dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    return float(np.degrees(-np.trapezoid(dyc * (np.cos(t) - 1), t) / np.pi))


def karman_trefftz(center=(-0.08, 0.06), te_angle_deg=10.0, n=200, alpha_deg=4.0):
    """Exact potential flow around a Karman-Trefftz airfoil.

    The Karman-Trefftz map generalises the Joukowski map to a finite trailing-edge
    angle tau (te_angle_deg); tau = 0 gives the Joukowski airfoil. The flow around
    the circle |zeta - mu| = R with the Kutta condition is known in closed form, so
    the surface Cp and Cl are exact references for the panel method.

    Returns (nodes, cp_nodes, cl_exact) with nodes clockwise from the trailing
    edge, unit chord and the leading edge at x = 0.
    """
    mu = complex(*center)
    R = abs(1 - mu)                         # circle passes through zeta = 1 -> TE
    beta = np.angle(1 - mu)
    a = np.radians(alpha_deg)
    k = 2.0 - np.radians(te_angle_deg) / np.pi

    phi = np.linspace(beta, beta - 2 * np.pi, n + 1)   # clockwise from the TE
    zeta = mu + R * np.exp(1j * phi)
    w = (zeta - 1) / (zeta + 1)
    # w^k with a continuous branch along the contour (w = 0 only at the TE end points)
    body = slice(1, -1)
    arg = np.unwrap(np.angle(w[body]))
    wk = np.zeros(n + 1, complex)
    wk[body] = np.exp(k * (np.log(np.abs(w[body])) + 1j * arg))
    z = k * (1 + wk) / (1 - wk)

    gamma = 4 * np.pi * R * np.sin(a - beta)     # Kutta condition at zeta = 1
    w_circle = (np.exp(-1j * a) - R**2 * np.exp(1j * a) / (zeta - mu) ** 2
                + 1j * gamma / (2 * np.pi * (zeta - mu)))
    cp = np.ones(n + 1)                          # TE is a stagnation point (tau > 0)
    dzdw = 2 * k**2 * wk[body] / w[body] / (1 - wk[body]) ** 2
    dwdzeta = 2 / (zeta[body] + 1) ** 2
    cp[body] = 1 - np.abs(w_circle[body] / (dzdw * dwdzeta)) ** 2

    x0, c = z.real.min(), z.real.max() - z.real.min()
    nodes = np.column_stack([(z.real - x0) / c, z.imag / c])
    nodes[-1] = nodes[0]
    return nodes, cp, 2 * gamma / c


# --------------------------------------------------------------------------- CLI / figure


def plot(result: Result, path: str, alphas=np.arange(-4.0, 10.1, 1.0)):
    """Four-panel summary: Cp, boundary layer, lift curve and drag polar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    inv = result.inviscid
    le = int(np.argmin(inv.xc))
    red, blue, green = "#c0392b", "#2471a3", "#1e8449"
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))

    a = ax[0, 0]
    a.plot(inv.xc[le:], inv.cp[le:], color=red, label="upper")
    a.plot(inv.xc[:le + 1], inv.cp[:le + 1], color=blue, label="lower")
    a.invert_yaxis()
    a.set(xlabel="x/c", ylabel="$C_p$", title=f"Pressure coefficient, α = {inv.alpha_deg:g}°")
    a.legend(loc="upper right")
    a.grid(alpha=0.3)
    ins = a.inset_axes([0.35, 0.04, 0.6, 0.2])
    ins.fill(inv.nodes[:, 0], inv.nodes[:, 1], color="#d5d8dc", ec="k", lw=0.6)
    ins.set_aspect("equal")
    ins.axis("off")

    a = ax[0, 1]
    b = a.twinx()
    for surf, col, name in ((result.upper, red, "upper"), (result.lower, blue, "lower")):
        a.semilogy(surf.x[1:], surf.theta[1:], color=col, label=f"θ/c {name}")
        b.plot(surf.x[1:], surf.H[1:], "--", color=col, lw=1)
        if not np.isnan(surf.x_transition):
            a.axvline(surf.x_transition, color=col, lw=0.8, ls=":")
    a.set(xlabel="x/c", ylabel="momentum thickness θ/c",
          title=f"Boundary layer, Re = {result.re:.2g}  (dotted: transition)")
    b.set_ylabel("shape factor H (dashed)")
    a.legend(loc="center right")
    a.grid(alpha=0.3, which="both")

    al, cl, cd, _, ok = polar(result.naca, alphas, result.re, n_panels=len(inv.length))
    a = ax[1, 0]
    a.plot(al, cl, "o-", color=green, label="panel method (inviscid)")
    a.plot(al, 2 * np.pi * np.radians(al - thin_airfoil_alpha_l0(result.naca)), "k--", lw=1,
           label="thin-airfoil theory")
    a.set(xlabel="α (deg)", ylabel="$C_l$", title="Lift curve")
    a.legend()
    a.grid(alpha=0.3)

    a = ax[1, 1]
    a.plot(cd[ok] * 1e4, cl[ok], "o-", color=green)
    title = "Drag polar (attached flow)"
    if (~ok).any():
        out = ", ".join(f"{v:g}°" for v in al[~ok])
        title += f"\nα = {out} omitted: turbulent separation predicted"
    a.set(xlabel="$C_d$ × 10⁴ (drag counts)", ylabel="$C_l$", title=title)
    a.grid(alpha=0.3)

    fig.suptitle(f"NACA {result.naca}:  $C_l$ = {result.cl:.3f},  $C_d$ = {result.cd:.5f},  "
                 f"$C_{{m,c/4}}$ = {result.cm:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--naca", default="2412")
    ap.add_argument("--alpha", type=float, default=4.0, help="angle of attack, degrees")
    ap.add_argument("--re", type=float, default=3e6, help="chord Reynolds number")
    ap.add_argument("--panels", type=int, default=200)
    ap.add_argument("--trip", type=float, default=None, help="forced transition x/c")
    ap.add_argument("--out", default=None, help="write a summary figure (PNG)")
    args = ap.parse_args(argv)

    r = analyse(args.naca, args.alpha, args.re, args.panels, args.trip)
    print(f"NACA {args.naca}  alpha={args.alpha:g} deg  Re={args.re:.3g}  panels={args.panels}")
    print(f"  Cl = {r.cl:.4f}   (pressure integration {r.inviscid.cl_pressure:.4f})")
    print(f"  Cd = {r.cd:.5f}   (upper {r.cd_upper:.5f}, lower {r.cd_lower:.5f})")
    print(f"  Cm,c/4 = {r.cm:.4f}")
    print(f"  transition x/c: upper {r.upper.x_transition:.3f}, lower {r.lower.x_transition:.3f}")
    for note in r.notes:
        print("  note:", note)
    if args.out:
        plot(r, args.out)
        print("  figure ->", args.out)


if __name__ == "__main__":
    main()
