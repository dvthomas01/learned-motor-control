"""Dwell-time Lyapunov certificate for gain changes, and the projection onto it.

Derivation: docs/part_b_certificate.md. The model is Part A's frictionless
linear discrete closed loop at the control rate (the one behind
``gaingen.stability``), built at the load estimate J_L_hat with the nominal
plant. State s = [plant (n), I, D, y_prev], measured from the regulation
equilibrium. For gains g, P_g solves M_g^T P M_g - P = -Q and V_g(s) = s^T P_g s.

A change g -> g' at a decision boundary is certified when g' passes Part A's
frozen check, lies in the gain box, and

    c(g, g') = lambda_max(P_g^-1 (T M_g^m)^T P_g' (T M_g^m)) <= 1 - c_margin,

where m is the decision period and T is the bumpless derivative transfer.
Then V_{g'} at the start of the next hold is at most V_g at the start of this
one. Keeping the gains (g' = g) is certified exactly when Part A accepts g.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

from gaingen.baselines.zn import discretize, linear_zn_config
from gaingen.config import Config
from gaingen.stability import closed_loop_radii, is_stable

from gaingen.adaptive.schedule import transfer_scale


@dataclass(frozen=True)
class CertificateConfig:
    c_margin: float
    adapt_ki: bool
    lyapunov_max_doublings: int
    projection_iterations: int
    root_iterations: int
    gradient_step: float   # natural-log units
    output_buffer: float


def load_certificate_config(path: str | Path, raw: dict | None = None) -> CertificateConfig:
    import yaml
    data = raw if raw is not None else yaml.safe_load(Path(path).read_text())
    block = data["certificate"]
    out = CertificateConfig(
        c_margin=float(block["c_margin"]),
        adapt_ki=bool(block["adapt_ki"]),
        lyapunov_max_doublings=int(block["lyapunov_max_doublings"]),
        projection_iterations=int(block["projection_iterations"]),
        root_iterations=int(block["root_iterations"]),
        gradient_step=float(block["gradient_step"]),
        output_buffer=float(block["output_buffer"]),
    )
    if not 0.0 < out.c_margin < 1.0 or out.output_buffer < 0.0 or out.gradient_step <= 0.0:
        raise ValueError("certificate: need 0 < c_margin < 1, output_buffer >= 0, gradient_step > 0")
    return out


def state_scale(cfg: Config, J_L_hat: float) -> np.ndarray:
    """Per-state scale for Q = diag(1 / scale^2), units of each state.

    Angles in output radians, rates at the reference bandwidth w_ref (rad/s,
    geometric mean of the gain-rule bandwidth range), currents at the current
    that gives the rigid load an acceleration of w_ref^2 rad/s^2 per rad.
    """
    p = cfg.plant
    w_ref = float(np.sqrt(cfg.gain_rule.bandwidth_min * cfg.gain_rule.bandwidth_max))
    i_ref = (J_L_hat + p.J_m_reflected) * w_ref**2 / p.torque_per_amp
    plant = [p.N, p.N * w_ref, 1.0, w_ref]
    if p.current_lag:
        plant.append(i_ref)
    return np.array(plant + [i_ref, i_ref, 1.0])


# ---------------------------------------------------------------- kernels


@njit(cache=True)
def closed_loop_matrix(Ad, Bd, C, kp, ki, kd, dt, N_d):
    """Same matrix as gaingen.baselines.zn.pid_closed_loop, s = [x, I, D, y_prev]."""
    n = Ad.shape[0]
    M = np.zeros((n + 3, n + 3))
    tf = kd / (kp * N_d)
    a = tf / (tf + dt)
    b = kd / (tf + dt)
    for i in range(n):
        for j in range(n):
            M[i, j] = Ad[i, j] - Bd[i] * (kp + b) * C[j]
        M[i, n] = Bd[i]
        M[i, n + 1] = Bd[i] * a
        M[i, n + 2] = Bd[i] * b
    for j in range(n):
        M[n, j] = -ki * dt * C[j]
        M[n + 1, j] = -b * C[j]
        M[n + 2, j] = C[j]
    M[n, n] = 1.0
    M[n + 1, n + 1] = a
    M[n + 1, n + 2] = b
    return M


@njit(cache=True)
def dlyap_doubling(M, qdiag, max_doublings):
    """P = sum_k (M^T)^k Q M^k by doubling. Returns (P, converged).

    Converged means M^(2^j) fell below 1e-9 entrywise, so M is Schur stable.
    """
    n = M.shape[0]
    P = np.zeros((n, n))
    for i in range(n):
        P[i, i] = qdiag[i]
    A = M.copy()
    A2 = np.empty((n, n))
    W = np.empty((n, n))
    for _ in range(max_doublings):
        for i in range(n):
            for j in range(n):
                s = 0.0
                for k in range(n):
                    s += P[i, k] * A[k, j]
                W[i, j] = s
        for i in range(n):
            for j in range(i, n):
                s = 0.0
                for k in range(n):
                    s += A[k, i] * W[k, j]
                P[i, j] += s
                P[j, i] = P[i, j]
        size = 0.0
        for i in range(n):
            for j in range(n):
                s = 0.0
                for k in range(n):
                    s += A[i, k] * A[k, j]
                A2[i, j] = s
                if abs(s) > size:
                    size = abs(s)
        A, A2 = A2, A
        if not np.isfinite(size) or size > 1e20:
            return P, False
        if size < 1e-9:
            return P, True
    return P, False


@njit(cache=True)
def schur_below(M, radius, max_doublings):
    """True when every eigenvalue of M has modulus below radius, by repeated squaring of M / radius."""
    n = M.shape[0]
    A = M / radius
    A2 = np.empty((n, n))
    for _ in range(max_doublings):
        size = 0.0
        for i in range(n):
            for j in range(n):
                s = 0.0
                for k in range(n):
                    s += A[i, k] * A[k, j]
                A2[i, j] = s
                if abs(s) > size:
                    size = abs(s)
        A, A2 = A2, A
        if not np.isfinite(size) or size > 1e20:
            return False
        if size < 1e-9:
            return True
    return False


@njit(cache=True)
def _matrix_power(M, m):
    out = np.eye(M.shape[0])
    base = M.copy()
    k = m
    while k > 0:
        if k & 1:
            out = out @ base
        base = base @ base
        k >>= 1
    return out


@njit(cache=True)
def _anchor_row(Ad, Bd, C, qdiag, g, dt, N_d, m, max_doublings):
    """(R, P, rho, ok) for current gains g. R = M^m L^-T with P = L L^T."""
    M = closed_loop_matrix(Ad, Bd, C, g[0], g[1], g[2], dt, N_d)
    P, ok = dlyap_doubling(M, qdiag, max_doublings)
    size = M.shape[0]
    if not ok:
        return np.zeros((size, size)), P, np.inf, False
    L = np.linalg.cholesky(P)
    Linv = np.linalg.inv(L)
    R = _matrix_power(M, m) @ np.ascontiguousarray(Linv.T)
    G = np.ascontiguousarray(R.T) @ P @ R
    rho = np.max(np.linalg.eigvalsh(0.5 * (G + G.T)))
    return R, P, rho, True


@njit(cache=True)
def _g_matrix(R, g, h, Ad, Bd, C, qdiag, dt, N_d, max_doublings):
    """Symmetric G(g, h) = R^T T^T P_h T R, whose largest eigenvalue is c. ok False if P_h diverges."""
    M2 = closed_loop_matrix(Ad, Bd, C, h[0], h[1], h[2], dt, N_d)
    P2, ok = dlyap_doubling(M2, qdiag, max_doublings)
    if not ok:
        return P2, False
    s = transfer_scale(g[0], g[2], h[0], h[2], N_d, dt)
    d = Ad.shape[0] + 1
    PT = P2.copy()
    for j in range(PT.shape[0]):
        PT[d, j] *= s
        PT[j, d] *= s
    G = np.ascontiguousarray(R.T) @ PT @ R
    return 0.5 * (G + G.T), True


@njit(cache=True)
def _c_value(R, g, h, Ad, Bd, C, qdiag, dt, N_d, max_doublings):
    """c(g, h) given R for g. Inf when h's loop does not converge."""
    G, ok = _g_matrix(R, g, h, Ad, Bd, C, qdiag, dt, N_d, max_doublings)
    if not ok:
        return np.inf
    return np.max(np.linalg.eigvalsh(G))


@njit(cache=True)
def _qp_hildreth(target, A, b, rows, sweeps):
    """min ||d - target||^2 subject to A[:rows] d <= b[:rows], by dual coordinate ascent."""
    d = target.copy()
    lam = np.zeros(rows)
    for _ in range(sweeps):
        moved = 0.0
        for i in range(rows):
            norm = np.sum(A[i] * A[i])
            if norm <= 0.0:
                continue
            new = max(0.0, lam[i] + (np.sum(A[i] * d) - b[i]) / norm)
            delta = new - lam[i]
            if delta != 0.0:
                d -= delta * A[i]
                lam[i] = new
                moved = max(moved, abs(delta) * np.sqrt(norm))
        if moved < 1e-13:
            break
    return d


@njit(cache=True)
def _part_a_ok(h, Ad, Bd, C, dt, N_d, pd_margin, full_tol):
    """Part A's frozen check for a changed gain set: R_full < 1 and R_PD < 1 - pd_margin.

    Repeated squaring decides strict inequalities. It can differ from Part A's
    eigensolver only when a radius sits within rounding of a threshold.
    """
    M = closed_loop_matrix(Ad, Bd, C, h[0], h[1], h[2], dt, N_d)
    if not schur_below(M, 1.0, 64):
        return False
    n = Ad.shape[0]
    size = M.shape[0]
    keep = np.empty(size - 1, dtype=np.int64)
    j = 0
    for i in range(size):
        if i != n:
            keep[j] = i
            j += 1
    Mpd = np.empty((size - 1, size - 1))
    for a in range(size - 1):
        for b in range(size - 1):
            Mpd[a, b] = M[keep[a], keep[b]]
    return schur_below(Mpd, 1.0 - pd_margin, 64)


@njit(cache=True)
def _clip_box(x, lo, hi, free, anchor):
    out = x.copy()
    for i in range(3):
        if not free[i]:
            out[i] = anchor[i]
        elif out[i] < lo[i]:
            out[i] = lo[i]
        elif out[i] > hi[i]:
            out[i] = hi[i]
    return out


@njit(cache=True)
def _pull_back(R, g, a, c_a, b, c_b, out_level, n_root, Ad, Bd, C, qdiag, dt, N_d, max_doublings):
    """Feasible point on the segment a -> b closest to b, by Illinois steps on c - out_level.

    a is feasible (c_a <= out_level), b is not. Returns (point, c at point).
    """
    ta, fa = 0.0, c_a - out_level
    tb, fb = 1.0, c_b - out_level
    side = 0
    t_ok, c_ok = 0.0, c_a
    for _ in range(n_root):
        if fb != fa:
            t = tb - fb * (tb - ta) / (fb - fa)
            if not (ta < t < tb):
                t = 0.5 * (ta + tb)
        else:
            t = 0.5 * (ta + tb)
        ct = _c_value(R, g, np.exp(a + t * (b - a)), Ad, Bd, C, qdiag, dt, N_d, max_doublings)
        ft = ct - out_level if np.isfinite(ct) else 1.0
        if ft <= 0.0:
            ta, fa = t, ft
            t_ok, c_ok = t, ct
            if side == -1:
                fb *= 0.5
            side = -1
        else:
            tb, fb = t, ft
            if side == 1:
                fa *= 0.5
            side = 1
    return a + t_ok * (b - a), c_ok


@njit(cache=True)
def _project_row(
    R, g, prop, Ad, Bd, C, qdiag, dt, N_d, max_doublings, rho,
    lo, hi, free, level, buffer, n_iter, n_root, step, pd_margin, full_tol,
):
    """Closest certified gains to prop in log space. Returns (gains, changed)."""
    u0 = np.log(g)
    raw = np.log(prop)
    target = _clip_box(raw, lo, hi, free, u0)
    clipped = False
    same = True
    for i in range(3):
        if target[i] != raw[i]:
            clipped = True
        if target[i] != u0[i]:
            same = False
    if same:
        return g.copy(), clipped
    tg = np.exp(target)
    c_t = _c_value(R, g, tg, Ad, Bd, C, qdiag, dt, N_d, max_doublings)
    if c_t <= level and _part_a_ok(tg, Ad, Bd, C, dt, N_d, pd_margin, full_tol):
        return tg, clipped
    out_level = level - buffer
    best = u0.copy()
    c_best = rho
    best_dist = np.sqrt(np.sum((u0 - target) ** 2))
    x = u0.copy()
    cx = rho
    size = R.shape[0]
    rows_max = size + 6
    A = np.zeros((rows_max, 3))
    bvec = np.zeros(rows_max)
    Gx, okx = _g_matrix(R, g, np.exp(x), Ad, Bd, C, qdiag, dt, N_d, max_doublings)
    for _ in range(n_iter):
        if not okx:
            break
        lam_x, V = np.linalg.eigh(Gx)
        # One linear constraint per eigenvalue branch: lam_i(x) + a_i . (d - x) <= out_level.
        for i in range(size):
            for k in range(3):
                A[i, k] = 0.0
        usable = True
        for k in range(3):
            if not free[k]:
                continue
            xk = x.copy()
            xk[k] += step
            Gk, okk = _g_matrix(R, g, np.exp(xk), Ad, Bd, C, qdiag, dt, N_d, max_doublings)
            if not okk:
                usable = False
                break
            dG = (Gk - Gx) / step
            for i in range(size):
                v = V[:, i]
                A[i, k] = np.sum(v * (dG @ v))
        if not usable:
            break
        rows = 0
        for i in range(size):
            bvec[rows] = out_level - lam_x[i] + np.sum(A[i] * x)
            for k in range(3):
                A[rows, k] = A[i, k]
            rows += 1
        for k in range(3):
            if free[k]:
                for j in range(3):
                    A[rows, j] = 0.0
                    A[rows + 1, j] = 0.0
                A[rows, k] = 1.0
                bvec[rows] = hi[k]
                A[rows + 1, k] = -1.0
                bvec[rows + 1] = -lo[k]
                rows += 2
        cand = _qp_hildreth(target, A, bvec, rows, 500)
        cand = _clip_box(cand, lo, hi, free, u0)
        Gc, okc = _g_matrix(R, g, np.exp(cand), Ad, Bd, C, qdiag, dt, N_d, max_doublings)
        if not okc:
            # The linear step left the stable set. Halve it and relinearize there.
            x = 0.5 * (best + cand)
            Gx, okx = _g_matrix(R, g, np.exp(x), Ad, Bd, C, qdiag, dt, N_d, max_doublings)
            cx = np.max(np.linalg.eigvalsh(Gx)) if okx else np.inf
            continue
        cc = np.max(np.linalg.eigvalsh(Gc))
        dist = np.sqrt(np.sum((cand - target) ** 2))
        if cc <= out_level and dist < best_dist:
            best, c_best, best_dist = cand.copy(), cc, dist
        # Iterates may sit slightly outside the set; the best feasible point is kept.
        x, cx, Gx, okx = cand.copy(), cc, Gc, True
    if not cx <= out_level and np.isfinite(cx):
        dist_x = np.sqrt(np.sum((x - target) ** 2))
        if dist_x < best_dist:
            point, c_point = _pull_back(
                R, g, best, c_best, x, cx, out_level, n_root,
                Ad, Bd, C, qdiag, dt, N_d, max_doublings,
            )
            dist_p = np.sqrt(np.sum((point - target) ** 2))
            if dist_p < best_dist:
                best, c_best, best_dist = point, c_point, dist_p
    # Part A on the result. Pull back toward g if it fails; g itself passes.
    out = np.exp(best)
    if not _part_a_ok(out, Ad, Bd, C, dt, N_d, pd_margin, full_tol):
        ta, tb = 0.0, 1.0
        for _ in range(30):
            t = 0.5 * (ta + tb)
            trial = np.exp(u0 + t * (best - u0))
            ok = _part_a_ok(trial, Ad, Bd, C, dt, N_d, pd_margin, full_tol)
            ok = ok and _c_value(R, g, trial, Ad, Bd, C, qdiag, dt, N_d, max_doublings) <= out_level
            if ok:
                ta = t
            else:
                tb = t
        out = np.exp(u0 + ta * (best - u0))
    return out, True


@njit(cache=True, parallel=True)
def _project_batch(
    R, g, prop, Ad, Bd, C, qdiag, dt, N_d, max_doublings, rho,
    lo, hi, free, level, buffer, n_iter, n_root, step, pd_margin, full_tol,
):
    batch = g.shape[0]
    out = np.empty((batch, 3))
    changed = np.zeros(batch, dtype=np.bool_)
    for b in prange(batch):
        o, ch = _project_row(
            R[b], g[b], prop[b], Ad[b], Bd[b], C[b], qdiag[b], dt, N_d, max_doublings, rho[b],
            lo, hi, free, level, buffer, n_iter, n_root, step, pd_margin, full_tol,
        )
        out[b] = o
        changed[b] = ch
    return out, changed


@njit(cache=True, parallel=True)
def _anchor_batch(Ad, Bd, C, qdiag, g, use, dt, N_d, m, max_doublings):
    batch = g.shape[0]
    size = Ad.shape[1] + 3
    R = np.zeros((batch, size, size))
    P = np.zeros((batch, size, size))
    rho = np.full(batch, np.inf)
    for b in prange(batch):
        if use[b]:
            Rb, Pb, rb, ok = _anchor_row(Ad[b], Bd[b], C[b], qdiag[b], g[b], dt, N_d, m, max_doublings)
            if ok:
                R[b] = Rb
                P[b] = Pb
                rho[b] = rb
    return R, P, rho


@njit(cache=True, parallel=True)
def _c_batch(R, g, h, Ad, Bd, C, qdiag, dt, N_d, max_doublings):
    out = np.empty(g.shape[0])
    for b in prange(g.shape[0]):
        out[b] = _c_value(R[b], g[b], h[b], Ad[b], Bd[b], C[b], qdiag[b], dt, N_d, max_doublings)
    return out


@njit(cache=True, parallel=True)
def _part_a_batch(h, Ad, Bd, C, dt, N_d, pd_margin, full_tol):
    out = np.empty(h.shape[0], dtype=np.bool_)
    for b in prange(h.shape[0]):
        out[b] = _part_a_ok(h[b], Ad[b], Bd[b], C[b], dt, N_d, pd_margin, full_tol)
    return out


# ---------------------------------------------------------------- Python API


@dataclass
class Anchor:
    """Cached quantities for the gains currently in use, one row per episode."""

    gains: np.ndarray     # (batch, 3) physical
    P: np.ndarray         # (batch, s, s)
    R: np.ndarray         # (batch, s, s)
    rho: np.ndarray       # (batch,) c(g, g): energy factor over one hold with no change
    part_a: np.ndarray    # (batch,) bool, Part A's check through gaingen.stability


class CertificateModel:
    """Per-episode linear model at J_L_hat on the nominal plant."""

    def __init__(self, cfg: Config, J_L_hat: np.ndarray, cert: CertificateConfig, decision_period: int):
        J = np.asarray(J_L_hat, dtype=float).reshape(-1)
        if np.any(J <= 0.0) or decision_period < 1:
            raise ValueError("J_L_hat must be positive and decision_period at least 1")
        self.cfg = cfg
        self.cert = cert
        self.J = J
        self.m = int(decision_period)
        lin = linear_zn_config(cfg)
        mats = [discretize(lin, float(j)) for j in J]
        self.Ad = np.ascontiguousarray(np.stack([a for a, _, _ in mats]))
        self.Bd = np.ascontiguousarray(np.stack([b for _, b, _ in mats]))
        self.C = np.ascontiguousarray(np.stack([c for _, _, c in mats]))
        self.qdiag = np.ascontiguousarray(np.stack([1.0 / state_scale(cfg, float(j)) ** 2 for j in J]))
        self.dt = cfg.sim.dt_control
        self.N_d = cfg.controller.N_d
        self.lo = np.log(cfg.gain_ranges.low)
        self.hi = np.log(cfg.gain_ranges.high)
        self.free = np.array([True, cert.adapt_ki, True])
        self.level = 1.0 - cert.c_margin

    def _gains(self, gains: np.ndarray) -> np.ndarray:
        g = np.ascontiguousarray(np.asarray(gains, dtype=float).reshape(-1, 3))
        if g.shape != (len(self.J), 3) or np.any(~np.isfinite(g)) or np.any(g <= 0.0):
            raise ValueError(f"gains must be positive with shape ({len(self.J)}, 3)")
        return g

    def anchor(self, gains: np.ndarray, part_a: np.ndarray | None = None) -> Anchor:
        """Cache P, R, rho for the gains in use.

        part_a: known Part A flags, for gains the projection or satisfies()
        already certified. Omitted runs Part A's own check (gaingen.stability).
        """
        g = self._gains(gains)
        if part_a is None:
            flags = is_stable(closed_loop_radii(self.cfg, self.J, g), self.cfg)
        else:
            flags = np.asarray(part_a, dtype=bool).reshape(-1).copy()
        R, P, rho = _anchor_batch(
            self.Ad, self.Bd, self.C, self.qdiag, g, flags,
            self.dt, self.N_d, self.m, self.cert.lyapunov_max_doublings,
        )
        return Anchor(gains=g, P=P, R=R, rho=rho, part_a=flags)

    def c_value(self, anchor: Anchor, proposed: np.ndarray) -> np.ndarray:
        """c(g, g') per row. Inf where the current gains fail Part A."""
        h = self._gains(proposed)
        c = _c_batch(
            anchor.R, anchor.gains, h, self.Ad, self.Bd, self.C, self.qdiag,
            self.dt, self.N_d, self.cert.lyapunov_max_doublings,
        )
        return np.where(anchor.part_a, c, np.inf)

    def part_a(self, gains: np.ndarray) -> np.ndarray:
        """Part A's frozen check in the kernel (complex eigensolver)."""
        h = self._gains(gains)
        st = self.cfg.stability
        return _part_a_batch(h, self.Ad, self.Bd, self.C, self.dt, self.N_d, st.radius_margin, st.full_radius_tol)

    def in_box(self, gains: np.ndarray) -> np.ndarray:
        h = np.log(self._gains(gains))
        return np.all((h >= self.lo - 1e-12) & (h <= self.hi + 1e-12), axis=1)

    def satisfies(self, anchor: Anchor, proposed: np.ndarray) -> np.ndarray:
        """Certificate per row. No change: Part A's check. A change: Part A, the box, and c <= level."""
        h = self._gains(proposed)
        same = np.all(h == anchor.gains, axis=1)
        if self.cert.adapt_ki:
            ki_ok = np.ones(len(h), dtype=bool)
        else:
            ki_ok = h[:, 1] == anchor.gains[:, 1]
        changed = ~same
        ok = anchor.part_a.copy()
        if np.any(changed):
            rows = np.flatnonzero(changed)
            c = self.c_value(anchor, h)[rows]
            ok[rows] &= (c <= self.level) & self.part_a(h)[rows] & self.in_box(h)[rows] & ki_ok[rows]
        return ok

    def project(self, anchor: Anchor, proposed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest certified gains in log space, and whether each row was changed.

        Rows whose current gains fail Part A are returned at the current gains,
        marked changed; the caller must start from certified gains.
        """
        h = self._gains(proposed)
        if not np.all(anchor.part_a):
            raise ValueError("project needs current gains that pass Part A; use project_initial first")
        st = self.cfg.stability
        cert = self.cert
        out, changed = _project_batch(
            anchor.R, anchor.gains, h, self.Ad, self.Bd, self.C, self.qdiag,
            self.dt, self.N_d, cert.lyapunov_max_doublings, anchor.rho,
            self.lo, self.hi, self.free, self.level, cert.output_buffer,
            cert.projection_iterations, cert.root_iterations, cert.gradient_step,
            st.radius_margin, st.full_radius_tol,
        )
        same = ~changed
        out[same] = h[same]
        return out, changed

    def energy(self, anchor: Anchor, s_tilde: np.ndarray) -> np.ndarray:
        """V_g(s~) = s~^T P_g s~ per row. s_tilde: (batch, s) deviation from equilibrium."""
        s = np.asarray(s_tilde, dtype=float)
        return np.einsum("bi,bij,bj->b", s, anchor.P, s)
