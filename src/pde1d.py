from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from .models import a_periodic


@dataclass
class ReferenceSolution:
    x: np.ndarray
    u: np.ndarray
    x_half: np.ndarray
    grad_u_half: np.ndarray
    flux_half: np.ndarray
    eps: float
    residual_inf: float
    newton_iterations: int

    def u_at(self, xq: np.ndarray) -> np.ndarray:
        return np.interp(xq, self.x, self.u)

    def flux_at(self, xq: np.ndarray) -> np.ndarray:
        return np.interp(xq, self.x_half, self.flux_half)

    def grad_at(self, xq: np.ndarray) -> np.ndarray:
        return self.flux_at(xq) / a_periodic(np.mod(xq / self.eps, 1.0))


def solve_reference(
    eps: float,
    f_value: float = 1.0,
    n_cells: int = 8192,
    tol: float = 1.0e-10,
    step_tol: float = 1.0e-12,
    max_iter: int = 80,
) -> ReferenceSolution:
    r"""
    Solve the conservative finite-difference discretization of

        -(a(x/eps) u')' + u^3 + u = f_value,
        u(0)=u(1)=0.

    The nonlinear system is strictly monotone.  Newton's method is equipped
    with an Armijo line search and two stopping tests:

    1. an algebraic residual test;
    2. a Newton-step test, needed when the residual reaches the floating-point
       floor caused by cancellation of O(h^{-2}) diffusion terms.

    The latter is essential on the 4096--16384 cell reference grids used in
    the quick and full experiments.  On those grids, requiring an absolute
    residual below 1e-10 can be impossible even after the Newton correction is
    at machine precision.
    """
    if not (0.0 < eps <= 1.0):
        raise ValueError("eps must lie in (0,1]")
    if n_cells < 64:
        raise ValueError("n_cells must be at least 64")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")

    x = np.linspace(0.0, 1.0, n_cells + 1)
    h = 1.0 / n_cells
    x_half = 0.5 * (x[:-1] + x[1:])
    a_half = a_periodic(np.mod(x_half / eps, 1.0))
    n_interior = n_cells - 1
    forcing = f_value * np.ones(n_interior, dtype=float)
    u = np.zeros(n_cells + 1, dtype=float)

    def residual_and_jacobian(u_full: np.ndarray):
        ui = u_full[1:-1]
        a_left = a_half[:-1]
        a_right = a_half[1:]

        flux_right = a_right * (u_full[2:] - ui)
        flux_left = a_left * (ui - u_full[:-2])
        residual = (
            -(flux_right - flux_left) / h**2
            + ui**3
            + ui
            - forcing
        )

        diagonal = (a_left + a_right) / h**2 + 3.0 * ui**2 + 1.0
        lower = -a_left[1:] / h**2
        upper = -a_right[:-1] / h**2
        jacobian = diags(
            [lower, diagonal, upper],
            offsets=[-1, 0, 1],
            format="csc",
        )
        return residual, jacobian

    initial_residual, _ = residual_and_jacobian(u)
    initial_inf = max(float(np.linalg.norm(initial_residual, ord=np.inf)), 1.0)
    residual_inf = initial_inf
    iterations = 0

    for iteration in range(1, max_iter + 1):
        residual, jacobian = residual_and_jacobian(u)
        residual_inf = float(np.linalg.norm(residual, ord=np.inf))
        iterations = iteration - 1

        # Relative-to-data residual criterion.  For this problem initial_inf=1,
        # so this preserves the requested absolute tolerance on moderate grids.
        if residual_inf <= tol * initial_inf:
            break

        delta = np.asarray(spsolve(jacobian, -residual), dtype=float)
        if not np.all(np.isfinite(delta)):
            raise RuntimeError("reference Newton solve produced a non-finite step")

        delta_inf = float(np.linalg.norm(delta, ord=np.inf))
        u_inf = float(np.linalg.norm(u[1:-1], ord=np.inf))

        # A tiny Newton correction is a reliable convergence indicator when
        # residual evaluation has reached its floating-point cancellation floor.
        if delta_inf <= step_tol * (1.0 + u_inf):
            u[1:-1] += delta
            residual_inf = float(
                np.linalg.norm(residual_and_jacobian(u)[0], ord=np.inf)
            )
            iterations = iteration
            break

        old_l2 = float(np.linalg.norm(residual))
        step = 1.0
        accepted = False
        while step >= 2.0**-24:
            trial = u.copy()
            trial[1:-1] += step * delta
            trial_residual, _ = residual_and_jacobian(trial)
            trial_l2 = float(np.linalg.norm(trial_residual))
            if trial_l2 <= (1.0 - 1.0e-4 * step) * old_l2:
                u = trial
                accepted = True
                break
            step *= 0.5

        if not accepted:
            # If Armijo fails only because both residuals are at roundoff level,
            # accept a machine-small correction; otherwise report a real failure.
            if delta_inf <= 10.0 * step_tol * (1.0 + u_inf):
                u[1:-1] += delta
                residual_inf = float(
                    np.linalg.norm(residual_and_jacobian(u)[0], ord=np.inf)
                )
                iterations = iteration
                break
            raise RuntimeError(
                "reference Newton line search failed before convergence: "
                f"eps={eps:g}, n_cells={n_cells}, residual_inf={residual_inf:.3e}, "
                f"step_inf={delta_inf:.3e}"
            )
    else:
        raise RuntimeError(
            "reference Newton solve failed to converge: "
            f"eps={eps:g}, n_cells={n_cells}, residual_inf={residual_inf:.3e}, "
            f"tol={tol:.1e}, step_tol={step_tol:.1e}, max_iter={max_iter}"
        )

    grad_u_half = np.diff(u) / h
    flux_half = a_half * grad_u_half
    return ReferenceSolution(
        x=x,
        u=u,
        x_half=x_half,
        grad_u_half=grad_u_half,
        flux_half=flux_half,
        eps=eps,
        residual_inf=residual_inf,
        newton_iterations=iterations,
    )


def cubic_reaction_conjugate(r: np.ndarray) -> np.ndarray:
    """
    G(s)=0.5*s^2+0.25*s^4 and G'(s)=s+s^3.
    Return G*(r)=r*s-G(s), where s+s^3=r.
    """
    disc = np.sqrt(0.25 * r**2 + 1.0 / 27.0)
    s = np.cbrt(0.5 * r + disc) + np.cbrt(0.5 * r - disc)
    return r * s - 0.5 * s**2 - 0.25 * s**4


class HarmonicCorrector:
    def __init__(self, grid_size: int = 32768):
        y = np.linspace(0.0, 1.0, grid_size + 1)
        inv_a = 1.0 / a_periodic(y)
        a_hom = 1.0 / np.trapezoid(inv_a, y)
        dchi = a_hom * inv_a - 1.0

        chi = np.zeros_like(y)
        dy = 1.0 / grid_size
        chi[1:] = np.cumsum(0.5 * (dchi[:-1] + dchi[1:]) * dy)
        chi -= np.trapezoid(chi, y)
        chi[-1] = chi[0]

        self.a_hom = float(a_hom)
        self._chi = CubicSpline(y, chi, bc_type="periodic")
        self._dchi = CubicSpline(y, dchi, bc_type="periodic")

    def chi(self, y: np.ndarray) -> np.ndarray:
        return self._chi(np.mod(y, 1.0))

    def dchi(self, y: np.ndarray) -> np.ndarray:
        return self._dchi(np.mod(y, 1.0))
