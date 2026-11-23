"""Reproduce Figure 3 of Di Fiore et al. (2021) and compare against the paper.

Unpowered re-entry of the Orion-like capsule, 125 km down to parachute
deployment at 5 km. Plots the published curve (digitized), the trajectory the
paper's own stated drag parameters produce, and a two-parameter fit.

Run:  python figures.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from atmosphere import density, gravity, RE_EARTH

# Table 3
M_CAPSULE = 7500.0        # kg
A_REF = 78.54             # m^2
H0, V0, H_CHUTE = 125000.0, 7900.0, 5000.0
CD_PAPER = 6.14           # Section 2.4, low-fidelity model

# Figure 3 read off the published plot by eye. Reading error is roughly
# +/- 100 m/s in the steep section, so treat any fit to better than that
# as coincidence.
FIG3 = np.array([
    [125000, 7900], [110000, 7930], [100000, 7930], [90000, 7910],
    [80000, 7850], [70000, 7600], [62000, 7000], [56000, 6000],
    [51000, 5000], [45000, 4000], [40000, 3000], [34000, 2000],
    [26000, 1000], [20000, 500], [10000, 180], [5000, 100],
])


def trajectory(gamma0_deg, cd_area):
    """Unpowered descent from H0. cd_area is C_D * A_ref [m^2]."""
    def rhs(t, s):
        V, gamma, h, _ = s
        drag_accel = 0.5 * density(h) * V * V * cd_area / M_CAPSULE
        g = gravity(h)
        return [-drag_accel - g * np.sin(gamma),
                -g * np.cos(gamma) / V + V / (h + RE_EARTH) * np.cos(gamma),
                V * np.sin(gamma),
                V * np.cos(gamma) / (h + RE_EARTH)]

    def chute(t, s):
        return s[2] - H_CHUTE
    chute.terminal = True
    chute.direction = -1

    return solve_ivp(rhs, [0.0, 6000.0],
                     [V0, np.radians(gamma0_deg), H0, 0.0],
                     events=chute, rtol=1e-9, atol=1e-9, max_step=2.0)


def rms_vs_fig3(gamma0_deg, cd_area):
    """RMS velocity error against the digitized figure, in m/s."""
    sol = trajectory(gamma0_deg, cd_area)
    h, V = sol.y[2], sol.y[0]
    order = np.argsort(h)
    predicted = np.interp(FIG3[:, 0], h[order], V[order])
    return float(np.sqrt(np.mean((predicted - FIG3[:, 1]) ** 2)))


def fit():
    """Recover gamma0 and C_D*A_ref from the published curve.

    gamma0 is not given in Table 3, so it has to come from somewhere. Fitting
    both against Figure 3 recovers it and tests the drag parameters at the
    same time.
    """
    def objective(p):
        gamma0, cd_area = p
        if cd_area <= 1.0 or gamma0 > -0.2 or gamma0 < -40.0:
            return 1e9
        return rms_vs_fig3(gamma0, cd_area)

    best, best_err = None, np.inf
    for gamma0 in np.arange(-1.0, -12.1, -0.5):
        for cd_area in (15, 20, 25, 30, 35, 40, 50, 60, 80, 120):
            e = objective([gamma0, cd_area])
            if e < best_err:
                best, best_err = (gamma0, cd_area), e
    res = minimize(objective, best, method='Nelder-Mead',
                   options={'xatol': 1e-3, 'fatol': 1e-3})
    return res.x[0], res.x[1], res.fun


def main():
    gamma0, cd_area, err = fit()
    paper_area = CD_PAPER * A_REF

    print(f"fitted   gamma0 = {gamma0:7.2f} deg   C_D*A = {cd_area:7.1f} m^2"
          f"   RMS = {err:.0f} m/s")
    print(f"paper                              C_D*A = {paper_area:7.1f} m^2"
          f"   RMS = {rms_vs_fig3(gamma0, paper_area):.0f} m/s")
    print(f"paper is {paper_area / cd_area:.1f}x larger")
    print(f"ballistic coefficient  fitted {M_CAPSULE / cd_area:6.1f}"
          f"   paper {M_CAPSULE / paper_area:6.1f}   real Orion ~330 kg/m^2")

    fit_sol = trajectory(gamma0, cd_area)
    paper_sol = trajectory(gamma0, paper_area)

    blue, orange, ink, muted, grid = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e3e2de'
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=170)
    fig.patch.set_facecolor('#fcfcfb')
    ax.set_facecolor('#fcfcfb')

    ax.plot(paper_sol.y[2] / 1e4, paper_sol.y[0], color=orange, lw=2,
            label=f"paper's $C_D$={CD_PAPER}, $A_{{ref}}$={A_REF}")
    ax.plot(fit_sol.y[2] / 1e4, fit_sol.y[0], color=blue, lw=2,
            label=f'fitted $C_D A$ = {cd_area:.1f} m$^2$')
    ax.plot(FIG3[:, 0] / 1e4, FIG3[:, 1], 'o', ms=6, color=ink,
            mfc='#fcfcfb', mew=1.6, label='Fig. 3, digitized', zorder=5)

    ax.set_xlim(14, 0)
    ax.set_ylim(0, 8400)
    ax.set_xlabel('h  [$\\times 10^4$ m]', color=muted, fontsize=11)
    ax.set_ylabel('V  [m/s]', color=muted, fontsize=11)
    ax.set_title(f'Figure 3 reproduction: unpowered re-entry, '
                 f'$\\gamma_0$ = {gamma0:.2f}°',
                 color=ink, fontsize=13, pad=12, loc='left')
    ax.grid(True, color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=muted, labelsize=10)
    legend = ax.legend(frameon=False, fontsize=10, loc='lower left')
    for text in legend.get_texts():
        text.set_color(muted)

    fig.tight_layout()
    fig.savefig('figures/fig3_check.png', facecolor='#fcfcfb')
    print('wrote figures/fig3_check.png')


if __name__ == '__main__':
    main()
