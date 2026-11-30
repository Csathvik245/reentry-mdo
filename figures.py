"""Reproduce Figures 3 and 5 of Di Fiore et al. (2021) and compare.

Unpowered re-entry of the Orion-like capsule, 125 km down to parachute
deployment at 5 km. Each figure is plotted three ways: the published curve
(digitized), the curve the paper's own stated parameters produce, and a fit.

Run:  python figures.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, minimize_scalar

from atmosphere import density, gravity, RE_EARTH

# Table 3
M_CAPSULE = 7500.0        # kg
A_REF = 78.54             # m^2
H0, V0, H_CHUTE = 125000.0, 7900.0, 5000.0
CD_PAPER = 6.14           # Section 2.4, low-fidelity model

K_SUTTON_GRAVES = 1.7415e-4   # Earth, SI
R_NOSE_TABLE1 = 12.0          # R_N/D = 1.20 with D = 10 m

BLUE, ORANGE, INK = '#2a78d6', '#eb6834', '#0b0b0b'
MUTED, GRID, PAPERW = '#52514e', '#e3e2de', '#fcfcfb'

# Figure 3 read off the published plot by eye. Reading error is roughly
# +/- 100 m/s in the steep section, so treat any fit to better than that
# as coincidence.
FIG3 = np.array([
    [125000, 7900], [110000, 7930], [100000, 7930], [90000, 7910],
    [80000, 7850], [70000, 7600], [62000, 7000], [56000, 6000],
    [51000, 5000], [45000, 4000], [40000, 3000], [34000, 2000],
    [26000, 1000], [20000, 500], [10000, 180], [5000, 100],
])

# Figure 5 likewise, by eye. The peak value (5.3e5 W/m^2) and its altitude
# (62 km) are the two numbers readable with any confidence; the shape of the
# flanks is a looser reading.
FIG5 = np.array([
    [125000, 2e3], [115000, 4e3], [105000, 8e3], [95000, 2.0e4],
    [90000, 3.0e4], [85000, 4.5e4], [80000, 7.0e4], [76000, 1.05e5],
    [72000, 1.6e5], [70000, 2.0e5], [68000, 2.6e5], [66000, 3.3e5],
    [64000, 4.3e5], [62000, 5.3e5], [60000, 5.2e5], [58000, 4.8e5],
    [56000, 4.2e5], [54000, 3.4e5], [52000, 2.6e5], [50000, 1.9e5],
    [48000, 1.3e5], [46000, 8.5e4], [44000, 5.5e4], [42000, 3.3e4],
    [40000, 2.0e4], [38000, 1.2e4], [35000, 5e3], [30000, 1.5e3],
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


def rms_vs(published, h, y):
    """RMS error of y(h) against a digitized curve."""
    order = np.argsort(h)
    return float(np.sqrt(np.mean(
        (np.interp(published[:, 0], h[order], y[order]) - published[:, 1]) ** 2)))


def style(ax, title, xlabel, ylabel):
    ax.set_xlim(14, 0)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=11)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=11)
    ax.set_title(title, color=INK, fontsize=13, pad=12, loc='left')
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10)
    legend = ax.legend(frameon=False, fontsize=10)
    for text in legend.get_texts():
        text.set_color(MUTED)


# --- Figure 3 --------------------------------------------------------------

def fit_fig3():
    """Recover gamma0 and C_D*A_ref from the published curve.

    gamma0 is not given in Table 3, so it has to come from somewhere. Fitting
    both against Figure 3 recovers it and tests the drag parameters at the
    same time.
    """
    def objective(p):
        gamma0, cd_area = p
        if cd_area <= 1.0 or gamma0 > -0.2 or gamma0 < -40.0:
            return 1e9
        sol = trajectory(gamma0, cd_area)
        return rms_vs(FIG3, sol.y[2], sol.y[0])

    best, best_err = None, np.inf
    for gamma0 in np.arange(-1.0, -12.1, -0.5):
        for cd_area in (15, 20, 25, 30, 35, 40, 50, 60, 80, 120):
            e = objective([gamma0, cd_area])
            if e < best_err:
                best, best_err = (gamma0, cd_area), e
    res = minimize(objective, best, method='Nelder-Mead',
                   options={'xatol': 1e-3, 'fatol': 1e-3})
    return res.x[0], res.x[1], res.fun


def plot_fig3(gamma0, cd_area, err):
    paper_area = CD_PAPER * A_REF
    fit_sol, paper_sol = trajectory(gamma0, cd_area), trajectory(gamma0, paper_area)

    print(f"fitted   gamma0 = {gamma0:7.2f} deg   C_D*A = {cd_area:7.1f} m^2"
          f"   RMS = {err:.0f} m/s")
    print(f"paper                              C_D*A = {paper_area:7.1f} m^2"
          f"   RMS = {rms_vs(FIG3, paper_sol.y[2], paper_sol.y[0]):.0f} m/s")
    print(f"paper is {paper_area / cd_area:.1f}x larger")
    print(f"ballistic coefficient  fitted {M_CAPSULE / cd_area:6.1f}"
          f"   paper {M_CAPSULE / paper_area:6.1f}   real Orion ~330 kg/m^2")
    print(f"implied C_D  with A_ref = {A_REF:.2f} m^2 (R = 5 m a radius)  "
          f"{cd_area / A_REF:.2f}")
    print(f"             with A_ref = {np.pi * 2.5 ** 2:.2f} m^2 "
          f"(R = 5 m a diameter) {cd_area / (np.pi * 2.5 ** 2):.2f}")

    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=170)
    fig.patch.set_facecolor(PAPERW)
    ax.set_facecolor(PAPERW)
    ax.plot(paper_sol.y[2] / 1e4, paper_sol.y[0], color=ORANGE, lw=2,
            label=f"paper's $C_D$={CD_PAPER}, $A_{{ref}}$={A_REF}")
    ax.plot(fit_sol.y[2] / 1e4, fit_sol.y[0], color=BLUE, lw=2,
            label=f'fitted $C_D A$ = {cd_area:.1f} m$^2$')
    ax.plot(FIG3[:, 0] / 1e4, FIG3[:, 1], 'o', ms=6, color=INK,
            mfc=PAPERW, mew=1.6, label='Fig. 3, digitized', zorder=5)
    ax.set_ylim(0, 8400)
    style(ax, f'Figure 3: unpowered re-entry, $\\gamma_0$ = {gamma0:.2f}°',
          'h  [$\\times 10^4$ m]', 'V  [m/s]')
    ax.legend(frameon=False, fontsize=10, loc='lower left',
              labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig('figures/fig3_check.png', facecolor=PAPERW)
    print('wrote figures/fig3_check.png')


# --- Figure 5 --------------------------------------------------------------

def heat_flux(h, V, r_nose):
    """Sutton-Graves stagnation-point convective heat flux [W/m^2]."""
    rho = np.array([density(z) for z in np.atleast_1d(h)])
    return K_SUTTON_GRAVES * np.sqrt(rho / r_nose) * V ** 3


def fit_fig5_rnose(gamma0, cd_area):
    """Fit the nose radius against Figure 5, holding the trajectory fixed."""
    sol = trajectory(gamma0, cd_area)
    h, V = sol.y[2], sol.y[0]
    res = minimize_scalar(lambda rn: rms_vs(FIG5, h, heat_flux(h, V, rn)),
                          bounds=(0.3, 40.0), method='bounded')
    return res.x, res.fun


def fit_fig5_free():
    """Fit gamma0, C_D*A_ref and R_N against Figure 5 alone.

    Figure 3 fixes the trajectory from the velocity profile; this asks what
    trajectory the heat flux profile wants, independently. If the paper is
    internally consistent the two should agree. They do not.
    """
    def objective(p):
        gamma0, cd_area, r_nose = p
        if (cd_area <= 1.0 or gamma0 > -0.2 or gamma0 < -40.0
                or r_nose <= 0.3 or r_nose > 60.0):
            return 1e18
        sol = trajectory(gamma0, cd_area)
        return rms_vs(FIG5, sol.y[2],
                      heat_flux(sol.y[2], sol.y[0], r_nose))

    best = None
    for gamma0 in np.arange(-0.6, -8.1, -0.3):
        for cd_area in (20, 30, 45, 70, 110, 170, 260, 400):
            for r_nose in (3.0, 6.0, 12.0, 25.0):
                e = objective([gamma0, cd_area, r_nose])
                if best is None or e < best[0]:
                    best = (e, [gamma0, cd_area, r_nose])
    res = minimize(objective, best[1], method='Nelder-Mead',
                   options={'xatol': 1e-3, 'fatol': 1e-2, 'maxiter': 4000})
    return res.x, res.fun


def cross_check(fig3_params, fig5_params):
    """Score each parameter set against both published figures.

    The point of the table: no single set fits both. Figure 3 wants a shallow
    entry with little drag; Figure 5 wants a steep entry with a lot of it.
    Figure 5's preferred C_D*A_ref divided by A_ref = 78.54 lands within 7%
    of the paper's stated C_D = 6.14, so the stated drag is the one that
    agrees with Figure 5 and disagrees with Figure 3, not a value that is
    simply wrong.
    """
    print()
    print(f"{'':42s}{'RMS vs Fig 3':>14s}{'RMS vs Fig 5':>14s}")
    for label, (gamma0, cd_area, r_nose) in (
            ('Fig 3 fit (gamma0, C_D*A)', fig3_params),
            ('Fig 5 fit (gamma0, C_D*A, R_N)', fig5_params)):
        sol = trajectory(gamma0, cd_area)
        q = heat_flux(sol.y[2], sol.y[0], r_nose)
        print(f'  {label:40s}'
              f'{rms_vs(FIG3, sol.y[2], sol.y[0]):11.0f} m/s'
              f'{rms_vs(FIG5, sol.y[2], q):14.2e}')
    print(f'    Fig 3 wants  gamma0 = {fig3_params[0]:6.2f} deg, '
          f'C_D*A = {fig3_params[1]:6.1f} m^2  -> C_D = '
          f'{fig3_params[1] / A_REF:5.2f}')
    print(f'    Fig 5 wants  gamma0 = {fig5_params[0]:6.2f} deg, '
          f'C_D*A = {fig5_params[1]:6.1f} m^2  -> C_D = '
          f'{fig5_params[1] / A_REF:5.2f}   (paper states {CD_PAPER})')


def plot_fig5(fig3_params, fig5_params):
    g3, cda3, rn3 = fig3_params
    g5, cda5, rn5 = fig5_params
    s3, s5 = trajectory(g3, cda3), trajectory(g5, cda5)
    q3 = heat_flux(s3.y[2], s3.y[0], rn3)
    q5 = heat_flux(s5.y[2], s5.y[0], rn5)

    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=170)
    fig.patch.set_facecolor(PAPERW)
    ax.set_facecolor(PAPERW)
    ax.plot(s3.y[2] / 1e4, q3 / 1e5, color=ORANGE, lw=2,
            label=f'Fig. 3 trajectory ($\\gamma_0$={g3:.1f}°, '
                  f'$C_D A$={cda3:.0f})')
    ax.plot(s5.y[2] / 1e4, q5 / 1e5, color=BLUE, lw=2,
            label=f'Fig. 5 trajectory ($\\gamma_0$={g5:.0f}°, '
                  f'$C_D A$={cda5:.0f})')
    ax.plot(FIG5[:, 0] / 1e4, FIG5[:, 1] / 1e5, 'o', ms=6, color=INK,
            mfc=PAPERW, mew=1.6, label='Fig. 5, digitized', zorder=5)
    ax.set_ylim(0, 6.2)
    style(ax, 'Figure 5: the two figures want different trajectories',
          'h  [$\\times 10^4$ m]', 'heat flux  [$\\times 10^5$ W/m$^2$]')
    ax.legend(frameon=False, fontsize=10, loc='upper left', labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig('figures/fig5_check.png', facecolor=PAPERW)
    print('wrote figures/fig5_check.png')


def main():
    gamma0, cd_area, err = fit_fig3()
    plot_fig3(gamma0, cd_area, err)

    (g5, cda5, rn5), err5 = fit_fig5_free()
    fig3_params = (gamma0, cd_area, R_NOSE_TABLE1)
    fig5_params = (g5, cda5, rn5)
    cross_check(fig3_params, fig5_params)
    plot_fig5(fig3_params, fig5_params)


if __name__ == '__main__':
    main()
