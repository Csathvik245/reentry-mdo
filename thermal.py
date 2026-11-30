"""Step II: stagnation-point heating and TPS temperature history."""
import numpy as np
from scipy.integrate import solve_ivp

from atmosphere import density, gravity, RE_EARTH

R_CAPSULE, D_CAPSULE = 5.0, 10.0
R_NOSE = 1.20 * D_CAPSULE
THETA_D = np.radians(23.04)
A_TPS = 2.0 * np.pi * R_NOSE ** 2 * (1.0 - np.cos(THETA_D))

M_CAPSULE, A_REF = 7500.0, 78.54
H0, V0, H_CHUTE = 125000.0, 7900.0, 5000.0
CD_PAPER = 6.14
CD_AREA_FITTED = 31.2
GAMMA0 = -1.35

RHO_TPS, CP_TPS, EPS_TPS = 6000.0, 628.0, 0.9
T_TPS_MAX = 2273.15
K_TPS_T = [300.0, 1300.0, 2300.0]
K_TPS_K = [58.0, 64.0, 134.0]

SIGMA = 5.670374419e-8
T_INIT = 288.15
K_SUTTON_GRAVES = 1.7415e-4


def q_convective(rho, V, r_nose=R_NOSE):
    """Sutton-Graves stagnation-point convective heat flux [W/m^2]."""
    return K_SUTTON_GRAVES * np.sqrt(rho / r_nose) * V ** 3


def k_tps(T):
    """ZrB2 thermal conductivity [W/mK] from Table 4."""
    return float(np.interp(T, K_TPS_T, K_TPS_K))


def entry(gamma0_deg, cd_area, s_tps):
    """Trajectory and TPS temperature from H0 to H_CHUTE.

    State: [V, gamma, h, beta, T_tps, Q]. The TPS is thermally thin at these
    thicknesses, so temperature is uniform through the slab and obeys a
    lumped balance; summarise() reports the Biot number as a check.
    """
    denom = RHO_TPS * CP_TPS * s_tps

    def rhs(t, y):
        V, gamma, h, _, T, _ = y
        rho = density(h)
        g = gravity(h)
        qdot = q_convective(rho, V)
        return [
            -0.5 * rho * V * V * cd_area / M_CAPSULE - g * np.sin(gamma),
            -g * np.cos(gamma) / V + V / (h + RE_EARTH) * np.cos(gamma),
            V * np.sin(gamma),
            V * np.cos(gamma) / (h + RE_EARTH),
            (qdot - EPS_TPS * SIGMA * (T ** 4 - T_INIT ** 4)) / denom,
            qdot,
        ]

    def chute(t, y):
        return y[2] - H_CHUTE
    chute.terminal = True
    chute.direction = -1

    return solve_ivp(rhs, [0.0, 6000.0],
                     [V0, np.radians(gamma0_deg), H0, 0.0, T_INIT, 0.0],
                     events=chute, rtol=1e-9, atol=1e-9, max_step=2.0)


def summarise(label, sol, s_tps):
    V, h, T, Q = sol.y[0], sol.y[2], sol.y[4], sol.y[5]
    rho = np.array([density(z) for z in h])
    qdot = q_convective(rho, V)

    i_q, i_T = int(np.argmax(qdot)), int(np.argmax(T))
    Bi = 4.0 * EPS_TPS * SIGMA * T[i_T] ** 3 * s_tps / k_tps(T[i_T])
    mass = RHO_TPS * A_TPS * s_tps

    print(f"{label}   s_TPS = {s_tps * 1000:.1f} mm")
    print(f"  peak q_conv   {qdot[i_q] / 1e4:8.1f} W/cm^2  "
          f"at h = {h[i_q] / 1000:5.1f} km, V = {V[i_q]:6.0f} m/s, "
          f"t = {sol.t[i_q]:5.1f} s")
    print(f"  peak T_TPS    {T[i_T]:8.1f} K      "
          f"at h = {h[i_T] / 1000:5.1f} km, t = {sol.t[i_T]:5.1f} s"
          f"   {'OVER LIMIT' if T[i_T] > T_TPS_MAX else 'within limit'}"
          f" ({T_TPS_MAX:.0f} K)")
    print(f"  heat load     {Q[-1] / 1e6:8.1f} MJ/m^2")
    print(f"  TPS mass      {mass:8.1f} kg   {100 * mass / M_CAPSULE:.1f}%"
          f" of vehicle")
    print(f"  Biot at peak  {Bi:8.3f}      "
          f"{'lumped model valid' if Bi < 0.1 else 'lumped model marginal'}")
    print()
    return qdot[i_q], T[i_T]


def main():
    print(f"R_N = {R_NOSE:.1f} m   A_TPS = {A_TPS:.2f} m^2 "
          f"({A_TPS / A_REF:.3f} of A_ref)\n")

    cases = [("fitted C_D*A = 31.2 m^2 ", CD_AREA_FITTED),
             ("paper  C_D*A = 482.2 m^2", CD_PAPER * A_REF)]

    for label, cd_area in cases:
        for s in (0.002, 0.003):
            summarise(label, entry(GAMMA0, cd_area, s), s)


if __name__ == '__main__':
    main()
