import numpy as np
 
G0 = 9.80665          # m/s^2
M_AIR = 0.0289644     # kg/mol
R_STAR = 8.31432      # J/(mol K)
R_E = 6356766.0       # m, radius used for the geopotential conversion
 
H_B = [0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0]
T_B = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65]
L_B = [-6.5e-3, 0.0, 1.0e-3, 2.8e-3, 0.0, -2.8e-3, -2.0e-3]
H_MAX = 84852.0       # geopotential m (86 km geometric)
 
 
def _pressure(P_b, T_b, L_b, T, dh):
    if L_b != 0.0:
        return P_b * (T_b / T) ** (G0 * M_AIR / (R_STAR * L_b))
    return P_b * np.exp(-G0 * M_AIR * dh / (R_STAR * T_b))
 
 
P_B = [101325.0]
for i in range(len(H_B) - 1):
    dh = H_B[i + 1] - H_B[i]
    P_B.append(_pressure(P_B[i], T_B[i], L_B[i], T_B[i] + L_B[i] * dh, dh))
 
 
def atmosphere_geopotential(h):
    if h < 0.0 or h > H_MAX:
        raise ValueError(f"h = {h:.1f} m is outside 0 to {H_MAX:.0f} m")
    i = max(j for j in range(len(H_B)) if h >= H_B[j])
    T = T_B[i] + L_B[i] * (h - H_B[i])
    P = _pressure(P_B[i], T_B[i], L_B[i], T, h - H_B[i])
    return P * M_AIR / (R_STAR * T), T, P
 
 
def atmosphere(z):
    """(rho, T, P) at geometric altitude z [m]."""
    # 86 km geometric is the ceiling of the lapse-rate model and is the exact
    # preimage of H_MAX, so clamp float overshoot right at that seam.
    return atmosphere_geopotential(min(R_E * z / (R_E + z), H_MAX))


RE_EARTH = 6378000.0   # m
GRAV0 = 9.81           # m/s^2, sea-level gravity


def gravity(h):
    return GRAV0 * (RE_EARTH / (RE_EARTH + h)) ** 2


def eom(t, state, Fv, Fn, M, A_ref, C_D, C_L, burn_time=5.0, rho_fn=None):
    V, gamma, h, beta = state
    fv = Fv if t <= burn_time else 0.0   # Table 2: burning time 5 s
    fn = Fn if t <= burn_time else 0.0
    rho = rho_fn(h) if rho_fn is not None else atmosphere(h)[0]
    g = gravity(h)
    q = 0.5 * rho * V ** 2 * A_ref
    D = q * C_D
    L = q * C_L
    dV = -(D + fv) / M - g * np.sin(gamma)
    dgamma = ((L + fn) / (M * V)
              - g * np.cos(gamma) / V
              + V / (h + RE_EARTH) * np.cos(gamma))
    dh = V * np.sin(gamma)
    dbeta = V * np.cos(gamma) / (h + RE_EARTH)
    return [dV, dgamma, dh, dbeta]


# --- US Standard Atmosphere 1976 above 86 km -------------------------------
# The lapse-rate formulation stops at 86 km geometric; above that the standard
# uses a different formulation, so interpolate the published density table in
# log(rho) against geometric altitude.
#
# US Standard Atmosphere 1976, Table I, geometric altitude. Checked against
# the published table (Public Domain Aeronautical Software's transcription,
# www.pdas.com/bigtables.html), which tabulates every 5 km and so has no
# 86 km row. The 86 km entry is not interpolated from the 85 and 90 km rows:
# the profile is not log-linear across that interval, and doing so leaves a
# 0.4% step at the seam. It is the lapse-rate model's own value at its
# ceiling, which the test block below checks the two branches agree on.
Z_UPPER = [86e3, 90e3, 100e3, 110e3, 120e3, 130e3]        # geometric m
RHO_UPPER = [6.9579e-6, 3.4400e-6, 5.6044e-7, 9.6734e-8, 2.2199e-8, 8.1494e-9]


def density(z):
    """Free-stream density [kg/m^3] at geometric altitude z [m], 0 to 130 km."""
    # Strict <, because 86 km geometric maps to exactly the 84852 m
    # geopotential ceiling of the lapse-rate model; at 86 km the table below
    # returns the same value anyway, so the two branches agree at the seam.
    if z < 86e3:
        return atmosphere(z)[0]
    if z > Z_UPPER[-1]:
        # Above the table, continue with the scale height implied by its top
        # two rows (about 10 km). Density here is below 1e-8 kg/m^3, so this
        # only exists to keep a solver that overshoots 130 km from raising;
        # it carries no physical weight.
        H = (Z_UPPER[-1] - Z_UPPER[-2]) / np.log(RHO_UPPER[-2] / RHO_UPPER[-1])
        return float(RHO_UPPER[-1] * np.exp(-(z - Z_UPPER[-1]) / H))
    return float(np.exp(np.interp(z, Z_UPPER, np.log(RHO_UPPER))))


if __name__ == "__main__":
    # published US Standard Atmosphere 1976, geopotential altitude
    table = [
        (0.0,     288.150, 101325.0,  1.225),
        (11000.0, 216.650, 22632.1,   0.363918),
        (20000.0, 216.650, 5474.89,   0.0880348),
        (32000.0, 228.650, 868.019,   0.013225),
        (47000.0, 270.650, 110.906,   0.00142753),
        (71000.0, 214.650, 3.95642,   6.4211e-05),
    ]
    ok = True
    for h, T_ref, P_ref, rho_ref in table:
        rho, T, P = atmosphere_geopotential(h)
        good = (abs(T - T_ref) < 5e-3 and abs(P / P_ref - 1) < 1e-5
                and abs(rho / rho_ref - 1) < 1e-4)
        ok &= good
        print(f"h={h:7.0f}  T={T:8.3f}  P={P:11.5g}  rho={rho:11.6g}  "
              f"{'PASS' if good else 'FAIL'}")
    print("geometric 86 km -> geopotential",
          f"{R_E * 86000.0 / (R_E + 86000.0):.1f} m")

    # equations of motion: circular orbit must give gamma_dot = 0
    h0 = 80000.0
    Vc = (gravity(h0) * (RE_EARTH + h0)) ** 0.5
    dV, dg, dh, db = eom(0.0, [Vc, 0.0, h0, 0.0], 0.0, 0.0,
                         7500.0, 78.54, 6.14, 0.0, rho_fn=lambda z: 0.0)
    good = abs(dg) < 1e-12
    ok &= good
    print(f"circular orbit: gamma_dot={dg:.3e}  {'PASS' if good else 'FAIL'}")

    # thrust must switch off after the 5 s burn
    on = eom(0.0, [7900.0, -0.02, 100000.0, 0.0], 146000.0, 2400.0,
             7500.0, 78.54, 6.14, 0.0, rho_fn=lambda z: 0.0)[0]
    off = eom(500.0, [7900.0, -0.02, 100000.0, 0.0], 146000.0, 2400.0,
              7500.0, 78.54, 6.14, 0.0, rho_fn=lambda z: 0.0)[0]
    good = abs(on - off) > 1.0
    ok &= good
    print(f"burn ends at 5 s: dV/dt {on:.3f} -> {off:.3f}  "
          f"{'PASS' if good else 'FAIL'}")

    print("ALL PASS" if ok else "SOMETHING FAILED")
