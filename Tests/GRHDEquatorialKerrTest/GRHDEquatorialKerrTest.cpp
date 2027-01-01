/* GRChombo
 * Copyright 2012 The GRChombo collaboration.
 * Please refer to LICENSE in GRChombo's root directory.
 */

// The equatorial Kerr-Schild geometry against finite differences, known
// orbits and the spacetime normalization, and the isothermal recovery.

#include "EquatorialKerrSchild.hpp"
#include "IsothermalEOS.hpp"
#include "Valencia.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>

static int failures = 0;

static void near(const char *what, double x, double y, double tol)
{
    if (!(std::abs(x - y) <= tol * std::max(1.0, std::abs(y))))
    {
        std::cout << "FAIL " << what << ": " << x << " is not " << y << "\n";
        ++failures;
    }
}

static double u_squared(const GRHD::CellGeometry &g, double vr, double vp,
                        double potential)
{
    // g_ab V^a V^b for V = (1, dr/dt, dphi/dt)
    const double a2 = g.lapse * g.lapse + 2.0 * potential;
    const double x[2] = {vr + g.shift_U[0], vp + g.shift_U[1]};
    double s = -a2;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            s += g.spatial_metric_LL[i][j] * x[i] * x[j];
    return s;
}

int main()
{
    const double M = 0.7;
    for (double spin : {0.0, 0.6, -0.9})
    {
        EquatorialKerrSchild::params_t p;
        p.mass = M;
        p.spin = spin * M;
        p.companion_mass = 0.4 * M;
        const EquatorialKerrSchild metric(p);
        for (double x : {1.5, 3.0, 7.0, 40.0})
        {
            const double r = x * M, e = 1e-5 * r;
            const auto g = metric.geometry(r);
            const auto lo = metric.geometry(r - e), hi = metric.geometry(r + e);
            const auto d = metric.derivatives(r);
            near("d lapse", d.lapse[0], (hi.lapse - lo.lapse) / (2 * e), 1e-8);
            near("d shift", d.shift_U[0][0],
                 (hi.shift_U[0] - lo.shift_U[0]) / (2 * e), 1e-8);
            near("d log sqrt gamma", d.log_sqrt_det_spatial_metric[0],
                 std::log(metric.sqrt_det_gamma(r + e) /
                          metric.sqrt_det_gamma(r - e)) / (2 * e), 1e-8);
            const auto &L = g.spatial_metric_LL;
            const auto &U = g.spatial_metric_UU;
            near("det", std::sqrt(L[0][0] * L[1][1] - L[0][1] * L[0][1]),
                 metric.sqrt_det_gamma(r), 1e-13);
            FOR(i, j)
            {
                double unit = 0.0;
                FOR(k) { unit += L[i][k] * U[k][j]; }
                near("inverse", unit, i == j ? 1.0 : 0.0, 1e-12);
                near("d gamma", d.spatial_metric_LL[0][i][j],
                     (hi.spatial_metric_LL[i][j] - lo.spatial_metric_LL[i][j]) /
                         (2 * e), 1e-7);
            }
            // g_tt = -(1 - 2M/r), g_tphi = -2Ma/r, whatever the slicing
            near("g_tt", u_squared(g, 0.0, 0.0, 0.0), -(1.0 - 2.0 * M / r),
                 1e-13);
            near("g_tphi", L[1][0] * g.shift_U[0], -2.0 * M * p.spin / r,
                 1e-13);

            // the tide's gradient, and its 1/r^3 expansion near the hole
            const double phi = 0.8, sx = 300.0 * M, sy = 100.0 * M;
            const auto tide = metric.tide(r, std::cos(phi), std::sin(phi), sx, sy);
            const double h = 1e-4;
            near("d tide / d phi",
                 tide.d_phi / (M * 1e-6),
                 (metric.tide(r, std::cos(phi + h), std::sin(phi + h), sx, sy)
                      .potential -
                  metric.tide(r, std::cos(phi - h), std::sin(phi - h), sx, sy)
                      .potential) / (2 * h) / (M * 1e-6), 1e-3);
            const double s = std::hypot(sx, sy);
            const double mu = (r * std::cos(phi) * sx + r * std::sin(phi) * sy) /
                              (r * s);
            near("quadrupole", tide.potential /
                 (-0.4 * M * r * r / (s * s * s) * 0.5 * (3 * mu * mu - 1)),
                 1.0, 3.0 * r / s / std::abs(0.5 * (3 * mu * mu - 1)));

            // infall keeps its energy and angular momentum
            for (double L0 : {0.0, 1.1 * M})
            {
                const double E = 1.0;
                double vr, vp;
                metric.infall(r, E, L0, vr, vp);
                const double ut = 1.0 / std::sqrt(-u_squared(g, vr, vp, 0.0));
                const double b = g.shift_U[0];
                const double u_t = ut * (-(1.0 - 2.0 * M / r) +
                                         L[0][0] * b * vr + L[0][1] * b * vp);
                const double u_phi =
                    ut * (L[1][0] * (b + vr) + L[1][1] * vp);
                near("infall energy", -u_t, E, 1e-11);
                near("infall angular momentum", u_phi, L0, 1e-11);
                if (vr >= 0.0)
                    near("infall is inward", vr, -1.0, 0.0);
            }

            // recovery inverts compute_conserved
            const IsothermalEOS eos;
            GRHD::Primitive<double> prim;
            const double T = 0.01;
            prim.rho = 2.3;
            prim.pressure = prim.rho * T;
            prim.eps = eos.eps(T);
            prim.velocity_U[0] = -0.3 / std::sqrt(L[0][0]);
            prim.velocity_U[1] = 0.5 / std::sqrt(L[1][1]);
            prim.velocity_U[2] = 0.0;
            const auto c = GRHD::compute_conserved(prim, eos, L);
            const auto back =
                GRHD::recover_primitive_isothermal(c.D, c.S_L, T, eos, U);
            near("rho", back.rho, prim.rho, 1e-13);
            FOR(i)
            {
                near("velocity", back.velocity_U[i], prim.velocity_U[i], 1e-13);
            }
        }
        const double r_isco = metric.isco();
        double e0, l0, e1, l1;
        metric.circular_orbit(r_isco * (1.0 - 1e-3), e0, l0);
        metric.circular_orbit(r_isco * (1.0 + 1e-3), e1, l1);
        near("energy is least at the ISCO", (e1 - e0) / 2e-3, 0.0, 1e-5);
        // a circular orbit's own E and L give back dphi/dt
        const double r = 1.5 * r_isco;
        double e, l, vr, vp;
        metric.circular_orbit(r, e, l);
        metric.infall(r, e, l, vr, vp);
        near("circular dphi/dt", vp / metric.orbital_frequency(r), 1.0, 1e-7);
    }
    {
        EquatorialKerrSchild::params_t p;
        near("Schwarzschild ISCO", EquatorialKerrSchild(p).isco(), 6.0, 1e-13);
        p.spin = 0.9;
        near("a = 0.9 ISCO", EquatorialKerrSchild(p).isco(), 2.3209, 1e-4);
    }
    std::cout << (failures ? "equatorial Kerr test FAILED"
                           : "equatorial Kerr test passed") << std::endl;
    return failures != 0;
}
