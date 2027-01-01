/* GRChombo
 * Copyright 2012 The GRChombo collaboration.
 * Please refer to LICENSE in GRChombo's root directory.
 */

#ifndef EQUATORIALKERRSCHILD_HPP_
#define EQUATORIALKERRSCHILD_HPP_

#include "StaticMetric.hpp"
#include <algorithm>
#include <cmath>

//! Kerr in the equatorial plane of a thin disk, with a distant companion.
/*!
 * Coordinates (r, phi, z): the horizon-penetrating Kerr-Schild radius and
 * azimuth, and the proper height z above the plane, for a disk that is thin
 * (z << r), so nothing depends on z. With G = c = 1, hole mass M, spin
 * a = J / M:
 *
 *   ds^2 = -(1 - 2M/r) dt^2 + (4M/r) dt dr - (4Ma/r) dt dphi
 *          + (1 + 2M/r) dr^2 - 2a (1 + 2M/r) dr dphi
 *          + (r^2 + a^2 + 2Ma^2/r) dphi^2 + dz^2
 *
 * so alpha = (1 + 2M/r)^(-1/2), beta^r = 2M / (r + 2M), beta^phi = 0 and
 * sqrt(gamma) = sqrt(r^2 + 2Mr), whatever the spin.
 *
 * The companion (mass q M) is far away (separation >> r >> M matters only
 * through its weak tide), so it enters as its Newtonian tidal potential in
 * g_tt:  alpha^2 -> alpha^2 + 2 Phi, with
 *
 *   Phi = -q M [ 1/|x - s| - 1/|s| - x.s / |s|^3 ] ,   x = r (cos phi, sin phi).
 *
 * The last term is the indirect one: the coordinates are centred on the
 * hole, which falls towards the companion. Phi vanishes at the hole as r^2.
 */
class EquatorialKerrSchild
{
  public:
    struct params_t
    {
        double mass = 1.0;            //!< M, in the code's length unit
        double spin = 0.0;            //!< a = J / M, |a| <= M
        double companion_mass = 0.0;  //!< q M
    };

    //! A companion's tidal potential at a point, and its gradient
    struct Tide
    {
        double potential = 0.0;
        double d_r = 0.0;
        double d_phi = 0.0;
    };

    explicit EquatorialKerrSchild(const params_t &a_params) : m_params(a_params)
    {
    }

    double mass() const { return m_params.mass; }
    double spin() const { return m_params.spin; }

    double sqrt_det_gamma(double r) const
    {
        return std::sqrt(r * (r + 2.0 * m_params.mass));
    }

    //! The hole's own geometry at radius r (no companion)
    GRHD::CellGeometry geometry(double r) const
    {
        const double M = m_params.mass;
        const double a = m_params.spin;
        const double h = 1.0 + 2.0 * M / r;

        GRHD::CellGeometry g;
        g.spatial_metric_LL[0][0] = h;
        g.spatial_metric_LL[0][1] = g.spatial_metric_LL[1][0] = -a * h;
        g.spatial_metric_LL[1][1] = r * r + a * a * h;
        g.spatial_metric_LL[2][2] = 1.0;

        // the determinant of the (r, phi) block is h r^2
        g.spatial_metric_UU[0][0] = (r * r + a * a * h) / (h * r * r);
        g.spatial_metric_UU[0][1] = g.spatial_metric_UU[1][0] = a / (r * r);
        g.spatial_metric_UU[1][1] = 1.0 / (r * r);
        g.spatial_metric_UU[2][2] = 1.0;

        g.lapse = 1.0 / std::sqrt(h);
        g.shift_U[0] = 2.0 * M / (r + 2.0 * M);

        // K_ij = (L_beta gamma)_ij / (2 alpha), the metric being stationary;
        // only an energy equation needs it
        const auto d = derivatives(r);
        FOR(i, j)
        {
            double lie = g.shift_U[0] * d.spatial_metric_LL[0][i][j];
            if (i == 0)
                lie += g.spatial_metric_LL[0][j] * d.shift_U[0][0];
            if (j == 0)
                lie += g.spatial_metric_LL[i][0] * d.shift_U[0][0];
            g.extrinsic_curvature_LL[i][j] = 0.5 * lie / g.lapse;
        }
        return g;
    }

    //! Its derivatives: only those along r are not zero
    GRHD::StaticMetricDerivatives<double> derivatives(double r) const
    {
        const double M = m_params.mass;
        const double a = m_params.spin;
        const double h = 1.0 + 2.0 * M / r;
        const double dh = -2.0 * M / (r * r);

        GRHD::StaticMetricDerivatives<double> d;
        d.lapse[0] = -0.5 * dh / (h * std::sqrt(h));
        d.shift_U[0][0] = -2.0 * M / ((r + 2.0 * M) * (r + 2.0 * M));
        d.spatial_metric_LL[0][0][0] = dh;
        d.spatial_metric_LL[0][0][1] = d.spatial_metric_LL[0][1][0] = -a * dh;
        d.spatial_metric_LL[0][1][1] = 2.0 * r + a * a * dh;
        d.log_sqrt_det_spatial_metric[0] = (r + M) / (r * (r + 2.0 * M));
        return d;
    }

    //! The companion's tide at (r, phi), the companion at (sx, sy)
    Tide tide(double r, double cos_phi, double sin_phi, double sx,
              double sy) const
    {
        Tide out;
        const double qM = m_params.companion_mass;
        if (qM == 0.0)
            return out;
        const double s2 = sx * sx + sy * sy;
        const double s_inv = 1.0 / std::sqrt(s2);
        const double s3_inv = s_inv * s_inv * s_inv;
        const double x = r * cos_phi, y = r * sin_phi;
        const double dx = x - sx, dy = y - sy;
        const double d_inv = 1.0 / std::sqrt(dx * dx + dy * dy);
        const double d3_inv = d_inv * d_inv * d_inv;
        const double gx = qM * (dx * d3_inv + sx * s3_inv);
        const double gy = qM * (dy * d3_inv + sy * s3_inv);
        out.potential =
            -qM * (d_inv - s_inv - (x * sx + y * sy) * s3_inv);
        out.d_r = gx * cos_phi + gy * sin_phi;
        out.d_phi = x * gy - y * gx;
        return out;
    }

    // ------------------------------------------------ orbits in the plane

    double horizon() const
    {
        const double M = m_params.mass, a = m_params.spin;
        return M + std::sqrt(M * M - a * a);
    }

    //! The innermost stable circular orbit, prograde for a > 0
    double isco() const
    {
        const double M = m_params.mass, x = m_params.spin / M;
        const double z1 =
            1.0 + std::cbrt(1.0 - x * x) *
                      (std::cbrt(1.0 + x) + std::cbrt(1.0 - x));
        const double z2 = std::sqrt(3.0 * x * x + z1 * z1);
        const double root = std::sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2));
        return M * (3.0 + z2 - (x < 0.0 ? -root : root));
    }

    //! dphi/dt of a circular geodesic
    double orbital_frequency(double r) const
    {
        const double M = m_params.mass, a = m_params.spin;
        return std::sqrt(M) / (r * std::sqrt(r) + a * std::sqrt(M));
    }

    //! Specific energy and angular momentum of a circular geodesic
    void circular_orbit(double r, double &energy, double &ang_mom) const
    {
        const double M = m_params.mass, x = m_params.spin / M;
        const double u = M / r, u32 = u * std::sqrt(u);
        const double norm = std::sqrt(1.0 - 3.0 * u + 2.0 * x * u32);
        energy = (1.0 - 2.0 * u + x * u32) / norm;
        ang_mom = std::sqrt(M * r) * (1.0 - 2.0 * x * u32 + x * x * u * u) /
                  norm;
    }

    //! dr/dt and dphi/dt at r of an infalling geodesic of given energy and
    //! angular momentum, regular through the horizon
    void infall(double r, double energy, double ang_mom, double &v_r,
                double &v_phi) const
    {
        const auto g = geometry(r);
        const double alpha2 = g.lapse * g.lapse;
        const double b = g.shift_U[0];
        // g^{ab} u_a u_b = -1 with u_t = -energy, u_phi = ang_mom:
        // A u_r^2 + 2 B u_r + C = 0, and u^r = A u_r + B < 0
        const double A = g.spatial_metric_UU[0][0] - b * b / alpha2;
        const double B =
            g.spatial_metric_UU[0][1] * ang_mom - energy * b / alpha2;
        const double C = g.spatial_metric_UU[1][1] * ang_mom * ang_mom + 1.0 -
                         energy * energy / alpha2;
        const double root = std::sqrt(std::max(0.0, B * B - A * C));
        const double u_r = C / (root - B);
        const double W = (energy + b * u_r) / g.lapse;
        v_r = g.lapse * (g.spatial_metric_UU[0][0] * u_r +
                         g.spatial_metric_UU[0][1] * ang_mom) / W - b;
        v_phi = g.lapse * (g.spatial_metric_UU[1][0] * u_r +
                           g.spatial_metric_UU[1][1] * ang_mom) / W;
    }

  private:
    params_t m_params;
};

#endif /* EQUATORIALKERRSCHILD_HPP_ */
