#ifndef GRHD_TECLYN_MICHEL_DATA_HPP_
#define GRHD_TECLYN_MICHEL_DATA_HPP_
#include "HydroKernels.hpp"
#include "SchwarzschildData.hpp"
#include <array>
#include <map>
#include <numbers>

// Test-fluid Michel solution in ingoing Cartesian Kerr-Schild coordinates.
// The mass flux and Bernoulli constants follow the existing Michel tests.
class MichelData
{
  public:
    double mass, gamma, sonic_radius, sonic_density, inner_radius;
    double polytropic_K, flux, bernoulli;
    struct Radial
    {
        double rho, pressure, ur, vr;
    };
    mutable std::map<double, Radial> cache;
    MichelData(double m, double g, double rc, double rhoc, double inner)
        : mass(m), gamma(g), sonic_radius(rc), sonic_density(rhoc),
          inner_radius(inner)
    {
        const double cs2 = m / (2 * rc - 3 * m);
        const double q   = cs2 / (g * (1 - cs2 / (g - 1)));
        polytropic_K     = q / std::pow(rhoc, g - 1);
        const double u   = std::sqrt(m / (2 * rc));
        flux             = rc * rc * rhoc * u;
        bernoulli = (1 + g * q / (g - 1)) * std::sqrt(1 - 2 * m / rc + u * u);
    }
    Radial radial(double r) const
    {
        if (const auto it = cache.find(r); it != cache.end())
            return it->second;
        const double f = 1 - 2 * mass / r;
        auto enthalpy  = [&](double u)
        {
            return 1 + gamma * polytropic_K / (gamma - 1) *
                           std::pow(flux / (r * r * u), gamma - 1);
        };
        auto residual = [&](double u)
        {
            const double h = enthalpy(u);
            return h * h * (f + u * u) - bernoulli * bernoulli;
        };
        double u;
        if (std::abs(r / sonic_radius - 1) < 1.e-10)
            u = std::sqrt(mass / (2 * sonic_radius));
        else
        {
            double lower, upper = 100.;
            if (f <= 0)
                lower = std::max(std::sqrt(-f), 1.e-12);
            else
            {
                // Locate the unique minimum before selecting the transonic
                // branch. A sampled sign scan can miss the nearly double root.
                double lo = 1.e-12, hi = 100.;
                for (int n = 0; n < 100; ++n)
                {
                    const double mid = std::sqrt(lo * hi), h = enthalpy(mid);
                    const double derivative =
                        h * mid * mid - (gamma - 1) * (h - 1) * (f + mid * mid);
                    if (derivative > 0)
                        hi = mid;
                    else
                        lo = mid;
                }
                const double minimum = std::sqrt(lo * hi);
                if (residual(minimum) > 1.e-12)
                    amrex::Abort("Michel Bernoulli minimum has no root");
                lower = minimum;
                if (r > sonic_radius)
                {
                    lower = 1.e-12;
                    upper = minimum;
                }
            }
            double fl = residual(lower);
            if (fl * residual(upper) > 0)
                amrex::Abort("Michel root is not bracketed");
            for (int n = 0; n < 100; ++n)
            {
                const double mid = 0.5 * (lower + upper), fm = residual(mid);
                if (fl * fm <= 0)
                    upper = mid;
                else
                {
                    lower = mid;
                    fl    = fm;
                }
            }
            u = 0.5 * (lower + upper);
        }
        const double rho = flux / (r * r * u);
        const double p   = polytropic_K * std::pow(rho, gamma);
        const double A = 1 + 2 * mass / r, q = A - 1;
        const double energy = std::sqrt(f + u * u);
        // Rationalized normalization remains regular at r=2M.
        const double ut = (1 + A * u * u) / (energy + q * u);
        const double W  = ut / std::sqrt(A);
        Radial result{rho, p, -u, -u / W + q / std::sqrt(A)};
        if (!(std::isfinite(W) && W >= 1 && A * result.vr * result.vr < 1))
            amrex::Abort("Invalid Michel four-velocity");
        cache.emplace(r, result);
        return result;
    }
    void fill(TeclynHydro::MutableArray s, int i, int j, int k,
              const std::array<double, 3> &x) const
    {
        using namespace TeclynHydro;
        double radius = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        std::array<double, 3> n{1., 0., 0.};
        if (radius > 0)
            for (int a = 0; a < 3; ++a)
                n[a] = x[a] / radius;
        // This extension is only used inside the explicitly held inner region.
        const double r = std::max(radius, 0.5 * inner_radius);
        fill_schwarzschild_geometry(s, i, j, k, x, mass, inner_radius);
        const auto data = radial(r);
        GRHD::Primitive<double> p{};
        p.rho      = data.rho;
        p.pressure = data.pressure;
        p.eps      = p.pressure / ((gamma - 1) * p.rho);
        for (int a = 0; a < 3; ++a)
            p.velocity_U[a] = data.vr * n[a];
        const auto g = geometry(s, i, j, k);
        store_conserved(
            s, i, j, k,
            GRHD::compute_conserved(p, IdealGasEOS(gamma), g.spatial_metric_LL),
            volume(g));
        store_primitive(s, i, j, k, p);
    }
};
#endif
