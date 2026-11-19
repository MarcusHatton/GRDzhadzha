#ifndef GRHD_TECLYN_TORUS_DATA_HPP_
#define GRHD_TECLYN_TORUS_DATA_HPP_
#include "FluidParameters.hpp"
#include "SchwarzschildData.hpp"
#include <limits>

// Schwarzschild specialization of the potential/constant-ell construction in
// Source/Matter/GRHD/FixedBGTorus.hpp, without its Chombo grid dependencies.
class TorusData
{
  public:
    FluidParameters p;
    double ell, surface, enthalpy_peak, polytropic_K;
    explicit TorusData(const FluidParameters &params) : p(params)
    {
        ell = std::sqrt(p.bh_mass * p.torus_peak) /
              (1 - 2 * p.bh_mass / p.torus_peak);
        surface       = potential(p.torus_inner, 0, 0);
        enthalpy_peak = std::exp(surface - potential(p.torus_peak, 0, 0));
        polytropic_K  = (enthalpy_peak - 1) * (p.gamma - 1) /
                       (p.gamma * std::pow(p.torus_density, p.gamma - 1));
        const double dr = 1.e-4 * p.bh_mass;
        if (!(std::isfinite(surface) && surface < 0 && enthalpy_peak > 1 &&
              potential(p.torus_inner + dr, 0, 0) <
                  potential(p.torus_inner - dr, 0, 0)))
            amrex::Abort(
                "Torus surface is not on a closed outer equilibrium lobe");
    }
    double potential(double x, double y, double z) const
    {
        const double R2 = x * x + y * y, r = std::sqrt(R2 + z * z);
        if (r <= 2 * p.bh_mass || R2 == 0)
            return std::numeric_limits<double>::infinity();
        const double f           = 1 - 2 * p.bh_mass / r,
                     denominator = 1 - ell * ell * f / R2;
        if (denominator <= 0)
            return std::numeric_limits<double>::infinity();
        return 0.5 * std::log(f / denominator);
    }
    double disk_density(const std::array<double, 3> &x) const
    {
        if (std::hypot(x[0], x[1]) < p.torus_inner)
            return 0;
        const double h = std::exp(surface - potential(x[0], x[1], x[2]));
        return h > 1 ? p.torus_density * std::pow((h - 1) / (enthalpy_peak - 1),
                                                  1 / (p.gamma - 1))
                     : 0;
    }
    void fill(TeclynHydro::MutableArray s, int i, int j, int k,
              const std::array<double, 3> &x) const
    {
        using namespace TeclynHydro;
        fill_schwarzschild_geometry(s, i, j, k, x, p.bh_mass, p.inner_radius);
        const auto g      = geometry(s, i, j, k);
        const double disk = disk_density(x);
        GRHD::Primitive<double> fluid{};
        fluid.rho = p.atmosphere_density + disk;
        fluid.pressure =
            p.atmosphere_pressure + polytropic_K * std::pow(disk, p.gamma);
        fluid.eps = fluid.pressure / ((p.gamma - 1) * fluid.rho);
        if (disk > 0)
        {
            const double R2     = x[0] * x[0] + x[1] * x[1],
                         r      = std::sqrt(R2 + x[2] * x[2]);
            const double omega  = ell * (1 - 2 * p.bh_mass / r) / R2;
            const double weight = disk / fluid.rho;
            // Blend into Eulerian-rest atmosphere at the low-density surface.
            const std::array<double, 3> transport{-omega * x[1], omega * x[0],
                                                  0.};
            for (int a = 0; a < 3; ++a)
                fluid.velocity_U[a] =
                    weight * (transport[a] + g.shift_U[a]) / g.lapse;
        }
        const IdealGasEOS eos(p.gamma);
        store_conserved(
            s, i, j, k,
            GRHD::compute_conserved(fluid, eos, g.spatial_metric_LL),
            volume(g));
        store_primitive(s, i, j, k, fluid);
    }
};
#endif
