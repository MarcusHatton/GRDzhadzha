#ifndef GRHD_TECLYN_HYDRO_MATTER_HPP_
#define GRHD_TECLYN_HYDRO_MATTER_HPP_
#include "CCZ4Vars.hpp"
#include "EMTensor.hpp"
#include "FluidParameters.hpp"
#include "HydroKernels.hpp"
#include <numbers>

class HydroMatter
{
  public:
    using Vars = CCZ4Vars;
    FluidParameters params;
    template <class deriv_t>
    emtensor_t compute_emtensor(int i, int j, int k, TeclynHydro::Array state,
                                const deriv_t &, const Tensor::Rank2 &) const
    {
        const auto g = TeclynHydro::geometry(state, i, j, k);
        const IdealGasEOS eos(params.gamma);
        const auto p = TeclynHydro::primitive(state, i, j, k, eos);
        const auto q = GRHD::compute_conserved(p, eos, g.spatial_metric_LL);
        const auto v =
            GRHD::TensorAlgebra::lower_all(p.velocity_U, g.spatial_metric_LL);
        const double W =
            GRHD::compute_lorentz_factor(p.velocity_U, g.spatial_metric_LL);
        const double e =
            p.rho * eos.compute_specific_enthalpy(p.rho, p.eps, p.pressure) *
            W * W;
        emtensor_t out{};
        out.rho = q.D + q.tau;
        out.trS = 0;
        for (int a = 0; a < 3; ++a)
        {
            out.j(a) = q.S_L[a];
            for (int b = 0; b < 3; ++b)
            {
                out.S(a, b) =
                    e * v[a] * v[b] + p.pressure * g.spatial_metric_LL[a][b];
                out.trS += g.spatial_metric_UU[a][b] * out.S(a, b);
            }
        }
        return out;
    }
    template <class deriv_t>
    einstein_sources_t
    compute_einstein_sources(int i, int j, int k, TeclynHydro::Array state,
                             const deriv_t &deriv, const Tensor::Rank2 &h) const
    {
        const auto stress   = compute_emtensor(i, j, k, state, deriv, h);
        const double factor = 8 * std::numbers::pi * params.coupling;
        einstein_sources_t out{};
        out.rho = factor * stress.rho;
        out.trS = factor * stress.trS;
        for (int a = 0; a < 3; ++a)
        {
            out.j(a) = factor * stress.j(a);
            for (int b = 0; b < 3; ++b)
                out.S(a, b) = factor * stress.S(a, b);
        }
        return out;
    }
    // Hydro flux divergence is a separate conservative grid operator.
    template <class deriv_t>
    void add_matter_rhs(int, int, int, TeclynHydro::MutableArray,
                        TeclynHydro::Array, const deriv_t &) const
    {
    }
};
#endif
