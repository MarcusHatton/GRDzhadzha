#ifndef GRHD_TECLYN_KERNEL_TESTS_HPP_
#define GRHD_TECLYN_KERNEL_TESTS_HPP_
#include "HydroMatter.hpp"
#include "MichelData.hpp"
#include "TorusData.hpp"
#include <AMReX_FArrayBox.H>
#include <AMReX_Loop.H>

inline void run_kernel_tests()
{
    auto close = [](double value, double expected)
    {
        if (!std::isfinite(value) ||
            std::abs(value - expected) >
                2.e-10 * std::max(1., std::abs(expected)))
            amrex::Abort("GRHD kernel regression failed");
    };
    using namespace TeclynHydro;
    Matrix metric;
    metric[0][0] = 1.4;
    metric[1][1] = 1.2;
    metric[2][2] = 0.9;
    metric[0][1] = metric[1][0] = 0.1;
    metric[0][2] = metric[2][0] = 0.02;
    const auto inverse = GRHD::TensorAlgebra::compute_inverse_sym(metric);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            double product = 0;
            for (int k = 0; k < 3; ++k)
                product += metric[i][k] * inverse[k][j];
            close(product, i == j ? 1. : 0.);
        }
    const IdealGasEOS eos(5. / 3.);
    GRHD::Primitive<double> p{};
    p.rho                = 0.7;
    p.pressure           = 0.2;
    p.eps                = p.pressure / ((eos.adiabatic_index() - 1) * p.rho);
    p.velocity_U[0]      = 0.2;
    p.velocity_U[1]      = -0.1;
    const auto q         = GRHD::compute_conserved(p, eos, metric);
    const auto recovered = GRHD::recover_primitive(q, eos, inverse);
    if (!recovered.success)
        amrex::Abort("Recovery round-trip failed");
    close(recovered.primitive.rho, p.rho);
    close(recovered.primitive.pressure, p.pressure);
    for (int a = 0; a < 3; ++a)
        close(recovered.primitive.velocity_U[a], p.velocity_U[a]);
    Vector shift;
    shift[0]         = 0.03;
    const auto exact = GRHD::compute_flux(p, q, 0, 0.8, shift);
    const auto hlle  = GRHD::compute_hlle_flux(p, p, q, q, eos, metric, inverse,
                                               0, 0.8, shift);
    close(hlle.D, exact.D);
    close(hlle.tau, exact.tau);
    for (int a = 0; a < 3; ++a)
        close(hlle.S_L[a], exact.S_L[a]);

    amrex::FArrayBox fab(amrex::Box(amrex::IntVect(-3), amrex::IntVect(3)),
                         NUM_VARS);
    fab.setVal(0.);
    auto s          = fab.array();
    const double dx = 0.1, alpha = 0.8, K = 0.09, grad_lapse = 0.02,
                 grad_shift = 0.03, grad_metric = 0.04;
    amrex::LoopOnCpu(fab.box(),
                     [&](int i, int j, int k)
                     {
                         s(i, j, k, c_chi) = 1. / (2. + grad_metric * i * dx);
                         s(i, j, k, c_h11) = s(i, j, k, c_h22) =
                             s(i, j, k, c_h33) = 1.;
                         s(i, j, k, c_lapse)   = alpha + grad_lapse * i * dx;
                         s(i, j, k, c_shift1)  = grad_shift * i * dx;
                         s(i, j, k, c_K)       = K;
                         const auto g          = geometry(s, i, j, k);
                         store_conserved(s, i, j, k,
                                         GRHD::compute_conserved(
                                             p, eos, g.spatial_metric_LL),
                                         volume(g));
                         store_primitive(s, i, j, k, p);
                     });
    const auto g       = geometry(s, 0, 0, 0);
    const auto state   = conserved(s, 0, 0, 0, volume(g));
    const auto rhs     = source(s, 0, 0, 0, eos, dx);
    const auto stress  = GRHD::compute_spatial_stress_UU(p, eos, g);
    double contraction = 0.;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            contraction += stress[a][b] * g.extrinsic_curvature_LL[a][b];
    close(rhs.D, 0.);
    close(rhs.S_L[0],
          volume(g) *
              (-(state.D + state.tau) * grad_lapse + state.S_L[0] * grad_shift +
               0.5 * alpha * grad_metric *
                   (stress[0][0] + stress[1][1] + stress[2][2])));
    close(rhs.tau,
          volume(g) * (alpha * contraction - 0.5 * state.S_L[0] * grad_lapse));
    const auto recovered_dens =
        GRHD::recover_primitive(state, eos, g.spatial_metric_UU);
    if (!recovered_dens.success)
        amrex::Abort("Densitized recovery round-trip failed");
    close(recovered_dens.primitive.rho, p.rho);
    const HydroMatter matter;
    const FourthOrderDerivatives deriv(dx);
    const Tensor::Rank2 dummy{};
    const auto em = matter.compute_emtensor(0, 0, 0, s, deriv, dummy);
    const auto einstein =
        matter.compute_einstein_sources(0, 0, 0, s, deriv, dummy);
    close(em.rho, state.D + state.tau);
    close(einstein.rho, 8 * std::numbers::pi * matter.params.coupling * em.rho);
    for (int a = 0; a < 3; ++a)
    {
        close(em.j(a), state.S_L[a]);
        close(einstein.j(a),
              8 * std::numbers::pi * matter.params.coupling * em.j(a));
    }
    const MichelData michel(1., 4. / 3., 8., 1.e-8, 1.);
    for (double radius : {0.75, 1., 1.99, 2., 2.01, 4., 7.99, 8., 8.01, 16.})
    {
        const auto p = michel.radial(radius);
        const double h =
            1 + michel.gamma * p.pressure / ((michel.gamma - 1) * p.rho);
        close(radius * radius * p.rho * (-p.ur) / michel.flux, 1.);
        close(h * h * (1 - 2 / radius + p.ur * p.ur) /
                  (michel.bernoulli * michel.bernoulli),
              1.);
        michel.fill(s, 0, 0, 0, {radius, 0, 0});
        const auto g    = geometry(s, 0, 0, 0);
        const auto prim = primitive(s, 0, 0, 0, IdealGasEOS(michel.gamma));
        const double W =
            GRHD::compute_lorentz_factor(prim.velocity_U, g.spatial_metric_LL);
        close(W * (prim.velocity_U[0] - g.shift_U[0] / g.lapse), p.ur);
        close(GRHD::TensorAlgebra::compute_determinant_sym(g.spatial_metric_LL),
              1 + 2 / radius);
    }
    // Check stationary ADM relation 2 alpha K_ij = (Lie_beta gamma)_ij
    // and the analytic conformal connection against independent differences.
    const std::array<double, 3> x{2.3, 1.4, 0.9};
    michel.fill(s, 0, 0, 0, x);
    const auto base = geometry(s, 0, 0, 0);
    double dgamma[3][3][3]{}, dbeta[3][3]{}, gamma_connection[3]{};
    for (int d = 0; d < 3; ++d)
    {
        auto lo = x, hi = x;
        const double step  = 1.e-4;
        lo[d]             -= step;
        hi[d]             += step;
        michel.fill(s, -1, 0, 0, lo);
        michel.fill(s, 1, 0, 0, hi);
        auto gl = geometry(s, -1, 0, 0), gh = geometry(s, 1, 0, 0);
        for (int a = 0; a < 3; ++a)
        {
            dbeta[d][a] = (gh.shift_U[a] - gl.shift_U[a]) / (2 * step);
            gamma_connection[a] -=
                (gh.spatial_metric_UU[a][d] / s(1, 0, 0, c_chi) -
                 gl.spatial_metric_UU[a][d] / s(-1, 0, 0, c_chi)) /
                (2 * step);
            for (int b = 0; b < 3; ++b)
                dgamma[d][a][b] =
                    (gh.spatial_metric_LL[a][b] - gl.spatial_metric_LL[a][b]) /
                    (2 * step);
        }
    }
    for (int a = 0; a < 3; ++a)
    {
        if (std::abs(gamma_connection[a] - s(0, 0, 0, c_Gamma1 + a)) > 1.e-8)
            amrex::Abort("Kerr-Schild Gamma mismatch");
        for (int b = 0; b < 3; ++b)
        {
            double lie = 0;
            for (int d = 0; d < 3; ++d)
                lie += base.shift_U[d] * dgamma[d][a][b] +
                       base.spatial_metric_LL[d][b] * dbeta[a][d] +
                       base.spatial_metric_LL[a][d] * dbeta[b][d];
            if (std::abs(lie - 2 * base.lapse *
                                   base.extrinsic_curvature_LL[a][b]) > 1.e-8)
                amrex::Abort("Kerr-Schild K mismatch");
        }
    }
    FluidParameters torus_params;
    torus_params.gamma = 4. / 3.;
    const TorusData torus(torus_params);
    close(torus.disk_density({torus_params.torus_peak, 0, 0}) /
              torus_params.torus_density,
          1.);
    close(torus.disk_density({0, 0, 0}), 0.);
    close(torus.disk_density({20, 0, 0}), 0.);
    const double dr = 1.e-4;
    if (std::abs(
            (torus.potential(8 + dr, 0, 0) - torus.potential(8 - dr, 0, 0)) /
            (2 * dr)) > 1.e-9)
        amrex::Abort("Torus pressure maximum misplaced");
    for (double radius : {7., 8., 10.})
    {
        const double density = torus.disk_density({radius, 0, 0});
        const double pressure =
            torus.polytropic_K * std::pow(density, torus_params.gamma);
        const double h = 1 + torus_params.gamma * pressure /
                                 ((torus_params.gamma - 1) * density);
        const double dp = (torus.polytropic_K *
                               std::pow(torus.disk_density({radius + dr, 0, 0}),
                                        torus_params.gamma) -
                           torus.polytropic_K *
                               std::pow(torus.disk_density({radius - dr, 0, 0}),
                                        torus_params.gamma)) /
                          (2 * dr);
        const double dW = (torus.potential(radius + dr, 0, 0) -
                           torus.potential(radius - dr, 0, 0)) /
                          (2 * dr);
        if (std::abs(dp / (density * h) + dW) > 1.e-8)
            amrex::Abort("Torus pressure balance failed");
        torus.fill(s, 0, 0, 0, {radius, 0, 0});
        const auto g = geometry(s, 0, 0, 0);
        const auto fluid =
            primitive(s, 0, 0, 0, IdealGasEOS(torus_params.gamma));
        const double weight = density / fluid.rho;
        close((g.lapse * fluid.velocity_U[1]) / weight,
              torus.ell * (1 - 2 / radius) / radius);
        close(g.lapse * fluid.velocity_U[0] - g.shift_U[0],
              -(1 - weight) * g.shift_U[0]);
        GRHD::RecoveryOptions options;
        options.density_scaled_tolerance = true;
        options.pressure_floor           = 1.e-19;
        const auto result                = GRHD::recover_primitive(
            conserved(s, 0, 0, 0, volume(g)), IdealGasEOS(torus_params.gamma),
            g.spatial_metric_UU, options);
        if (!result.success)
            amrex::Abort("Torus recovery failed");
        close(result.primitive.rho / fluid.rho, 1.);
    }
    amrex::Print()
        << "GRHD kernel tests passed: tensor inverse, recovery, HLLE, "
           "densitization, metric sources, Einstein coupling, Michel, torus\n";
}
#endif
