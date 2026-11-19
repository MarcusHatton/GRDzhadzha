#ifndef GRHD_TECLYN_BINARY_KITP_TESTS_HPP_
#define GRHD_TECLYN_BINARY_KITP_TESTS_HPP_
#include "BinaryKITPData.hpp"
#include "MetricBoundary.hpp"
#include <AMReX_FArrayBox.H>
#include <AMReX_Loop.H>

inline void run_binary_tests()
{
    using namespace TeclynHydro;
    auto close = [](double a, double b)
    {
        if (!std::isfinite(a) ||
            std::abs(a - b) > 1.e-10 * std::max(std::abs(b), 1.))
            amrex::Abort("Binary initial fluid kernel check failed");
    };
    const BinaryKITPData initial;
    amrex::FArrayBox fab(amrex::Box(amrex::IntVect(0), amrex::IntVect(0)),
                         NUM_VARS);
    fab.setVal(0);
    auto s            = fab.array();
    s(0, 0, 0, c_chi) = 1;
    s(0, 0, 0, c_h11) = s(0, 0, 0, c_h22) = s(0, 0, 0, c_h33) = 1;
    s(0, 0, 0, c_lapse)                                       = 0.8;
    s(0, 0, 0, c_shift1)                                      = 0.02;
    const std::array<double, 3> x{30., 0., 0.75};
    initial.fill_fluid(s, 0, 0, 0, x, 1.5, 48.);
    const auto g = geometry(s, 0, 0, 0);
    const IdealGasEOS eos(initial.fluid.gamma);
    const auto p = primitive(s, 0, 0, 0, eos);
    close(p.rho / (initial.fluid.atmosphere_density +
                   initial.binary.sigma * initial.profile.column_factor(30) *
                       initial.profile.vertical_weight(30, .75, 1.5, 48)),
          1.);
    close(g.lapse * p.velocity_U[0] - g.shift_U[0], 0.);
    close(g.lapse * p.velocity_U[1], initial.profile.azimuthal_velocity(30));
    GRHD::RecoveryOptions options;
    options.density_scaled_tolerance = true;
    options.pressure_floor           = initial.fluid.pressure_floor;
    const auto recovered             = GRHD::recover_primitive(
        conserved(s, 0, 0, 0, volume(g)), eos, g.spatial_metric_UU, options);
    if (!recovered.success)
        amrex::Abort("Binary fluid round-trip failed");
    close(recovered.primitive.rho / p.rho, 1.);
    close(recovered.primitive.pressure / p.pressure, 1.);
    const auto &b = initial.binary;
    const double potential =
        -b.mass_plus / std::sqrt(std::pow(x[0] - b.offset_plus, 2) +
                                 x[2] * x[2] + b.softening * b.softening) -
        b.mass_minus / std::sqrt(std::pow(x[0] - b.offset_minus, 2) +
                                 x[2] * x[2] + b.softening * b.softening);
    close(p.pressure / std::max(initial.fluid.atmosphere_pressure,
                                -p.rho * potential /
                                    (b.profile.mach * b.profile.mach *
                                     b.profile.pressure_divisor)),
          1.);

    std::array<int, 3> n;
    std::array<double, 3> extent;
    GRParmParse().get("amr.n_cell", n);
    GRParmParse().get("geometry.prob_extent", extent);
    const amrex::Box box(amrex::IntVect(0),
                         amrex::IntVect(n[0] - 1, n[1] - 1, n[2] - 1));
    const amrex::RealBox real({0., 0., 0.}, {extent[0], extent[1], extent[2]});
    const int periodic[3] = {0, 0, 0};
    const amrex::Geometry geom(box, &real, 0, periodic);
    const amrex::BoxArray boxes(box);
    const amrex::DistributionMapping mapping(boxes);
    amrex::MultiFab state(boxes, mapping, NUM_VARS, 3),
        rhs(boxes, mapping, NUM_VARS, 0);
    state.setVal(0.8);
    rhs.setVal(7.);
    MetricBoundary(geom).apply(rhs, state);
    bool changed = false;
    for (amrex::MFIter mfi(rhs); mfi.isValid(); ++mfi)
    {
        const auto r = rhs.const_array(mfi);
        amrex::LoopOnCpu(
            mfi.validbox(),
            [&](int i, int j, int k)
            {
                for (int c = NUM_CCZ4_VARS; c < NUM_VARS; ++c)
                    if (r(i, j, k, c) != 7.)
                        amrex::Abort("Sommerfeld modified a fluid component");
                changed = changed || r(i, j, k, c_lapse) != 7.;
            });
    }
    if (!changed)
        amrex::Abort("Metric boundary unit test did not exercise Sommerfeld");
    amrex::Print() << "Binary KITP unit tests passed: initial density, shifted "
                      "velocity, recovery, metric-only boundaries\n";
}
#endif
