#ifndef GRHD_TECLYN_COMPARE_STATE_HPP_
#define GRHD_TECLYN_COMPARE_STATE_HPP_
#include "StateVariables.hpp"
#include <AMReX_PlotFileUtil.H>
#include <cmath>

// Compare every valid cell/component, allowing different box decompositions.
inline void compare_state(const amrex::MultiFab &state,
                          const amrex::Geometry &geom, double time,
                          const std::string &path)
{
    amrex::PlotFileData reference(path);
    if (reference.finestLevel() != 0 ||
        reference.probDomain(0) != geom.Domain() ||
        std::abs(reference.time() - time) > 1.e-12 ||
        reference.varNames() != StateVariables::names)
        amrex::Abort("Reference plotfile does not match state/time/geometry");
    for (int dir = 0; dir < 3; ++dir)
        if (reference.probLo()[dir] != geom.ProbLo(dir) ||
            reference.probHi()[dir] != geom.ProbHi(dir))
            amrex::Abort("Reference plotfile physical domain differs");
    auto original = reference.get(0);
    amrex::MultiFab difference(state.boxArray(), state.DistributionMap(),
                               NUM_VARS, 0);
    difference.ParallelCopy(original);
    difference.minus(state, 0, NUM_VARS, 0);
    double largest = 0;
    for (int c = 0; c < NUM_VARS; ++c)
    {
        const double error = difference.norm0(c, 0, false);
        if (!std::isfinite(error) ||
            error > 1.e-13 + 1.e-10 * original.norm0(c, 0, false))
            amrex::Abort("State comparison failed for " +
                         StateVariables::names[c]);
        largest = std::max(largest, error);
    }
    amrex::Print() << "Full-state comparison passed; max absolute error="
                   << largest << '\n';
}
#endif
