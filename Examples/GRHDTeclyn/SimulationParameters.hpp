#ifndef GRHD_TECLYN_SIMULATION_PARAMETERS_HPP_
#define GRHD_TECLYN_SIMULATION_PARAMETERS_HPP_
#include "BaseParameterChecker.hpp"
#include "BinaryKITPData.hpp"
#include "CCZ4RHS.hpp"
#include "FluidParameters.hpp"
#include "MovingPunctureGauge.hpp"
#ifdef USE_TWOPUNCTURES
#include "BoostedBHInitialData.hpp"
#include "TwoPuncturesInitialData.hpp"
#endif
class SimulationParameters
{
  public:
    static void check_params()
    {
        BaseParameterChecker::check_params();
        CCZ4_params_t::check_params();
        MovingPunctureGauge<FourthOrderDerivatives>::params_t::check_params();
        const FluidParameters hydro;
        GRParmParse pp;
        int levels, order;
        pp.get("amr.max_level", levels);
        pp.get("evolution.spatial_derivative_order", order);
        if (levels != 0)
            amrex::Abort("GRHD port currently requires amr.max_level=0 (no "
                         "refluxing yet)");
        if (order != 4)
            amrex::Abort(
                "GRHD port currently requires fourth-order metric derivatives");
        std::array<int, 3> periodic;
        pp.get("geometry.is_periodic", periodic);
        if (hydro.problem == "binary_kitp")
        {
#ifdef USE_TWOPUNCTURES
            TwoPuncturesInitialData::check_params();
            const BinaryKITPParameters checked;
            std::array<double, 3> extent, center;
            pp.get("geometry.prob_extent", extent);
            pp.get("geometry.center", center);
            for (int d = 0; d < 3; ++d)
                if (std::abs(center[d] - 0.5 * extent[d]) > 1.e-12 * extent[d])
                    amrex::Abort(
                        "Binary KITP requires domain-centered initial data");
#else
            amrex::Abort("Binary KITP requires USE_TWOPUNCTURES=TRUE");
#endif
        }
        if (hydro.single_bh() || hydro.problem == "binary_kitp")
        {
            for (int value : periodic)
                if (value)
                    amrex::Abort(
                        "Single-BH tests require nonperiodic boundaries");
            BoundaryConditions::params_t boundary;
            boundary.fill_params();
            for (int d = 0; d < 3; ++d)
                if (boundary.lo_condition[d] !=
                        BoundaryConditions::FIRST_ORDER_EXTRAPOLATION_BC ||
                    boundary.hi_condition[d] !=
                        BoundaryConditions::FIRST_ORDER_EXTRAPOLATION_BC)
                    amrex::Abort("Michel requires FIRST_ORDER_EXTRAPOLATION_BC "
                                 "placeholders, overridden by analytic data");
            return;
        }
        for (int value : periodic)
            if (!value)
                amrex::Abort(
                    "Initial GRHD port tests require periodic boundaries; "
                    "hydro-specific outer BCs are not implemented yet");
    }
};
#endif
