#include "BinaryKITPTests.hpp"
#include "CompareState.hpp"
#include "DefaultLevelBld.hpp"
#include "HydroLevel.hpp"
#include "KernelTests.hpp"
#include "SetupFunctions.hpp"
#include "StateTypes.hpp"

int main(int argc, char **argv)
{
    mainSetup(argc, argv);
    if (!just_check_params())
    {
        GRParmParse pp;
        bool tests = false;
        pp.query("hydro.unit_tests", tests);
        if (tests)
        {
            if (FluidParameters().problem == "binary_kitp")
                run_binary_tests();
            else
                run_kernel_tests();
        }
        else
        {
            DefaultLevelBld<HydroLevel> builder;
            GRAmr amr(&builder);
            double stop;
            int steps, check_int, plot_int;
            pp.get("evolution.stop_time", stop);
            pp.get("evolution.max_steps", steps);
            pp.get("amr.check_int", check_int);
            pp.get("amr.plot_int", plot_int);
            amr.init(0., stop);
            while (amr.okToContinue() &&
                   (steps < 0 || amr.levelSteps(0) < steps) &&
                   (stop < 0 || amr.cumTime() < stop))
                amr.coarseTimeStep(stop);
            if (check_int >= 0 &&
                amr.stepOfLastCheckPoint() < amr.levelSteps(0))
                amr.checkPoint();
            if (plot_int >= 0 && amr.stepOfLastPlotFile() < amr.levelSteps(0))
                amr.writePlotFile();
            std::string reference;
            pp.query("hydro.reference_plotfile", reference);
            if (!reference.empty())
                compare_state(amr.getLevel(0).get_new_data(state_index),
                              amr.Geom(0), amr.cumTime(), reference);
        }
    }
    mainFinalize();
}
