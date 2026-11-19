#ifndef GRHD_TECLYN_FLUID_PARAMETERS_HPP_
#define GRHD_TECLYN_FLUID_PARAMETERS_HPP_
#include "GRParmParse.hpp"
#include <cmath>
#include <string>
struct FluidParameters
{
    double gamma = 5.0 / 3.0, rho_floor = 1.e-12, pressure_floor = 1.e-14;
    double cfl = 0.25, coupling = 1., hubble = 0.01;
    bool evolve_metric  = true;
    std::string problem = "flrw";
    double bh_mass = 1., sonic_radius = 8., sonic_density = 1.e-8,
           inner_radius = 1.;
    int slice_interval  = 0;
    double torus_inner = 5., torus_peak = 8., torus_density = 1.e-8;
    double atmosphere_density = 1.e-13, atmosphere_pressure = 1.e-15;
    bool single_bh() const { return problem == "michel" || problem == "torus"; }
    FluidParameters()
    {
        GRParmParse pp;
        pp.query("hydro.gamma", gamma);
        pp.query("hydro.rho_floor", rho_floor);
        pp.query("hydro.pressure_floor", pressure_floor);
        pp.query("hydro.cfl", cfl);
        pp.query("hydro.G_Newton", coupling);
        pp.query("hydro.hubble", hubble);
        pp.query("hydro.evolve_metric", evolve_metric);
        pp.query("hydro.problem", problem);
        pp.query("hydro.bh_mass", bh_mass);
        pp.query("hydro.sonic_radius", sonic_radius);
        pp.query("hydro.sonic_density", sonic_density);
        pp.query("hydro.inner_radius", inner_radius);
        pp.query("hydro.slice_interval", slice_interval);
        pp.query("hydro.torus_inner", torus_inner);
        pp.query("hydro.torus_peak", torus_peak);
        pp.query("hydro.torus_density", torus_density);
        pp.query("hydro.atmosphere_density", atmosphere_density);
        pp.query("hydro.atmosphere_pressure", atmosphere_pressure);
        if (!(std::isfinite(gamma) && gamma > 1 && gamma <= 2 &&
              std::isfinite(rho_floor) && rho_floor > 0 &&
              std::isfinite(pressure_floor) && pressure_floor > 0 &&
              std::isfinite(cfl) && cfl > 0 && cfl <= 0.5 &&
              std::isfinite(coupling) && coupling >= 0 &&
              std::isfinite(hubble)))
            amrex::Abort("Invalid hydro parameters");
        if (problem != "flrw" && problem != "contact" && problem != "shock" &&
            problem != "uniform" && problem != "michel" && problem != "torus" &&
            problem != "binary_kitp")
            amrex::Abort("Unknown hydro.problem");
        if (problem == "flrw" &&
            (coupling <= 0 || !evolve_metric || hubble <= 0))
            amrex::Abort(
                "FLRW requires positive G and H and an evolved metric");
        if (problem == "michel" &&
            !(std::isfinite(bh_mass) && bh_mass > 0 &&
              std::isfinite(sonic_radius) && sonic_radius > 3 * bh_mass &&
              bh_mass / (2 * sonic_radius - 3 * bh_mass) < gamma - 1 &&
              gamma < 2 && std::isfinite(sonic_density) &&
              sonic_density > rho_floor && std::isfinite(inner_radius) &&
              inner_radius > 0 && inner_radius < 2 * bh_mass))
            amrex::Abort("Invalid Michel parameters");
        if (slice_interval < 0)
            amrex::Abort("Negative slice interval");
        if (problem == "binary_kitp" &&
            !(evolve_metric && std::isfinite(atmosphere_density) &&
              atmosphere_density > rho_floor &&
              std::isfinite(atmosphere_pressure) &&
              atmosphere_pressure > pressure_floor))
            amrex::Abort("Binary KITP requires an evolved metric and positive "
                         "atmosphere above floors");
        if (problem == "torus" &&
            !(std::isfinite(bh_mass) && bh_mass > 0 &&
              std::isfinite(inner_radius) && inner_radius > 0 &&
              inner_radius < 2 * bh_mass && std::isfinite(torus_inner) &&
              torus_inner > 2 * bh_mass && std::isfinite(torus_peak) &&
              torus_peak > 6 * bh_mass && torus_peak > torus_inner &&
              std::isfinite(torus_density) &&
              torus_density > atmosphere_density &&
              std::isfinite(atmosphere_density) &&
              atmosphere_density > rho_floor &&
              std::isfinite(atmosphere_pressure) &&
              atmosphere_pressure > pressure_floor))
            amrex::Abort("Invalid torus parameters");
    }
};
#endif
