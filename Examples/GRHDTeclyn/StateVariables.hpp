#ifndef GRHD_TECLYN_STATE_VARIABLES_HPP_
#define GRHD_TECLYN_STATE_VARIABLES_HPP_
#include "ArrayTools.hpp"
#include "CCZ4StateVariables.hpp"
enum
{
    c_D = NUM_CCZ4_VARS,
    c_S1,
    c_S2,
    c_S3,
    c_tau,
    c_rho,
    c_pressure,
    c_v1,
    c_v2,
    c_v3,
    NUM_VARS
};
namespace StateVariables
{
// Only the first five fluid slots are evolved. Primitives are refreshed caches.
static const amrex::Vector<std::string> fluid_names = {
    "dens_D", "dens_S1",  "dens_S2", "dens_S3", "dens_tau",
    "rho",    "pressure", "v1",      "v2",      "v3"};
static const auto names =
    ArrayTools::concatenate(CCZ4StateVariables::names, fluid_names);
static const std::array<BCParity, 10> fluid_parities = {
    BCParity::even,  BCParity::odd_x, BCParity::odd_y, BCParity::odd_z,
    BCParity::even,  BCParity::even,  BCParity::even,  BCParity::odd_x,
    BCParity::odd_y, BCParity::odd_z};
static const auto parities =
    ArrayTools::concatenate(CCZ4StateVariables::parities, fluid_parities);
static const std::array<amrex::Real, 10> fluid_asymptotic_values = {};
static const auto asymptotic_values = ArrayTools::concatenate(
    CCZ4StateVariables::asymptotic_values, fluid_asymptotic_values);
} // namespace StateVariables
#endif
