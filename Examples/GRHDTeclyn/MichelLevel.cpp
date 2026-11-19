#include "ConstraintsWithMatter.hpp"
#include "HydroLevel.hpp"
#include "HydroMatter.hpp"
#include "StateTypes.hpp"
#include "TorusData.hpp"
#include <AMReX_Loop.H>
#include <AMReX_ParallelDescriptor.H>
#include <fstream>
#include <iomanip>
#include <sstream>

using namespace TeclynHydro;

std::array<double, 3> HydroLevel::position(int i, int j, int k) const
{
    const auto &g = Geom();
    return {(i + 0.5) * g.CellSize(0) - 0.5 * g.ProbLength(0),
            (j + 0.5) * g.CellSize(1) - 0.5 * g.ProbLength(1),
            (k + 0.5) * g.CellSize(2) - 0.5 * g.ProbLength(2)};
}
bool HydroLevel::held_cell(int i, int j, int k) const
{
    const auto x = position(i, j, k);
    return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] <
           params.inner_radius * params.inner_radius;
}
void HydroLevel::build_bh_reference(const amrex::MultiFab &state)
{
    // One CPU prototype; radial solutions are cached during initialization.
    bh_reference = std::make_unique<amrex::MultiFab>(
        state.boxArray(), state.DistributionMap(), NUM_VARS, state.nGrow());
    std::unique_ptr<MichelData> michel;
    std::unique_ptr<TorusData> torus;
    if (params.problem == "torus")
        torus = std::make_unique<TorusData>(params);
    else
        michel = std::make_unique<MichelData>(
            params.bh_mass, params.gamma, params.sonic_radius,
            params.sonic_density, params.inner_radius);
    if (params.problem == "torus" && Geom().CellSize(0) > params.inner_radius)
        amrex::Abort("Torus grid does not resolve the held inner region");
    for (amrex::MFIter mfi(*bh_reference); mfi.isValid(); ++mfi)
    {
        auto s = bh_reference->array(mfi);
        amrex::LoopOnCpu(
            mfi.fabbox(),
            [&](int i, int j, int k)
            {
                const auto x = position(i, j, k);
                if (torus)
                {
                    if (!Geom().Domain().contains(amrex::IntVect(i, j, k)) &&
                        torus->disk_density(x) > 1.e-8 * params.torus_density)
                        amrex::Abort("Torus intersects the outer boundary");
                    torus->fill(s, i, j, k, x);
                }
                else
                    michel->fill(s, i, j, k, x);
            });
    }
}
void HydroLevel::apply_bh_boundary(amrex::MultiFab &state, bool ghosts)
{
    if (!params.single_bh())
        return;
    if (!bh_reference)
        build_bh_reference(state);
    const auto domain = Geom().Domain();
    for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi)
    {
        auto s         = state.array(mfi);
        const auto ref = bh_reference->const_array(mfi);
        amrex::LoopOnCpu(ghosts ? mfi.fabbox() : mfi.validbox(),
                         [&](int i, int j, int k)
                         {
                             if (!domain.contains(amrex::IntVect(i, j, k)) ||
                                 held_cell(i, j, k))
                                 for (int c = 0; c < NUM_VARS; ++c)
                                     s(i, j, k, c) = ref(i, j, k, c);
                         });
    }
}

void HydroLevel::michel_diagnostics()
{
    auto &state       = get_new_data(state_index);
    const double time = get_state_data(state_index).curTime();
    const double dx = Geom().CellSize(0), dv = dx * dx * dx;
    amrex::MultiFab snapshot(state.boxArray(), state.DistributionMap(),
                             NUM_VARS, state.nGrow());
    FillPatch(*this, snapshot, state.nGrow(), time, state_index, 0, NUM_VARS);
    apply_bh_boundary(snapshot, true);
    amrex::MultiFab constraints(state.boxArray(), state.DistributionMap(), 4,
                                0);
    ConstraintsWithMatter<HydroMatter>::compute_mf(constraints, 0, 4, snapshot,
                                                   Geom(), time, nullptr, 0);
    const auto domain = Geom().Domain();
    const IdealGasEOS eos(params.gamma);
    GRHD::AtmosphereOptions floors;
    floors.rho_floor      = params.rho_floor;
    floors.pressure_floor = params.pressure_floor;
    double mass = 0, outer = 0, inner = 0, rho_err = 0, rho_norm = 0,
           chi_err = 0, count = 0, ham = 0;
    double outward = 0, shell_flux = 0, shell_count = 0;
    const double rmin = 3 * params.bh_mass;
    const double rmax =
        0.375 * std::min({Geom().ProbLength(0), Geom().ProbLength(1),
                          Geom().ProbLength(2)});
    if (rmax <= rmin)
        amrex::Abort("Michel diagnostic domain must extend beyond r=3M");
    const double sample_radius = 4 * params.bh_mass;
    for (amrex::MFIter mfi(snapshot); mfi.isValid(); ++mfi)
    {
        auto s   = snapshot.const_array(mfi),
             ref = bh_reference->const_array(mfi);
        auto h   = constraints.const_array(mfi);
        amrex::LoopOnCpu(
            mfi.validbox(),
            [&](int i, int j, int k)
            {
                if (held_cell(i, j, k))
                    return;
                const auto x = position(i, j, k);
                const double radius =
                    std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                mass += s(i, j, k, c_D) * dv;
                for (int d = 0; d < 3; ++d)
                    for (int sign : {-1, 1})
                    {
                        const int ni = i + sign * (d == 0),
                                  nj = j + sign * (d == 1),
                                  nk = k + sign * (d == 2);
                        const bool outside =
                            !domain.contains(amrex::IntVect(ni, nj, nk));
                        if (!outside && !held_cell(ni, nj, nk))
                            continue;
                        const auto flux =
                            face_flux(s, i + (sign > 0 && d == 0),
                                      j + (sign > 0 && d == 1),
                                      k + (sign > 0 && d == 2), d, eos, floors);
                        (outside ? outer : inner) += sign * flux.D * dx * dx;
                    }
                const auto g     = geometry(s, i, j, k);
                const auto p     = primitive(s, i, j, k, eos);
                double transport = 0;
                for (int a = 0; a < 3; ++a)
                    transport += (g.lapse * p.velocity_U[a] - g.shift_U[a]) *
                                 x[a] / radius;
                if (radius >= 2 * params.bh_mass)
                    outward = std::max(outward, transport);
                if (std::abs(radius - sample_radius) < 0.5 * dx)
                {
                    shell_flux += -4 * std::numbers::pi * radius * radius *
                                  s(i, j, k, c_D) * transport;
                    ++shell_count;
                }
                if (radius < rmin || radius > rmax)
                    return;
                rho_err  += std::abs(p.rho - ref(i, j, k, c_rho));
                rho_norm += ref(i, j, k, c_rho);
                chi_err +=
                    std::abs(s(i, j, k, c_chi) / ref(i, j, k, c_chi) - 1);
                ++count;
                ham = std::max(ham, std::abs(h(i, j, k, 0)));
            });
    }
    for (double *v : {&mass, &outer, &inner, &rho_err, &rho_norm, &chi_err,
                      &count, &shell_flux, &shell_count})
        amrex::ParallelDescriptor::ReduceRealSum(*v);
    amrex::ParallelDescriptor::ReduceRealMax(ham);
    amrex::ParallelDescriptor::ReduceRealMax(outward);
    std::string directory;
    GRParmParse().get("grteclyn.output_path", directory);
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        const std::string file = directory + "/michel.csv";
        const bool exists      = std::ifstream(file).good();
        std::ofstream out(file, std::ios::app);
        if (!exists)
            out << "time,active_mass,outer_outward_flux,inner_into_mask_flux,"
                   "rho_relative_l1,chi_relative_l1,ham_exterior_max,max_"
                   "outward_transport,mdot_r4\n";
        out << std::setprecision(17) << time << ',' << mass << ',' << outer
            << ',' << inner << ',' << rho_err / rho_norm << ','
            << chi_err / count << ',' << ham << ',' << outward << ','
            << shell_flux / shell_count << '\n';
        if (!out)
            amrex::Abort("Cannot write Michel diagnostics");
        amrex::Print() << "Michel exterior rho L1=" << rho_err / rho_norm
                       << " mdot(r=4M)=" << shell_flux / shell_count << '\n';
    }
    int max_steps;
    double stop;
    GRParmParse().get("evolution.max_steps", max_steps);
    GRParmParse().get("evolution.stop_time", stop);
    const int step = parent->levelSteps(0);
    if (params.slice_interval == 0 ||
        (step % params.slice_interval && step != max_steps &&
         time < stop - 1.e-12))
        return;
    std::ostringstream name;
    name << directory << "/slice_" << std::setw(5) << std::setfill('0') << step
         << "_rank" << amrex::ParallelDescriptor::MyProc() << ".csv";
    std::ofstream out(name.str());
    out << "time,x,y,z,rho,rho_exact,transport_x,transport_y,chi,chi_exact,"
           "held\n"
        << std::setprecision(17);
    const int kz = domain.smallEnd(2) + domain.length(2) / 2;
    for (amrex::MFIter mfi(snapshot); mfi.isValid(); ++mfi)
    {
        auto s   = snapshot.const_array(mfi),
             ref = bh_reference->const_array(mfi);
        amrex::LoopOnCpu(mfi.validbox(),
                         [&](int i, int j, int k)
                         {
                             if (k != kz)
                                 return;
                             auto x       = position(i, j, k);
                             const auto g = geometry(s, i, j, k);
                             out << time << ',' << x[0] << ',' << x[1] << ','
                                 << x[2] << ',' << s(i, j, k, c_rho) << ','
                                 << ref(i, j, k, c_rho) << ','
                                 << g.lapse * s(i, j, k, c_v1) - g.shift_U[0]
                                 << ','
                                 << g.lapse * s(i, j, k, c_v2) - g.shift_U[1]
                                 << ',' << s(i, j, k, c_chi) << ','
                                 << ref(i, j, k, c_chi) << ','
                                 << held_cell(i, j, k) << '\n';
                         });
    }
    if (!out)
        amrex::Abort("Cannot write Michel density slice");
}
