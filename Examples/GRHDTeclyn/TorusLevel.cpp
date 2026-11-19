#include "ConstraintsWithMatter.hpp"
#include "HydroLevel.hpp"
#include "HydroMatter.hpp"
#include "StateTypes.hpp"
#include <AMReX_Loop.H>
#include <AMReX_ParallelDescriptor.H>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <sstream>

using namespace TeclynHydro;

void HydroLevel::torus_diagnostics()
{
    const auto &state = get_new_data(state_index);
    const double time = get_state_data(state_index).curTime(),
                 dx = Geom().CellSize(0), dv = dx * dx * dx;
    amrex::MultiFab snapshot(state.boxArray(), state.DistributionMap(),
                             NUM_VARS, state.nGrow());
    FillPatch(*this, snapshot, state.nGrow(), time, state_index, 0, NUM_VARS);
    apply_bh_boundary(snapshot, true);
    amrex::MultiFab constraints(state.boxArray(), state.DistributionMap(), 4,
                                0);
    ConstraintsWithMatter<HydroMatter>::compute_mf(constraints, 0, 4, snapshot,
                                                   Geom(), time, nullptr, 0);
    const IdealGasEOS eos(params.gamma);
    GRHD::AtmosphereOptions floors;
    floors.rho_floor      = params.rho_floor;
    floors.pressure_floor = params.pressure_floor;
    const auto domain     = Geom().Domain();
    double mass = 0, J = 0, excess = 0, rmean = 0, z2 = 0, err = 0, norm = 0,
           ham = 0, maxrho = 0, outer = 0, inner = 0;
    std::array<double, 128> histogram{};
    const double dr = 0.5 *
                      std::hypot(Geom().ProbLength(0), Geom().ProbLength(1)) /
                      histogram.size();
    for (amrex::MFIter mfi(snapshot); mfi.isValid(); ++mfi)
    {
        const auto s   = snapshot.const_array(mfi),
                   ref = bh_reference->const_array(mfi),
                   h   = constraints.const_array(mfi);
        amrex::LoopOnCpu(
            mfi.validbox(),
            [&](int i, int j, int k)
            {
                if (held_cell(i, j, k))
                    return;
                const auto x    = position(i, j, k);
                const double R  = std::hypot(x[0], x[1]),
                             r  = std::sqrt(R * R + x[2] * x[2]);
                const auto g    = geometry(s, i, j, k);
                mass           += s(i, j, k, c_D) * dv;
                J += (x[0] * s(i, j, k, c_S2) - x[1] * s(i, j, k, c_S1)) * dv;
                maxrho = std::max(maxrho, s(i, j, k, c_rho));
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
                if (r < 3 * params.bh_mass)
                    return;
                // A morphology measure, not a conserved tracer: subtract the
                // rest-atmosphere contribution and exclude the near-hole
                // region.
                const double weight =
                    std::max(s(i, j, k, c_D) -
                                 params.atmosphere_density * volume(g),
                             0.) *
                    dv;
                excess += weight;
                rmean  += weight * R;
                z2     += weight * x[2] * x[2];
                histogram[std::min(int(histogram.size()) - 1, int(R / dr))] +=
                    weight;
                err += std::abs(s(i, j, k, c_rho) - ref(i, j, k, c_rho)) * dv;
                norm +=
                    std::max(ref(i, j, k, c_rho) - params.atmosphere_density,
                             0.) *
                    dv;
                if (ref(i, j, k, c_rho) > 0.01 * params.torus_density)
                    ham = std::max(ham, std::abs(h(i, j, k, 0)));
            });
    }
    for (double *v :
         {&mass, &J, &excess, &rmean, &z2, &err, &norm, &outer, &inner})
        amrex::ParallelDescriptor::ReduceRealSum(*v);
    amrex::ParallelDescriptor::ReduceRealSum(histogram.data(),
                                             histogram.size());
    amrex::ParallelDescriptor::ReduceRealMax(ham);
    amrex::ParallelDescriptor::ReduceRealMax(maxrho);
    if (!(excess > 0 && norm > 0))
        amrex::Abort("Torus is absent from the resolved grid");
    double cumulative = 0, r90 = 0;
    for (std::size_t n = 0; n < histogram.size(); ++n)
    {
        if (cumulative + histogram[n] >= 0.9 * excess)
        {
            r90 = dr * (n + (0.9 * excess - cumulative) / histogram[n]);
            break;
        }
        cumulative += histogram[n];
    }
    const double period =
        2 * std::numbers::pi *
        std::sqrt(std::pow(params.torus_peak, 3) / params.bh_mass);
    std::string directory;
    GRParmParse().get("grteclyn.output_path", directory);
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        const std::string file = directory + "/torus.csv";
        const bool exists      = std::ifstream(file).good();
        std::ofstream out(file, std::ios::app);
        if (!exists)
            out << "time,orbits,active_mass,angular_momentum,excess_mass,r_"
                   "mean,r90,z_rms,rho_relative_l1,max_rho,ham_disk_max,outer_"
                   "outward_flux,inner_into_mask_flux\n";
        out << std::setprecision(17) << time << ',' << time / period << ','
            << mass << ',' << J << ',' << excess << ',' << rmean / excess << ','
            << r90 << ',' << std::sqrt(z2 / excess) << ',' << err / norm << ','
            << maxrho << ',' << ham << ',' << outer << ',' << inner << '\n';
        if (!out)
            amrex::Abort("Cannot write torus diagnostics");
        amrex::Print() << "Torus t=" << time << " rho L1=" << err / norm
                       << " R90=" << r90 << " J=" << J << '\n';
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
    for (int plane = 0; plane < 2; ++plane)
    {
        const int axis = plane == 0 ? 2 : 1;
        const int cut  = domain.smallEnd(axis) + domain.length(axis) / 2;
        std::ostringstream name;
        name << directory << "/torus_" << (plane == 0 ? "xy" : "xz") << '_'
             << std::setw(5) << std::setfill('0') << step << "_rank"
             << amrex::ParallelDescriptor::MyProc() << ".csv";
        std::ofstream out(name.str());
        out << "time,x,y,z,rho,rho_reference,transport_x,transport_y,transport_"
               "z,pressure,chi,held\n"
            << std::setprecision(17);
        for (amrex::MFIter mfi(snapshot); mfi.isValid(); ++mfi)
        {
            const auto s   = snapshot.const_array(mfi),
                       ref = bh_reference->const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(),
                             [&](int i, int j, int k)
                             {
                                 if ((plane == 0 ? k : j) != cut)
                                     return;
                                 const auto x = position(i, j, k);
                                 const auto g = geometry(s, i, j, k);
                                 out << time << ',' << x[0] << ',' << x[1]
                                     << ',' << x[2] << ',' << s(i, j, k, c_rho)
                                     << ',' << ref(i, j, k, c_rho);
                                 for (int a = 0; a < 3; ++a)
                                     out << ','
                                         << g.lapse * s(i, j, k, c_v1 + a) -
                                                g.shift_U[a];
                                 out << ',' << s(i, j, k, c_pressure) << ','
                                     << s(i, j, k, c_chi) << ','
                                     << held_cell(i, j, k) << '\n';
                             });
        }
        if (!out)
            amrex::Abort("Cannot write torus slice");
    }
}
