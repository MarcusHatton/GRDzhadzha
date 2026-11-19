#include "BinaryKITPData.hpp"
#include "ConstraintsWithMatter.hpp"
#include "HydroLevel.hpp"
#include "HydroMatter.hpp"
#include "StateTypes.hpp"
#ifdef USE_TWOPUNCTURES
#include "BoostedBHInitialData.hpp"
#include "TwoPuncturesInitialData.hpp"
#endif
#include <AMReX_Loop.H>
#include <AMReX_ParallelDescriptor.H>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

using namespace TeclynHydro;

void HydroLevel::init_binary()
{
#ifdef USE_TWOPUNCTURES
    auto &state = get_new_data(state_index);
    TwoPuncturesInitialData initial_metric(Geom().CellSize(0));
    initial_metric.solve();
    const BinaryKITPData initial_gas;
    for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi)
    {
        auto s = state.array(mfi);
        amrex::LoopOnCpu(mfi.validbox(),
                         [&](int i, int j, int k)
                         {
                             initial_metric(i, j, k, s);
                             initial_gas.fill_fluid(
                                 s, i, j, k, position(i, j, k),
                                 Geom().CellSize(2), Geom().ProbLength(2));
                         });
    }
#else
    amrex::Abort("Binary KITP requires USE_TWOPUNCTURES=TRUE");
#endif
}

void HydroLevel::binary_fluid_boundary(amrex::MultiFab &state)
{
    const auto domain = Geom().Domain();
    const IdealGasEOS eos(params.gamma);
    for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi)
    {
        auto s = state.array(mfi);
        amrex::LoopOnCpu(
            mfi.fabbox(),
            [&](int i, int j, int k)
            {
                const amrex::IntVect iv(i, j, k);
                if (domain.contains(iv))
                    return;
                const auto g = geometry(s, i, j, k);
                auto p       = primitive(s, i, j, k, eos);
                for (int d = 0; d < 3; ++d)
                {
                    const double transport =
                        g.lapse * p.velocity_U[d] - g.shift_U[d];
                    if ((iv[d] < domain.smallEnd(d) && transport > 0) ||
                        (iv[d] > domain.bigEnd(d) && transport < 0))
                        p.velocity_U[d] = g.shift_U[d] / g.lapse;
                }
                const double v2 = GRHD::TensorAlgebra::compute_dot_product(
                    p.velocity_U, p.velocity_U, g.spatial_metric_LL);
                if (!(v2 < 1 && std::isfinite(v2)))
                    amrex::Abort(
                        "Binary outflow ghost velocity is not timelike");
                store_primitive(s, i, j, k, p);
                store_conserved(
                    s, i, j, k,
                    GRHD::compute_conserved(p, eos, g.spatial_metric_LL),
                    volume(g));
            });
    }
}

void HydroLevel::binary_diagnostics()
{
    const auto &state = get_new_data(state_index);
    const double time = get_state_data(state_index).curTime();
    const double dx = Geom().CellSize(0), dv = dx * dx * dx;
    amrex::MultiFab snapshot(state.boxArray(), state.DistributionMap(),
                             NUM_VARS, state.nGrow());
    FillPatch(*this, snapshot, state.nGrow(), time, state_index, 0, NUM_VARS);
    binary_fluid_boundary(snapshot);
    amrex::MultiFab constraints(state.boxArray(), state.DistributionMap(), 4,
                                0);
    ConstraintsWithMatter<HydroMatter>::compute_mf(constraints, 0, 4, snapshot,
                                                   Geom(), time, nullptr, 0);
    const BinaryKITPParameters config;
    const IdealGasEOS eos(params.gamma);
    GRHD::AtmosphereOptions floors;
    floors.rho_floor      = params.rho_floor;
    floors.pressure_floor = params.pressure_floor;
    double mass = 0, cavity = 0, outer = 0, maxrho = 0, maxv2 = 0, minchi = 1,
           shift = 0, maxK = 0, hamfar = 0, hamdisk = 0;
    const auto domain = Geom().Domain();
    const int nx = domain.length(0), ny = domain.length(1);
    std::vector<double> columns(2 * nx * ny, 0.);
    for (amrex::MFIter mfi(snapshot); mfi.isValid(); ++mfi)
    {
        auto s = snapshot.const_array(mfi), h = constraints.const_array(mfi);
        amrex::LoopOnCpu(
            mfi.validbox(),
            [&](int i, int j, int k)
            {
                const auto x    = position(i, j, k);
                const double R  = std::hypot(x[0], x[1]);
                const auto g    = geometry(s, i, j, k);
                const auto p    = primitive(s, i, j, k, eos);
                mass           += s(i, j, k, c_D) * dv;
                const int column =
                    (j - domain.smallEnd(1)) * nx + i - domain.smallEnd(0);
                columns[column]           += p.rho * dx;
                columns[nx * ny + column] += s(i, j, k, c_D) * dx;
                if (R < config.profile.separation)
                    cavity += s(i, j, k, c_D) * dv;
                maxrho = std::max(maxrho, p.rho);
                maxv2 =
                    std::max(maxv2, GRHD::TensorAlgebra::compute_dot_product(
                                        p.velocity_U, p.velocity_U,
                                        g.spatial_metric_LL));
                minchi = std::min(minchi, s(i, j, k, c_chi));
                maxK   = std::max(maxK, std::abs(s(i, j, k, c_K)));
                for (int d = 0; d < 3; ++d)
                    shift = std::max(shift, std::abs(g.shift_U[d]));
                const double nearest = std::sqrt(
                    std::min(std::pow(x[0] - config.offset_plus, 2),
                             std::pow(x[0] - config.offset_minus, 2)) +
                    x[1] * x[1] + x[2] * x[2]);
                if (nearest > 3 * config.profile.mass)
                    hamfar = std::max(hamfar, std::abs(h(i, j, k, 0)));
                if (R > 2 * config.profile.separation)
                    hamdisk = std::max(hamdisk, std::abs(h(i, j, k, 0)));
                const amrex::IntVect iv(i, j, k);
                for (int d = 0; d < 3; ++d)
                    for (int sign : {-1, 1})
                        if (iv[d] ==
                            (sign < 0 ? domain.smallEnd(d) : domain.bigEnd(d)))
                            outer += sign * dx * dx *
                                     face_flux(s, i + (sign > 0 && d == 0),
                                               j + (sign > 0 && d == 1),
                                               k + (sign > 0 && d == 2), d, eos,
                                               floors)
                                         .D;
            });
    }
    for (double *v : {&mass, &cavity, &outer})
        amrex::ParallelDescriptor::ReduceRealSum(*v);
    for (double *v : {&maxrho, &maxv2, &shift, &maxK, &hamfar, &hamdisk})
        amrex::ParallelDescriptor::ReduceRealMax(*v);
    amrex::ParallelDescriptor::ReduceRealMin(minchi);
    std::string directory;
    GRParmParse().get("grteclyn.output_path", directory);
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        const auto file   = directory + "/binary_kitp.csv";
        const bool exists = std::ifstream(file).good();
        std::ofstream out(file, std::ios::app);
        if (!exists)
            out << "time,mass,cavity_mass,outer_outward_flux,max_rho,max_v2,"
                   "min_chi,max_shift_component,max_abs_K,ham_far_max,ham_disk_"
                   "max\n";
        out << std::setprecision(17) << time << ',' << mass << ',' << cavity
            << ',' << outer << ',' << maxrho << ',' << maxv2 << ',' << minchi
            << ',' << shift << ',' << maxK << ',' << hamfar << ',' << hamdisk
            << '\n';
        if (!out)
            amrex::Abort("Cannot write binary KITP diagnostics");
        amrex::Print() << "Binary KITP t=" << time << " max_v2=" << maxv2
                       << " Ham_far=" << hamfar << " shift=" << shift << '\n';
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
    amrex::ParallelDescriptor::ReduceRealSum(columns.data(), columns.size());
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        std::ostringstream path;
        path << directory << "/binary_columns_" << std::setw(5)
             << std::setfill('0') << step << ".csv";
        std::ofstream out(path.str());
        out << "time,x,y,sigma_coordinate,sigma_densitized\n"
            << std::setprecision(17);
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
            {
                const auto x =
                    position(i + domain.smallEnd(0), j + domain.smallEnd(1), 0);
                out << time << ',' << x[0] << ',' << x[1] << ','
                    << columns[j * nx + i] << ','
                    << columns[nx * ny + j * nx + i] << '\n';
            }
        if (!out)
            amrex::Abort("Cannot write binary column density");
    }
    for (int plane = 0; plane < 2; ++plane)
    {
        std::ostringstream path;
        path << directory << "/binary_" << (plane == 0 ? "xy" : "xz") << '_'
             << std::setw(5) << std::setfill('0') << step << "_rank"
             << amrex::ParallelDescriptor::MyProc() << ".csv";
        std::ofstream out(path.str());
        out << "time,x,y,z,rho,pressure,transport_x,transport_y,transport_z,"
               "chi,lapse\n"
            << std::setprecision(17);
        const int axis = plane == 0 ? 2 : 1;
        const int cut  = domain.smallEnd(axis) + domain.length(axis) / 2;
        for (amrex::MFIter mfi(snapshot); mfi.isValid(); ++mfi)
        {
            auto s = snapshot.const_array(mfi);
            amrex::LoopOnCpu(
                mfi.validbox(),
                [&](int i, int j, int k)
                {
                    if ((plane == 0 ? k : j) != cut)
                        return;
                    const auto x = position(i, j, k);
                    const auto g = geometry(s, i, j, k);
                    out << time << ',' << x[0] << ',' << x[1] << ',' << x[2]
                        << ',' << s(i, j, k, c_rho) << ','
                        << s(i, j, k, c_pressure);
                    for (int d = 0; d < 3; ++d)
                        out << ','
                            << g.lapse * s(i, j, k, c_v1 + d) - g.shift_U[d];
                    out << ',' << s(i, j, k, c_chi) << ',' << g.lapse << '\n';
                });
        }
        if (!out)
            amrex::Abort("Cannot write binary KITP slice");
    }
}
