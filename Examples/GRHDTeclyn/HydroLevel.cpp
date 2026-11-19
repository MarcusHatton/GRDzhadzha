#include "HydroLevel.hpp"
#include "AlgebraicConstraintsEnforcer.hpp"
#include "BinaryKITPData.hpp"
#include "CCZ4RHSWithMatter.hpp"
#include "ConstraintsWithMatter.hpp"
#include "HydroMatter.hpp"
#include "MetricBoundary.hpp"
#include "MovingPunctureGauge.hpp"
#include "PositiveChiAndLapse.hpp"
#include "StateTypes.hpp"
#include <AMReX_Loop.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <sstream>

using namespace TeclynHydro;

void HydroLevel::variableSetUp()
{
    state_variable_set_up();
    ConstraintsWithMatter<HydroMatter>::set_up(state_index);
    EMTensor<HydroMatter, EMTensorOptions::justEnergyDensity>::set_up(
        state_index);
}

void HydroLevel::initData()
{
    auto &state = get_new_data(state_index);
    state.setVal(0.);
    if (params.problem == "binary_kitp")
    {
        init_binary();
        return;
    }
    if (params.single_bh())
    {
        build_bh_reference(state);
        amrex::MultiFab::Copy(state, *bh_reference, 0, 0, NUM_VARS,
                              state.nGrow());
        return;
    }
    const auto dx       = Geom().CellSizeArray();
    const auto lo       = Geom().ProbLoArray();
    const double length = Geom().ProbLength(0);
    const IdealGasEOS eos(params.gamma);
    for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi)
    {
        auto s = state.array(mfi);
        amrex::LoopOnCpu(
            mfi.fabbox(),
            [&](int i, int j, int k)
            {
                s(i, j, k, c_chi) = s(i, j, k, c_lapse) = 1;
                s(i, j, k, c_h11) = s(i, j, k, c_h22) = s(i, j, k, c_h33) = 1;
                GRHD::Primitive<double> p{};
                const double x =
                    (lo[0] + (i + 0.5) * dx[0] - Geom().ProbLo(0)) / length;
                p.rho      = 1.;
                p.pressure = 0.1;
                if (params.problem == "contact")
                {
                    p.rho = 1 + 0.2 * std::sin(2 * std::numbers::pi * x);
                    p.velocity_U[0] = 0.2;
                }
                if (params.problem == "shock")
                {
                    p.rho      = x < 0.5 ? 1. : 0.125;
                    p.pressure = x < 0.5 ? 1. : 0.1;
                }
                if (params.problem == "flrw")
                {
                    // Spatially flat FLRW data satisfying 3 H^2 = 8 pi G E.
                    p.rho = 3 * params.hubble * params.hubble /
                            (8 * std::numbers::pi * params.coupling *
                             (1 + 0.1 / (params.gamma - 1)));
                    p.pressure      = 0.1 * p.rho;
                    s(i, j, k, c_K) = -3 * params.hubble;
                }
                p.eps = p.pressure / ((params.gamma - 1) * p.rho);
                store_conserved(
                    s, i, j, k,
                    GRHD::compute_conserved(
                        p, eos, geometry(s, i, j, k).spatial_metric_LL),
                    1.);
                store_primitive(s, i, j, k, p);
            });
    }
}

void HydroLevel::recover(amrex::MultiFab &state, bool ghosts)
{
    const IdealGasEOS eos(params.gamma);
    GRHD::RecoveryOptions options;
    options.pressure_floor           = params.pressure_floor;
    options.density_scaled_tolerance = true;
    options.tolerance                = 1.e-12;
    GRHD::AtmosphereOptions floors;
    floors.rho_floor      = params.rho_floor;
    floors.pressure_floor = params.pressure_floor;
    const double dV       = std::pow(Geom().CellSize(0), 3);
    for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi)
    {
        auto s           = state.array(mfi);
        const auto valid = mfi.validbox();
        amrex::LoopOnCpu(
            ghosts ? mfi.fabbox() : valid,
            [&](int i, int j, int k)
            {
                const auto g       = geometry(s, i, j, k);
                const double sqrtg = volume(g);
                auto q             = conserved(s, i, j, k, sqrtg);
                const auto r       = GRHD::recover_primitive(
                    q, eos, g.spatial_metric_UU, options);
                if (!r.success)
                {
                    std::ostringstream message;
                    message << "GRHD recovery failed at " << i << ',' << j
                            << ',' << k << ": D=" << q.D << " tau=" << q.tau
                            << " residual=" << r.residual << " S2="
                            << GRHD::TensorAlgebra::compute_dot_product(
                                   q.S_L, q.S_L, g.spatial_metric_UU)
                            << " f(p_floor)="
                            << GRHD::detail::pressure_residual(
                                   params.pressure_floor, q.D, q.tau,
                                   GRHD::TensorAlgebra::compute_dot_product(
                                       q.S_L, q.S_L, g.spatial_metric_UU),
                                   params.gamma, options.max_velocity_squared)
                            << " lapse=" << g.lapse
                            << " chi=" << s(i, j, k, c_chi);
                    amrex::Abort(message.str());
                }
                auto p = r.primitive;
                if (p.rho < params.rho_floor ||
                    p.pressure < params.pressure_floor)
                {
                    const double old_D = q.D;
                    GRHD::enforce_primitive_floors(p, eos, g.spatial_metric_LL,
                                                   floors);
                    q = GRHD::compute_conserved(p, eos, g.spatial_metric_LL);
                    store_conserved(s, i, j, k, q, sqrtg);
                    if (valid.contains(amrex::IntVect(i, j, k)))
                    {
                        ++reset_events;
                        const double delta  = (q.D - old_D) * sqrtg * dV;
                        added_mass         += std::max(delta, 0.);
                        removed_mass       += std::max(-delta, 0.);
                    }
                }
                store_primitive(s, i, j, k, p);
            });
    }
}

void HydroLevel::specific_eval_rhs(amrex::MultiFab &soln, amrex::MultiFab &rhs,
                                   amrex::Real)
{
    const double dx = Geom().CellSize(0);
    rhs.setVal(0.);
    apply_bh_boundary(soln, true);
    const AlgebraicConstraintsEnforcer enforce;
    const PositiveChiAndLapse positive;
    for (amrex::MFIter mfi(soln); mfi.isValid(); ++mfi)
    {
        auto s = soln.array(mfi);
        amrex::LoopOnCpu(mfi.fabbox(),
                         [&](int i, int j, int k)
                         {
                             enforce(i, j, k, s);
                             positive(i, j, k, s);
                         });
    }
    recover(soln, true);
    if (params.problem == "binary_kitp")
        binary_fluid_boundary(soln);
    if (params.evolve_metric)
    {
        const CCZ4RHSWithMatter<HydroMatter, FourthOrderDerivatives> ccz4(dx);
        const MovingPunctureGauge<FourthOrderDerivatives> gauge(dx);
        const FourthOrderDerivatives deriv(dx);
        double sigma;
        GRParmParse().get("evolution.sigma", sigma);
        for (amrex::MFIter mfi(rhs); mfi.isValid(); ++mfi)
        {
            const auto s = soln.const_array(mfi);
            auto r       = rhs.array(mfi);
            amrex::LoopOnCpu(
                mfi.validbox(),
                [&](int i, int j, int k)
                {
                    if (params.single_bh() && held_cell(i, j, k))
                        return;
                    ccz4.compute_chi_and_h_ij(i, j, k, r, s);
                    ccz4.compute_A_ij_and_Theta_and_Gamma(i, j, k, r, s);
                    ccz4.add_emtensor_rhs(i, j, k, r, s);
                    if (!params.single_bh())
                        gauge.calculate_rhs(i, j, k, r, s);
                    deriv.add_dissipation(
                        i, j, k, r.cellData(i, j, k), s, sigma,
                        params.single_bh() ? c_lapse : NUM_CCZ4_VARS);
                });
        }
    }
    const IdealGasEOS eos(params.gamma);
    GRHD::AtmosphereOptions floors;
    floors.rho_floor      = params.rho_floor;
    floors.pressure_floor = params.pressure_floor;
    for (amrex::MFIter mfi(rhs); mfi.isValid(); ++mfi)
    {
        const auto s = soln.const_array(mfi);
        auto r       = rhs.array(mfi);
        amrex::LoopOnCpu(mfi.validbox(),
                         [&](int i, int j, int k)
                         {
                             if (params.single_bh() && held_cell(i, j, k))
                                 return;
                             auto q = source(s, i, j, k, eos, dx);
                             for (int dir = 0; dir < 3; ++dir)
                             {
                                 const auto flo =
                                     face_flux(s, i, j, k, dir, eos, floors);
                                 const auto fhi = face_flux(
                                     s, i + (dir == 0), j + (dir == 1),
                                     k + (dir == 2), dir, eos, floors);
                                 q.D   -= (fhi.D - flo.D) / dx;
                                 q.tau -= (fhi.tau - flo.tau) / dx;
                                 for (int a = 0; a < 3; ++a)
                                     q.S_L[a] -= (fhi.S_L[a] - flo.S_L[a]) / dx;
                             }
                             store_conserved(r, i, j, k, q, 1.);
                         });
    }
    if (params.problem == "binary_kitp")
        MetricBoundary(Geom()).apply(rhs, soln);
}

void HydroLevel::specific_update_ode(amrex::MultiFab &state)
{
    apply_bh_boundary(state, false);
    const AlgebraicConstraintsEnforcer enforce;
    const PositiveChiAndLapse positive;
    for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi)
    {
        auto s = state.array(mfi);
        amrex::LoopOnCpu(mfi.validbox(),
                         [&](int i, int j, int k)
                         {
                             enforce(i, j, k, s);
                             positive(i, j, k, s);
                         });
    }
    recover(state, false);
}
void HydroLevel::specific_advance()
{
    specific_update_ode(get_new_data(state_index));
}
void HydroLevel::specific_post_timestep() { diagnostics(); }
void HydroLevel::specific_post_init() { diagnostics(); }

double HydroLevel::timestep(double stop_time)
{
    auto &state = get_new_data(state_index);
    recover(state, false);
    const IdealGasEOS eos(params.gamma);
    double inverse_dt = 0.;
    const double dx   = Geom().CellSize(0);
    for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi)
    {
        const auto s = state.const_array(mfi);
        amrex::LoopOnCpu(
            mfi.validbox(),
            [&](int i, int j, int k)
            {
                if (params.single_bh() && held_cell(i, j, k))
                    return;
                const auto g = geometry(s, i, j, k);
                const auto p = primitive(s, i, j, k, eos);
                double local = 0;
                for (int dir = 0; dir < 3; ++dir)
                {
                    const auto speeds = GRHD::compute_characteristic_speeds(
                        p, eos, g.spatial_metric_LL, g.spatial_metric_UU, dir,
                        g.lapse, g.shift_U);
                    local += std::max(std::abs(speeds.lower),
                                      std::abs(speeds.upper)) /
                             dx;
                }
                inverse_dt = std::max(inverse_dt, local);
            });
    }
    amrex::ParallelDescriptor::ReduceRealMax(inverse_dt);
    double multiplier;
    GRParmParse().get("evolution.dt_multiplier", multiplier);
    double dt =
        std::min(multiplier * dx, params.cfl / std::max(inverse_dt, 1.e-100));
    const double time = get_state_data(state_index).curTime();
    if (stop_time > time)
        dt = std::min(dt, stop_time - time);
    return dt;
}
void HydroLevel::computeInitialDt(int, int, amrex::Vector<int> &,
                                  const amrex::Vector<amrex::IntVect> &,
                                  amrex::Vector<amrex::Real> &dt, double stop)
{
    dt[0] = timestep(stop);
}
void HydroLevel::computeNewDt(int, int, amrex::Vector<int> &,
                              const amrex::Vector<amrex::IntVect> &,
                              amrex::Vector<amrex::Real> &dt_min,
                              amrex::Vector<amrex::Real> &dt, double stop, int)
{
    dt_min[0] = dt[0] = timestep(stop);
}

std::string HydroLevel::restart_signature() const
{
    std::ostringstream os;
    os << std::setprecision(17) << "densitized_grhd_v1 " << params.gamma << ' '
       << params.rho_floor << ' ' << params.pressure_floor << ' '
       << params.coupling << ' ' << params.evolve_metric << ' '
       << params.problem << ' ' << params.hubble;
    if (params.problem == "michel")
        os << " michel_ks_v1 " << params.bh_mass << ' ' << params.sonic_radius
           << ' ' << params.sonic_density << ' ' << params.inner_radius;
    if (params.problem == "torus")
        os << " torus_ks_v1 " << params.bh_mass << ' ' << params.inner_radius
           << ' ' << params.torus_inner << ' ' << params.torus_peak << ' '
           << params.torus_density << ' ' << params.atmosphere_density << ' '
           << params.atmosphere_pressure;
    if (params.problem == "binary_kitp")
        os << BinaryKITPParameters().signature() << ' '
           << params.atmosphere_density << ' ' << params.atmosphere_pressure;
    GRParmParse pp;
    for (const char *key :
         {"evolution.sigma", "ccz4.kappa1", "ccz4.kappa2", "ccz4.kappa3",
          "ccz4.min_chi", "ccz4.min_lapse", "gauge.lapse_advec_coeff",
          "gauge.lapse_coeff", "gauge.lapse_power", "gauge.shift_Gamma_coeff",
          "gauge.shift_advec_coeff", "gauge.eta", "gauge.eta_cutoff_radius"})
    {
        double value;
        pp.get(key, value);
        os << ' ' << value;
    }
    int formulation;
    bool covariant, cutoff;
    pp.get("ccz4.formulation", formulation);
    pp.get("ccz4.covariantZ4", covariant);
    pp.get("gauge.enable_eta_cutoff", cutoff);
    os << ' ' << formulation << ' ' << covariant << ' ' << cutoff;
    return os.str();
}
void HydroLevel::specific_post_checkpoint(const std::string &dir,
                                          std::ostream &)
{
    long events  = reset_events;
    double added = added_mass, removed = removed_mass;
    amrex::ParallelDescriptor::ReduceLongSum(events);
    amrex::ParallelDescriptor::ReduceRealSum(added);
    amrex::ParallelDescriptor::ReduceRealSum(removed);
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        std::ofstream out(dir + "/GRHDConfig");
        out << restart_signature() << '\n'
            << std::setprecision(17) << events << ' ' << added << ' ' << removed
            << '\n';
        if (!out)
            amrex::Abort("Failed to write GRHD checkpoint metadata");
    }
}
void HydroLevel::specific_post_restart()
{
    std::string dir;
    GRParmParse().get("amr.restart", dir);
    std::ifstream in(dir + "/GRHDConfig");
    std::string signature;
    std::getline(in, signature);
    long events;
    double added, removed;
    if (signature != restart_signature() || !(in >> events >> added >> removed))
        amrex::Abort("Incompatible/missing GRHD restart metadata");
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        reset_events = events;
        added_mass   = added;
        removed_mass = removed;
    }
    if (params.single_bh())
        build_bh_reference(get_new_data(state_index));
    recover(get_new_data(state_index), false);
    diagnostics();
}

void HydroLevel::diagnostics()
{
    if (params.problem == "michel")
        michel_diagnostics();
    if (params.problem == "torus")
        torus_diagnostics();
    if (params.problem == "binary_kitp")
        binary_diagnostics();
    const auto &state = get_new_data(state_index);
    const double dx = Geom().CellSize(0), dV = dx * dx * dx;
    const double time    = get_state_data(state_index).curTime();
    auto constraints     = derive(Constraints::name, time, 0);
    const double ham_max = constraints->norm0(0, 0, false);
    double mass = 0., energy = 0., mean_chi = 0., mean_K = 0., mean_rho = 0.,
           mean_p = 0., l1 = 0.;
    for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi)
    {
        const auto s = state.const_array(mfi);
        amrex::LoopOnCpu(mfi.validbox(),
                         [&](int i, int j, int k)
                         {
                             mass     += s(i, j, k, c_D) * dV;
                             energy   += s(i, j, k, c_tau) * dV;
                             mean_chi += s(i, j, k, c_chi) * dV;
                             mean_K   += s(i, j, k, c_K) * dV;
                             mean_rho += s(i, j, k, c_rho) * dV;
                             mean_p   += s(i, j, k, c_pressure) * dV;
                             if (params.problem == "contact")
                             {
                                 const double phase =
                                     2 * std::numbers::pi *
                                     ((i + 0.5) * dx - 0.2 * time) /
                                     Geom().ProbLength(0);
                                 l1 += std::abs(s(i, j, k, c_rho) -
                                                (1 + 0.2 * std::sin(phase))) *
                                       dV;
                             }
                         });
    }
    for (auto *value :
         {&mass, &energy, &mean_chi, &mean_K, &mean_rho, &mean_p, &l1})
        amrex::ParallelDescriptor::ReduceRealSum(*value);
    long events  = reset_events;
    double added = added_mass, removed = removed_mass;
    amrex::ParallelDescriptor::ReduceLongSum(events);
    amrex::ParallelDescriptor::ReduceRealSum(added);
    amrex::ParallelDescriptor::ReduceRealSum(removed);
    const double box_volume =
        Geom().ProbLength(0) * Geom().ProbLength(1) * Geom().ProbLength(2);
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        std::string directory;
        GRParmParse().get("grteclyn.output_path", directory);
        const std::string filename = directory + "/hydro.csv";
        const bool exists          = std::ifstream(filename).good();
        std::ofstream out(filename, std::ios::app);
        if (!exists)
            out << "time,mass,dens_tau,chi,K,rho,pressure,contact_l1,resets,"
                   "added_mass,removed_mass,ham_max\n";
        out << std::setprecision(17) << time << ',' << mass << ',' << energy
            << ',' << mean_chi / box_volume << ',' << mean_K / box_volume << ','
            << mean_rho / box_volume << ',' << mean_p / box_volume << ','
            << l1 / box_volume << ',' << events << ',' << added << ','
            << removed << ',' << ham_max << '\n';
        if (!out)
            amrex::Abort("Failed to write hydro diagnostics");
        amrex::Print() << "GRHD t=" << time << " mass=" << mass
                       << " resets=" << events << '\n';
    }
}
