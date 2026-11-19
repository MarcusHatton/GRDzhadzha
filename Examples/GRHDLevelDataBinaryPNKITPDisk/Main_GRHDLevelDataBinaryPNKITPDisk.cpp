/* GRChombo
 * Copyright 2012 The GRChombo collaboration.
 * Please refer to LICENSE in GRChombo's root directory.
 */

#include "CircularBinaryPN.hpp"
#include "Coordinates.hpp"
#include "FixedBGFArrayBoxFiniteVolume.hpp"
#include "IdealGasEOS.hpp"
#include "TensorAlgebra.hpp"
#include "UserVariables.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

#ifdef CH_MPI
#include "mpi.h"
#endif

namespace
{
struct SimulationConfig
{
    int num_cells = 192;
    int num_z_cells = 25;
    int num_ghosts = 2;
    double domain_length = 96.0;
    double final_time = 0.5;
    double output_interval = 0.5;
    double cfl = 0.14;
    double max_dt = 0.02;

    double mass_1 = 0.5;
    double mass_2 = 0.5;
    double separation = 8.0;
    double binary_phase = 0.0;
    double binary_time = 0.0;
    double binary_angular_velocity = 0.0;
    double softening_radius = 0.5;
    double metric_time_derivative_step = 1.0e-3;

    double mach = 10.0;
    double aspect_ratio = 0.1;
    double cavity_radius_factor = 2.5;
    double cavity_delta = 1.0e-5;
    double outer_cutoff_radius = 1.0e10;
    double rho_peak = 4.0e-5;

    double rho_floor = 1.0e-10;
    double pressure_floor = 8.0e-14;
    double max_velocity_squared = 0.72;
    double limiter_theta = 1.3;
    bool use_reconstruction = true;
    bool use_static_metric_sources = true;
    bool use_metric_volume_time_sources = true;

    double alpha_viscosity = 0.03;
    double viscosity_beta = 0.0;
    double sink_size = 1.0;
    double sink_rate = 1.0e4;
    double sink_shape = 4.0;

    std::string benchmark = "legacy";
    std::string initial_data = "kitp";
    double minidisk_inner_radius_in_a = 0.0;
    double minidisk_outer_radius_in_a = 0.3;
    double minidisk_density = 1.0;
    double minidisk_atmosphere = 1.0e-6;
    bool local_isothermal = false;
    bool normalize_vertical_density = false;
    bool initial_only = false;
    double pressure_divisor = 5.0 / 3.0;
    double kinematic_viscosity = 0.0;

    bool write_density_frames = true;
    int frame_pixel_scale = 4;

    double checkpoint_interval = 50.0;
    std::string restart_file;
    std::string output_dir;
};

struct BinaryPNFactory
{
    CircularBinaryPN::params_t params;
    double dx = 1.0;

    CircularBinaryPN operator()(double time) const
    {
        auto time_params = params;
        time_params.time += time;
        return CircularBinaryPN(time_params, dx);
    }
};

struct BinaryState
{
    std::array<std::array<double, CH_SPACEDIM>, 2> position;
    std::array<std::array<double, CH_SPACEDIM>, 2> velocity;
    std::array<double, 2> mass;
    double omega = 0.0;
};

struct Diagnostics
{
    double mass = 0.0;
    double disk_mass = 0.0;
    double tau = 0.0;
    double max_rho = 0.0;
    double max_pressure = 0.0;
    double max_velocity = 0.0;
    double max_lorentz_factor = 1.0;
    long long failed_recoveries = 0;
    long long floored_primitives = 0;
    long long conserved_resets = 0;
};

int mpi_rank()
{
#ifdef CH_MPI
    int rank = 0;
    MPI_Comm_rank(Chombo_MPI::comm, &rank);
    return rank;
#else
    return 0;
#endif
}

int mpi_size()
{
#ifdef CH_MPI
    int size = 1;
    MPI_Comm_size(Chombo_MPI::comm, &size);
    return size;
#else
    return 1;
#endif
}

bool is_io_rank() { return mpi_rank() == 0; }

void synchronize_ranks()
{
#ifdef CH_MPI
    MPI_Barrier(Chombo_MPI::comm);
#endif
}

void ensure_directory(const std::string &dir) { mkdir(dir.c_str(), 0755); }

double parse_positive_double(const char *text, const std::string &name)
{
    errno = 0;
    char *end = nullptr;
    const double value = std::strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' || !std::isfinite(value) ||
        value <= 0.0)
    {
        throw std::runtime_error(name + " must be a positive finite number");
    }
    return value;
}

int parse_positive_int(const char *text, const std::string &name)
{
    const double value = parse_positive_double(text, name);
    if (value > static_cast<double>(std::numeric_limits<int>::max()) ||
        std::floor(value) != value)
        throw std::runtime_error(name + " must be a positive integer");
    return static_cast<int>(value);
}

double parse_nonnegative_double(const char *text, const std::string &name)
{
    errno = 0;
    char *end = nullptr;
    const double value = std::strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' || !std::isfinite(value) || value < 0.0)
        throw std::runtime_error(name + " must be a nonnegative finite number");
    return value;
}

SimulationConfig make_config_from_args(int argc, char *argv[])
{
    SimulationConfig config;
    // Select the preset first so explicit options are independent of order.
    for (int arg = 1; arg < argc; ++arg)
        if (std::string(argv[arg]) == "--benchmark")
        {
            if (++arg >= argc)
                throw std::runtime_error("--benchmark requires paper or sailfish");
            config.benchmark = argv[arg];
            if (config.benchmark != "paper" && config.benchmark != "sailfish")
                throw std::runtime_error("--benchmark requires paper or sailfish");
        }
    const bool benchmark = config.benchmark != "legacy";
    double separation = benchmark ? 1000.0 : config.separation;
    double domain_in_a = 12.0;
    double orbits = 1.0;
    double output_orbits = 0.01;
    double checkpoint_orbits = 0.25;
    double nu_in_binary_units = 1.0e-3;
    double sink_radius_in_a = 0.05;
    double sink_rate_in_omega = 10.0;
    if (benchmark)
    {
        config.num_z_cells = 1;
        config.num_cells = 512;
        config.alpha_viscosity = 0.0;
        config.rho_peak = 1.0;
        config.rho_floor = 1.0e-10;
        config.local_isothermal = true;
        config.normalize_vertical_density = true;
        config.pressure_divisor = config.benchmark == "paper" ? 1.0 : 5.0 / 3.0;
        config.limiter_theta = 1.5;
    }
    bool have_final_time = false;
    bool have_orbits = false;
    bool have_minidisk_options = false;
    for (int arg = 1; arg < argc; ++arg)
    {
        const std::string option = argv[arg];
        const bool benchmark_option = option == "--orbits" || option == "--domain-in-a" ||
            option == "--output-orbits" || option == "--checkpoint-orbits" ||
            option == "--nu" || option == "--sink-radius-in-a" || option == "--sink-rate-in-omega";
        if (benchmark_option && !benchmark)
            throw std::runtime_error(option + " requires --benchmark");
        if (benchmark && (option == "--domain-length" || option == "--checkpoint-interval"))
            throw std::runtime_error("use --domain-in-a and --checkpoint-orbits with --benchmark");
        auto require_value = [&](const std::string &name) {
            if (++arg >= argc)
                throw std::runtime_error(name + " requires a value");
            return argv[arg];
        };

        if (option == "--benchmark")
            require_value(option);
        else if (option == "--initial-data")
            config.initial_data = require_value(option);
        else if (option == "--minidisk-rin")
        {
            config.minidisk_inner_radius_in_a = parse_nonnegative_double(require_value(option), option);
            have_minidisk_options = true;
        }
        else if (option == "--minidisk-rout")
        {
            config.minidisk_outer_radius_in_a = parse_positive_double(require_value(option), option);
            have_minidisk_options = true;
        }
        else if (option == "--minidisk-density")
        {
            config.minidisk_density = parse_positive_double(require_value(option), option);
            have_minidisk_options = true;
        }
        else if (option == "--minidisk-atmosphere")
        {
            config.minidisk_atmosphere = parse_positive_double(require_value(option), option);
            have_minidisk_options = true;
        }
        else if (option == "--separation")
            separation = parse_positive_double(require_value(option), "separation");
        else if (option == "--orbits")
        {
            orbits = parse_positive_double(require_value(option), "orbits");
            have_orbits = true;
        }
        else if (option == "--domain-in-a")
            domain_in_a = parse_positive_double(require_value(option), "domain_in_a");
        else if (option == "--output-orbits")
            output_orbits = parse_positive_double(require_value(option), "output_orbits");
        else if (option == "--checkpoint-orbits")
            checkpoint_orbits = parse_positive_double(require_value(option), "checkpoint_orbits");
        else if (option == "--nu")
            nu_in_binary_units = parse_nonnegative_double(require_value(option), "nu");
        else if (option == "--sink-radius-in-a")
            sink_radius_in_a = parse_positive_double(require_value(option), "sink_radius_in_a");
        else if (option == "--sink-rate-in-omega")
            sink_rate_in_omega = parse_nonnegative_double(require_value(option), "sink_rate_in_omega");
        else if (option == "--initial-only")
            config.initial_only = true;
        else if (option == "--restart")
            config.restart_file = require_value(option);
        else if (option == "--checkpoint-interval")
            config.checkpoint_interval = parse_positive_double(
                require_value(option), "checkpoint_interval");
        else if (option == "--output-dir")
            config.output_dir = require_value(option);
        else if (option == "--num-cells")
            config.num_cells =
                parse_positive_int(require_value(option), "num_cells");
        else if (option == "--num-z-cells")
            config.num_z_cells =
                parse_positive_int(require_value(option), "num_z_cells");
        else if (option == "--domain-length")
            config.domain_length = parse_positive_double(
                require_value(option), "domain_length");
        else if (option == "--no-frames")
            config.write_density_frames = false;
        else if (!option.empty() && option[0] == '-')
            throw std::runtime_error("unknown option: " + option);
        else if (!have_final_time)
        {
            config.final_time = parse_positive_double(argv[arg], "final_time");
            have_final_time = true;
        }
        else
            throw std::runtime_error("multiple final_time arguments");
    }
    config.separation = separation;
    if (benchmark)
    {
        if (have_final_time)
            throw std::runtime_error("benchmark time is specified with --orbits");
        const double omega = std::sqrt((config.mass_1 + config.mass_2) /
                                      std::pow(separation, 3));
        const double period = 2.0 * std::acos(-1.0) / omega;
        config.domain_length = domain_in_a * separation;
        config.final_time = config.initial_only ? 0.0 : orbits * period;
        config.output_interval = output_orbits * period;
        config.checkpoint_interval = checkpoint_orbits * period;
        config.max_dt = 0.002 / omega;
        config.metric_time_derivative_step = 1.0e-5 / omega;
        config.softening_radius = 0.05 * separation;
        config.kinematic_viscosity = nu_in_binary_units * separation * separation * omega;
        config.sink_size = sink_radius_in_a * separation / config.mass_1;
        config.sink_rate = sink_rate_in_omega * omega;
        if (config.num_z_cells != 1)
            config.rho_floor /= separation; // Volume-density unit is Sigma0/a.
        config.pressure_floor = config.rho_floor *
            (config.mass_1 + config.mass_2) / separation * 1.0e-4;
    }
    else if (have_orbits)
        throw std::runtime_error("--orbits requires --benchmark");
    if (config.initial_only)
        config.final_time = 0.0;
    if (config.initial_data != "kitp" && config.initial_data != "minidisks")
        throw std::runtime_error("--initial-data requires kitp or minidisks");
    if (have_minidisk_options && config.initial_data != "minidisks")
        throw std::runtime_error("--minidisk-* options require --initial-data minidisks");
    if (config.initial_data == "minidisks")
    {
        if (config.benchmark != "sailfish" || config.mass_1 != config.mass_2)
            throw std::runtime_error("minidisks requires --benchmark sailfish and equal masses");
        if (config.minidisk_inner_radius_in_a >= config.minidisk_outer_radius_in_a ||
            config.minidisk_outer_radius_in_a > 0.5)
            throw std::runtime_error("minidisks requires 0 <= rin < rout <= 0.5 (in units of a)");
        const double column_floor = config.num_z_cells == 1 ? config.rho_floor :
            config.rho_floor * config.num_z_cells * config.domain_length/config.num_cells;
        if (config.minidisk_atmosphere < column_floor ||
            config.minidisk_density <= config.minidisk_atmosphere)
            throw std::runtime_error("minidisks requires density > atmosphere >= density floor");
        config.rho_peak = config.minidisk_density;
    }
    return config;
}

std::string default_output_dir()
{
    struct stat info;
    if (stat("Examples/GRHDLevelDataBinaryPNKITPDisk", &info) == 0)
        return "Examples/GRHDLevelDataBinaryPNKITPDisk/output";
    return "output";
}

Box make_domain_box(const SimulationConfig &config)
{
    return Box(IntVect(D_DECL(0, 0, 0)),
               IntVect(D_DECL(config.num_cells - 1,
                              config.num_cells - 1,
                              config.num_z_cells - 1)));
}

std::array<int, 2> choose_xy_tiling(const Box &domain_box, int num_tiles)
{
    const int nx = domain_box.size(0);
    const int ny = domain_box.size(1);
    num_tiles = std::max(1, std::min(num_tiles, nx * ny));

    std::array<int, 2> best = {{1, 1}};
    double best_score = std::numeric_limits<double>::max();
    for (int tiles_y = 1; tiles_y <= num_tiles; ++tiles_y)
    {
        if (num_tiles % tiles_y != 0)
            continue;
        const int tiles_x = num_tiles / tiles_y;
        if (tiles_x > nx || tiles_y > ny)
            continue;

        const double tile_dx = static_cast<double>(nx) / tiles_x;
        const double tile_dy = static_cast<double>(ny) / tiles_y;
        const double score = std::abs(std::log(tile_dx / tile_dy));
        if (score < best_score)
        {
            best_score = score;
            best = {{tiles_x, tiles_y}};
        }
    }
    return best;
}

DisjointBoxLayout make_xy_tiled_layout(const Box &domain_box)
{
    const int num_procs = mpi_size();
    const auto tiling = choose_xy_tiling(domain_box, num_procs);
    const int tiles_x = tiling[0];
    const int tiles_y = tiling[1];
    const int nx = domain_box.size(0);
    const int ny = domain_box.size(1);

    Vector<Box> boxes;
    Vector<int> proc_map;
    int proc = 0;
    for (int tile_y = 0; tile_y < tiles_y; ++tile_y)
    {
        for (int tile_x = 0; tile_x < tiles_x; ++tile_x)
        {
            IntVect lo = domain_box.smallEnd();
            IntVect hi = domain_box.bigEnd();
            lo[0] = domain_box.smallEnd(0) + (tile_x * nx) / tiles_x;
            hi[0] = domain_box.smallEnd(0) +
                    ((tile_x + 1) * nx) / tiles_x - 1;
            lo[1] = domain_box.smallEnd(1) + (tile_y * ny) / tiles_y;
            hi[1] = domain_box.smallEnd(1) +
                    ((tile_y + 1) * ny) / tiles_y - 1;
            boxes.push_back(Box(lo, hi));
            proc_map.push_back(proc % num_procs);
            ++proc;
        }
    }

    DisjointBoxLayout grids(boxes, proc_map, ProblemDomain(domain_box));
    grids.close();
    return grids;
}

std::array<double, CH_SPACEDIM> make_center(const SimulationConfig &config,
                                            double dx)
{
    return {0.5 * config.num_cells * dx, 0.5 * config.num_cells * dx,
            0.5 * config.num_z_cells * dx};
}

CircularBinaryPN::params_t make_background_params(
    const SimulationConfig &config)
{
    CircularBinaryPN::params_t params;
    params.mass_1 = config.mass_1;
    params.mass_2 = config.mass_2;
    params.separation = config.separation;
    params.angular_velocity = config.binary_angular_velocity;
    params.phase = config.binary_phase;
    params.time = config.binary_time;
    params.softening_radius = config.softening_radius;
    params.center = {{0.0, 0.0, 0.0}};
    return params;
}

BinaryPNFactory make_background_factory(const SimulationConfig &config,
                                        double dx)
{
    BinaryPNFactory factory;
    factory.params = make_background_params(config);
    factory.dx = dx;
    return factory;
}

GRHD::AtmosphereOptions make_atmosphere_options(
    const SimulationConfig &config)
{
    GRHD::AtmosphereOptions atmosphere;
    atmosphere.rho_floor = config.rho_floor;
    atmosphere.pressure_floor = config.pressure_floor;
    atmosphere.max_velocity_squared = config.max_velocity_squared;
    return atmosphere;
}

GRHD::RecoveryOptions make_recovery_options(const SimulationConfig &config)
{
    GRHD::RecoveryOptions options;
    options.max_iterations = 80;
    options.pressure_floor = config.pressure_floor;
    options.max_velocity_squared = std::min(0.95, config.max_velocity_squared + 0.03);
    if (config.benchmark != "legacy" &&
        (config.num_z_cells != 1 || config.initial_data == "minidisks"))
        options.density_scaled_tolerance = true;
    return options;
}

using KitpOperatorBase = GRHD::TimeDependentFixedBGLevelDataFiniteVolumeOperator<
    IdealGasEOS, BinaryPNFactory>;

std::array<bool, CH_SPACEDIM> kitp_no_inflow_boundaries(const SimulationConfig &config)
{
    std::array<bool, CH_SPACEDIM> result = {};
    // Isolated minidisks must not be replenished by extrapolated edge gas.
    result[0] = result[1] = config.initial_data == "minidisks";
    result[2] = config.benchmark != "legacy" && config.num_z_cells != 1;
    return result;
}

// Audit every explicit recovery, including RK stages. These are gross changes
// since process start, not a time-integrated physical source or restart total.
class KitpOperator : public KitpOperatorBase
{
    bool m_audit;
public:
    double added_D = 0.0, removed_D = 0.0, max_changed_D = 0.0;
    KitpOperator(const IdealGasEOS &eos, const BinaryPNFactory &factory,
                 double dx, const std::array<double, CH_SPACEDIM> &center,
                 const SimulationConfig &config)
        : KitpOperatorBase(eos, factory, dx, center, make_atmosphere_options(config),
                          config.limiter_theta, config.use_reconstruction,
                          make_recovery_options(config), config.use_static_metric_sources,
                          config.use_metric_volume_time_sources,
                          config.metric_time_derivative_step, kitp_no_inflow_boundaries(config)),
          m_audit(config.benchmark != "legacy" && config.num_z_cells != 1) {}

    GRHD::AtmosphereResetDiagnostics recover_primitives(
        LevelData<FArrayBox> &state, double time)
    {
        if (!m_audit)
            return KitpOperatorBase::recover_primitives(state, time);
        std::vector<double> before;
        const auto &grids = state.disjointBoxLayout();
        for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
            for (BoxIterator bit(grids[dit]); bit.ok(); ++bit)
                before.push_back(GRHD::load_conserved(state[dit], bit()).D);
        auto result = KitpOperatorBase::recover_primitives(state, time);
        std::size_t index = 0;
        for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
            for (BoxIterator bit(grids[dit]); bit.ok(); ++bit)
            {
                const double old_D = before[index++];
                const double new_D = GRHD::load_conserved(state[dit], bit()).D;
                const double change = new_D - old_D;
                added_D += std::max(0.0, change);
                removed_D += std::max(0.0, -change);
                if (change != 0.0)
                    max_changed_D = std::max(max_changed_D, std::max(old_D, new_D));
            }
        return result;
    }
};

double total_mass(const SimulationConfig &config)
{
    return config.mass_1 + config.mass_2;
}

double binary_angular_velocity(const SimulationConfig &config)
{
    if (config.binary_angular_velocity != 0.0)
        return config.binary_angular_velocity;
    return std::sqrt(total_mass(config) /
                     (config.separation * config.separation *
                      config.separation));
}

BinaryState make_binary_state(const SimulationConfig &config, double time)
{
    BinaryState state;
    state.mass[0] = config.mass_1;
    state.mass[1] = config.mass_2;
    state.omega = binary_angular_velocity(config);

    const double phase =
        config.binary_phase + state.omega * (config.binary_time + time);
    const double cos_phase = std::cos(phase);
    const double sin_phase = std::sin(phase);
    const double radius_1 = config.mass_2 / total_mass(config) *
                            config.separation;
    const double radius_2 = config.mass_1 / total_mass(config) *
                            config.separation;

    for (int body = 0; body < 2; ++body)
    {
        FOR(dir)
        {
            state.position[body][dir] = 0.0;
            state.velocity[body][dir] = 0.0;
        }
    }

    state.position[0][0] = radius_1 * cos_phase;
    state.position[0][1] = radius_1 * sin_phase;
    state.position[1][0] = -radius_2 * cos_phase;
    state.position[1][1] = -radius_2 * sin_phase;

    state.velocity[0][0] = -state.omega * radius_1 * sin_phase;
    state.velocity[0][1] = state.omega * radius_1 * cos_phase;
    state.velocity[1][0] = state.omega * radius_2 * sin_phase;
    state.velocity[1][1] = -state.omega * radius_2 * cos_phase;
    return state;
}

double stable_logistic_cutoff(double radius, double outer_radius,
                             double width = 1.0)
{
    const double arg = -2.0 * (radius - outer_radius) / width;
    if (arg > 700.0)
        return 1.0;
    if (arg < -700.0)
        return 0.0;
    return 1.0 - 1.0 / (1.0 + std::exp(arg));
}

double kitp_sigma_midplane(double radius, const SimulationConfig &config)
{
    const double safe_radius = std::max(radius, 1.0e-12);
    const double cavity_radius = config.cavity_radius_factor * config.separation;
    const double cavity_profile =
        (1.0 - config.cavity_delta) *
            std::exp(-std::pow(cavity_radius / safe_radius, 12.0)) +
        config.cavity_delta;
    return cavity_profile *
           stable_logistic_cutoff(radius, config.outer_cutoff_radius,
                                 config.benchmark == "legacy" ? 1.0 : config.separation);
}

double kitp_radial_velocity(double radius, double phi,
                            const SimulationConfig &config)
{
    const double omega_bin = binary_angular_velocity(config);
    const double v0 = 1.0e-4 * omega_bin * config.separation;
    return v0 * std::sin(phi) * (radius / config.separation) *
           std::exp(-std::pow(radius / (3.5 * config.separation), 6.0));
}

double kitp_phi_velocity(double radius, const SimulationConfig &config)
{
    const double safe_radius = std::max(radius, 1.0e-12);
    const double omega_bin = binary_angular_velocity(config);
    const double omega_gas = std::sqrt(
        total_mass(config) / (safe_radius * safe_radius * safe_radius) *
        std::max(0.0, 1.0 - 1.0 / (config.mach * config.mach)));
    if (omega_gas <= 0.0)
        return 0.0;
    const double omega = std::pow(std::pow(omega_bin, -4.0) +
                                      std::pow(omega_gas, -4.0),
                                  -0.25);
    return omega * safe_radius;
}

double binary_point_mass_potential(
    const std::array<double, CH_SPACEDIM> &position,
    const BinaryState &binary, const SimulationConfig &config)
{
    double potential = 0.0;
    for (int body = 0; body < 2; ++body)
    {
        double radius_squared =
            config.softening_radius * config.softening_radius;
        FOR(dir)
        {
            const double displacement =
                position[dir] - binary.position[body][dir];
            radius_squared += displacement * displacement;
        }
        potential -= binary.mass[body] / std::sqrt(radius_squared);
    }
    return potential;
}

// Isothermal projection changes energy while preserving Valencia D and S_i.
// The pressure floor is included in the scalar enthalpy solve.
template <class eos_t>
GRHD::Primitive<double> isothermal_primitive(
    GRHD::Conserved<double> &conserved, double temperature,
    const GRHD::CellGeometry &geometry, const eos_t &eos,
    double pressure_floor)
{
    if (!(conserved.D > 0.0) || !std::isfinite(conserved.D))
        throw std::runtime_error("invalid D in isothermal projection");
    const double s2 = TensorAlgebra::compute_dot_product(
        conserved.S_L, conserved.S_L, geometry.spatial_metric_UU);
    const double factor = eos.adiabatic_index() / (eos.adiabatic_index() - 1.0);
    double h = 1.0 + factor * temperature;
    double W = std::sqrt(1.0 + s2 / std::pow(conserved.D * h, 2));
    if (conserved.D / W * temperature < pressure_floor)
    {
        double lo = 1.0;
        double hi = W;
        for (int n = 0; n < 64; ++n)
        {
            W = 0.5 * (lo + hi);
            h = 1.0 + factor * std::max(temperature, pressure_floor * W / conserved.D);
            if (std::pow(conserved.D * h, 2) * (W * W - 1.0) > s2)
                hi = W;
            else
                lo = W;
        }
        W = 0.5 * (lo + hi);
        h = 1.0 + factor * std::max(temperature, pressure_floor * W / conserved.D);
    }
    GRHD::Primitive<double> primitive;
    primitive.rho = conserved.D / W;
    primitive.pressure = std::max(pressure_floor, primitive.rho * temperature);
    primitive.eps = primitive.pressure / ((eos.adiabatic_index() - 1.0) * primitive.rho);
    FOR(i)
    {
        primitive.velocity_U[i] = 0.0;
        FOR(j)
            primitive.velocity_U[i] += geometry.spatial_metric_UU[i][j] *
                conserved.S_L[j] / (conserved.D * h * W);
    }
    conserved.tau = conserved.D * h * W - primitive.pressure - conserved.D;
    return primitive;
}

template <class eos_t>
void apply_kitp_thermal_reset(
    LevelData<FArrayBox> &state, double time, double dx,
    const std::array<double, CH_SPACEDIM> &center,
    const SimulationConfig &config, const eos_t &eos)
{
    if (!config.local_isothermal)
        return;
    const auto background = make_background_factory(config, dx)(time);
    const auto binary = make_binary_state(config, time);
    const auto &grids = state.disjointBoxLayout();
    for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
        for (BoxIterator bit(grids[dit]); bit.ok(); ++bit)
        {
            const auto iv = bit();
            const Coordinates<double> coords(iv, dx, center);
            const std::array<double, CH_SPACEDIM> position = {coords.x, coords.y, coords.z};
            const double temperature = -binary_point_mass_potential(position, binary, config) /
                (config.mach * config.mach * config.pressure_divisor);
            const auto geometry = GRHD::load_fixed_background_geometry(background, iv, dx, center);
            auto conserved = GRHD::load_conserved(state[dit], iv);
            const auto primitive = isothermal_primitive(conserved, temperature, geometry, eos,
                                                        config.pressure_floor);
            GRHD::store_conserved(state[dit], iv, conserved);
            GRHD::store_primitive(state[dit], iv, primitive);
        }
}

double cell_averaged_vertical_gaussian(double H, double z, const SimulationConfig &config)
{
    const double dx = config.domain_length / config.num_cells;
    const double root2H = std::sqrt(2.0) * H;
    const double lower = (z - 0.5*dx) / root2H;
    const double upper = (z + 0.5*dx) / root2H;
    double fraction;
    if (lower >= 0.0)
        fraction = 0.5 * (std::erfc(lower) - std::erfc(upper));
    else if (upper <= 0.0)
        fraction = 0.5 * (std::erfc(-upper) - std::erfc(-lower));
    else
        fraction = 0.5 * (std::erf(upper) - std::erf(lower));
    const double retained = std::erf(0.5 * config.num_z_cells * dx / root2H);
    return fraction / (dx * retained);
}

double kitp_vertical_profile(double radius, double z, const SimulationConfig &config)
{
    if (config.num_z_cells == 1)
        return 1.0;
    // In the far field H=c_iso/Omega_K; the Sailfish temperature includes 1/gamma.
    const double pressure_factor = config.benchmark == "legacy" ? 1.0 :
                                   std::sqrt(config.pressure_divisor);
    const double H = std::max(config.aspect_ratio * radius / pressure_factor, 1.0e-12);
    if (config.benchmark != "legacy")
    {
        // Cell-average the Gaussian and normalize within the finite z domain.
        // This preserves Sigma even where H is smaller than one grid cell.
        return cell_averaged_vertical_gaussian(H, z, config);
    }
    double profile = std::exp(-0.5 * std::pow(z / H, 2));
    if (config.normalize_vertical_density)
        profile /= std::sqrt(2.0 * std::acos(-1.0)) * H;
    return profile;
}

double minidisk_scale_height(const std::array<double, CH_SPACEDIM> &position,
                            const BinaryState &binary, const SimulationConfig &config)
{
    // Thin-layer hydrostatic estimate in the softened binary potential.
    // Use the same binary-potential temperature as the isothermal projection.
    double potential_depth = 0.0, vertical_frequency_squared = 0.0;
    for (int body = 0; body < 2; ++body)
    {
        const double r2 = std::pow(position[0]-binary.position[body][0], 2) +
                          std::pow(position[1]-binary.position[body][1], 2) +
                          config.softening_radius*config.softening_radius;
        potential_depth += binary.mass[body]/std::sqrt(r2);
        vertical_frequency_squared += binary.mass[body]/std::pow(r2, 1.5);
    }
    return std::sqrt(potential_depth/(config.mach*config.mach*
        config.pressure_divisor*vertical_frequency_squared));
}

template <class eos_t>
GRHD::Primitive<double> sailfish_minidisks_primitive(
    const std::array<double, CH_SPACEDIM> &position,
    const BinaryState &binary, const SimulationConfig &config,
    const eos_t &eos, const GRHD::CellGeometry &geometry,
    const GRHD::AtmosphereOptions &atmosphere)
{
    auto primitive = GRHD::make_atmosphere_primitive<double>(eos, atmosphere);
    primitive.rho = config.minidisk_atmosphere;
    double potential = binary_point_mass_potential(position, binary, config);
    Tensor<1, double> coordinate_velocity;
    FOR(i) { coordinate_velocity[i] = 0.0; }
    bool in_disk = false;
    double outer_bound = 0.0;
    for (int body = 0; body < 2; ++body)
    {
        const double x = position[0] - binary.position[body][0];
        const double y = position[1] - binary.position[body][1];
        const double radius = std::hypot(x, y);
        const double outer = config.minidisk_outer_radius_in_a * config.separation;
        outer_bound = std::max(outer_bound,
            std::hypot(binary.position[body][0], binary.position[body][1]) + outer);
        if (radius > config.minidisk_inner_radius_in_a * config.separation && radius < outer)
        {
            primitive.rho = config.minidisk_density;
            // Match Sailfish: unsoftened Keplerian velocity, softened host-only pressure.
            const double speed = std::sqrt(binary.mass[body] / radius);
            coordinate_velocity[0] = binary.velocity[body][0] - speed * y / radius;
            coordinate_velocity[1] = binary.velocity[body][1] + speed * x / radius;
            potential = -binary.mass[body] / std::hypot(radius, config.softening_radius);
            in_disk = true;
            break;
        }
    }
    if (!in_disk)
    {
        const double radius = std::hypot(position[0], position[1]);
        if (radius > outer_bound)
        {
            const double speed = std::sqrt(total_mass(config) / radius);
            coordinate_velocity[0] = -speed * position[1] / radius;
            coordinate_velocity[1] = speed * position[0] / radius;
        }
    }
    if (config.num_z_cells > 1)
    {
        const double height = config.num_z_cells*config.domain_length/config.num_cells;
        const double ambient_rho = config.minidisk_atmosphere/height;
        primitive.rho = ambient_rho;
        if (in_disk)
        {
            const double H = minidisk_scale_height(position, binary, config);
            const double disk_rho = (config.minidisk_density-config.minidisk_atmosphere)*
                cell_averaged_vertical_gaussian(H, position[2], config);
            primitive.rho += disk_rho;
            // The distant atmosphere inside the binary region is stationary.
            // Blend by mass so tenuous gas does not inherit fast disk rotation.
            FOR(i) coordinate_velocity[i] *= disk_rho/primitive.rho;
        }
        potential = binary_point_mass_potential(position, binary, config);
    }
    primitive.pressure = std::max(config.pressure_floor,
        -primitive.rho * potential / (config.mach * config.mach * config.pressure_divisor));
    primitive.eps = primitive.pressure / ((eos.adiabatic_index() - 1.0) * primitive.rho);
    FOR(i) primitive.velocity_U[i] = (coordinate_velocity[i] + geometry.shift_U[i]) / geometry.lapse;
    // Do not silently clip Newtonian initial velocities into a different GR state.
    const double v2 = TensorAlgebra::compute_dot_product(
        primitive.velocity_U, primitive.velocity_U, geometry.spatial_metric_LL);
    if (!std::isfinite(v2) || v2 >= config.max_velocity_squared)
        throw std::runtime_error("minidisk initial speed exceeds the GRHD limit; increase separation or --minidisk-rin");
    GRHD::enforce_primitive_floors(primitive, eos, geometry.spatial_metric_LL, atmosphere);
    return primitive;
}

template <class eos_t>
GRHD::Primitive<double> kitp_primitive(
    const std::array<double, CH_SPACEDIM> &position,
    const BinaryState &binary, const SimulationConfig &config,
    const eos_t &eos, const GRHD::CellGeometry &geometry,
    const GRHD::AtmosphereOptions &atmosphere)
{
    if (config.initial_data == "minidisks")
        return sailfish_minidisks_primitive(position, binary, config, eos, geometry, atmosphere);
    GRHD::Primitive<double> primitive =
        GRHD::make_atmosphere_primitive<double>(eos, atmosphere);

    const double radius = std::sqrt(position[0] * position[0] +
                                    position[1] * position[1]);
    if (radius <= 1.0e-12)
        return primitive;

    const double phi = std::atan2(position[1], position[0]);
    const double vertical_profile = kitp_vertical_profile(radius, position[2], config);
    const double zero_sigma = config.rho_floor / config.rho_peak;
    const double density_scale =
        kitp_sigma_midplane(radius, config) * vertical_profile + zero_sigma;

    primitive.rho = std::max(config.rho_floor, config.rho_peak * density_scale);
    const double potential = binary_point_mass_potential(position, binary, config);
    const double sound_speed_squared =
        std::max(config.pressure_floor / primitive.rho,
                 -potential / (config.mach * config.mach));
    primitive.pressure = std::max(
        config.pressure_floor,
        primitive.rho * sound_speed_squared / config.pressure_divisor);
    primitive.eps = primitive.pressure /
                    ((eos.adiabatic_index() - 1.0) * primitive.rho);

    const double radial_velocity = kitp_radial_velocity(radius, phi, config);
    const double phi_velocity = kitp_phi_velocity(radius, config);
    Tensor<1, double> coordinate_velocity;
    coordinate_velocity[0] =
        radial_velocity * std::cos(phi) - phi_velocity * std::sin(phi);
    coordinate_velocity[1] =
        radial_velocity * std::sin(phi) + phi_velocity * std::cos(phi);
    coordinate_velocity[2] = 0.0;

    FOR(dir)
    {
        primitive.velocity_U[dir] =
            (coordinate_velocity[dir] + geometry.shift_U[dir]) /
            geometry.lapse;
    }

    GRHD::enforce_primitive_floors(primitive, eos,
                                   geometry.spatial_metric_LL, atmosphere);
    return primitive;
}

template <class eos_t>
void fill_kitp_level_data(LevelData<FArrayBox> &state,
                          const BinaryPNFactory &background_factory,
                          const eos_t &eos, double time, double dx,
                          const std::array<double, CH_SPACEDIM> &center,
                          const SimulationConfig &config,
                          const GRHD::AtmosphereOptions &atmosphere)
{
    const auto background = background_factory(time);
    const BinaryState binary = make_binary_state(config, time);
    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    DataIterator dit = grids.dataIterator();
    for (dit.begin(); dit.ok(); ++dit)
    {
        state[dit].setVal(0.0);
        BoxIterator bit(state[dit].box());
        for (bit.begin(); bit.ok(); ++bit)
        {
            const IntVect iv = bit();
            const Coordinates<double> coords(iv, dx, center);
            const std::array<double, CH_SPACEDIM> position = {
                coords.x, coords.y, coords.z};
            const auto geometry = GRHD::load_fixed_background_geometry(
                background, iv, dx, center);
            const auto primitive = kitp_primitive(
                position, binary, config, eos, geometry, atmosphere);
            GRHD::store_primitive(state[dit], iv, primitive);
            GRHD::store_conserved(
                state[dit], iv,
                GRHD::compute_conserved(primitive, eos,
                                        geometry.spatial_metric_LL));
        }
    }
}


double sink_kernel(double radius_squared, double sink_radius,
                   const SimulationConfig &config)
{
    if (sink_radius <= 0.0 || config.sink_rate == 0.0)
        return 0.0;
    const double size_squared = sink_radius * sink_radius;
    return std::exp(-std::pow(radius_squared / size_squared,
                              0.5 * config.sink_shape));
}

void add_kitp_sink_rhs(FArrayBox &rhs, const FArrayBox &state,
                       const Box &interior_box, double dx,
                       const std::array<double, CH_SPACEDIM> &center,
                       const BinaryState &binary,
                       const SimulationConfig &config,
                       const GRHD::AtmosphereOptions &atmosphere)
{
    if (config.sink_rate == 0.0 || config.sink_size <= 0.0)
        return;

    BoxIterator bit(interior_box);
    for (bit.begin(); bit.ok(); ++bit)
    {
        const IntVect iv = bit();
        const auto primitive = GRHD::load_primitive(state, iv);
        if (primitive.rho <= 10.0 * atmosphere.rho_floor)
            continue;

        const Coordinates<double> coords(iv, dx, center);
        const std::array<double, CH_SPACEDIM> position = {
            coords.x, coords.y, coords.z};
        double rate = 0.0;
        for (int body = 0; body < 2; ++body)
        {
            double radius_squared = 0.0;
            FOR(dir)
            {
                const double displacement =
                    position[dir] - binary.position[body][dir];
                radius_squared += displacement * displacement;
            }
            const double sink_radius = config.sink_size * binary.mass[body];
            rate += config.sink_rate *
                    sink_kernel(radius_squared, sink_radius, config);
        }
        if (rate == 0.0)
            continue;

        const auto conserved = GRHD::load_conserved(state, iv);
        rhs(iv, c_GRHD_D) -= rate * conserved.D;
        rhs(iv, c_GRHD_tau) -= rate * conserved.tau;
        FOR(dir) { rhs(iv, c_GRHD_S1 + dir) -= rate * conserved.S_L[dir]; }
    }
}

template <class eos_t>
void apply_kitp_sink_decay(
    LevelData<FArrayBox> &state, double time, double dt, double dx,
    const std::array<double, CH_SPACEDIM> &center,
    const SimulationConfig &config, const eos_t &eos,
    const GRHD::AtmosphereOptions &atmosphere)
{
    if (config.sink_rate == 0.0 || config.sink_size <= 0.0)
        return;

    const BinaryState binary = make_binary_state(config, time);
    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    DataIterator dit = grids.dataIterator();
    const double atmosphere_D = atmosphere.rho_floor;
    const double atmosphere_tau =
        atmosphere.pressure_floor / (eos.adiabatic_index() - 1.0);

    for (dit.begin(); dit.ok(); ++dit)
    {
        BoxIterator bit(grids[dit]);
        for (bit.begin(); bit.ok(); ++bit)
        {
            const IntVect iv = bit();
            const auto conserved = GRHD::load_conserved(state[dit], iv);
            if (conserved.D <= 0.0)
                continue;

            const Coordinates<double> coords(iv, dx, center);
            const std::array<double, CH_SPACEDIM> position = {
                coords.x, coords.y, coords.z};
            double rate = 0.0;
            for (int body = 0; body < 2; ++body)
            {
                double radius_squared = 0.0;
                FOR(dir)
                {
                    const double displacement =
                        position[dir] - binary.position[body][dir];
                    radius_squared += displacement * displacement;
                }
                const double sink_radius =
                    config.sink_size * binary.mass[body];
                rate += config.sink_rate *
                        sink_kernel(radius_squared, sink_radius, config);
            }
            if (rate == 0.0)
                continue;

            double decay = std::exp(-rate * dt);
            if (config.benchmark != "legacy")
            {
                // Remove mass, momentum, and energy in the same proportion.
                // Stop at the density floor without adding a stationary reservoir.
                const double rho = GRHD::load_primitive(state[dit], iv).rho;
                decay = std::min(1.0, std::max(decay, atmosphere.rho_floor / rho));
                state[dit](iv, c_GRHD_D) = decay * conserved.D;
                state[dit](iv, c_GRHD_tau) = decay * conserved.tau;
                FOR(dir)
                    state[dit](iv, c_GRHD_S1 + dir) = decay * conserved.S_L[dir];
                continue;
            }
            state[dit](iv, c_GRHD_D) =
                atmosphere_D + decay * (conserved.D - atmosphere_D);
            state[dit](iv, c_GRHD_tau) =
                atmosphere_tau + decay * (conserved.tau - atmosphere_tau);
            FOR(dir)
            {
                state[dit](iv, c_GRHD_S1 + dir) = decay * conserved.S_L[dir];
            }
        }
    }
}

IntVect clamped_neighbor(const IntVect &iv, int direction, int offset,
                         const Box &domain_box)
{
    IntVect neighbor = iv;
    neighbor[direction] += offset;
    if (neighbor[direction] < domain_box.smallEnd(direction))
        neighbor[direction] = domain_box.smallEnd(direction);
    if (neighbor[direction] > domain_box.bigEnd(direction))
        neighbor[direction] = domain_box.bigEnd(direction);
    return neighbor;
}

double alpha_dynamic_viscosity(const GRHD::Primitive<double> &primitive,
                               const std::array<double, CH_SPACEDIM> &position,
                               const BinaryState &binary,
                               const SimulationConfig &config,
                               const IdealGasEOS &eos)
{
    if (config.kinematic_viscosity > 0.0)
        return primitive.rho * config.kinematic_viscosity;
    if (config.alpha_viscosity == 0.0)
        return 0.0;
    double omega_squared = 0.0;
    for (int body = 0; body < 2; ++body)
    {
        double radius_squared = 1.0e-10;
        FOR(dir)
        {
            const double displacement =
                position[dir] - binary.position[body][dir];
            radius_squared += displacement * displacement;
        }
        omega_squared += binary.mass[body] * std::pow(radius_squared, -1.5);
    }
    const double sound_speed_squared =
        eos.adiabatic_index() * primitive.pressure /
        std::max(primitive.rho, config.rho_floor);
    return primitive.rho * config.alpha_viscosity * sound_speed_squared /
           std::sqrt(std::max(omega_squared, 1.0e-300));
}

GRHD::Conserved<double> viscous_flux_for_cell(
    const FArrayBox &state, const IntVect &iv, int flux_direction,
    const Box &domain_box, double dx,
    const std::array<double, CH_SPACEDIM> &center,
    const BinaryState &binary, const SimulationConfig &config,
    const IdealGasEOS &eos,
    const GRHD::AtmosphereOptions &atmosphere)
{
    GRHD::Conserved<double> flux = GRHD::zero_conserved<double>();
    const auto primitive = GRHD::load_primitive(state, iv);
    if (primitive.rho <= 10.0 * atmosphere.rho_floor)
        return flux;

    const Coordinates<double> coords(iv, dx, center);
    const std::array<double, CH_SPACEDIM> position = {
        coords.x, coords.y, coords.z};
    const double mu = alpha_dynamic_viscosity(
        primitive, position, binary, config, eos);
    if (mu == 0.0)
        return flux;

    double gradv[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
    for (int coord_dir = 0; coord_dir < 2; ++coord_dir)
    {
        const IntVect minus_iv = clamped_neighbor(iv, coord_dir, -1, domain_box);
        const IntVect plus_iv = clamped_neighbor(iv, coord_dir, 1, domain_box);
        const double denominator =
            std::max(1, plus_iv[coord_dir] - minus_iv[coord_dir]) * dx;
        const auto minus_primitive = GRHD::load_primitive(state, minus_iv);
        const auto plus_primitive = GRHD::load_primitive(state, plus_iv);
        for (int velocity_dir = 0; velocity_dir < 2; ++velocity_dir)
        {
            gradv[velocity_dir][coord_dir] =
                (plus_primitive.velocity_U[velocity_dir] -
                 minus_primitive.velocity_U[velocity_dir]) /
                denominator;
        }
    }

    const double divergence = gradv[0][0] + gradv[1][1];
    double tau[2][2];
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            tau[i][j] = mu * (gradv[i][j] + gradv[j][i] +
                              (config.viscosity_beta - 2.0 / 3.0) *
                                  static_cast<double>(i == j) * divergence);
        }
    }

    const double vx = primitive.velocity_U[0];
    const double vy = primitive.velocity_U[1];
    if (flux_direction == 0)
    {
        flux.S_L[0] = -tau[0][0];
        flux.S_L[1] = -tau[0][1];
        flux.tau = -tau[0][0] * vx - tau[0][1] * vy;
    }
    else
    {
        flux.S_L[0] = -tau[1][0];
        flux.S_L[1] = -tau[1][1];
        flux.tau = -tau[1][0] * vx - tau[1][1] * vy;
    }
    return flux;
}

double kitp_face_dynamic_viscosity(double rho_left, double rho_right,
                                    const SimulationConfig &config)
{
    if (config.num_z_cells == 1)
        return 0.5 * (rho_left + rho_right) * config.kinematic_viscosity;
    // Harmonic mu is second-order for smooth profiles and bounds mu/rho by
    // 2*nu on either side of an atmosphere interface, unlike arithmetic mu.
    const double low = std::min(rho_left, rho_right);
    const double high = std::max(rho_left, rho_right);
    return high > 0.0 ? config.kinematic_viscosity * (2.0 * low / (1.0 + low/high)) : 0.0;
}

double kitp_viscous_timestep(double dx, const SimulationConfig &config)
{
    if (config.kinematic_viscosity == 0.0)
        return std::numeric_limits<double>::max();
    return (config.num_z_cells == 1 ? 0.15 : 0.04) * dx * dx / config.kinematic_viscosity;
}

GRHD::Conserved<double> kitp_viscous_face_flux(
    const FArrayBox &state, const IntVect &left, int normal, double dx,
    const SimulationConfig &config)
{
    const IntVect right = left + GRHD::direction_offset(normal);
    const int dimensions = config.num_z_cells == 1 ? 2 : CH_SPACEDIM;
    const auto pleft = GRHD::load_primitive(state, left);
    const auto pright = GRHD::load_primitive(state, right);
    const double mu = kitp_face_dynamic_viscosity(pleft.rho, pright.rho, config);
    double grad[CH_SPACEDIM][CH_SPACEDIM] = {};
    for (int i = 0; i < dimensions; ++i)
    {
        grad[i][normal] = (pright.velocity_U[i] - pleft.velocity_U[i]) / dx;
        for (int tangent = 0; tangent < dimensions; ++tangent)
        {
            if (tangent == normal)
                continue;
            for (const IntVect &iv : {left, right})
            {
                const auto plus = GRHD::load_primitive(state, iv + GRHD::direction_offset(tangent));
                const auto minus = GRHD::load_primitive(state, iv - GRHD::direction_offset(tangent));
                grad[i][tangent] += (plus.velocity_U[i] - minus.velocity_U[i]) / (4.0 * dx);
            }
        }
    }
    double divergence = 0.0;
    for (int i = 0; i < dimensions; ++i)
        divergence += grad[i][i];
    auto flux = GRHD::zero_conserved<double>();
    for (int i = 0; i < dimensions; ++i)
    {
        const double stress = mu * (grad[i][normal] + grad[normal][i] +
            (config.viscosity_beta - 2.0 / 3.0) * (i == normal) * divergence);
        flux.S_L[i] = -stress;
        flux.tau -= stress * 0.5 * (pleft.velocity_U[i] + pright.velocity_U[i]);
    }
    return flux;
}

void add_kitp_viscous_rhs(FArrayBox &rhs, const FArrayBox &state,
                          const Box &interior_box, const Box &domain_box,
                          double dx,
                          const std::array<double, CH_SPACEDIM> &center,
                          const BinaryState &binary,
                          const SimulationConfig &config,
                          const IdealGasEOS &eos,
                          const GRHD::AtmosphereOptions &atmosphere)
{
    if (config.alpha_viscosity == 0.0 && config.kinematic_viscosity == 0.0)
        return;

    BoxIterator bit(interior_box);
    for (bit.begin(); bit.ok(); ++bit)
    {
        const IntVect iv = bit();
        const int dimensions = config.benchmark != "legacy" && config.num_z_cells != 1 ? CH_SPACEDIM : 2;
        for (int direction = 0; direction < dimensions; ++direction)
        {
            if (config.benchmark != "legacy")
            {
                const auto lo = kitp_viscous_face_flux(
                    state, iv - GRHD::direction_offset(direction), direction, dx, config);
                const auto hi = kitp_viscous_face_flux(state, iv, direction, dx, config);
                rhs(iv, c_GRHD_tau) -= (hi.tau - lo.tau) / dx;
                for (int i = 0; i < dimensions; ++i)
                    rhs(iv, c_GRHD_S1 + i) -= (hi.S_L[i] - lo.S_L[i]) / dx;
                continue;
            }
            const IntVect lo = clamped_neighbor(iv, direction, -1, domain_box);
            const IntVect hi = clamped_neighbor(iv, direction, 1, domain_box);
            const auto flux_lo = viscous_flux_for_cell(
                state, lo, direction, domain_box, dx, center, binary, config,
                eos, atmosphere);
            const auto flux_hi = viscous_flux_for_cell(
                state, hi, direction, domain_box, dx, center, binary, config,
                eos, atmosphere);
            rhs(iv, c_GRHD_tau) -= (flux_hi.tau - flux_lo.tau) /
                                   (2.0 * dx);
            rhs(iv, c_GRHD_S1) -= (flux_hi.S_L[0] - flux_lo.S_L[0]) /
                                  (2.0 * dx);
            rhs(iv, c_GRHD_S2) -= (flux_hi.S_L[1] - flux_lo.S_L[1]) /
                                  (2.0 * dx);
        }
    }
}

template <class eos_t>
void add_kitp_source_rhs(LevelData<FArrayBox> &rhs,
                         LevelData<FArrayBox> &state,
                         const Box &domain_box, double time, double dx,
                         const std::array<double, CH_SPACEDIM> &center,
                         const SimulationConfig &config, const eos_t &eos,
                         const GRHD::AtmosphereOptions &atmosphere)
{
    state.exchange();
    const BinaryState binary = make_binary_state(config, time);
    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    DataIterator dit = grids.dataIterator();
    for (dit.begin(); dit.ok(); ++dit)
    {
        add_kitp_viscous_rhs(rhs[dit], state[dit], grids[dit], domain_box,
                             dx, center, binary, config, eos, atmosphere);
    }
}

template <class level_operator_t, class eos_t>
void compute_kitp_rhs(level_operator_t &level_operator,
                      LevelData<FArrayBox> &rhs, LevelData<FArrayBox> &state,
                      const ProblemDomain &domain,
                      const Tensor<1, double> &inverse_dx_U, double time,
                      double dx,
                      const std::array<double, CH_SPACEDIM> &center,
                      const SimulationConfig &config, const eos_t &eos,
                      const GRHD::AtmosphereOptions &atmosphere)
{
    apply_kitp_thermal_reset(state, time, dx, center, config, eos);
    level_operator.compute_rhs(rhs, state, domain, inverse_dx_U, time);
    add_kitp_source_rhs(rhs, state, domain.domainBox(), time, dx, center,
                        config, eos, atmosphere);
}

template <class level_operator_t, class eos_t>
void advance_kitp_ssprk2(level_operator_t &level_operator,
                         LevelData<FArrayBox> &state,
                         const ProblemDomain &domain,
                         const Tensor<1, double> &inverse_dx_U, double time,
                         double dt, double dx,
                         const std::array<double, CH_SPACEDIM> &center,
                         const SimulationConfig &config, const eos_t &eos,
                         const GRHD::AtmosphereOptions &atmosphere,
                         GRHD::AtmosphereResetDiagnostics &recovery_totals)
{
    apply_kitp_sink_decay(state, time, 0.5 * dt, dx, center, config, eos,
                          atmosphere);
    recovery_totals.add(level_operator.recover_primitives(state, time));
    apply_kitp_thermal_reset(state, time, dx, center, config, eos);

    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    LevelData<FArrayBox> old_state(grids, NUM_VARS, state.ghostVect());
    LevelData<FArrayBox> stage_state(grids, NUM_VARS, state.ghostVect());
    LevelData<FArrayBox> rhs_initial(grids, NUM_VARS, IntVect::Zero);
    LevelData<FArrayBox> rhs_stage(grids, NUM_VARS, IntVect::Zero);

    state.copyTo(old_state);
    state.copyTo(stage_state);
    compute_kitp_rhs(level_operator, rhs_initial, state, domain, inverse_dx_U,
                     time, dx, center, config, eos, atmosphere);
    level_operator.update_conserved(stage_state, rhs_initial, dt, time + dt, false);
    recovery_totals.add(level_operator.recover_primitives(stage_state, time + dt));
    compute_kitp_rhs(level_operator, rhs_stage, stage_state, domain,
                     inverse_dx_U, time + dt, dx, center, config, eos,
                     atmosphere);

    DataIterator dit = grids.dataIterator();
    for (dit.begin(); dit.ok(); ++dit)
    {
        GRHD::combine_ssprk2_conserved_state(state[dit], old_state[dit],
                                             stage_state[dit], rhs_stage[dit],
                                             grids[dit], dt);
    }
    recovery_totals.add(level_operator.recover_primitives(state, time + dt));
    apply_kitp_sink_decay(state, time + dt, 0.5 * dt, dx, center, config, eos,
                          atmosphere);
    recovery_totals.add(level_operator.recover_primitives(state, time + dt));
    apply_kitp_thermal_reset(state, time + dt, dx, center, config, eos);
}

Diagnostics compute_diagnostics(
    const LevelData<FArrayBox> &state,
    const BinaryPNFactory &background_factory, double time, double dx,
    const std::array<double, CH_SPACEDIM> &center,
    const GRHD::AtmosphereOptions &atmosphere,
    const GRHD::AtmosphereResetDiagnostics &recovery_totals)
{
    Diagnostics diagnostics;
    diagnostics.failed_recoveries = recovery_totals.num_failed_recoveries;
    diagnostics.floored_primitives = recovery_totals.num_floored_primitives;
    diagnostics.conserved_resets = recovery_totals.num_conserved_resets;

    // A one-cell slab represents a surface density, not a dx-thick 3D disk.
    const bool planar = state.disjointBoxLayout().physDomain().domainBox().size(2) == 1;
    const double cell_volume = std::pow(dx, planar ? 2 : CH_SPACEDIM);
    const auto background = background_factory(time);
    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    DataIterator dit = grids.dataIterator();
    for (dit.begin(); dit.ok(); ++dit)
    {
        BoxIterator bit(grids[dit]);
        for (bit.begin(); bit.ok(); ++bit)
        {
            const IntVect iv = bit();
            const auto conserved = GRHD::load_conserved(state[dit], iv);
            const auto primitive = GRHD::load_primitive(state[dit], iv);
            const auto geometry = GRHD::load_fixed_background_geometry(
                background, iv, dx, center);
            const double proper_volume =
                std::exp(GRHD::spatial_metric_log_sqrt_det(geometry)) *
                cell_volume;
            diagnostics.mass += conserved.D * proper_volume;
            diagnostics.tau += conserved.tau * proper_volume;
            if (primitive.rho > 10.0 * atmosphere.rho_floor)
                diagnostics.disk_mass += conserved.D * proper_volume;
            diagnostics.max_rho =
                std::max(diagnostics.max_rho, primitive.rho);
            diagnostics.max_pressure =
                std::max(diagnostics.max_pressure, primitive.pressure);
            const double velocity_squared = GRHD::compute_velocity_squared(
                primitive.velocity_U, geometry.spatial_metric_LL);
            diagnostics.max_velocity = std::max(
                diagnostics.max_velocity,
                std::sqrt(std::max(0.0, velocity_squared)));
            diagnostics.max_lorentz_factor = std::max(
                diagnostics.max_lorentz_factor,
                GRHD::compute_lorentz_factor(primitive.velocity_U,
                                             geometry.spatial_metric_LL));
        }
    }

#ifdef CH_MPI
    double local_sums[3] = {diagnostics.mass, diagnostics.disk_mass,
                            diagnostics.tau};
    double global_sums[3] = {0.0, 0.0, 0.0};
    MPI_Allreduce(local_sums, global_sums, 3, MPI_DOUBLE, MPI_SUM,
                  Chombo_MPI::comm);
    double local_maxima[4] = {diagnostics.max_rho,
                              diagnostics.max_pressure,
                              diagnostics.max_velocity,
                              diagnostics.max_lorentz_factor};
    double global_maxima[4] = {0.0, 0.0, 0.0, 1.0};
    MPI_Allreduce(local_maxima, global_maxima, 4, MPI_DOUBLE, MPI_MAX,
                  Chombo_MPI::comm);
    diagnostics.mass = global_sums[0];
    diagnostics.disk_mass = global_sums[1];
    diagnostics.tau = global_sums[2];
    diagnostics.max_rho = global_maxima[0];
    diagnostics.max_pressure = global_maxima[1];
    diagnostics.max_velocity = global_maxima[2];
    diagnostics.max_lorentz_factor = global_maxima[3];
#endif
    return diagnostics;
}

bool leveldata_state_is_finite(const LevelData<FArrayBox> &state)
{
    bool local_ok = true;
    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    DataIterator dit = grids.dataIterator();
    for (dit.begin(); dit.ok(); ++dit)
    {
        BoxIterator bit(grids[dit]);
        for (bit.begin(); bit.ok(); ++bit)
        {
            const auto conserved = GRHD::load_conserved(state[dit], bit());
            const auto primitive = GRHD::load_primitive(state[dit], bit());
            local_ok = local_ok && std::isfinite(conserved.D) &&
                       std::isfinite(conserved.tau) &&
                       std::isfinite(primitive.rho) &&
                       std::isfinite(primitive.pressure);
            FOR(dir)
            {
                local_ok = local_ok && std::isfinite(conserved.S_L[dir]) &&
                           std::isfinite(primitive.velocity_U[dir]);
            }
        }
    }
#ifdef CH_MPI
    int local_value = local_ok ? 1 : 0;
    int global_value = 0;
    MPI_Allreduce(&local_value, &global_value, 1, MPI_INT, MPI_MIN,
                  Chombo_MPI::comm);
    return global_value == 1;
#else
    return local_ok;
#endif
}

void append_diagnostics(std::ofstream &out, int step, double time,
                        const Diagnostics &diagnostics)
{
    out << step << ',' << std::setprecision(17) << time << ','
        << diagnostics.mass << ',' << diagnostics.disk_mass << ','
        << diagnostics.tau << ',' << diagnostics.max_rho << ','
        << diagnostics.max_pressure << ',' << diagnostics.max_velocity << ','
        << diagnostics.max_lorentz_factor << ','
        << diagnostics.failed_recoveries << ','
        << diagnostics.floored_primitives << ','
        << diagnostics.conserved_resets << '\n';
    out.flush();
}

std::array<double, 2> kitp_vertical_boundary_flux(
    const FArrayBox &state, const Box &interior, const ProblemDomain &domain,
    const CircularBinaryPN &background, double dx,
    const std::array<double, CH_SPACEDIM> &center, const SimulationConfig &config)
{
    FArrayBox primitives(state.box(), NUM_VARS), slopes(state.box(), NUM_VARS);
    primitives.copy(state);
    const IdealGasEOS eos(5.0/3.0);
    const auto atmosphere = make_atmosphere_options(config);
    GRHD::fill_conserved_outflow_boundaries_from_fixed_background(
        primitives, interior, state.box(), domain, background, eos, dx, center,
        atmosphere, make_recovery_options(config));
    slopes.setVal(0.0);
    Box slope_box = state.box();
    slope_box.grow(-GRHD::direction_offset(2));
    GRHD::compute_primitive_slopes(slopes, primitives, slope_box, 2, config.limiter_theta);
    std::array<double, 2> sums = {};
    for (int side = 0; side < 2; ++side)
    {
        const int k = side == 0 ? domain.domainBox().smallEnd(2) : domain.domainBox().bigEnd(2);
        if (k < interior.smallEnd(2) || k > interior.bigEnd(2))
            continue;
        Box face_cells = interior;
        face_cells.setSmall(2, k);
        face_cells.setBig(2, k);
        for (BoxIterator bit(face_cells); bit.ok(); ++bit)
        {
            const auto left = side == 0 ? bit() - GRHD::direction_offset(2) : bit();
            const auto flux = GRHD::compute_farraybox_muscl_hlle_flux_from_fixed_background(
                primitives, slopes, background, eos, left, 2, dx, center,
                atmosphere, config.use_reconstruction, &domain, true);
            const auto geometry = GRHD::average_geometry(
                GRHD::load_fixed_background_geometry(background, left, dx, center),
                GRHD::load_fixed_background_geometry(background, left + GRHD::direction_offset(2), dx, center));
            sums[side] += (side == 0 ? -1.0 : 1.0) * flux.D * dx * dx *
                std::exp(GRHD::spatial_metric_log_sqrt_det(geometry));
        }
    }
    return sums;
}

void write_benchmark_diagnostics(
    const std::string &path, const LevelData<FArrayBox> &state, double time,
    double dx, const std::array<double, CH_SPACEDIM> &center,
    const SimulationConfig &config, bool append)
{
    if (config.benchmark == "legacy")
        return;
    const auto binary = make_binary_state(config, time);
    const auto background = make_background_factory(config, dx)(time);
    const double area = dx * dx;
    const double flux_unit = config.rho_peak * config.separation *
                            config.separation * binary.omega;
    const double shell_radius = 0.2 * config.separation;
    const bool planar = config.num_z_cells == 1;
    const double volume = planar ? area : area * dx;
    // Shell integration of D sqrt(gamma) (v_transport - v_BH). Inflow and
    // outflow are stored separately; positive net_out means net outward flow.
    double sums[12] = {};
    double error = 0.0;
    const auto &grids = state.disjointBoxLayout();
    for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
    {
        if (!planar)
        {
            const auto boundary = kitp_vertical_boundary_flux(
                state[dit], grids[dit], grids.physDomain(), background, dx, center, config);
            sums[10] += boundary[1] / flux_unit;
            sums[11] += boundary[0] / flux_unit;
        }
        for (BoxIterator bit(grids[dit]); bit.ok(); ++bit)
        {
            const auto iv = bit();
            const Coordinates<double> c(iv, dx, center);
            const std::array<double, CH_SPACEDIM> pos = {c.x, c.y, c.z};
            const auto p = GRHD::load_primitive(state[dit], iv);
            const auto u = GRHD::load_conserved(state[dit], iv);
            const auto g = GRHD::load_fixed_background_geometry(background, iv, dx, center);
            const double target = std::max(config.pressure_floor,
                -p.rho * binary_point_mass_potential(pos, binary, config) /
                (config.mach * config.mach * config.pressure_divisor));
            error = std::max(error, std::abs(p.pressure - target) / target);
            const double r = std::hypot(c.x, c.y);
            if (r < 2.0 * config.separation)
                sums[0] += p.rho * volume / (config.rho_peak * config.separation * config.separation);
            if (p.rho <= 1.01 * config.rho_floor)
                sums[5] += 1.0;
            sums[6] += 1.0;
            const double vz = g.lapse * p.velocity_U[2] - g.shift_U[2];
            sums[7] += p.rho * volume;
            sums[8] += p.rho * volume * std::pow(c.z / config.separation, 2);
            sums[9] += p.rho * volume * std::pow(vz / (config.separation * binary.omega), 2);
            for (int b = 0; b < 2; ++b)
            {
                const double rx = c.x - binary.position[b][0];
                const double ry = c.y - binary.position[b][1];
                const double rz = planar ? 0.0 : c.z - binary.position[b][2];
                const double rb = std::sqrt(rx*rx + ry*ry + rz*rz);
                if (std::abs(rb - shell_radius) > 0.5 * dx || rb == 0.0)
                    continue;
                const double vr = ((g.lapse * p.velocity_U[0] - g.shift_U[0] - binary.velocity[b][0]) * rx +
                    (g.lapse * p.velocity_U[1] - g.shift_U[1] - binary.velocity[b][1]) * ry +
                    (vz - binary.velocity[b][2]) * rz) / rb;
                const double flux = u.D * std::exp(GRHD::spatial_metric_log_sqrt_det(g)) * vr * volume / dx / flux_unit;
                sums[1 + 2*b + (flux > 0.0)] += std::abs(flux);
            }
        }
    }
#ifdef CH_MPI
    MPI_Allreduce(MPI_IN_PLACE, sums, 12, MPI_DOUBLE, MPI_SUM, Chombo_MPI::comm);
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, Chombo_MPI::comm);
#endif
    if (is_io_rank())
    {
        std::ofstream out(path, append ? std::ios::app : std::ios::out);
        if (!out)
            throw std::runtime_error("cannot write benchmark diagnostics");
        if (!append)
        {
            out << "time,orbits,cavity_mass_in_sigma0_a2,bh1_in,bh1_out,bh1_net_out,"
                   "bh2_in,bh2_out,bh2_net_out,thermal_relative_error,floor_fraction";
            if (!planar)
                out << ",height_rms_in_a,vz_rms_in_aOmega,top_net_out,bottom_net_out";
            out << '\n';
        }
        out << std::setprecision(17) << time << ',' << time * binary.omega / (2*std::acos(-1.0))
            << ',' << sums[0];
        for (int b = 0; b < 2; ++b)
            out << ',' << sums[1+2*b] << ',' << sums[2+2*b] << ',' << sums[2+2*b]-sums[1+2*b];
        out << ',' << error << ',' << sums[5]/sums[6];
        if (!planar)
            out << ',' << std::sqrt(sums[8]/sums[7]) << ',' << std::sqrt(sums[9]/sums[7])
                << ',' << sums[10] << ',' << sums[11];
        out << '\n';
    }
}

std::string rank_suffix()
{
    std::ostringstream suffix;
    suffix << "rank" << std::setw(4) << std::setfill('0') << mpi_rank();
    return suffix.str();
}

std::string final_slice_path(const std::string &base)
{
    if (mpi_size() == 1)
        return base + "_final_slice.csv";
    return base + "_final_slice_" + rank_suffix() + ".csv";
}

void write_slice_csv(const std::string &path, const LevelData<FArrayBox> &state,
                     const BinaryPNFactory &background_factory, double time,
                     double dx,
                     const std::array<double, CH_SPACEDIM> &center,
                     int k_mid)
{
    std::ofstream out(path.c_str());
    if (!out)
        throw std::runtime_error("could not open " + path);
    out << "x,y,radius,rho,pressure,vx,vy,D,Sx,Sy,tau,lapse,transport_vx,transport_vy,z,vz,Sz,transport_vz\n";
    out << std::setprecision(17);
    const auto background = background_factory(time);
    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    DataIterator dit = grids.dataIterator();
    for (dit.begin(); dit.ok(); ++dit)
    {
        const Box &box = grids[dit];
        for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j)
        {
            for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i)
            {
                const IntVect iv(D_DECL(i, j, k_mid));
                const Coordinates<double> coords(iv, dx, center);
                const auto primitive = GRHD::load_primitive(state[dit], iv);
                const auto conserved = GRHD::load_conserved(state[dit], iv);
                const auto geometry = GRHD::load_fixed_background_geometry(
                    background, iv, dx, center);
                const double radius =
                    std::sqrt(coords.x * coords.x + coords.y * coords.y);
                out << coords.x << ',' << coords.y << ',' << radius << ','
                    << primitive.rho << ',' << primitive.pressure << ','
                    << primitive.velocity_U[0] << ','
                    << primitive.velocity_U[1] << ',' << conserved.D << ','
                    << conserved.S_L[0] << ',' << conserved.S_L[1] << ','
                    << conserved.tau << ',' << geometry.lapse << ','
                    << geometry.lapse * primitive.velocity_U[0] - geometry.shift_U[0] << ','
                    << geometry.lapse * primitive.velocity_U[1] - geometry.shift_U[1] << ','
                    << coords.z << ',' << primitive.velocity_U[2] << ',' << conserved.S_L[2] << ','
                    << geometry.lapse * primitive.velocity_U[2] - geometry.shift_U[2] << '\n';
            }
        }
    }
}

void write_3d_projections(const std::string &base, const LevelData<FArrayBox> &state,
                          double time, double dx,
                          const std::array<double, CH_SPACEDIM> &center,
                          const SimulationConfig &config)
{
    if (config.benchmark == "legacy" || config.num_z_cells == 1)
        return;
    std::ofstream columns(base + "_columns_" + rank_suffix() + ".csv");
    std::ofstream vertical(base + "_xz_" + rank_suffix() + ".csv");
    if (!columns || !vertical)
        throw std::runtime_error("cannot write 3D density projections");
    columns << "time,x,y,sigma,rho_midplane,z_rms,vz_rms\n" << std::setprecision(17);
    vertical << "time,x,y,z,rho,pressure,D,Sx,Sy,Sz,tau,vx,vy,vz\n" << std::setprecision(17);
    const auto &grids = state.disjointBoxLayout();
    // The driver partitions x/y only, so every local column contains all z cells.
    for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
    {
        const auto &box = grids[dit];
        for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j)
            for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i)
            {
                double sigma = 0.0, z2 = 0.0, vz2 = 0.0, midplane = 0.0;
                const Coordinates<double> column(IntVect(D_DECL(i,j,0)), dx, center);
                for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k)
                {
                    const IntVect iv(D_DECL(i,j,k));
                    const Coordinates<double> coords(iv, dx, center);
                    const auto p = GRHD::load_primitive(state[dit], iv);
                    const double weight = p.rho * dx;
                    sigma += weight;
                    z2 += weight * coords.z * coords.z;
                    vz2 += weight * p.velocity_U[2] * p.velocity_U[2];
                    if (k == config.num_z_cells/2)
                        midplane = p.rho;
                    if (j == config.num_cells/2)
                    {
                        const auto u = GRHD::load_conserved(state[dit], iv);
                        vertical << time << ',' << coords.x << ',' << coords.y << ',' << coords.z
                            << ',' << p.rho << ',' << p.pressure << ',' << u.D
                            << ',' << u.S_L[0] << ',' << u.S_L[1] << ',' << u.S_L[2] << ',' << u.tau
                            << ',' << p.velocity_U[0] << ',' << p.velocity_U[1] << ',' << p.velocity_U[2] << '\n';
                    }
                }
                columns << time << ',' << column.x << ',' << column.y << ',' << sigma << ',' << midplane
                        << ',' << std::sqrt(z2/sigma) << ',' << std::sqrt(vz2/sigma) << '\n';
            }
    }
}

std::array<unsigned char, 3> interpolate_color(double value)
{
    const std::array<std::array<int, 3>, 5> palette = {{{68, 1, 84},
                                                        {59, 82, 139},
                                                        {33, 145, 140},
                                                        {94, 201, 98},
                                                        {253, 231, 37}}};
    value = std::min(1.0, std::max(0.0, value));
    const double scaled = value * static_cast<double>(palette.size() - 1);
    int index = static_cast<int>(std::floor(scaled));
    if (index >= static_cast<int>(palette.size()) - 1)
        index = static_cast<int>(palette.size()) - 2;
    const double fraction = scaled - index;
    std::array<unsigned char, 3> color;
    for (int component = 0; component < 3; ++component)
    {
        const double channel =
            palette[index][component] +
            fraction * (palette[index + 1][component] -
                        palette[index][component]);
        color[component] = static_cast<unsigned char>(
            std::min(255.0, std::max(0.0, std::round(channel))));
    }
    return color;
}

void set_pixel(std::vector<unsigned char> &pixels, int width, int height,
               int x, int y, const std::array<unsigned char, 3> &color)
{
    if (x < 0 || x >= width || y < 0 || y >= height)
        return;
    const int offset = 3 * (y * width + x);
    pixels[offset] = color[0];
    pixels[offset + 1] = color[1];
    pixels[offset + 2] = color[2];
}

void draw_marker(std::vector<unsigned char> &pixels, int width, int height,
                 double x, double y, double dx,
                 const std::array<double, CH_SPACEDIM> &center,
                 int scale, const std::array<unsigned char, 3> &color)
{
    const int i = static_cast<int>(std::round((x + center[0]) / dx - 0.5));
    const int j = static_cast<int>(std::round((y + center[1]) / dx - 0.5));
    const int px = (i * scale) + scale / 2;
    const int py = height - 1 - ((j * scale) + scale / 2);
    const int radius = std::max(2, 2 * scale);
    for (int offset = -radius; offset <= radius; ++offset)
    {
        set_pixel(pixels, width, height, px + offset, py, color);
        set_pixel(pixels, width, height, px, py + offset, color);
    }
}

void write_density_frame_ppm(
    const std::string &frame_dir, const LevelData<FArrayBox> &state,
    const BinaryPNFactory &background_factory, double time, double dx,
    const std::array<double, CH_SPACEDIM> &center,
    const SimulationConfig &config, int frame_index)
{
    std::ostringstream snapshot_base;
    snapshot_base << frame_dir << "/frame_" << std::setw(4) << std::setfill('0') << frame_index;
    write_3d_projections(snapshot_base.str(), state, time, dx, center, config);
    const int scale = std::max(1, config.frame_pixel_scale);
    const int width = config.num_cells * scale;
    const int height = config.num_cells * scale;
    const int num_pixels = config.num_cells * config.num_cells;
    std::vector<double> local_density(num_pixels, 0.0);

    const int k_mid = config.num_z_cells / 2;
    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    DataIterator dit = grids.dataIterator();
    for (dit.begin(); dit.ok(); ++dit)
    {
        const Box &box = grids[dit];
        for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j)
        {
            for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i)
            {
                const IntVect iv(D_DECL(i, j, k_mid));
                const auto primitive = GRHD::load_primitive(state[dit], iv);
                local_density[j * config.num_cells + i] = primitive.rho;
            }
        }
    }

#ifdef CH_MPI
    std::vector<double> global_density(is_io_rank() ? num_pixels : 1, 0.0);
    MPI_Reduce(local_density.data(),
               is_io_rank() ? global_density.data() : nullptr, num_pixels,
               MPI_DOUBLE, MPI_SUM, 0, Chombo_MPI::comm);
    if (!is_io_rank())
        return;
    local_density.swap(global_density);
#else
    if (!is_io_rank())
        return;
#endif

    ensure_directory(frame_dir);
    if (config.initial_data == "minidisks" && config.num_z_cells == 1)
    {
        const std::string path = snapshot_base.str() + "_density.csv";
        const std::string temporary = path + ".tmp";
        std::ofstream density(temporary);
        density << "time,x,y,sigma\n" << std::setprecision(17);
        for (int j = 0; j < config.num_cells; ++j)
            for (int i = 0; i < config.num_cells; ++i)
            {
                const Coordinates<double> coords(IntVect(D_DECL(i,j,0)), dx, center);
                density << time << ',' << coords.x << ',' << coords.y << ','
                        << local_density[j*config.num_cells+i] << '\n';
            }
        density.close();
        if (!density || std::rename(temporary.c_str(), path.c_str()) != 0)
            throw std::runtime_error("could not finalize density snapshot " + path);
    }
    std::vector<unsigned char> pixels(3 * width * height, 0);
    const double log_min = std::log10(config.rho_floor);
    const double density_unit = config.benchmark != "legacy" && config.num_z_cells != 1 ?
        config.rho_peak / config.separation : config.rho_peak;
    const double log_max = std::log10(density_unit);
    const double log_span = std::max(1.0e-300, log_max - log_min);
    for (int j = 0; j < config.num_cells; ++j)
    {
        for (int i = 0; i < config.num_cells; ++i)
        {
            const double rho = local_density[j * config.num_cells + i];
            const double value =
                (std::log10(std::max(config.rho_floor, rho)) - log_min) /
                log_span;
            const auto color = interpolate_color(value);
            const int x0 = i * scale;
            const int y0 = height - (j + 1) * scale;
            for (int py = y0; py < y0 + scale; ++py)
            {
                for (int px = x0; px < x0 + scale; ++px)
                    set_pixel(pixels, width, height, px, py, color);
            }
        }
    }

    const BinaryState binary = make_binary_state(config, time);
    const std::array<unsigned char, 3> white = {{255, 255, 255}};
    draw_marker(pixels, width, height, binary.position[0][0],
                binary.position[0][1], dx, center, scale, white);
    draw_marker(pixels, width, height, binary.position[1][0],
                binary.position[1][1], dx, center, scale, white);

    std::ostringstream path;
    path << frame_dir << "/frame_" << std::setw(4) << std::setfill('0')
         << frame_index << ".ppm";
    std::ofstream out(path.str().c_str(), std::ios::binary);
    if (!out)
        throw std::runtime_error("could not open " + path.str());
    out << "P6\n" << width << ' ' << height << "\n255\n";
    out.write(reinterpret_cast<const char *>(pixels.data()),
              static_cast<std::streamsize>(pixels.size()));
    (void)background_factory;
}

struct RestartData
{
    double time = 0.0;
    double next_output_time = 0.0;
    double next_checkpoint_time = 0.0;
    int steps = 0;
    int frame_index = 0;
    Diagnostics initial_diagnostics;
    GRHD::AtmosphereResetDiagnostics recovery_totals;
};

std::string config_signature(const SimulationConfig &config)
{
    std::ostringstream out;
    out << (config.benchmark != "legacy" && config.num_z_cells != 1 ?
                "kitp_3d_v2 " : "kitp_thermal_v2 ")
        << std::setprecision(17) << config.num_cells << ' '
        << config.num_z_cells << ' ' << config.num_ghosts << ' '
        << config.domain_length << ' ' << config.output_interval << ' '
        << config.cfl << ' ' << config.max_dt << ' ' << config.mass_1 << ' '
        << config.mass_2 << ' ' << config.separation << ' '
        << config.binary_phase << ' ' << config.binary_time << ' '
        << config.binary_angular_velocity << ' ' << config.softening_radius
        << ' ' << config.metric_time_derivative_step << ' ' << config.mach
        << ' ' << config.aspect_ratio << ' ' << config.cavity_radius_factor
        << ' ' << config.cavity_delta << ' ' << config.outer_cutoff_radius
        << ' ' << config.rho_peak << ' ' << config.rho_floor << ' '
        << config.pressure_floor << ' ' << config.max_velocity_squared << ' '
        << config.limiter_theta << ' ' << config.use_reconstruction << ' '
        << config.use_static_metric_sources << ' '
        << config.use_metric_volume_time_sources << ' '
        << config.alpha_viscosity << ' ' << config.viscosity_beta << ' '
        << config.sink_size << ' ' << config.sink_rate << ' '
        << config.sink_shape << ' ' << config.benchmark << ' '
        << config.local_isothermal << ' ' << config.normalize_vertical_density << ' '
        << config.pressure_divisor << ' ' << config.kinematic_viscosity;
    // Preserve existing KITP signatures byte-for-byte; new initial data is distinct.
    if (config.initial_data != "kitp")
        out << (config.num_z_cells == 1 ? " sailfish_minidisks_v2_diode " :
                " sailfish_minidisks_3d_v1 ") << config.minidisk_inner_radius_in_a << ' '
            << config.minidisk_outer_radius_in_a << ' ' << config.minidisk_density
            << ' ' << config.minidisk_atmosphere;
    return out.str();
}

template <class value_t>
void write_binary_value(std::ostream &out, const value_t &value)
{
    out.write(reinterpret_cast<const char *>(&value), sizeof(value_t));
}

template <class value_t>
value_t read_binary_value(std::istream &in)
{
    value_t value;
    in.read(reinterpret_cast<char *>(&value), sizeof(value_t));
    if (!in)
        throw std::runtime_error("checkpoint ended unexpectedly");
    return value;
}

void write_checkpoint_diagnostics(std::ostream &out,
                                  const Diagnostics &diagnostics)
{
    write_binary_value(out, diagnostics.mass);
    write_binary_value(out, diagnostics.disk_mass);
    write_binary_value(out, diagnostics.tau);
    write_binary_value(out, diagnostics.max_rho);
    write_binary_value(out, diagnostics.max_pressure);
    write_binary_value(out, diagnostics.max_velocity);
    write_binary_value(out, diagnostics.max_lorentz_factor);
    write_binary_value(out,
                       static_cast<std::uint64_t>(
                           diagnostics.failed_recoveries));
    write_binary_value(out,
                       static_cast<std::uint64_t>(
                           diagnostics.floored_primitives));
    write_binary_value(out,
                       static_cast<std::uint64_t>(
                           diagnostics.conserved_resets));
}

Diagnostics read_checkpoint_diagnostics(std::istream &in)
{
    Diagnostics diagnostics;
    diagnostics.mass = read_binary_value<double>(in);
    diagnostics.disk_mass = read_binary_value<double>(in);
    diagnostics.tau = read_binary_value<double>(in);
    diagnostics.max_rho = read_binary_value<double>(in);
    diagnostics.max_pressure = read_binary_value<double>(in);
    diagnostics.max_velocity = read_binary_value<double>(in);
    diagnostics.max_lorentz_factor = read_binary_value<double>(in);
    diagnostics.failed_recoveries =
        static_cast<long long>(read_binary_value<std::uint64_t>(in));
    diagnostics.floored_primitives =
        static_cast<long long>(read_binary_value<std::uint64_t>(in));
    diagnostics.conserved_resets =
        static_cast<long long>(read_binary_value<std::uint64_t>(in));
    return diagnostics;
}

struct CheckpointFileHeader
{
    RestartData restart;
    std::uint64_t value_count = 0;
    std::streampos state_offset;
};

CheckpointFileHeader read_checkpoint_header(
    std::istream &in, const SimulationConfig &config)
{
    char magic[8];
    in.read(magic, sizeof(magic));
    const std::string expected_magic("KITPCHK1", 8);
    if (!in || std::string(magic, sizeof(magic)) != expected_magic)
        throw std::runtime_error("not a KITP checkpoint");

    const std::uint32_t version =
        read_binary_value<std::uint32_t>(in);
    const std::int32_t num_components =
        read_binary_value<std::int32_t>(in);
    const std::int32_t num_cells = read_binary_value<std::int32_t>(in);
    const std::int32_t num_z_cells =
        read_binary_value<std::int32_t>(in);
    const std::int32_t num_ghosts =
        read_binary_value<std::int32_t>(in);
    if (version != 1 || num_components != NUM_VARS)
        throw std::runtime_error("unsupported KITP checkpoint format");
    if (num_cells != config.num_cells ||
        num_z_cells != config.num_z_cells ||
        num_ghosts != config.num_ghosts)
        throw std::runtime_error(
            "checkpoint grid does not match this run");

    CheckpointFileHeader header;
    header.restart.steps = read_binary_value<std::int32_t>(in);
    header.restart.frame_index = read_binary_value<std::int32_t>(in);
    header.restart.time = read_binary_value<double>(in);
    header.restart.next_output_time = read_binary_value<double>(in);
    header.restart.next_checkpoint_time = read_binary_value<double>(in);
    header.restart.recovery_totals.num_cells =
        static_cast<long long>(read_binary_value<std::uint64_t>(in));
    header.restart.recovery_totals.num_failed_recoveries =
        static_cast<long long>(read_binary_value<std::uint64_t>(in));
    header.restart.recovery_totals.num_floored_primitives =
        static_cast<long long>(read_binary_value<std::uint64_t>(in));
    header.restart.recovery_totals.num_conserved_resets =
        static_cast<long long>(read_binary_value<std::uint64_t>(in));
    header.restart.initial_diagnostics =
        read_checkpoint_diagnostics(in);

    const std::uint64_t signature_size =
        read_binary_value<std::uint64_t>(in);
    if (signature_size > 16384)
        throw std::runtime_error("invalid checkpoint configuration signature");
    std::string signature(static_cast<std::size_t>(signature_size), '\0');
    in.read(&signature[0],
            static_cast<std::streamsize>(signature.size()));
    if (!in || signature != config_signature(config))
        throw std::runtime_error(
            "checkpoint configuration does not match this run");

    header.value_count = read_binary_value<std::uint64_t>(in);
    header.state_offset = in.tellg();
    return header;
}

std::size_t checkpoint_value_index(
    const IntVect &iv, int component, const Box &storage_box)
{
    const std::size_t nx = storage_box.size(0);
    const std::size_t ny = storage_box.size(1);
    const std::size_t i = iv[0] - storage_box.smallEnd(0);
    const std::size_t j = iv[1] - storage_box.smallEnd(1);
    const std::size_t k = iv[2] - storage_box.smallEnd(2);
    return (((k * ny + j) * nx + i) * NUM_VARS +
            static_cast<std::size_t>(component));
}

Box checkpoint_storage_box(const SimulationConfig &config)
{
    Box box = make_domain_box(config);
    box.grow(config.num_ghosts);
    return box;
}

std::uint64_t checkpoint_value_count(const Box &storage_box)
{
    std::uint64_t count = NUM_VARS;
    FOR(dir)
    {
        count *= static_cast<std::uint64_t>(storage_box.size(dir));
    }
    return count;
}

std::string checkpoint_path(const std::string &checkpoint_dir, int steps)
{
    std::ostringstream path;
    path << checkpoint_dir << "/checkpoint_step_" << std::setw(8)
         << std::setfill('0') << steps << ".bin";
    return path.str();
}

void write_checkpoint(
    const std::string &path, const LevelData<FArrayBox> &state,
    const SimulationConfig &config, double time, int steps, int frame_index,
    double next_output_time, double next_checkpoint_time,
    const Diagnostics &initial_diagnostics,
    const GRHD::AtmosphereResetDiagnostics &recovery_totals)
{
    const Box domain_box = make_domain_box(config);
    const Box storage_box = checkpoint_storage_box(config);
    const std::uint64_t count64 = checkpoint_value_count(storage_box);
    const std::uint64_t plane_count64 = count64 / storage_box.size(2);
    if (plane_count64 > static_cast<std::uint64_t>(
                      std::numeric_limits<int>::max()))
        throw std::runtime_error("checkpoint plane is too large for MPI reduction");
    const int count = static_cast<int>(plane_count64);

    std::vector<double> local_state(static_cast<std::size_t>(count), 0.0);
    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    std::vector<double> global_state(
        is_io_rank() ? static_cast<std::size_t>(count) : 1, 0.0);

    int write_ok = 1;
    std::string write_error;
    const std::string temporary_path = path + ".tmp";
    std::ofstream out;
    if (is_io_rank())
    {
        try
        {
            out.open(temporary_path.c_str(), std::ios::binary | std::ios::trunc);
            if (!out)
                throw std::runtime_error(
                    "could not create checkpoint " + temporary_path);
            out.write("KITPCHK1", 8);
            write_binary_value(out, static_cast<std::uint32_t>(1));
            write_binary_value(out,
                               static_cast<std::int32_t>(NUM_VARS));
            write_binary_value(
                out, static_cast<std::int32_t>(config.num_cells));
            write_binary_value(
                out, static_cast<std::int32_t>(config.num_z_cells));
            write_binary_value(
                out, static_cast<std::int32_t>(config.num_ghosts));
            write_binary_value(out, static_cast<std::int32_t>(steps));
            write_binary_value(out, static_cast<std::int32_t>(frame_index));
            write_binary_value(out, time);
            write_binary_value(out, next_output_time);
            write_binary_value(out, next_checkpoint_time);
            write_binary_value(
                out, static_cast<std::uint64_t>(recovery_totals.num_cells));
            write_binary_value(
                out, static_cast<std::uint64_t>(
                         recovery_totals.num_failed_recoveries));
            write_binary_value(
                out, static_cast<std::uint64_t>(
                         recovery_totals.num_floored_primitives));
            write_binary_value(
                out, static_cast<std::uint64_t>(
                         recovery_totals.num_conserved_resets));
            write_checkpoint_diagnostics(out, initial_diagnostics);
            const std::string signature = config_signature(config);
            write_binary_value(
                out, static_cast<std::uint64_t>(signature.size()));
            out.write(signature.data(),
                      static_cast<std::streamsize>(signature.size()));
            write_binary_value(out, count64);
            if (!out)
                throw std::runtime_error("failed while writing checkpoint header");
        }
        catch (const std::exception &error)
        {
            write_ok = 0;
            write_error = error.what();
        }
    }
#ifdef CH_MPI
    MPI_Bcast(&write_ok, 1, MPI_INT, 0, Chombo_MPI::comm);
#endif
    if (!write_ok)
        throw std::runtime_error(
            is_io_rank() ? write_error : "checkpoint write failed on rank 0");

    // Keep the original on-disk ordering, buffering only one global z plane.
    for (int k = storage_box.smallEnd(2); k <= storage_box.bigEnd(2); ++k)
    {
        const Box plane_box(IntVect(D_DECL(storage_box.smallEnd(0), storage_box.smallEnd(1), k)),
                            IntVect(D_DECL(storage_box.bigEnd(0), storage_box.bigEnd(1), k)));
        std::fill(local_state.begin(), local_state.end(), 0.0);
        for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
        {
            const Box piece = state[dit].box() & plane_box;
            for (BoxIterator bit(piece); bit.ok(); ++bit)
            {
                const IntVect iv = bit();
                IntVect owner_iv = iv;
                FOR(dir)
                    owner_iv[dir] = std::max(domain_box.smallEnd(dir),
                                            std::min(domain_box.bigEnd(dir), owner_iv[dir]));
                if (!grids[dit].contains(owner_iv))
                    continue;
                for (int component = 0; component < NUM_VARS; ++component)
                    local_state[checkpoint_value_index(iv, component, plane_box)] =
                        state[dit](iv, component);
            }
        }
#ifdef CH_MPI
        MPI_Reduce(local_state.data(), is_io_rank() ? global_state.data() : nullptr,
                   count, MPI_DOUBLE, MPI_SUM, 0, Chombo_MPI::comm);
#else
        global_state.swap(local_state);
#endif
        if (is_io_rank())
            out.write(reinterpret_cast<const char *>(global_state.data()),
                      static_cast<std::streamsize>(plane_count64 * sizeof(double)));
    }
    if (is_io_rank())
    {
        out.close();
        if (!out)
        {
            write_ok = 0;
            write_error = "failed while writing checkpoint " + temporary_path;
        }
        else if (std::rename(temporary_path.c_str(), path.c_str()) != 0)
        {
            write_ok = 0;
            write_error = "could not finalize checkpoint " + path;
        }
    }
#ifdef CH_MPI
    MPI_Bcast(&write_ok, 1, MPI_INT, 0, Chombo_MPI::comm);
#endif
    if (!write_ok)
        throw std::runtime_error(is_io_rank() ? write_error : "checkpoint write failed on rank 0");
}

RestartData read_checkpoint_metadata(const std::string &path,
                                     const SimulationConfig &config)
{
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in)
        throw std::runtime_error("could not open checkpoint " + path);
    return read_checkpoint_header(in, config).restart;
}

void read_checkpoint_state(const std::string &path,
                           LevelData<FArrayBox> &state,
                           const SimulationConfig &config)
{
    const Box storage_box = checkpoint_storage_box(config);
    const std::uint64_t expected_count =
        checkpoint_value_count(storage_box);
    const std::uint64_t plane_count = expected_count / storage_box.size(2);
    if (plane_count > static_cast<std::uint64_t>(
                             std::numeric_limits<int>::max()))
        throw std::runtime_error("checkpoint plane is too large for MPI broadcast");

    std::vector<double> global_state(
        static_cast<std::size_t>(plane_count), 0.0);
    int read_ok = 1;
    std::string read_error;
    std::ifstream in;
    if (is_io_rank())
    {
        try
        {
            in.open(path.c_str(), std::ios::binary);
            if (!in)
                throw std::runtime_error(
                    "could not reopen checkpoint " + path);
            const CheckpointFileHeader header =
                read_checkpoint_header(in, config);
            if (header.value_count != expected_count)
                throw std::runtime_error(
                    "checkpoint state size does not match the grid");
        }
        catch (const std::exception &error)
        {
            read_ok = 0;
            read_error = error.what();
        }
    }
#ifdef CH_MPI
    MPI_Bcast(&read_ok, 1, MPI_INT, 0, Chombo_MPI::comm);
#endif
    if (!read_ok)
        throw std::runtime_error(
            is_io_rank() ? read_error : "checkpoint read failed on rank 0");
    const DisjointBoxLayout &grids = state.disjointBoxLayout();
    for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
        if (!storage_box.contains(state[dit].box()))
            throw std::runtime_error("state ghost box exceeds checkpoint storage");
    for (int k = storage_box.smallEnd(2); k <= storage_box.bigEnd(2); ++k)
    {
        const Box plane_box(IntVect(D_DECL(storage_box.smallEnd(0), storage_box.smallEnd(1), k)),
                            IntVect(D_DECL(storage_box.bigEnd(0), storage_box.bigEnd(1), k)));
        if (is_io_rank())
        {
            in.read(reinterpret_cast<char *>(global_state.data()),
                    static_cast<std::streamsize>(plane_count * sizeof(double)));
            read_ok = static_cast<bool>(in);
        }
#ifdef CH_MPI
        MPI_Bcast(&read_ok, 1, MPI_INT, 0, Chombo_MPI::comm);
#endif
        if (!read_ok)
            throw std::runtime_error("checkpoint state data is incomplete");
#ifdef CH_MPI
        MPI_Bcast(global_state.data(), static_cast<int>(plane_count), MPI_DOUBLE, 0, Chombo_MPI::comm);
#endif
        for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
        {
            const Box piece = state[dit].box() & plane_box;
            for (BoxIterator bit(piece); bit.ok(); ++bit)
                for (int component = 0; component < NUM_VARS; ++component)
                    state[dit](bit(), component) =
                        global_state[checkpoint_value_index(bit(), component, plane_box)];
        }
    }
}

bool file_exists(const std::string &path)
{
    struct stat info;
    return stat(path.c_str(), &info) == 0;
}

void write_summary(const std::string &path, const SimulationConfig &config,
                   int num_boxes, int num_ranks,
                   const Diagnostics &initial_diagnostics,
                   const Diagnostics &final_diagnostics, double final_time,
                   int steps, double dx)
{
    std::ofstream out(path.c_str());
    if (!out)
        throw std::runtime_error("could not open " + path);
    out << std::setprecision(17);
    out << "driver GRHDLevelDataBinaryPNKITPDisk\n";
    out << "benchmark " << config.benchmark << '\n';
    out << "initial_data " << config.initial_data << '\n';
    if (config.initial_data == "minidisks")
    {
        out << "minidisk_inner_radius_in_a " << config.minidisk_inner_radius_in_a << '\n';
        out << "minidisk_outer_radius_in_a " << config.minidisk_outer_radius_in_a << '\n';
        out << "minidisk_density " << config.minidisk_density << '\n';
        out << "minidisk_atmosphere " << config.minidisk_atmosphere << '\n';
        out << "initial_pressure " << (config.num_z_cells == 1 ?
            "host_only_in_disks_binary_in_atmosphere" : "binary_potential_isothermal") << '\n';
        if (config.num_z_cells > 1)
            out << "minidisk_atmosphere_volume_density " << config.minidisk_atmosphere/(config.num_z_cells*dx) << '\n';
        out << "planar_boundary no_inflow_numerical_flux\n";
    }
    out << "local_isothermal " << config.local_isothermal << '\n';
    out << "pressure_divisor " << config.pressure_divisor << '\n';
    out << "normalize_vertical_density " << config.normalize_vertical_density << '\n';
    out << "compactness " << total_mass(config) / config.separation << '\n';
    out << "binary_period " << 2.0 * std::acos(-1.0) / binary_angular_velocity(config) << '\n';
    out << "final_orbits " << final_time * binary_angular_velocity(config) / (2.0 * std::acos(-1.0)) << '\n';
    out << "dx_in_a " << dx / config.separation << '\n';
    out << "nu_in_binary_units " << config.kinematic_viscosity /
        (config.separation * config.separation * binary_angular_velocity(config)) << '\n';
    out << "sink_radius_in_a " << config.sink_size * config.mass_1 / config.separation << '\n';
    out << "sink_rate_in_omega " << config.sink_rate / binary_angular_velocity(config) << '\n';
    out << "method fixed_grdzhadzha_circular_binary_pn_leveldata_kitp_circumbinary_disk_muscl_hlle_ssprk2\n";
    out << "num_cells " << config.num_cells << '\n';
    out << "num_z_cells " << config.num_z_cells << '\n';
    out << "z_domain_length " << config.num_z_cells * dx << '\n';
    out << "z_domain_in_a " << config.num_z_cells * dx / config.separation << '\n';
    out << "state_components " << NUM_VARS << '\n';
    out << "checkpoint_io streamed_z_planes\n";
    if (config.benchmark != "legacy" && config.num_z_cells != 1)
    {
        out << "vertical_profile " << (config.initial_data == "minidisks" ?
            "local_binary_gravity_cell_averaged_gaussian_plus_uniform_atmosphere" :
            "pressure_matched_cell_averaged_gaussian_normalized_to_box") << '\n';
        out << "vertical_boundary no_inflow_numerical_flux\n";
        out << "vertical_flux_diagnostic reconstructed_face\n";
        out << "viscous_face_density harmonic\n";
        out << "viscous_cfl 0.04\n";
        if (config.initial_data == "minidisks")
            out << "initial_scale_height_rule sqrt_binary_midplane_temperature_over_vertical_frequency_squared\n";
        else
            out << "initial_effective_aspect_ratio " << config.aspect_ratio / std::sqrt(config.pressure_divisor) << '\n';
        out << "rho_unit " << config.rho_peak / config.separation << '\n';
        out << "recovery_tolerance " << make_recovery_options(config).tolerance << '\n';
        out << "density_scaled_recovery_tolerance 1\n";
        if (config.initial_data != "minidisks")
            out << "cavity_scale_height_cells " << config.aspect_ratio * config.cavity_radius_factor * config.separation / (dx * std::sqrt(config.pressure_divisor)) << '\n';
    }
    out << "num_boxes " << num_boxes << '\n';
    out << "mpi_ranks " << num_ranks << '\n';
    out << "slice_output "
        << ((num_ranks == 1) ? "single_file" : "rank_local_files") << '\n';
    out << "dx " << dx << '\n';
    out << "domain_length " << config.domain_length << '\n';
    out << "final_time " << final_time << '\n';
    out << "max_dt " << config.max_dt << '\n';
    out << "checkpoint_interval " << config.checkpoint_interval << '\n';
    out << "restart_file "
        << (config.restart_file.empty() ? "none" : config.restart_file)
        << '\n';
    out << "steps " << steps << '\n';
    out << "mass_1 " << config.mass_1 << '\n';
    out << "mass_2 " << config.mass_2 << '\n';
    out << "separation " << config.separation << '\n';
    out << "binary_phase " << config.binary_phase << '\n';
    out << "binary_time " << config.binary_time << '\n';
    out << "final_binary_time " << config.binary_time + final_time << '\n';
    out << "binary_angular_velocity " << binary_angular_velocity(config)
        << '\n';
    out << "softening_radius " << config.softening_radius << '\n';
    out << "mach " << config.mach << '\n';
    out << "aspect_ratio " << config.aspect_ratio << '\n';
    out << "cavity_radius "
        << config.cavity_radius_factor * config.separation << '\n';
    out << "cavity_delta " << config.cavity_delta << '\n';
    out << "outer_cutoff_radius " << config.outer_cutoff_radius << '\n';
    out << "rho_peak " << config.rho_peak << '\n';
    out << "rho_floor " << config.rho_floor << '\n';
    out << "pressure_floor " << config.pressure_floor << '\n';
    out << "alpha_viscosity " << config.alpha_viscosity << '\n';
    out << "viscosity_beta " << config.viscosity_beta << '\n';
    out << "sink_size " << config.sink_size << '\n';
    out << "sink_rate " << config.sink_rate << '\n';
    out << "sink_shape " << config.sink_shape << '\n';
    out << "sink_update exact_exponential_operator_split" << '\n';
    out << "initial_mass " << initial_diagnostics.mass << '\n';
    out << "final_mass " << final_diagnostics.mass << '\n';
    out << "relative_mass_change "
        << (final_diagnostics.mass - initial_diagnostics.mass) /
               initial_diagnostics.mass
        << '\n';
    out << "initial_disk_mass " << initial_diagnostics.disk_mass << '\n';
    out << "final_disk_mass " << final_diagnostics.disk_mass << '\n';
    out << "relative_disk_mass_change "
        << (final_diagnostics.disk_mass - initial_diagnostics.disk_mass) /
               initial_diagnostics.disk_mass
        << '\n';
    out << "max_rho " << final_diagnostics.max_rho << '\n';
    out << "max_pressure " << final_diagnostics.max_pressure << '\n';
    out << "max_velocity " << final_diagnostics.max_velocity << '\n';
    out << "max_lorentz_factor " << final_diagnostics.max_lorentz_factor
        << '\n';
    out << "failed_recoveries " << final_diagnostics.failed_recoveries
        << '\n';
    out << "floored_primitives " << final_diagnostics.floored_primitives
        << '\n';
    out << "conserved_resets " << final_diagnostics.conserved_resets << '\n';
}

} // namespace

#ifndef KITP_DRIVER_TEST
int main(int argc, char *argv[])
{
#ifdef CH_MPI
    MPI_Init(&argc, &argv);
#endif
    auto finish = [](int code) {
#ifdef CH_MPI
        MPI_Finalize();
#endif
        return code;
    };

    try
    {
        const SimulationConfig config = make_config_from_args(argc, argv);
        const IdealGasEOS eos(5.0 / 3.0);
        const double dx = config.domain_length / config.num_cells;
        const Box domain_box = make_domain_box(config);
        const ProblemDomain domain(domain_box);
        const bool restarting = !config.restart_file.empty();

        RestartData restart;
        DisjointBoxLayout grids;
        if (restarting)
        {
            restart = read_checkpoint_metadata(config.restart_file, config);
            grids = make_xy_tiled_layout(domain_box);
            if (restart.time > config.final_time + 1.0e-14)
                throw std::runtime_error(
                    "final_time precedes the checkpoint time");
        }
        else
            grids = make_xy_tiled_layout(domain_box);

        LevelData<FArrayBox> state(grids, NUM_VARS,
                                   config.num_ghosts * IntVect::Unit);
        const auto center = make_center(config, dx);
        const auto background_factory = make_background_factory(config, dx);
        const auto atmosphere = make_atmosphere_options(config);
        Tensor<1, double> inverse_dx_U;
        FOR(dir) { inverse_dx_U[dir] = 1.0 / dx; }
        if (config.num_z_cells == 1)
            inverse_dx_U[2] = 0.0;

        KitpOperator level_operator(eos, background_factory, dx, center, config);

        double time = restarting ? restart.time : 0.0;
        int steps = restarting ? restart.steps : 0;
        int frame_index = restarting ? restart.frame_index : 1;
        double next_output_time =
            restarting ? restart.next_output_time : config.output_interval;
        double next_checkpoint_time =
            restarting ? restart.next_checkpoint_time
                       : config.checkpoint_interval;
        GRHD::AtmosphereResetDiagnostics recovery_totals =
            restarting ? restart.recovery_totals
                       : GRHD::AtmosphereResetDiagnostics();

        if (restarting)
            read_checkpoint_state(config.restart_file, state, config);
        else
        {
            fill_kitp_level_data(state, background_factory, eos, time, dx,
                                 center, config, atmosphere);
            recovery_totals.add(
                level_operator.recover_primitives(state, time));
        }
        // Export the actual Sailfish minidisk initial pressure before the first
        // evolution step applies the usual binary-potential isothermal reset.
        if (restarting || config.initial_data != "minidisks" || config.num_z_cells > 1)
            apply_kitp_thermal_reset(state, time, dx, center, config, eos);

        const std::string out_dir =
            config.output_dir.empty() ? default_output_dir()
                                      : config.output_dir;
        const std::string checkpoint_dir = out_dir + "/checkpoints";
        if (is_io_rank())
        {
            ensure_directory(out_dir);
            ensure_directory(out_dir + "/leveldata_binary_pn_kitp_disk_frames");
            ensure_directory(checkpoint_dir);
        }
        synchronize_ranks();
        const std::string base = out_dir + "/leveldata_binary_pn_kitp_disk";
        const std::string frame_dir =
            out_dir + "/leveldata_binary_pn_kitp_disk_frames";
        const std::string diagnostics_path = base + "_diagnostics.csv";
        const std::string benchmark_diagnostics_path = base + "_benchmark_diagnostics.csv";
        write_benchmark_diagnostics(benchmark_diagnostics_path, state, time, dx,
                                    center, config, restarting && file_exists(benchmark_diagnostics_path));
        if (!restarting)
        {
            write_slice_csv(base + "_initial_slice_" + rank_suffix() + ".csv",
                            state, background_factory, time, dx, center,
                            config.num_z_cells / 2);
            write_3d_projections(base + "_initial", state, time, dx, center, config);
        }

        const bool append_existing_diagnostics =
            restarting && file_exists(diagnostics_path);
        std::ofstream diagnostics_csv;
        if (is_io_rank())
        {
            const std::ios_base::openmode mode =
                append_existing_diagnostics ? std::ios::app : std::ios::out;
            diagnostics_csv.open(diagnostics_path.c_str(), mode);
            if (!diagnostics_csv)
                throw std::runtime_error("could not open diagnostics CSV");
            if (!append_existing_diagnostics)
                diagnostics_csv
                    << "step,time,mass,disk_mass,tau,max_rho,max_pressure,"
                       "max_velocity,max_lorentz_factor,failed_recoveries,"
                       "floored_primitives,conserved_resets\n";
        }

        Diagnostics initial_diagnostics;
        if (restarting)
            initial_diagnostics = restart.initial_diagnostics;
        else
            initial_diagnostics = compute_diagnostics(
                state, background_factory, time, dx, center, atmosphere,
                recovery_totals);

        double last_diagnostics_time = -1.0;
        if (!append_existing_diagnostics)
        {
            const Diagnostics diagnostics = compute_diagnostics(
                state, background_factory, time, dx, center, atmosphere,
                recovery_totals);
            if (is_io_rank())
                append_diagnostics(diagnostics_csv, steps, time, diagnostics);
            last_diagnostics_time = time;
        }
        if (!restarting && config.write_density_frames)
            write_density_frame_ppm(frame_dir, state, background_factory, time,
                                    dx, center, config, 0);

        int last_checkpoint_step = restarting ? steps : -1;
        auto write_scheduled_output = [&]() {
            write_benchmark_diagnostics(benchmark_diagnostics_path, state, time, dx,
                                        center, config, true);
            const Diagnostics diagnostics = compute_diagnostics(
                state, background_factory, time, dx, center, atmosphere,
                recovery_totals);
            if (is_io_rank())
                append_diagnostics(diagnostics_csv, steps, time, diagnostics);
            if (config.write_density_frames)
            {
                write_density_frame_ppm(frame_dir, state, background_factory,
                                        time, dx, center, config,
                                        frame_index);
                ++frame_index;
            }
            last_diagnostics_time = time;
            if (is_io_rank())
                std::cout << "step=" << steps << " orbits=" <<
                    time * binary_angular_velocity(config) / (2.0*std::acos(-1.0)) << std::endl;
            do
            {
                next_output_time += config.output_interval;
            } while (next_output_time <= time + 1.0e-12);
        };
        auto write_scheduled_checkpoint = [&]() {
            do
            {
                next_checkpoint_time += config.checkpoint_interval;
            } while (next_checkpoint_time <= time + 1.0e-12);
            const std::string path = checkpoint_path(checkpoint_dir, steps);
            write_checkpoint(path, state, config, time, steps, frame_index,
                             next_output_time, next_checkpoint_time,
                             initial_diagnostics, recovery_totals);
            last_checkpoint_step = steps;
            if (is_io_rank())
                std::cout << "Wrote checkpoint " << path << " at t=" << time
                          << std::endl;
        };

        while (time < config.final_time - 1.0e-14)
        {
            recovery_totals.add(
                level_operator.recover_primitives(state, time));
            apply_kitp_thermal_reset(state, time, dx, center, config, eos);
            const double stable_dt = level_operator.compute_stable_dt(
                state, domain_box, inverse_dx_U, config.cfl, time);
            if (!std::isfinite(stable_dt) || stable_dt <= 0.0)
                throw std::runtime_error("stable dt became invalid");

            double dt = std::min(std::min(stable_dt, config.max_dt),
                                 config.final_time - time);
            if (config.kinematic_viscosity > 0.0)
                dt = std::min(dt, kitp_viscous_timestep(dx, config));
            if (next_output_time > time + 1.0e-14)
                dt = std::min(dt, next_output_time - time);
            if (next_checkpoint_time > time + 1.0e-14)
                dt = std::min(dt, next_checkpoint_time - time);
            if (dt <= 1.0e-14)
            {
                bool handled_event = false;
                if (time >= next_output_time - 1.0e-12)
                {
                    write_scheduled_output();
                    handled_event = true;
                }
                if (time >= next_checkpoint_time - 1.0e-12)
                {
                    write_scheduled_checkpoint();
                    handled_event = true;
                }
                if (!handled_event)
                    throw std::runtime_error(
                        "timestep underflow away from an output event");
                continue;
            }

            advance_kitp_ssprk2(level_operator, state, domain, inverse_dx_U,
                                time, dt, dx, center, config, eos,
                                atmosphere, recovery_totals);
            time += dt;
            ++steps;
            recovery_totals.add(
                level_operator.recover_primitives(state, time));
            apply_kitp_thermal_reset(state, time, dx, center, config, eos);
            if (!leveldata_state_is_finite(state))
                throw std::runtime_error("state became non-finite");

            if (time >= next_output_time - 1.0e-12)
                write_scheduled_output();
            if (time >= next_checkpoint_time - 1.0e-12)
                write_scheduled_checkpoint();
        }

        // Include the true endpoint even when cadence accumulation misses it.
        if (config.initial_data == "minidisks" && config.write_density_frames &&
            time > last_diagnostics_time + 1.0e-14)
            write_scheduled_output();
        const Diagnostics final_diagnostics = compute_diagnostics(
            state, background_factory, time, dx, center, atmosphere,
            recovery_totals);
        if (std::abs(last_diagnostics_time - time) > 1.0e-12)
            write_benchmark_diagnostics(benchmark_diagnostics_path, state, time, dx,
                                        center, config, true);
        if (std::abs(last_diagnostics_time - time) > 1.0e-12 &&
            is_io_rank())
            append_diagnostics(diagnostics_csv, steps, time,
                               final_diagnostics);

        if (last_checkpoint_step != steps)
        {
            const std::string path = checkpoint_path(checkpoint_dir, steps);
            write_checkpoint(path, state, config, time, steps, frame_index,
                             next_output_time, next_checkpoint_time,
                             initial_diagnostics, recovery_totals);
            last_checkpoint_step = steps;
            if (is_io_rank())
                std::cout << "Wrote final checkpoint " << path << " at t="
                          << time << std::endl;
        }

        if (is_io_rank())
        {
            diagnostics_csv.close();
            write_summary(base + "_summary.txt", config, grids.size(),
                          mpi_size(), initial_diagnostics, final_diagnostics,
                          time, steps, dx);
        }

        write_slice_csv(final_slice_path(base), state, background_factory,
                        time, dx, center, config.num_z_cells / 2);
        write_3d_projections(base + "_final", state, time, dx, center, config);
        if (config.benchmark != "legacy" && config.num_z_cells != 1)
        {
            double changes[2] = {level_operator.added_D, level_operator.removed_D};
            double max_D = level_operator.max_changed_D;
#ifdef CH_MPI
            MPI_Allreduce(MPI_IN_PLACE, changes, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &max_D, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
            if (is_io_rank())
            {
                std::ofstream audit(base + "_floor_audit.txt");
                if (!audit) throw std::runtime_error("could not write floor audit");
                audit << std::setprecision(17)
                      << "scope since_process_start_including_RK_stages\n"
                      << "added_mass " << changes[0]*dx*dx*dx << '\n'
                      << "removed_mass " << changes[1]*dx*dx*dx << '\n'
                      << "added_mass_fraction " << changes[0]*dx*dx*dx/initial_diagnostics.mass << '\n'
                      << "max_changed_D_in_floor_units " << max_D/config.rho_floor << '\n';
            }
        }
        synchronize_ranks();

        if (!std::isfinite(final_diagnostics.max_rho) ||
            final_diagnostics.max_rho <= config.rho_floor)
            throw std::runtime_error("KITP disk density became invalid");
        // Isolated minidisks can drain through sinks and open boundaries.
        if (config.initial_data != "minidisks" && final_diagnostics.disk_mass <
            0.25 * initial_diagnostics.disk_mass)
            throw std::runtime_error("KITP disk lost too much mass");
        if (final_diagnostics.max_velocity >
            std::sqrt(config.max_velocity_squared) * 1.001)
            throw std::runtime_error("velocity cap was violated");

        if (is_io_rank())
        {
            std::cout << "GRHD LevelData binary PN KITP disk passed...\n"
                      << "  cells: " << config.num_cells << "^2 x "
                      << config.num_z_cells << "\n"
                      << "  boxes: " << grids.size() << "\n"
                      << "  mpi ranks: " << mpi_size() << "\n"
                      << "  steps: " << steps << "\n"
                      << "  final time: " << time << "\n"
                      << "  initial disk mass: "
                      << initial_diagnostics.disk_mass << "\n"
                      << "  final disk mass: " << final_diagnostics.disk_mass
                      << "\n"
                      << "  max rho: " << final_diagnostics.max_rho << "\n"
                      << "  max velocity: "
                      << final_diagnostics.max_velocity << "\n"
                      << "  conserved resets: "
                      << final_diagnostics.conserved_resets << "\n"
                      << "  wrote " << base << "_diagnostics.csv\n"
                      << "  wrote " << final_slice_path(base)
                      << ((mpi_size() == 1) ? "" : " on each rank") << "\n"
                      << "  wrote " << base << "_summary.txt";
            if (config.write_density_frames)
                std::cout << "\n  wrote density frames under " << frame_dir;
            std::cout << std::endl;
        }
    }
    catch (const std::exception &error)
    {
        if (is_io_rank())
            std::cerr << "GRHD LevelData binary PN KITP disk failed: "
                      << error.what() << std::endl;
        return finish(1);
    }

    return finish(0);
}
#endif
