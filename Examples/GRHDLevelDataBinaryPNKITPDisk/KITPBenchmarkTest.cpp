// Exercise the driver-local physics without creating a second implementation.
#define KITP_DRIVER_TEST
#include "Main_GRHDLevelDataBinaryPNKITPDisk.cpp"

void require_close(double actual, double expected, double tolerance,
                   const char *message)
{
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(message);
}

struct BoundaryTestBackground
{
    void compute_metric_background(ADMFixedBGVars::Vars<double> &vars,
                                   const Coordinates<double> &) const
    {
        vars = {};
        vars.lapse = 0.8;
        FOR(i) { vars.gamma[i][i] = 1.0; vars.shift[i] = 0.02; }
    }
};

void test_vertical_diode(const IdealGasEOS &eos)
{
    const Box domain_box(IntVect::Zero, IntVect::Zero);
    ProblemDomain domain(domain_box);
    const Box ghosted(IntVect(D_DECL(-2,-2,-2)), IntVect(D_DECL(2,2,2)));
    FArrayBox state(ghosted, NUM_VARS), slopes(ghosted, NUM_VARS);
    slopes.setVal(0.0);
    const BoundaryTestBackground background;
    const std::array<double, CH_SPACEDIM> center = {};
    for (int direction = 0; direction < CH_SPACEDIM; ++direction)
      for (int side : {-1, 1})
        for (double speed : {-0.03, 0.03})
        {
            GRHD::Primitive<double> p;
            p.rho = 1.0;
            p.pressure = 0.01;
            p.eps = p.pressure / (eos.adiabatic_index()-1.0);
            FOR(i) { p.velocity_U[i] = 0.0; }
            p.velocity_U[direction] = (speed + 0.02) / 0.8;
            for (BoxIterator bit(ghosted); bit.ok(); ++bit)
                GRHD::store_primitive(state, bit(), p);
            const auto left = side < 0 ? -GRHD::direction_offset(direction) : IntVect::Zero;
            const auto original = GRHD::compute_farraybox_muscl_hlle_flux_from_fixed_background(
                state, slopes, background, eos, left, direction, 1.0, center,
                GRHD::AtmosphereOptions(), false);
            const auto diode = GRHD::compute_farraybox_muscl_hlle_flux_from_fixed_background(
                state, slopes, background, eos, left, direction, 1.0, center,
                GRHD::AtmosphereOptions(), false, &domain, true);
            if (side*speed < 0.0)
            {
                require_close(diode.D, 0.0, 0.0, "diode admitted mass");
                require_close(diode.S_L[direction], 0.8*p.pressure, 1e-15, "diode lost pressure support");
                require_close(diode.tau, 0.02*p.pressure, 1e-15, "diode pressure work");
            }
            else
            {
                require_close(diode.D, original.D, 0.0, "diode altered outflow");
                require_close(diode.tau, original.tau, 0.0, "diode altered outflow energy");
                FOR(i) require_close(diode.S_L[i], original.S_L[i], 0.0, "diode altered outflow momentum");
            }
            ProblemDomain periodic = domain;
            periodic.setPeriodic(direction, true);
            const auto periodic_flux = GRHD::compute_farraybox_muscl_hlle_flux_from_fixed_background(
                state, slopes, background, eos, left, direction, 1.0, center,
                GRHD::AtmosphereOptions(), false, &periodic, true);
            require_close(periodic_flux.D, original.D, 0.0, "diode altered periodic interface");
        }
}

void test_stratified_viscous_decay(SimulationConfig config,
                                  const GRHD::Primitive<double> &base)
{
    config.num_z_cells = 7;
    config.kinematic_viscosity = 0.001;
    config.viscosity_beta = 0.0;
    const double dx = 0.1, dt = kitp_viscous_timestep(dx, config);
    const Box box(IntVect(D_DECL(-1,-1,-1)), IntVect(D_DECL(1,1,7)));
    FArrayBox state(box, NUM_VARS);
    const std::array<double, 7> rho = {{1e-10, 1e-10, 1.0, 1.0, 1.0, 1e-10, 1e-10}};
    for (int component : {1, 2})
    {
        std::array<double, 7> v = {{0.001, -0.001, 0.001, -0.001, 0.001, -0.001, 0.001}};
        auto rhs = [&](const std::array<double, 7> &vel) {
            for (BoxIterator bit(box); bit.ok(); ++bit)
            {
                const int k = std::max(0, std::min(6, bit()[2]));
                auto p = base;
                p.rho = rho[k];
                FOR(i) { p.velocity_U[i] = 0.0; }
                p.velocity_U[component] = vel[k];
                GRHD::store_primitive(state, bit(), p);
            }
            std::array<double, 7> result;
            for (int k = 0; k < 7; ++k)
            {
                const IntVect iv(D_DECL(0,0,k));
                const auto lo = kitp_viscous_face_flux(state, iv-GRHD::direction_offset(2), 2, dx, config);
                const auto hi = kitp_viscous_face_flux(state, iv, 2, dx, config);
                result[k] = -(hi.S_L[component]-lo.S_L[component])/(dx*rho[k]);
            }
            return result;
        };
        double initial_momentum = 0.0, energy = 0.0;
        for (int k = 0; k < 7; ++k)
        {
            initial_momentum += rho[k]*v[k];
            energy += 0.5*rho[k]*v[k]*v[k];
        }
        for (int step = 0; step < 100; ++step)
        {
            const auto first = rhs(v);
            auto stage = v;
            for (int k = 0; k < 7; ++k) stage[k] += dt*first[k];
            const auto second = rhs(stage);
            double momentum = 0.0, next_energy = 0.0;
            for (int k = 0; k < 7; ++k)
            {
                v[k] = 0.5*(v[k]+stage[k]+dt*second[k]);
                if (!std::isfinite(v[k]) || std::abs(v[k]) > 0.001000000001)
                    throw std::runtime_error("viscosity amplified atmosphere velocity");
                momentum += rho[k]*v[k];
                next_energy += 0.5*rho[k]*v[k]*v[k];
            }
            require_close(momentum, initial_momentum, 1e-15, "viscosity lost momentum");
            if (next_energy > energy+1e-20)
                throw std::runtime_error("viscosity increased kinetic energy");
            energy = next_energy;
        }
    }
}

void test_periodic_viscous_decay(SimulationConfig config,
                                const GRHD::Primitive<double> &base)
{
    config.num_z_cells = 4;
    config.kinematic_viscosity = 0.001;
    config.viscosity_beta = 0.0;
    const double dx = 0.1, dt = kitp_viscous_timestep(dx, config);
    const Box interior(IntVect::Zero, IntVect(D_DECL(3,3,3)));
    const Box ghosted(IntVect(D_DECL(-1,-1,-1)), IntVect(D_DECL(4,4,4)));
    FArrayBox state(ghosted, NUM_VARS);
    using Velocities = std::array<std::array<double, 3>, 64>;
    auto index = [](const IntVect &iv) {
        return (iv[0]+4)%4 + 4*((iv[1]+4)%4) + 16*((iv[2]+4)%4);
    };
    for (bool checkerboard : {false, true})
    {
        std::array<double, 64> rho;
        Velocities velocity;
        for (BoxIterator bit(interior); bit.ok(); ++bit)
        {
            const auto iv = bit();
            const int k = index(iv);
            const bool tenuous = checkerboard ? (iv[0]+iv[1]+iv[2])%2 : iv[2] < 2;
            rho[k] = tenuous ? 1e-10 : 1.0;
            FOR(i) velocity[k][i] = 0.001*std::sin(0.7*(k+1)*(i+1));
        }
        auto rhs = [&](const Velocities &v) {
            for (BoxIterator bit(ghosted); bit.ok(); ++bit)
            {
                const int k = index(bit());
                auto p = base;
                p.rho = rho[k];
                FOR(i) p.velocity_U[i] = v[k][i];
                GRHD::store_primitive(state, bit(), p);
            }
            Velocities result = {};
            for (BoxIterator bit(interior); bit.ok(); ++bit)
            {
                const auto iv = bit();
                const int k = index(iv);
                FOR(dir)
                {
                    const auto lo = kitp_viscous_face_flux(state, iv-GRHD::direction_offset(dir), dir, dx, config);
                    const auto hi = kitp_viscous_face_flux(state, iv, dir, dx, config);
                    FOR(i) result[k][i] -= (hi.S_L[i]-lo.S_L[i])/(dx*rho[k]);
                }
            }
            return result;
        };
        auto energy = [&](const Velocities &v) {
            double sum = 0.0;
            for (int k = 0; k < 64; ++k)
                FOR(i) sum += 0.5*rho[k]*v[k][i]*v[k][i];
            return sum;
        };
        std::array<double, 3> initial_momentum = {};
        for (int k = 0; k < 64; ++k)
            FOR(i) initial_momentum[i] += rho[k]*velocity[k][i];
        double previous_energy = energy(velocity);
        for (int step = 0; step < 100; ++step)
        {
            const auto first = rhs(velocity);
            auto stage = velocity;
            for (int k = 0; k < 64; ++k)
                FOR(i) stage[k][i] += dt*first[k][i];
            const auto second = rhs(stage);
            std::array<double, 3> momentum = {};
            for (int k = 0; k < 64; ++k)
                FOR(i)
                {
                    velocity[k][i] = 0.5*(velocity[k][i]+stage[k][i]+dt*second[k][i]);
                    momentum[i] += rho[k]*velocity[k][i];
                }
            FOR(i) require_close(momentum[i], initial_momentum[i], 1e-15,
                                 "periodic 3D viscosity lost momentum");
            const double next_energy = energy(velocity);
            if (!std::isfinite(next_energy) || next_energy > previous_energy+1e-18)
                throw std::runtime_error("periodic 3D viscosity increased kinetic energy");
            previous_energy = next_energy;
        }
    }
}

SimulationConfig test_config(std::vector<std::string> arguments)
{
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(&argument[0]);
    return make_config_from_args(argv.size(), argv.data());
}

void test_minidisks(const IdealGasEOS &eos)
{
    auto config = test_config({"test", "--benchmark", "sailfish", "--initial-data", "minidisks"});
    const auto boundaries = kitp_no_inflow_boundaries(config);
    if (!boundaries[0] || !boundaries[1] || boundaries[2])
        throw std::runtime_error("planar minidisks must forbid x/y boundary inflow");
    const auto atmosphere = make_atmosphere_options(config);
    auto geometry = GRHD::make_flat_cell_geometry();
    geometry.lapse = 0.9;
    geometry.shift_U[0] = 0.003;
    const double a = config.separation;
    for (double time : {0.0, 0.5*std::acos(-1.0)/binary_angular_velocity(config)})
    {
        const auto binary = make_binary_state(config, time);
        for (int body = 0; body < 2; ++body)
        {
            auto position = binary.position[body];
            position[0] += 0.2*a;
            const auto p = kitp_primitive(position, binary, config, eos, geometry, atmosphere);
            require_close(p.rho, 1.0, 0.0, "minidisk density");
            require_close(p.pressure, 0.5/std::hypot(0.2*a, config.softening_radius)/
                          (100.0*eos.adiabatic_index()), 1e-18, "minidisk host-only pressure");
            require_close(geometry.lapse*p.velocity_U[0]-geometry.shift_U[0],
                          binary.velocity[body][0], 1e-15, "minidisk orbital boost x");
            require_close(geometry.lapse*p.velocity_U[1], binary.velocity[body][1]+
                          std::sqrt(0.5/(0.2*a)), 1e-15, "minidisk local rotation plus boost y");
        }
    }
    const auto binary = make_binary_state(config, 0.0);
    for (double x : {0.0, 0.5*a, 0.8*a, 1.0*a})
    {
        const std::array<double, 3> position = {{x, 0.0, 0.0}};
        const auto p = kitp_primitive(position, binary, config, eos, geometry, atmosphere);
        require_close(p.rho, 1e-6, 0.0, "minidisk boundary or atmosphere density");
        require_close(geometry.lapse*p.velocity_U[1], x > 0.8*a ? std::sqrt(1.0/x) : 0.0,
                      1e-15, "atmosphere rotation outside disk region only");
    }
    config.minidisk_inner_radius_in_a = 0.1;
    const auto edge = kitp_primitive({{0.6*a, 0.0, 0.0}}, binary, config, eos, geometry, atmosphere);
    require_close(edge.rho, 1e-6, 0.0, "inner edge must be atmosphere");
    const auto signature = config_signature(config);
    config.minidisk_atmosphere *= 2;
    if (signature == config_signature(config)) throw std::runtime_error("minidisk restart signature collision");
    config.initial_data = "kitp";
    const auto kitp_boundaries = kitp_no_inflow_boundaries(config);
    if (kitp_boundaries[0] || kitp_boundaries[1] || kitp_boundaries[2])
        throw std::runtime_error("planar KITP boundary behavior changed");
    if (config_signature(config).find("minidisks") != std::string::npos)
        throw std::runtime_error("KITP signature changed");
    for (auto options : std::vector<std::vector<std::string>>{
        {"--num-z-cells", "0"}, {"--minidisk-rout", "0.6"},
        {"--minidisk-rin", "0.3"}, {"--minidisk-atmosphere", "1"}})
    {
        std::vector<std::string> arguments = {"test", "--benchmark", "sailfish", "--initial-data", "minidisks"};
        arguments.insert(arguments.end(), options.begin(), options.end());
        bool rejected = false;
        try { test_config(arguments); } catch (const std::runtime_error &) { rejected = true; }
        if (!rejected) throw std::runtime_error("invalid minidisk parameters accepted");
    }
}

void test_minidisks_3d(const IdealGasEOS &eos)
{
    auto config = test_config({"test", "--benchmark", "sailfish", "--initial-data", "minidisks",
                               "--num-cells", "64", "--num-z-cells", "17", "--domain-in-a", "2"});
    const auto boundaries = kitp_no_inflow_boundaries(config);
    for (bool active : boundaries)
        if (!active) throw std::runtime_error("3D minidisks need no-inflow on all axes");
    const auto atmosphere = make_atmosphere_options(config);
    const auto geometry = GRHD::make_flat_cell_geometry();
    const double dx = config.domain_length/config.num_cells;
    const auto binary = make_binary_state(config, 0.0);
    for (double x : {0.0, 0.5, 0.7, -0.7, 1.0})
    {
        double column = 0.0;
        for (int k = 0; k < config.num_z_cells; ++k)
        {
            const double z = (k+0.5-config.num_z_cells/2.0)*dx;
            const std::array<double, CH_SPACEDIM> position = {{x*config.separation, 0, z}};
            const auto p = kitp_primitive(position, binary, config, eos, geometry, atmosphere);
            const auto mirror = kitp_primitive({{position[0], 0, -z}}, binary, config, eos, geometry, atmosphere);
            column += p.rho*dx;
            require_close(p.rho, mirror.rho, 1e-16, "3D minidisk vertical density symmetry");
            require_close(p.pressure, -p.rho*binary_point_mass_potential(position, binary, config)/
                (config.mach*config.mach*config.pressure_divisor), 1e-18, "3D initial thermal closure");
            require_close(p.velocity_U[2], 0.0, 0.0, "3D initial vertical motion");
            FOR(i) require_close(p.velocity_U[i], mirror.velocity_U[i], 1e-15, "3D initial velocity symmetry");
        }
        const double target = std::abs(x) == 0.7 ? config.minidisk_density : config.minidisk_atmosphere;
        require_close(column, target, target*1e-12, "3D minidisk column normalization");
    }
    const std::array<double, 3> position = {{0.7*config.separation, 0, 0}};
    const double r1 = std::hypot(0.2*config.separation, config.softening_radius);
    const double r2 = std::hypot(1.2*config.separation, config.softening_radius);
    const double expected_H = std::sqrt((0.5/r1+0.5/r2)/
        (config.mach*config.mach*config.pressure_divisor*(0.5/std::pow(r1,3)+0.5/std::pow(r2,3))));
    require_close(minidisk_scale_height(position, binary, config), expected_H, 1e-12,
                  "3D local vertical scale height");
    if (config_signature(config).find("minidisks_3d_v1") == std::string::npos)
        throw std::runtime_error("missing 3D minidisk checkpoint signature");
}

int main(int argc, char **argv)
{
#ifdef CH_MPI
    MPI_Init(&argc, &argv);
#endif
    int result = 0;
    try
    {
        char name[] = "kitp";
        char opt[] = "--benchmark";
        char preset[] = "paper";
        char *args[] = {name, opt, preset};
        auto config = make_config_from_args(3, args);
        const IdealGasEOS eos(5.0 / 3.0);
        test_minidisks(eos);
        test_minidisks_3d(eos);
        const double a = config.separation;
        const double omega = binary_angular_velocity(config);
        const auto initial_binary = make_binary_state(config, 0.0);
        const auto quarter_binary = make_binary_state(config, 0.5 * std::acos(-1.0) / omega);
        require_close(quarter_binary.position[0][0], 0.0, 1e-10, "circular orbit x");
        require_close(quarter_binary.position[0][1], 0.5 * a, 1e-10, "circular orbit radius");
        require_close(config.kinematic_viscosity / (a*a*omega), 0.001, 1e-15, "nu normalization");
        require_close(config.sink_size * config.mass_1 / a, 0.05, 1e-15, "sink radius");
        require_close(config.sink_rate / omega, 10.0, 1e-14, "sink rate");

        const auto geometry = GRHD::make_flat_cell_geometry();
        test_vertical_diode(eos);
        const auto atmosphere = make_atmosphere_options(config);
        const double r = 3.0 * a;
        const std::array<double, CH_SPACEDIM> position = {r, 0.0, 0.0};
        const auto primitive = kitp_primitive(position, initial_binary, config, eos, geometry, atmosphere);
        const double sigma = (1.0 - 1e-5) * std::exp(-std::pow(2.5 / 3.0, 12)) + 1e-5;
        require_close(primitive.rho, sigma + config.rho_floor, 1e-14, "surface density profile");
        const double potential = -0.5 / std::hypot(r - 0.5*a, 0.05*a) -
                                 0.5 / std::hypot(r + 0.5*a, 0.05*a);
        require_close(primitive.pressure / primitive.rho, -potential / 100.0, 1e-16, "paper pressure");
        const double omega0 = std::sqrt(0.99 / std::pow(r, 3));
        const double vphi = r * std::pow(std::pow(omega0, -4) + std::pow(omega, -4), -0.25);
        require_close(primitive.velocity_U[1], vphi, 1e-15, "gas rotation");
        config.pressure_divisor = eos.adiabatic_index();
        auto sailfish = kitp_primitive(position, initial_binary, config, eos, geometry, atmosphere);
        require_close(sailfish.pressure / sailfish.rho, -potential / (100.0 * eos.adiabatic_index()),
                      1e-16, "Sailfish pressure convention");

        config.num_z_cells = 25;
        const double dz = config.domain_length / config.num_cells;
        const double H = config.aspect_ratio*r/std::sqrt(config.pressure_divisor);
        const double root_two = std::sqrt(2.0);
        const double column_normalization = std::erf(0.5*config.num_z_cells*dz/(root_two*H));
        const double central_cell_profile = std::erf(0.5*dz/(root_two*H))/(dz*column_normalization);
        require_close(kitp_vertical_profile(r, 0.0, config), central_cell_profile,
                      1e-15, "vertical thickness does not match pressure convention");
        double integrated = 0.0;
        for (int k = 0; k < config.num_z_cells; ++k)
        {
            auto pos = position;
            pos[2] = (k + 0.5 - 0.5*config.num_z_cells)*dz;
            integrated += (kitp_primitive(pos, initial_binary, config, eos, geometry, atmosphere).rho -
                           config.rho_floor) * dz;
        }
        require_close(integrated, sigma, 2e-13, "discrete vertical surface-density normalization");
        for (int nz : {16, 17})
            for (double radius : {0.001*a, 3*a, 8*a})
            {
                config.num_z_cells = nz;
                double sum = 0.0;
                for (int k = 0; k < nz; ++k)
                {
                    const double z = (k + 0.5 - 0.5*nz)*dz;
                    const double profile = kitp_vertical_profile(radius, z, config);
                    require_close(profile, kitp_vertical_profile(radius, -z, config),
                                  1e-16, "vertical reflection symmetry");
                    sum += profile*dz;
                }
                require_close(sum, 1.0, 2e-14, "unresolved or truncated column normalization");
            }

        auto curved = geometry;
        FOR(i)
        {
            curved.spatial_metric_LL[i][i] = 1.1;
            curved.spatial_metric_UU[i][i] = 1.0/1.1;
        }
        auto recovery_options = make_recovery_options(config);
        require_close(recovery_options.density_scaled_tolerance, 1.0, 0.0,
                      "3D recovery must scale with density");
        recovery_options.pressure_floor = 1e-30;
        for (double density : {1.0, 1e-3, 1e-13})
        {
            auto cold = primitive;
            cold.rho = density;
            cold.pressure = density * 1e-6;
            cold.eps = 1e-6/(eos.adiabatic_index()-1.0);
            auto conserved = GRHD::compute_conserved(cold, eos, curved.spatial_metric_LL);
            auto recovered = GRHD::recover_primitive(conserved, eos, curved.spatial_metric_UU,
                                                     recovery_options);
            if (!recovered.success) throw std::runtime_error("scaled recovery failed");
            require_close(recovered.primitive.rho/density, 1.0, 1e-10,
                          "scaled density recovery");
            require_close(recovered.primitive.pressure/cold.pressure, 1.0, 2e-6,
                          "scaled pressure recovery");
        }
        auto hot = primitive;
        hot.pressure = 0.2;
        hot.eps = hot.pressure / ((eos.adiabatic_index()-1) * hot.rho);
        hot.velocity_U[0] = 0.1;
        auto original = GRHD::compute_conserved(hot, eos, curved.spatial_metric_LL);
        for (double floor : {1e-15, 0.1})
        {
            auto cooled = original;
            auto p = isothermal_primitive(cooled, 1e-5, curved, eos, floor);
            require_close(cooled.D, original.D, 0.0, "cooling changed mass");
            FOR(i) require_close(cooled.S_L[i], original.S_L[i], 0.0, "cooling changed momentum");
            require_close(p.pressure, std::max(floor, p.rho*1e-5), 1e-15, "cooling temperature");
            auto back = GRHD::compute_conserved(p, eos, curved.spatial_metric_LL);
            require_close(back.D, original.D, 1e-14, "cooling consistency D");
            FOR(i) require_close(back.S_L[i], original.S_L[i], 1e-14, "cooling consistency S");
            require_close(back.tau, cooled.tau, 1e-14, "cooling consistency energy");
        }

        // v_y = x^2 has a constant viscous force 2 rho nu in y.
        config.num_z_cells = 1;
        const Box box(IntVect(D_DECL(-3,-3,0)), IntVect(D_DECL(3,3,0)));
        FArrayBox state(box, NUM_VARS);
        state.setVal(0.0);
        const double dx = 0.1;
        config.kinematic_viscosity = 0.001;
        for (BoxIterator bit(box); bit.ok(); ++bit)
        {
            auto p = primitive;
            p.rho = 1.0;
            p.velocity_U[0] = 0.0;
            p.velocity_U[1] = std::pow(bit()[0]*dx, 2);
            GRHD::store_primitive(state, bit(), p);
        }
        const auto left = kitp_viscous_face_flux(state, IntVect(D_DECL(-1,0,0)), 0, dx, config);
        const auto right = kitp_viscous_face_flux(state, IntVect::Zero, 0, dx, config);
        require_close(-(right.S_L[1]-left.S_L[1])/dx, 0.002, 1e-14, "viscous shear force");

        // Exercise every velocity/gradient direction, including normal stress.
        config.num_z_cells = 7;
        const Box volume_box(IntVect(D_DECL(-3,-3,-3)), IntVect(D_DECL(3,3,3)));
        FArrayBox volume(volume_box, NUM_VARS);
        volume.setVal(0.0);
        for (int direction = 0; direction < CH_SPACEDIM; ++direction)
            for (int component = 0; component < CH_SPACEDIM; ++component)
            {
                for (BoxIterator bit(volume_box); bit.ok(); ++bit)
                {
                    auto p = primitive;
                    p.rho = 1.0;
                    FOR(i) p.velocity_U[i] = 0.0;
                    p.velocity_U[component] = std::pow(bit()[direction]*dx, 2);
                    GRHD::store_primitive(volume, bit(), p);
                }
                const auto lo = kitp_viscous_face_flux(volume, -GRHD::direction_offset(direction),
                                                       direction, dx, config);
                const auto hi = kitp_viscous_face_flux(volume, IntVect::Zero, direction, dx, config);
                FOR(i)
                {
                    const double expected = i != component ? 0.0 :
                        (component == direction ? 8.0/3.0 : 2.0)*config.kinematic_viscosity;
                    require_close(-(hi.S_L[i]-lo.S_L[i])/dx, expected, 1e-14,
                                  "3D viscous force component");
                }
            }

        test_stratified_viscous_decay(config, primitive);
        test_periodic_viscous_decay(config, primitive);
        require_close(kitp_face_dynamic_viscosity(1e-13, 1.0, config),
                      config.kinematic_viscosity*2e-13/(1+1e-13), 1e-28,
                      "atmosphere interface viscosity");
        if (config_signature(config).find("kitp_3d_v2 ") != 0)
            throw std::runtime_error("corrected 3D checkpoint signature");

        // Test the actual split sink update, including saturation at the floor.
        config.num_z_cells = 1;
        const Box sink_box(IntVect::Zero, IntVect(D_DECL(3,3,0)));
        const auto grids = make_xy_tiled_layout(sink_box);
        LevelData<FArrayBox> sink_state(grids, NUM_VARS, IntVect::Zero);
        const double sink_dx = 0.01*a;
        const std::array<double, CH_SPACEDIM> sink_center =
            {0.5*sink_dx - 0.5*a, 0.5*sink_dx, 0.5*sink_dx};
        for (double density : {1e-4, config.rho_floor, 0.5*config.rho_floor})
            for (double dt : {0.001/omega, 1e7/omega})
            {
                auto p = primitive;
                p.rho = density;
                p.pressure = 0.01*density;
                p.eps = 0.01/(eos.adiabatic_index()-1.0);
                const auto before = GRHD::compute_conserved(p, eos, geometry.spatial_metric_LL);
                for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
                    for (BoxIterator bit(grids[dit]); bit.ok(); ++bit)
                    {
                        GRHD::store_primitive(sink_state[dit], bit(), p);
                        GRHD::store_conserved(sink_state[dit], bit(), before);
                    }
                apply_kitp_sink_decay(sink_state, 0.0, dt, sink_dx, sink_center,
                                      config, eos, atmosphere);
                for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
                    for (BoxIterator bit(grids[dit]); bit.ok(); ++bit)
                    {
                        const auto after = GRHD::load_conserved(sink_state[dit], bit());
                        const double fraction = after.D / before.D;
                        if (!(fraction > 0.0 && fraction <= 1.0))
                            throw std::runtime_error("sink injected mass or removed too much");
                        require_close(after.tau, fraction*before.tau, 1e-18, "sink energy ratio");
                        FOR(i) require_close(after.S_L[i], fraction*before.S_L[i],
                                              1e-18, "sink momentum ratio");
                        if (density <= config.rho_floor)
                            require_close(fraction, 1.0, 0.0, "sink altered floored state");
                        else if (dt > 1.0/omega)
                            require_close(fraction*density, config.rho_floor, 1e-24,
                                          "sink did not stop at density floor");
                        else if (!(fraction < 1.0))
                            throw std::runtime_error("sink failed to remove gas");
                    }
            }
        std::cout << "KITP benchmark tests passed: orbit, profiles, pressure conventions, "
                     "discrete vertical normalization, conservative cooling, 2D/3D viscous stress, "
                     "stratified viscous decay, vertical diode, sink removal, Sailfish minidisks.\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        result = 1;
    }
#ifdef CH_MPI
    MPI_Finalize();
#endif
    return result;
}
