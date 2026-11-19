// Evaluate the saved state's mass budget without advancing or overwriting it.
#define KITP_DRIVER_TEST
#include "Main_GRHDLevelDataBinaryPNKITPDisk.cpp"

int main(int argc, char **argv)
{
#ifdef CH_MPI
    MPI_Init(&argc, &argv);
#endif
    int status = 0;
    try
    {
        const auto config = make_config_from_args(argc, argv);
        if (config.restart_file.empty() || config.num_z_cells != 1)
            throw std::runtime_error("audit requires a planar --restart checkpoint");
        const auto restart = read_checkpoint_metadata(config.restart_file, config);
        const double time = restart.time;
        const double dx = config.domain_length/config.num_cells;
        const auto box = make_domain_box(config);
        const ProblemDomain domain(box);
        const auto grids = make_xy_tiled_layout(box);
        const auto center = make_center(config, dx);
        const auto factory = make_background_factory(config, dx);
        const auto background = factory(time);
        const auto binary = make_binary_state(config, time);
        const IdealGasEOS eos(5.0/3.0);
        const auto atmosphere = make_atmosphere_options(config);
        const auto recovery = make_recovery_options(config);
        LevelData<FArrayBox> state(grids, NUM_VARS, config.num_ghosts*IntVect::Unit);
        LevelData<FArrayBox> rhs(grids, NUM_VARS, IntVect::Zero);
        read_checkpoint_state(config.restart_file, state, config);
        Tensor<1, double> inverse_dx;
        FOR(i) { inverse_dx[i] = i == 2 ? 0.0 : 1.0/dx; }
        // Match the projection at the start of a normal RHS evaluation.
        apply_kitp_thermal_reset(state, time, dx, center, config, eos);
        if (is_io_rank())
            std::cout << std::setprecision(17) << "orbits "
                      << time*binary_angular_velocity(config)/(2*std::acos(-1.0)) << '\n';
        for (bool diode : {false, true})
        {
            const std::array<bool, CH_SPACEDIM> boundaries = {{diode, diode, false}};
            KitpOperatorBase op(eos, factory, dx, center, atmosphere,
                config.limiter_theta, config.use_reconstruction, recovery,
                config.use_static_metric_sources, config.use_metric_volume_time_sources,
                config.metric_time_derivative_step, boundaries);
            op.compute_rhs(rhs, state, domain, inverse_dx, time);
            // M, hydro dM/dt (including changing volume), sink dM/dt,
            // then inward/outward mass rates at x-, x+, y-, y+.
            double sums[11] = {};
            for (DataIterator dit = grids.dataIterator(); dit.ok(); ++dit)
            {
                for (BoxIterator bit(grids[dit]); bit.ok(); ++bit)
                {
                    const auto iv = bit();
                    const auto geometry = GRHD::load_fixed_background_geometry(background, iv, dx, center);
                    const double volume = dx*dx*std::exp(GRHD::spatial_metric_log_sqrt_det(geometry));
                    const double D = state[dit](iv, c_GRHD_D);
                    const double dlog = GRHD::fixed_background_log_sqrt_det_time_derivative(
                        factory, time, iv, dx, center, config.metric_time_derivative_step);
                    sums[0] += D*volume;
                    sums[1] += (rhs[dit](iv, c_GRHD_D) + D*dlog)*volume;
                    const Coordinates<double> coords(iv, dx, center);
                    const std::array<double, CH_SPACEDIM> position = {{coords.x, coords.y, coords.z}};
                    double rate = 0.0;
                    for (int body = 0; body < 2; ++body)
                    {
                        double r2 = 0.0;
                        FOR(i) { r2 += std::pow(position[i]-binary.position[body][i], 2); }
                        rate += config.sink_rate*sink_kernel(r2, config.sink_size*binary.mass[body], config);
                    }
                    if (state[dit](iv, c_GRHD_rho) > config.rho_floor)
                        sums[2] -= rate*D*volume;
                }
                FArrayBox primitives(state[dit].box(), NUM_VARS), slopes(state[dit].box(), NUM_VARS);
                GRHD::recover_primitives_from_fixed_background(primitives, state[dit], state[dit].box(),
                    eos, background, dx, center, recovery);
                for (int direction = 0; direction < 2; ++direction)
                {
                    slopes.setVal(0.0);
                    Box slope_box = state[dit].box();
                    slope_box.grow(-GRHD::direction_offset(direction));
                    GRHD::compute_primitive_slopes(slopes, primitives, slope_box, direction, config.limiter_theta);
                    for (int side = 0; side < 2; ++side)
                    {
                        const int edge = side == 0 ? box.smallEnd(direction) : box.bigEnd(direction);
                        if (edge < grids[dit].smallEnd(direction) || edge > grids[dit].bigEnd(direction))
                            continue;
                        Box cells = grids[dit];
                        cells.setSmall(direction, edge);
                        cells.setBig(direction, edge);
                        for (BoxIterator bit(cells); bit.ok(); ++bit)
                        {
                            const auto left = side == 0 ? bit()-GRHD::direction_offset(direction) : bit();
                            const auto flux = GRHD::compute_farraybox_muscl_hlle_flux_from_fixed_background(
                                primitives, slopes, background, eos, left, direction, dx, center,
                                atmosphere, config.use_reconstruction, &domain, diode);
                            const auto face = GRHD::average_geometry(
                                GRHD::load_fixed_background_geometry(background, left, dx, center),
                                GRHD::load_fixed_background_geometry(background, left+GRHD::direction_offset(direction), dx, center));
                            const double outward = (side == 0 ? -1.0 : 1.0)*flux.D*dx*
                                std::exp(GRHD::spatial_metric_log_sqrt_det(face));
                            sums[3+4*direction+2*side] += std::max(0.0, -outward);
                            sums[4+4*direction+2*side] += std::max(0.0, outward);
                        }
                    }
                }
            }
#ifdef CH_MPI
            double global[11];
            MPI_Allreduce(sums, global, 11, MPI_DOUBLE, MPI_SUM, Chombo_MPI::comm);
            std::copy(global, global+11, sums);
#endif
            if (is_io_rank())
            {
                std::cout << (diode ? "diode" : "original") << " mass " << sums[0]
                          << " hydro_mass_rate " << sums[1] << " sink_mass_rate " << sums[2];
                double net = 0.0;
                for (int face = 0; face < 4; ++face)
                {
                    net += sums[3+2*face]-sums[4+2*face];
                    std::cout << " face" << face << "_in " << sums[3+2*face]
                              << " face" << face << "_out " << sums[4+2*face];
                }
                std::cout << " net_boundary_in " << net
                          << " interior_discretization_residual " << sums[1]-net << '\n';
            }
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        status = 1;
    }
#ifdef CH_MPI
    MPI_Finalize();
#endif
    return status;
}
