#ifndef GRHD_TECLYN_BINARY_KITP_DATA_HPP_
#define GRHD_TECLYN_BINARY_KITP_DATA_HPP_
#include "FluidParameters.hpp"
#include "HydroKernels.hpp"
#include "KITPProfile.hpp"
#include <iomanip>
#include <sstream>

struct BinaryKITPParameters
{
    KITPProfile::Params profile;
    double sigma = 1.e-9, softening = 0.5;
    double mass_plus{}, mass_minus{}, offset_plus{}, offset_minus{};
    BinaryKITPParameters()
    {
        GRParmParse pp;
        pp.get("two_punctures.mass_plus", mass_plus);
        pp.get("two_punctures.mass_minus", mass_minus);
        pp.get("two_punctures.offset_plus", offset_plus);
        pp.get("two_punctures.offset_minus", offset_minus);
        profile.mass       = mass_plus + mass_minus;
        profile.separation = offset_plus - offset_minus;
        pp.query("kitp.mach", profile.mach);
        pp.query("kitp.aspect_ratio", profile.aspect_ratio);
        pp.query("kitp.pressure_divisor", profile.pressure_divisor);
        pp.query("kitp.cavity_radius_in_a", profile.cavity_radius_in_a);
        pp.query("kitp.cavity_fraction", profile.cavity_fraction);
        pp.query("kitp.outer_radius_in_a", profile.outer_radius_in_a);
        pp.query("kitp.surface_density", sigma);
        pp.query("kitp.temperature_softening", softening);
        bool swap = false, targets = false;
        pp.query("two_punctures.swap_xz", swap);
        pp.query("two_punctures.calculate_target_masses", targets);
        if (!(std::isfinite(mass_plus) && mass_plus > 0 &&
              mass_plus == mass_minus && offset_plus > 0 &&
              offset_minus == -offset_plus && !swap && !targets &&
              std::isfinite(sigma) && sigma > 0 && std::isfinite(softening) &&
              softening > 0))
            amrex::Abort("Binary KITP currently requires centered equal bare "
                         "masses on x, no axis swap, and positive gas scales");
        const KITPProfile checked(profile);
        std::array<double, 3> plus, minus, spin_plus, spin_minus;
        pp.get("two_punctures.momentum_plus", plus);
        pp.get("two_punctures.momentum_minus", minus);
        pp.get("two_punctures.spin_plus", spin_plus);
        pp.get("two_punctures.spin_minus", spin_minus);
        for (int d = 0; d < 3; ++d)
            if (!(std::isfinite(plus[d]) && plus[d] == -minus[d] &&
                  (d == 1 || plus[d] == 0) && spin_plus[d] == 0 &&
                  spin_minus[d] == 0))
                amrex::Abort("Binary KITP requires finite opposite y momenta "
                             "and zero spins");
        if (!(plus[1] > 0))
            amrex::Abort("Binary KITP requires prograde binary momentum");
    }
    std::string signature() const
    {
        std::ostringstream out;
        out << std::setprecision(17) << " binary_kitp_tp_v1 " << sigma << ' '
            << softening << ' ' << profile.mach << ' ' << profile.aspect_ratio
            << ' ' << profile.pressure_divisor << ' '
            << profile.cavity_radius_in_a << ' ' << profile.cavity_fraction
            << ' ' << profile.outer_radius_in_a;
        GRParmParse pp;
        for (const char *key :
             {"mass_plus", "mass_minus", "offset_plus", "offset_minus",
              "solver_tolerance", "epsilon", "tiny", "extend_radius"})
        {
            double v;
            pp.get(std::string("two_punctures.") + key, v);
            out << ' ' << v;
        }
        for (const char *key : {"num_points_A", "num_points_B",
                                "num_points_phi", "solver_max_iterations"})
        {
            int v;
            pp.get(std::string("two_punctures.") + key, v);
            out << ' ' << v;
        }
        for (const char *key :
             {"momentum_plus", "momentum_minus", "spin_plus", "spin_minus"})
        {
            std::array<double, 3> v;
            pp.get(std::string("two_punctures.") + key, v);
            for (double a : v)
                out << ' ' << a;
        }
        std::string lapse;
        bool spectral;
        pp.get("two_punctures.initial_lapse", lapse);
        pp.get("two_punctures.use_spectral_interpolation", spectral);
        out << ' ' << lapse << ' ' << spectral;
        if (lapse == "psi^n")
        {
            double exponent;
            pp.get("two_punctures.initial_lapse_psi_exponent", exponent);
            out << ' ' << exponent;
        }
        return out.str();
    }
};

class BinaryKITPData
{
  public:
    BinaryKITPParameters binary;
    FluidParameters fluid;
    KITPProfile profile{binary.profile};
    void fill_fluid(TeclynHydro::MutableArray s, int i, int j, int k,
                    const std::array<double, 3> &x, double dz,
                    double height) const
    {
        using namespace TeclynHydro;
        const auto g   = geometry(s, i, j, k);
        const double r = std::hypot(x[0], x[1]);
        GRHD::Primitive<double> p{};
        p.rho = fluid.atmosphere_density +
                binary.sigma * profile.column_factor(r) *
                    profile.vertical_weight(r, x[2], dz, height);
        double potential = 0;
        for (double offset : {binary.offset_minus, binary.offset_plus})
            potential -=
                binary.mass_plus /
                std::sqrt(std::pow(x[0] - offset, 2) + x[1] * x[1] +
                          x[2] * x[2] + binary.softening * binary.softening);
        p.pressure = std::max(fluid.atmosphere_pressure,
                              -p.rho * potential /
                                  (binary.profile.mach * binary.profile.mach *
                                   binary.profile.pressure_divisor));
        const IdealGasEOS eos(fluid.gamma);
        p.eps = p.pressure / ((fluid.gamma - 1) * p.rho);
        if (r > 0)
        {
            const double phi = std::atan2(x[1], x[0]);
            const double vr  = profile.radial_velocity(r, phi),
                         vp  = profile.azimuthal_velocity(r);
            const std::array<double, 3> transport{vr * x[0] / r - vp * x[1] / r,
                                                  vr * x[1] / r + vp * x[0] / r,
                                                  0};
            for (int d = 0; d < 3; ++d)
                p.velocity_U[d] = (transport[d] + g.shift_U[d]) / g.lapse;
        }
        const double v2 = GRHD::TensorAlgebra::compute_dot_product(
            p.velocity_U, p.velocity_U, g.spatial_metric_LL);
        if (!(std::isfinite(v2) && v2 < 1))
            amrex::Abort("KITP initial coordinate velocity is not timelike in "
                         "the binary metric");
        store_primitive(s, i, j, k, p);
        store_conserved(s, i, j, k,
                        GRHD::compute_conserved(p, eos, g.spatial_metric_LL),
                        volume(g));
    }
};
#endif
