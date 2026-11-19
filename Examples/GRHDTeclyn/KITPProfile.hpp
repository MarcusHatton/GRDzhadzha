#ifndef GRHD_TECLYN_KITP_PROFILE_HPP_
#define GRHD_TECLYN_KITP_PROFILE_HPP_
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Geometry-independent initial profiles, matching the existing driver's
// "sailfish" convention. This class neither supplies nor evolves a metric.
class KITPProfile
{
  public:
    struct Params
    {
        double mass = 1., separation = 1000., mach = 10.;
        double aspect_ratio = 0.1, pressure_divisor = 5. / 3.;
        double cavity_radius_in_a = 2.5, cavity_fraction = 1.e-5;
        double outer_radius_in_a = 1.e10;
    };

    explicit KITPProfile(Params params) : p(params)
    {
        for (double value :
             {p.mass, p.separation, p.mach, p.aspect_ratio, p.pressure_divisor,
              p.cavity_radius_in_a, p.outer_radius_in_a})
            if (!(std::isfinite(value) && value > 0))
                throw std::invalid_argument("Invalid KITP profile parameter");
        if (!(p.mach > 1 && std::isfinite(p.cavity_fraction) &&
              p.cavity_fraction > 0 && p.cavity_fraction < 1))
            throw std::invalid_argument("Invalid KITP Mach/cavity fraction");
    }

    double column_factor(double radius) const
    {
        check_radius(radius);
        const double cavity =
            radius == 0 ? p.cavity_fraction
                        : p.cavity_fraction +
                              (1 - p.cavity_fraction) *
                                  std::exp(-std::pow(p.cavity_radius_in_a *
                                                         p.separation / radius,
                                                     12));
        const double arg    = 2 * (radius / p.separation - p.outer_radius_in_a);
        const double tail   = std::exp(-std::abs(arg));
        const double cutoff = arg >= 0 ? tail / (1 + tail) : 1 / (1 + tail);
        return cavity * cutoff;
    }

    double binary_omega() const
    {
        return std::sqrt(p.mass / p.separation) / p.separation;
    }

    double radial_velocity(double radius, double phi) const
    {
        check_radius(radius);
        if (!std::isfinite(phi))
            throw std::invalid_argument("Invalid KITP azimuth");
        const double u = radius / p.separation;
        return 1.e-4 * binary_omega() * p.separation * std::sin(phi) * u *
               std::exp(-std::pow(u / 3.5, 6));
    }

    double azimuthal_velocity(double radius) const
    {
        check_radius(radius);
        if (radius == 0)
            return 0;
        const double gas =
            std::sqrt(p.mass / radius * (1 - 1 / (p.mach * p.mach))) / radius;
        const double bin = binary_omega();
        const double low = std::min(gas, bin), high = std::max(gas, bin);
        return radius * low / std::pow(1 + std::pow(low / high, 4), 0.25);
    }

    // Cell-average a Gaussian, normalized to unit column inside a centered
    // finite z domain. This remains normalized when H is smaller than dz.
    double vertical_weight(double radius, double z, double dz,
                           double height) const
    {
        check_radius(radius);
        if (!(std::isfinite(z) && std::isfinite(dz) && std::isfinite(height) &&
              dz > 0 && height >= dz &&
              std::abs(z) + 0.5 * dz <= 0.5 * height + 1.e-12 * height))
            throw std::invalid_argument("Invalid KITP vertical cell");
        const double H = std::max(
            p.aspect_ratio * radius / std::sqrt(p.pressure_divisor), 1.e-12);
        const double root2H = std::sqrt(2.) * H;
        const double lower  = (z - 0.5 * dz) / root2H;
        const double upper  = (z + 0.5 * dz) / root2H;
        double fraction;
        if (lower >= 0)
            fraction = 0.5 * (std::erfc(lower) - std::erfc(upper));
        else if (upper <= 0)
            fraction = 0.5 * (std::erfc(-upper) - std::erfc(-lower));
        else
            fraction = 0.5 * (std::erf(upper) - std::erf(lower));
        return fraction / (dz * std::erf(0.5 * height / root2H));
    }

  private:
    Params p;
    static void check_radius(double radius)
    {
        if (!(std::isfinite(radius) && radius >= 0))
            throw std::invalid_argument("Invalid KITP radius");
    }
};
#endif
