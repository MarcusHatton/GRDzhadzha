#include "KITPProfile.hpp"
#include <iostream>
#include <limits>

void close(double a, double b, double scale = 1.)
{
    if (!std::isfinite(a) || !std::isfinite(b) ||
        std::abs(a - b) > 2.e-13 * std::max(scale, std::abs(b)))
        throw std::runtime_error("KITP profile comparison failed");
}

int main()
{
    KITPProfile::Params p;
    const KITPProfile disk(p);
    for (double u : {0.01, 0.1, 0.5, 1., 2., 2.5, 3., 5., 10.})
    {
        const double r = u * p.separation;
        close(disk.column_factor(r),
              (1 - 1.e-5) * std::exp(-std::pow(2.5 / u, 12)) + 1.e-5);
        const double ob = std::sqrt(p.mass / std::pow(p.separation, 3));
        const double og =
            std::sqrt(p.mass / std::pow(r, 3) * (1 - 1 / (p.mach * p.mach)));
        const double vp =
            r * std::pow(std::pow(ob, -4) + std::pow(og, -4), -0.25);
        close(disk.azimuthal_velocity(r), vp);
        close(disk.radial_velocity(r, 0.3),
              1.e-4 * ob * p.separation * std::sin(0.3) * u *
                  std::exp(-std::pow(u / 3.5, 6)));
    }
    close(disk.column_factor(0), p.cavity_fraction);
    close(disk.azimuthal_velocity(0), 0);
    close(disk.radial_velocity(0, 0), 0);
    for (int cells : {1, 2, 13, 32})
        for (double r : {0., 1.e-6, 100., 2500., 1.e6})
        {
            const double dz = 10., height = cells * dz;
            double column = 0;
            for (int k = 0; k < cells; ++k)
            {
                const double z = (k + 0.5) * dz - 0.5 * height;
                const double w = disk.vertical_weight(r, z, dz, height);
                if (!(w >= 0 && std::isfinite(w)))
                    throw std::runtime_error("Invalid KITP vertical weight");
                close(w, disk.vertical_weight(r, -z, dz, height));
                column += w * dz;
            }
            close(column, 1.);
        }
    p.outer_radius_in_a = 10.;
    const KITPProfile finite(p);
    const double cavity = p.cavity_fraction + (1 - p.cavity_fraction) *
                                                  std::exp(-std::pow(0.25, 12));
    close(finite.column_factor(10 * p.separation), 0.5 * cavity);
    close(finite.column_factor(1000 * p.separation), 0);
    bool rejected = false;
    try
    {
        disk.column_factor(std::numeric_limits<double>::quiet_NaN());
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("NaN radius accepted");
    p.mach   = 1.;
    rejected = false;
    try
    {
        const KITPProfile invalid(p);
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("Invalid Mach accepted");
    std::cout
        << "KITP profiles passed: supplied equations, origin, finite cutoff, "
           "vertical column normalization/symmetry, invalid inputs\n";
}
