#ifndef GRHD_TECLYN_SCHWARZSCHILD_DATA_HPP_
#define GRHD_TECLYN_SCHWARZSCHILD_DATA_HPP_
#include "HydroKernels.hpp"
#include <array>

inline void fill_schwarzschild_geometry(TeclynHydro::MutableArray s, int i,
                                        int j, int k,
                                        const std::array<double, 3> &x,
                                        double mass, double inner_radius)
{
    const double radius = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    std::array<double, 3> n{1., 0., 0.};
    if (radius > 0)
        for (int a = 0; a < 3; ++a)
            n[a] = x[a] / radius;
    // The regularized extension is confined to the held interior.
    const double r = std::max(radius, 0.5 * inner_radius);
    const double q = 2 * mass / r, A = 1 + q, chi = std::pow(A, -1. / 3.);
    const double K = q * (1 + 1.5 * q) / (r * std::pow(A, 1.5));
    for (int c = 0; c < NUM_VARS; ++c)
        s(i, j, k, c) = 0;
    s(i, j, k, c_chi)   = chi;
    s(i, j, k, c_lapse) = 1 / std::sqrt(A);
    s(i, j, k, c_K)     = K;
    for (int a = 0; a < 3; ++a)
    {
        s(i, j, k, c_shift1 + a) = q / A * n[a];
        s(i, j, k, c_Gamma1 + a) =
            2 * q * (2 + 3 * q) / (3 * r * std::pow(A, 5. / 3.)) * n[a];
        for (int b = a; b < 3; ++b)
        {
            const double gij = (a == b ? 1. : 0.) + q * n[a] * n[b];
            const double kij = q / (r * std::sqrt(A)) *
                               ((a == b ? 1. : 0.) - (2 + q / 2) * n[a] * n[b]);
            s(i, j, k, sym_var_idx(c_h11, a, b)) = chi * gij;
            s(i, j, k, sym_var_idx(c_A11, a, b)) = chi * (kij - gij * K / 3);
        }
    }
}
#endif
