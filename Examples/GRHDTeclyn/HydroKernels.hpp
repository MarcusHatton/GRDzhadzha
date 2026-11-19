#ifndef GRHD_TECLYN_HYDRO_KERNELS_HPP_
#define GRHD_TECLYN_HYDRO_KERNELS_HPP_
#include "IdealGasEOS.hpp"
#include "StateVariables.hpp"
#include "StaticMetric.hpp"
#include "Tensor.hpp"
#include <AMReX_Array4.H>
#include <sstream>
#include <stdexcept>

#ifdef AMREX_USE_GPU
#error                                                                         \
    "This adapter is CPU-only; the shared recovery kernels are not device annotated"
#endif

namespace TeclynHydro
{
static_assert(AMREX_SPACEDIM == 3,
              "This adapter requires three spatial dimensions");
static_assert(sizeof(amrex::Real) == sizeof(double),
              "This adapter requires double precision");
using Array        = amrex::Array4<const amrex::Real>;
using MutableArray = amrex::Array4<amrex::Real>;
using Vector       = GRHD::Tensor<1, double>;
using Matrix       = GRHD::Tensor<2, double>;

inline GRHD::CellGeometry geometry(Array state, int i, int j, int k)
{
    GRHD::CellGeometry g;
    const double chi = state(i, j, k, c_chi);
    if (!(chi > 0) || !(state(i, j, k, c_lapse) > 0))
        throw std::runtime_error("Nonpositive metric chi/lapse");
    for (int a = 0; a < 3; ++a)
    {
        g.shift_U[a] = state(i, j, k, c_shift1 + a);
        for (int b = 0; b < 3; ++b)
        {
            g.spatial_metric_LL[a][b] =
                state(i, j, k, sym_var_idx(c_h11, a, b)) / chi;
            g.extrinsic_curvature_LL[a][b] =
                state(i, j, k, sym_var_idx(c_A11, a, b)) / chi +
                g.spatial_metric_LL[a][b] * state(i, j, k, c_K) / 3;
        }
    }
    const auto &m    = g.spatial_metric_LL;
    const double det = GRHD::TensorAlgebra::compute_determinant_sym(m);
    if (!(m[0][0] > 0 && m[0][0] * m[1][1] - m[0][1] * m[0][1] > 0 && det > 0 &&
          std::isfinite(det)))
    {
        std::ostringstream message;
        message << "Nonpositive spatial metric at " << i << ',' << j << ',' << k
                << ": chi=" << chi << " lapse=" << state(i, j, k, c_lapse)
                << " gamma=" << m[0][0] << ',' << m[0][1] << ',' << m[0][2]
                << ',' << m[1][1] << ',' << m[1][2] << ',' << m[2][2]
                << " det=" << det;
        throw std::runtime_error(message.str());
    }
    g.spatial_metric_UU = GRHD::TensorAlgebra::compute_inverse_sym(m);
    g.lapse             = state(i, j, k, c_lapse);
    return g;
}
inline double volume(const GRHD::CellGeometry &g)
{
    return std::sqrt(
        GRHD::TensorAlgebra::compute_determinant_sym(g.spatial_metric_LL));
}
inline GRHD::Primitive<double> primitive(Array s, int i, int j, int k,
                                         const IdealGasEOS &eos)
{
    GRHD::Primitive<double> p;
    p.rho      = s(i, j, k, c_rho);
    p.pressure = s(i, j, k, c_pressure);
    p.eps      = p.pressure / ((eos.adiabatic_index() - 1) * p.rho);
    for (int a = 0; a < 3; ++a)
        p.velocity_U[a] = s(i, j, k, c_v1 + a);
    return p;
}
inline GRHD::Conserved<double> conserved(Array s, int i, int j, int k,
                                         double sqrtg)
{
    auto q = GRHD::zero_conserved<double>();
    q.D    = s(i, j, k, c_D) / sqrtg;
    q.tau  = s(i, j, k, c_tau) / sqrtg;
    for (int a = 0; a < 3; ++a)
        q.S_L[a] = s(i, j, k, c_S1 + a) / sqrtg;
    return q;
}
inline void store_primitive(MutableArray s, int i, int j, int k,
                            const GRHD::Primitive<double> &p)
{
    s(i, j, k, c_rho)      = p.rho;
    s(i, j, k, c_pressure) = p.pressure;
    for (int a = 0; a < 3; ++a)
        s(i, j, k, c_v1 + a) = p.velocity_U[a];
}
inline void store_conserved(MutableArray s, int i, int j, int k,
                            const GRHD::Conserved<double> &q, double sqrtg)
{
    s(i, j, k, c_D)   = sqrtg * q.D;
    s(i, j, k, c_tau) = sqrtg * q.tau;
    for (int a = 0; a < 3; ++a)
        s(i, j, k, c_S1 + a) = sqrtg * q.S_L[a];
}
inline GRHD::CellGeometry face_geometry(const GRHD::CellGeometry &lo,
                                        const GRHD::CellGeometry &hi)
{
    auto g  = lo;
    g.lapse = 0.5 * (lo.lapse + hi.lapse);
    for (int a = 0; a < 3; ++a)
    {
        g.shift_U[a] = 0.5 * (lo.shift_U[a] + hi.shift_U[a]);
        for (int b = 0; b < 3; ++b)
            g.spatial_metric_LL[a][b] =
                0.5 * (lo.spatial_metric_LL[a][b] + hi.spatial_metric_LL[a][b]);
    }
    g.spatial_metric_UU =
        GRHD::TensorAlgebra::compute_inverse_sym(g.spatial_metric_LL);
    return g;
}
// i,j,k identify the right cell of a face, so both neighbouring cells use
// the identical numerical flux, including across MultiFab box boundaries.
inline GRHD::Flux<double> face_flux(Array s, int i, int j, int k, int dir,
                                    const IdealGasEOS &eos,
                                    const GRHD::AtmosphereOptions &floor)
{
    const int di = dir == 0, dj = dir == 1, dk = dir == 2;
    const auto left  = primitive(s, i - di, j - dj, k - dk, eos);
    const auto right = primitive(s, i, j, k, eos);
    const auto sl    = GRHD::compute_limited_slope(
        primitive(s, i - 2 * di, j - 2 * dj, k - 2 * dk, eos), left, right);
    const auto sr = GRHD::compute_limited_slope(
        left, right, primitive(s, i + di, j + dj, k + dk, eos));
    const auto g = face_geometry(geometry(s, i - di, j - dj, k - dk),
                                 geometry(s, i, j, k));
    auto f       = GRHD::compute_muscl_hlle_flux(
        left, right, sl, sr, eos, g.spatial_metric_LL, g.spatial_metric_UU, dir,
        g.lapse, g.shift_U, floor);
    const double sqrtg  = volume(g);
    f.D                *= sqrtg;
    f.tau              *= sqrtg;
    for (int a = 0; a < 3; ++a)
        f.S_L[a] *= sqrtg;
    return f;
}
inline GRHD::Conserved<double> source(Array s, int i, int j, int k,
                                      const IdealGasEOS &eos, double dx)
{
    const auto g       = geometry(s, i, j, k);
    const double sqrtg = volume(g);
    GRHD::StaticMetricDerivatives<double> deriv;
    for (int dir = 0; dir < 3; ++dir)
    {
        const int di = dir == 0, dj = dir == 1, dk = dir == 2;
        const auto lo    = geometry(s, i - di, j - dj, k - dk);
        const auto hi    = geometry(s, i + di, j + dj, k + dk);
        deriv.lapse[dir] = (hi.lapse - lo.lapse) / (2 * dx);
        for (int a = 0; a < 3; ++a)
        {
            deriv.shift_U[a][dir] = (hi.shift_U[a] - lo.shift_U[a]) / (2 * dx);
            for (int b = 0; b < 3; ++b)
                deriv.spatial_metric_LL[dir][a][b] =
                    (hi.spatial_metric_LL[a][b] - lo.spatial_metric_LL[a][b]) /
                    (2 * dx);
        }
    }
    // Densitized evolution: the volume factor is already in U and the face
    // flux. Leave log(sqrt(gamma)) derivatives zero; do NOT add -U*dlogg/dt.
    auto q = GRHD::compute_static_metric_source_terms(
        primitive(s, i, j, k, eos), conserved(s, i, j, k, sqrtg), eos, g,
        deriv);
    q.D   *= sqrtg;
    q.tau *= sqrtg;
    for (int a = 0; a < 3; ++a)
        q.S_L[a] *= sqrtg;
    return q;
}
} // namespace TeclynHydro
#endif
