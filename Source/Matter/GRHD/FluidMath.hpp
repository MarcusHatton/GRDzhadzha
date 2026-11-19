#ifndef GRHD_FLUID_MATH_HPP_
#define GRHD_FLUID_MATH_HPP_

// The scalar hydro kernels can also be used without Chombo's global Tensor
// class (GRTeclyn uses that name for a namespace). The default ABI is
// unchanged.
#ifndef GRHD_PORTABLE_TENSORS
#include "Tensor.hpp"
#include "TensorAlgebra.hpp"
namespace GRHD
{
constexpr int fluid_dimension = CH_SPACEDIM;
}
#else
#include <array>
#include <cstddef>

namespace GRHD
{
constexpr int fluid_dimension = 3;
template <int rank, class T> struct Tensor
{
    std::array<Tensor<rank - 1, T>, 3> values{};
    Tensor() = default;
    Tensor(T value) { *this = value; }
    Tensor &operator=(T value)
    {
        for (auto &entry : values)
            entry = value;
        return *this;
    }
    auto &operator[](std::size_t i) { return values[i]; }
    const auto &operator[](std::size_t i) const { return values[i]; }
};
template <class T> struct Tensor<1, T>
{
    std::array<T, 3> values{};
    Tensor() = default;
    Tensor(T value) { values.fill(value); }
    Tensor &operator=(T value)
    {
        values.fill(value);
        return *this;
    }
    T &operator[](std::size_t i) { return values[i]; }
    const T &operator[](std::size_t i) const { return values[i]; }
};
namespace TensorAlgebra
{
template <class T>
Tensor<1, T> lower_all(const Tensor<1, T> &v, const Tensor<2, T> &g)
{
    Tensor<1, T> result;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            result[i] += g[i][j] * v[j];
    return result;
}
template <class T>
T compute_dot_product(const Tensor<1, T> &v, const Tensor<1, T> &w,
                      const Tensor<2, T> &g)
{
    T result = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            result += g[i][j] * v[i] * w[j];
    return result;
}
template <class T> T compute_determinant_sym(const Tensor<2, T> &g)
{
    return g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[1][2]) -
           g[0][1] * (g[0][1] * g[2][2] - g[1][2] * g[0][2]) +
           g[0][2] * (g[0][1] * g[1][2] - g[1][1] * g[0][2]);
}
template <class T> Tensor<2, T> compute_inverse_sym(const Tensor<2, T> &g)
{
    const T det = compute_determinant_sym(g);
    Tensor<2, T> out;
    out[0][0] = (g[1][1] * g[2][2] - g[1][2] * g[1][2]) / det;
    out[1][1] = (g[0][0] * g[2][2] - g[0][2] * g[0][2]) / det;
    out[2][2] = (g[0][0] * g[1][1] - g[0][1] * g[0][1]) / det;
    out[0][1] = out[1][0] = (g[0][2] * g[1][2] - g[0][1] * g[2][2]) / det;
    out[0][2] = out[2][0] = (g[0][1] * g[1][2] - g[0][2] * g[1][1]) / det;
    out[1][2] = out[2][1] = (g[0][1] * g[0][2] - g[0][0] * g[1][2]) / det;
    return out;
}
} // namespace TensorAlgebra
} // namespace GRHD
#endif
#endif
