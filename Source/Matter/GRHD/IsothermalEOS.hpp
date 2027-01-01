/* GRChombo
 * Copyright 2012 The GRChombo collaboration.
 * Please refer to LICENSE in GRChombo's root directory.
 */

#ifndef GRHD_ISOTHERMALEOS_HPP_
#define GRHD_ISOTHERMALEOS_HPP_

#include "GRHDVars.hpp"
#include "FluidMath.hpp"
#include <cmath>

//! A gas whose temperature p / rho is prescribed (a function of position).
/*!
 * It radiates whatever it must to stay at that temperature, so there is no
 * energy equation: only D and S_i are evolved. The internal energy is an
 * ideal gas's, eps = (p / rho) / (Gamma - 1), and sound is isothermal,
 * c_s^2 = p / (rho h). The interface is IdealGasEOS's, so the flux and
 * Riemann kernels take either.
 */
class IsothermalEOS
{
  public:
    explicit IsothermalEOS(double a_adiabatic_index = 5.0 / 3.0)
        : m_adiabatic_index(a_adiabatic_index)
    {
    }

    double adiabatic_index() const { return m_adiabatic_index; }

    double eps(double temperature) const
    {
        return temperature / (m_adiabatic_index - 1.0);
    }

    //! h at a given temperature p / rho
    double enthalpy(double temperature) const
    {
        return 1.0 + eps(temperature) + temperature;
    }

    template <class data_t>
    data_t compute_specific_enthalpy(const data_t &rho, const data_t &eps,
                                     const data_t &pressure) const
    {
        return 1.0 + eps + pressure / rho;
    }

    template <class data_t>
    data_t compute_sound_speed_squared(const data_t &rho, const data_t &eps,
                                       const data_t &pressure) const
    {
        return pressure / (rho * compute_specific_enthalpy(rho, eps, pressure));
    }

  private:
    double m_adiabatic_index;
};

namespace GRHD
{
//! Primitives from (D, S_i) at a known temperature p / rho. With h known,
//! S^2 = (D h)^2 (W^2 - 1) gives W at once: no iteration, and no failure
//! while D > 0.
inline Primitive<double>
recover_primitive_isothermal(double D, const Tensor<1, double> &S_L,
                             double temperature, const IsothermalEOS &eos,
                             const Tensor<2, double> &spatial_metric_UU)
{
    const double Dh = D * eos.enthalpy(temperature);
    Tensor<1, double> S_U;
    double S_squared = 0.0;
    FOR(i)
    {
        S_U[i] = 0.0;
        FOR(j) { S_U[i] += spatial_metric_UU[i][j] * S_L[j]; }
        S_squared += S_U[i] * S_L[i];
    }
    const double W = std::sqrt(1.0 + S_squared / (Dh * Dh));

    Primitive<double> primitive;
    primitive.rho = D / W;
    primitive.pressure = primitive.rho * temperature;
    primitive.eps = eos.eps(temperature);
    FOR(i) { primitive.velocity_U[i] = S_U[i] / (Dh * W); }
    return primitive;
}
} // namespace GRHD

#endif /* GRHD_ISOTHERMALEOS_HPP_ */
