#ifndef GRHD_TECLYN_HYDRO_LEVEL_HPP_
#define GRHD_TECLYN_HYDRO_LEVEL_HPP_
#include "FluidParameters.hpp"
#include "GRAmrLevel.hpp"
#include "HydroKernels.hpp"
#include "MichelData.hpp"
#include <memory>
class HydroLevel : public GRAmrLevel
{
  public:
    using GRAmrLevel::GRAmrLevel;
    static void variableSetUp();
    void initData() override;
    void specific_eval_rhs(amrex::MultiFab &, amrex::MultiFab &,
                           amrex::Real) override;
    void specific_update_ode(amrex::MultiFab &) override;
    void specific_advance() override;
    void specific_post_timestep() override;
    void specific_post_init() override;
    void specific_post_restart() override;
    void specific_post_checkpoint(const std::string &, std::ostream &) override;
    void tag_cells(amrex::TagBoxArray &, amrex::Real) override {}
    void computeInitialDt(int, int, amrex::Vector<int> &,
                          const amrex::Vector<amrex::IntVect> &,
                          amrex::Vector<amrex::Real> &, amrex::Real) override;
    void computeNewDt(int, int, amrex::Vector<int> &,
                      const amrex::Vector<amrex::IntVect> &,
                      amrex::Vector<amrex::Real> &,
                      amrex::Vector<amrex::Real> &, amrex::Real, int) override;

  private:
    FluidParameters params;
    long reset_events = 0;
    double added_mass = 0., removed_mass = 0.;
    void recover(amrex::MultiFab &, bool ghosts);
    double timestep(double stop_time);
    void diagnostics();
    std::string restart_signature() const;
    std::unique_ptr<amrex::MultiFab> bh_reference;
    std::array<double, 3> position(int, int, int) const;
    bool held_cell(int, int, int) const;
    void build_bh_reference(const amrex::MultiFab &);
    void apply_bh_boundary(amrex::MultiFab &, bool);
    void michel_diagnostics();
    void torus_diagnostics();
    void init_binary();
    void binary_fluid_boundary(amrex::MultiFab &);
    void binary_diagnostics();
};
#endif
