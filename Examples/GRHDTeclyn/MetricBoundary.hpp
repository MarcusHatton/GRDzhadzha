#ifndef GRHD_TECLYN_METRIC_BOUNDARY_HPP_
#define GRHD_TECLYN_METRIC_BOUNDARY_HPP_
#include "BoundaryConditions.hpp"

// Global BCs remain foextrap for fluid ghost filling. Apply native Sommerfeld
// only to the metric components, so conservative fluid RHS is not overwritten.
class MetricBoundary : public BoundaryConditions
{
  public:
    explicit MetricBoundary(const amrex::Geometry &geom)
    {
        define(geom);
        m_params.lo_condition.fill(SOMMERFELD_BC);
        m_params.hi_condition.fill(SOMMERFELD_BC);
    }
    void apply(amrex::MultiFab &rhs, const amrex::MultiFab &soln) const
    {
        amrex::MultiFab metric(rhs, amrex::make_alias, 0, NUM_CCZ4_VARS);
        apply_sommerfeld_boundaries(metric, soln);
    }
};
#endif
