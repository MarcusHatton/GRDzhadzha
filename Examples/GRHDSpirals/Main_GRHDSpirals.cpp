/* GRChombo
 * Copyright 2012 The GRChombo collaboration.
 * Please refer to LICENSE in GRChombo's root directory.
 */

// A Keplerian disk around one black hole, stirred by an orbiting companion:
// isothermal GRHD in the equatorial plane of Kerr, on a log-polar mesh.
// README.md describes the equations, the units and the tests. Needs MPI.

#include "EquatorialKerrSchild.hpp"
#include "FiniteVolume.hpp"
#include "IsothermalEOS.hpp"
#include "StaticMetric.hpp"

#include "DisjointBoxLayout.H"
#include "FArrayBox.H"
#include "LevelData.H"
#include "SPMD.H"

#include "hdf5.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

using GRHD::CellGeometry;
using GRHD::Conserved;
using GRHD::Flux;
using GRHD::Primitive;
using GRHD::StaticMetricDerivatives;

namespace
{
constexpr double pi = 3.14159265358979323846;
constexpr int num_guard = 2;

enum Edge
{
    fixed_edge,
    outflow_edge
};

enum InitialData
{
    keplerian_disk, // circular geodesics, and the plunge inside the ISCO
    infall_flow,    // cold steady infall from rest at infinity (a test)
    radial_kick     // the disk with a small radial velocity (a test)
};

// Lengths and times are in units with G M = 1, as in the Newtonian problem,
// and separation_rg sets the speed of light: c^2 = separation_rg / a.
struct Params
{
    int n = 256;                 // zones in azimuth
    double r0 = 0.1, r1 = 4.0;   // edges; r1 is rounded to a whole ring
    double sigma0 = 1.0;         // initial surface density
    double mach = 10.0;          // T = p / rho = G M / (r mach^2)
    double cfl = 0.4;
    double theta = 1.5;          // minmod's theta
    double q = 1.0, a = 10.0;    // the companion's mass ratio, separation
    double separation_rg = 1e3;  // a in units of G M / c^2
    double spin = 0.0;           // J c / (G M^2)
    Edge inner = fixed_edge, outer = fixed_edge;
    InitialData initial = keplerian_disk;
    double kick = 1e-4;          // v_r / v_phi of radial_kick

    double orbits = 1.0;         // run length, in 2 pi sqrt(1 / GM) (r = 1)
    int frames = 100;
    double minutes = 0.0;        // stop after this much wall clock
    bool restart = false;
    std::string out = "output/spirals";

    double rg() const { return a / separation_rg; }
    double light() const { return std::sqrt(separation_rg / a); }
};

// ------------------------------------------------------------------- MPI

int my_rank()
{
    int r = 0;
    MPI_Comm_rank(Chombo_MPI::comm, &r);
    return r;
}

int num_ranks()
{
    int s = 1;
    MPI_Comm_size(Chombo_MPI::comm, &s);
    return s;
}

long global_sum(long x)
{
    MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_LONG, MPI_SUM, Chombo_MPI::comm);
    return x;
}

double global_min(double x)
{
    MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_DOUBLE, MPI_MIN, Chombo_MPI::comm);
    return x;
}

// ------------------------------------------------------------------ HDF5

void check(bool ok, const std::string &what)
{
    if (!ok)
        throw std::runtime_error(what);
}

struct File
{
    hid_t id;
    File(const std::string &path, bool write)
        : id(write ? H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT,
                               H5P_DEFAULT)
                   : H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT))
    {
        check(id >= 0, "cannot open " + path);
    }
    ~File() { H5Fclose(id); }

    void write(const char *name, const std::vector<double> &x,
               std::vector<hsize_t> dims)
    {
        hid_t space = dims.empty()
                          ? H5Screate(H5S_SCALAR)
                          : H5Screate_simple(int(dims.size()), dims.data(),
                                             nullptr);
        hid_t set = H5Dcreate2(id, name, H5T_NATIVE_DOUBLE, space, H5P_DEFAULT,
                               H5P_DEFAULT, H5P_DEFAULT);
        const herr_t e = H5Dwrite(set, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                                  H5P_DEFAULT, x.data());
        H5Dclose(set);
        H5Sclose(space);
        check(set >= 0 && e >= 0, std::string("cannot write ") + name);
    }
    void write(const char *name, double x) { write(name, {x}, {}); }

    void read(const char *name, std::vector<double> &x)
    {
        hid_t set = H5Dopen2(id, name, H5P_DEFAULT);
        check(set >= 0, std::string("no dataset ") + name);
        hid_t space = H5Dget_space(set);
        const bool fits = H5Sget_simple_extent_npoints(space) == hssize_t(x.size());
        const herr_t e = fits ? H5Dread(set, H5T_NATIVE_DOUBLE, H5S_ALL,
                                        H5S_ALL, H5P_DEFAULT, x.data())
                              : -1;
        H5Sclose(space);
        H5Dclose(set);
        check(e >= 0, std::string("cannot read ") + name);
    }
    double read(const char *name)
    {
        std::vector<double> x(1);
        read(name, x);
        return x[0];
    }
};

// ---------------------------------------------------------------- storage

// One component of a FArrayBox as an (i, j) array, ring by zone
struct View
{
    double *p;
    int ilo, jlo, ni;
    View(FArrayBox &f, int comp)
        : p(f.dataPtr(comp)), ilo(f.box().smallEnd(0)), jlo(f.box().smallEnd(1)),
          ni(f.box().size(0))
    {
    }
    double &operator()(int i, int j) const
    {
        return p[(i - ilo) + ni * (j - jlo)];
    }
};

// The state: D, S_r, S_phi. What is reconstructed: rho, dr/dt, r dphi/dt.
// Both the coordinate velocities are smooth through the horizon, and are the
// Newtonian v_r and v_phi far from the hole.
constexpr int num_vars = 3;

struct Gas
{
    std::array<double, num_vars> w;
};

// ------------------------------------------------------------- the solver

class Spirals
{
  public:
    explicit Spirals(const Params &params)
        : m_p(params), m_metric(metric_params(params)), m_eos(),
          m_dphi(2.0 * pi / params.n),
          m_nr(int(std::floor(std::log(params.r1 / params.r0) / m_dphi + 0.5))),
          m_omega(std::sqrt((1.0 + params.q) / (params.a * params.a * params.a)))
    {
        make_mesh();
        make_layout();
        initialize();
    }

    double time() const { return m_t; }
    double last_dt() const { return m_dt; }
    long steps() const { return m_step; }
    long zones() const { return long(m_nr) * m_p.n; }

    // RK2 (Heun), as in spirals.cart: the companion moves between the stages
    void step()
    {
        m_dt = timestep();
        const DataIterator dit = m_u.dataIterator();
        for (DataIterator d(dit); d.ok(); ++d)
            m_u0[d()].copy(m_u[d()]);
        euler(m_t, m_dt, true); // timestep() left the primitives
        euler(m_t + m_dt, m_dt, false);
        for (DataIterator d(dit); d.ok(); ++d)
        {
            m_u[d()].plus(m_u0[d()]);
            m_u[d()] *= 0.5;
        }
        m_t += m_dt;
        ++m_step;
    }

    double timestep()
    {
        primitives(m_t);
        double rate = 0.0;
        const double c = m_p.light();
        for (DataIterator d = m_u.dataIterator(); d.ok(); ++d)
        {
            const Box &b = m_grids[d()];
            const auto w = views(m_w[d()]);
            for (int j = b.smallEnd(1); j <= b.bigEnd(1); ++j)
                for (int i = b.smallEnd(0); i <= b.bigEnd(0); ++i)
                {
                    const Ring &ring = m_rings[i + num_guard];
                    CellGeometry g = ring.cell;
                    g.lapse = lapse(ring.cell.lapse,
                                    tide(ring.r, zone_angle(j), m_t).potential);
                    const auto prim = primitive(get(w, i, j), ring.r,
                                                ring.temperature, g);
                    double speed[2];
                    for (int dir = 0; dir < 2; ++dir)
                    {
                        const auto s = GRHD::compute_characteristic_speeds(
                            prim, m_eos, g.spatial_metric_LL,
                            g.spatial_metric_UU, dir, g.lapse, g.shift_U);
                        speed[dir] =
                            std::max(std::abs(s.lower), std::abs(s.upper));
                    }
                    rate = std::max(rate, speed[0] / ring.width +
                                              speed[1] / m_dphi);
                }
        }
        // from c t to t
        const double dt = global_min(m_p.cfl / rate) / c;
        if (!std::isfinite(dt) || dt <= 0.0)
            throw std::runtime_error("the time step is not finite");
        return dt;
    }

    // One frame, with the names and units of spirals.cart's reports, so that
    // its analysis reads both.
    void write_frame(const std::string &path)
    {
        const double c = m_p.light();
        const double dt = timestep();
        rates(m_t, true); // the solver's fluxes for the current state
        const long capped = global_sum(m_capped);
        enum
        {
            sigma,
            mass_density,
            v_r,
            v_phi,
            ang_mom,
            torque,
            num_zone
        };
        const int nr = m_nr, n = m_p.n;
        std::vector<std::vector<double>> zone(
            num_zone, std::vector<double>(size_t(nr) * n, 0.0));
        std::vector<std::vector<double>> face(
            2, std::vector<double>(size_t(nr + 1) * n, 0.0));
        for (DataIterator d = m_u.dataIterator(); d.ok(); ++d)
        {
            const Box &b = m_grids[d()];
            const auto u = views(m_u[d()]);
            const auto w = views(m_w[d()]);
            const auto fr = views(m_fr[d()]);
            const View tq(m_torque[d()], 0);
            for (int j = b.smallEnd(1); j <= b.bigEnd(1); ++j)
            {
                for (int i = b.smallEnd(0); i <= b.bigEnd(0); ++i)
                {
                    const Ring &ring = m_rings[i + num_guard];
                    const size_t k = size_t(i) * n + j;
                    // a zone's proper volume over its flat area r dr dphi
                    const double vol = ring.volume / (ring.r * ring.width);
                    zone[sigma][k] = w[0](i, j);
                    zone[mass_density][k] = u[0](i, j) * vol;
                    zone[v_r][k] = w[1](i, j) * c;
                    zone[v_phi][k] = w[2](i, j) * c;
                    zone[ang_mom][k] = u[2](i, j) * vol * c;
                    zone[torque][k] = tq(i, j) * vol * c * c;
                }
                const int ihi = b.bigEnd(0) == nr - 1 ? nr : b.bigEnd(0);
                for (int i = b.smallEnd(0); i <= ihi; ++i)
                {
                    const Face &f = m_faces[i];
                    const size_t k = size_t(i) * n + j;
                    face[0][k] = fr[0](i, j) * f.area / f.r * c;
                    face[1][k] = fr[2](i, j) * f.area / f.r * c * c;
                }
            }
        }
        for (auto &x : zone)
            gather(x);
        for (auto &x : face)
            gather(x);
        if (my_rank() != 0)
            return;

        double mass = 0.0, lz = 0.0;
        double lo = std::numeric_limits<double>::max(), hi = 0.0;
        for (int i = 0; i < nr; ++i)
        {
            const Ring &ring = m_rings[i + num_guard];
            for (int j = 0; j < n; ++j)
            {
                const size_t k = size_t(i) * n + j;
                mass += zone[mass_density][k] * ring.r * ring.width * m_dphi;
                lz += zone[ang_mom][k] * ring.r * ring.width * m_dphi;
                lo = std::min(lo, zone[sigma][k]);
                hi = std::max(hi, zone[sigma][k]);
            }
        }
        const std::string part = path + ".part";
        {
            File h(part, true);
            const std::vector<hsize_t> zd = {hsize_t(nr), hsize_t(n)};
            const std::vector<hsize_t> fd = {hsize_t(nr + 1), hsize_t(n)};
            h.write("surface_density", zone[sigma], zd);
            h.write("mass_density", zone[mass_density], zd);
            h.write("radial_velocity", zone[v_r], zd);
            h.write("azimuthal_velocity", zone[v_phi], zd);
            h.write("zone_angular_momentum", zone[ang_mom], zd);
            h.write("companion_torque", zone[torque], zd);
            h.write("face_mass_flux", face[0], fd);
            h.write("face_am_flux", face[1], fd);
            const double angle = m_omega * m_t;
            h.write("t", m_t);
            h.write("dt", dt);
            h.write("step", double(m_step));
            h.write("mass", mass);
            h.write("lz", lz);
            h.write("min_sigma", lo);
            h.write("max_sigma", hi);
            h.write("binary_orbits", angle / (2.0 * pi));
            h.write("secondary_x", m_p.a * std::cos(angle));
            h.write("secondary_y", m_p.a * std::sin(angle));
            h.write("speed_limit_hits", double(capped));
        }
        check(std::rename(part.c_str(), path.c_str()) == 0, "cannot write " + path);
        std::cout << std::setprecision(6) << "t " << m_t << "  binary orbit "
                  << angle_orbits() << "  step " << m_step << "  dt " << dt
                  << "  mass " << mass << "  lz " << lz << "  sigma " << lo
                  << ".." << hi;
        if (capped > 0)
            std::cout << "  speed limit hits " << capped;
        std::cout << std::endl;
    }

    void write_mesh(const std::string &path) const
    {
        if (my_rank() != 0)
            return;
        File h(path, true);
        std::vector<double> rf;
        for (const Face &f : m_faces)
            rf.push_back(f.r);
        h.write("r_faces", rf, {hsize_t(rf.size())});
        h.write("mach", m_p.mach);
        h.write("q", m_p.q);
        h.write("a", m_p.a);
        h.write("separation_rg", m_p.separation_rg);
        h.write("spin", m_p.spin);
        h.write("rg", m_p.rg());
        h.write("r_isco", m_metric.isco());
        h.write("r_horizon", m_metric.horizon());
    }

    void write_checkpoint(const std::string &path)
    {
        std::vector<std::vector<double>> u(
            num_vars, std::vector<double>(size_t(m_nr) * m_p.n, 0.0));
        for (DataIterator d = m_u.dataIterator(); d.ok(); ++d)
        {
            const Box &b = m_grids[d()];
            const auto v = views(m_u[d()]);
            for (int c = 0; c < num_vars; ++c)
                for (int j = b.smallEnd(1); j <= b.bigEnd(1); ++j)
                    for (int i = b.smallEnd(0); i <= b.bigEnd(0); ++i)
                        u[c][size_t(i) * m_p.n + j] = v[c](i, j);
        }
        for (auto &x : u)
            gather(x);
        if (my_rank() != 0)
            return;
        const std::string part = path + ".part";
        {
            File h(part, true);
            const std::vector<hsize_t> dims = {hsize_t(m_nr), hsize_t(m_p.n)};
            h.write("D", u[0], dims);
            h.write("S_r", u[1], dims);
            h.write("S_phi", u[2], dims);
            h.write("t", m_t);
            h.write("step", double(m_step));
            h.write("signature", signature(), {hsize_t(signature().size())});
        }
        check(std::rename(part.c_str(), path.c_str()) == 0, "cannot write " + path);
    }

    void read_checkpoint(const std::string &path)
    {
        std::vector<std::vector<double>> u(
            num_vars, std::vector<double>(size_t(m_nr) * m_p.n));
        File h(path, false);
        std::vector<double> sig(signature().size());
        h.read("signature", sig);
        check(sig == signature(), "the checkpoint is of a different problem");
        h.read("D", u[0]);
        h.read("S_r", u[1]);
        h.read("S_phi", u[2]);
        m_t = h.read("t");
        m_step = long(h.read("step"));
        for (DataIterator d = m_u.dataIterator(); d.ok(); ++d)
        {
            const Box &b = m_grids[d()];
            const auto v = views(m_u[d()]);
            for (int c = 0; c < num_vars; ++c)
                for (int j = b.smallEnd(1); j <= b.bigEnd(1); ++j)
                    for (int i = b.smallEnd(0); i <= b.bigEnd(0); ++i)
                        v[c](i, j) = u[c][size_t(i) * m_p.n + j];
        }
    }

    void describe() const
    {
        if (my_rank() != 0)
            return;
        std::cout << "mesh " << m_nr << " x " << m_p.n << ", r " << m_p.r0
                  << " to " << m_faces.back().r << " on " << num_ranks()
                  << " ranks\n"
                  << "a = " << m_p.a << " = " << m_p.separation_rg
                  << " r_g, spin " << m_p.spin << ": r_g " << m_p.rg()
                  << ", horizon " << m_metric.horizon() << ", ISCO "
                  << m_metric.isco() << ", inner edge " << m_p.r0 / m_p.rg()
                  << " r_g\n"
                  << "q " << m_p.q << ", mach " << m_p.mach << ", inner "
                  << (m_p.inner == fixed_edge ? "fixed" : "outflow")
                  << ", outer "
                  << (m_p.outer == fixed_edge ? "fixed" : "outflow")
                  << std::endl;
    }

  private:
    // A ring of zones, its geometry taken at r, the mean of its faces
    struct Ring
    {
        double r, width;
        double volume; // integral of sqrt(gamma) dr
        double temperature;
        CellGeometry cell;
        StaticMetricDerivatives<double> d;
    };
    struct Face
    {
        double r, area; // sqrt(gamma)
        CellGeometry geom;
    };

    static EquatorialKerrSchild::params_t metric_params(const Params &p)
    {
        EquatorialKerrSchild::params_t m;
        m.mass = p.rg();
        m.spin = p.spin * p.rg();
        m.companion_mass = p.q * p.rg();
        return m;
    }

    std::vector<double> signature() const
    {
        return {double(m_p.n), m_p.r0,  m_p.r1,  m_p.sigma0,
                m_p.mach,      m_p.cfl, m_p.theta, m_p.q,
                m_p.a,         m_p.separation_rg, m_p.spin,
                double(m_p.inner), double(m_p.outer), double(m_p.initial)};
    }

    double angle_orbits() const { return m_omega * m_t / (2.0 * pi); }
    double zone_angle(int j) const { return (j + 0.5) * m_dphi; }
    double face_angle(int j) const { return j * m_dphi; }

    void make_mesh()
    {
        const auto edge = [&](int i) { return m_p.r0 * std::exp(i * m_dphi); };
        for (int i = -num_guard; i < m_nr + num_guard; ++i)
        {
            Ring ring;
            const double lo = edge(i), hi = edge(i + 1);
            ring.r = 0.5 * (lo + hi);
            ring.width = hi - lo;
            // four-point Gauss quadrature; exact where sqrt(gamma) = r
            const double x[2] = {0.3399810435848563, 0.8611363115940526};
            const double wt[2] = {0.6521451548625461, 0.3478548451374538};
            ring.volume = 0.0;
            for (int k = 0; k < 2; ++k)
                for (int s = -1; s <= 1; s += 2)
                    ring.volume +=
                        0.5 * ring.width * wt[k] *
                        m_metric.sqrt_det_gamma(ring.r +
                                                0.5 * s * x[k] * ring.width);
            ring.temperature = m_p.rg() / (ring.r * m_p.mach * m_p.mach);
            ring.cell = m_metric.geometry(ring.r);
            ring.d = m_metric.derivatives(ring.r);
            // the fluxes carry sqrt(gamma), so the sources must not
            FOR(k) { ring.d.log_sqrt_det_spatial_metric[k] = 0.0; }
            m_rings.push_back(ring);
        }
        for (int i = 0; i <= m_nr; ++i)
        {
            Face f;
            f.r = edge(i);
            f.area = m_metric.sqrt_det_gamma(f.r);
            f.geom = m_metric.geometry(f.r);
            m_faces.push_back(f);
        }
    }

    void make_layout()
    {
        // pi rings of pj boxes, one box a rank, as square as they come
        const int size = num_ranks();
        int pi_best = 1;
        double best = std::numeric_limits<double>::max();
        for (int p = 1; p <= size; ++p)
        {
            if (size % p != 0 || m_nr / p < num_guard ||
                m_p.n / (size / p) < num_guard)
                continue;
            const double cost = double(m_nr) / p + double(m_p.n) * p / size;
            if (cost < best)
            {
                best = cost;
                pi_best = p;
            }
        }
        check(best < std::numeric_limits<double>::max(),
              "too many ranks for this mesh");
        const int pj = size / pi_best;
        Vector<Box> boxes;
        Vector<int> procs;
        for (int p = 0; p < pi_best; ++p)
            for (int s = 0; s < pj; ++s)
            {
                boxes.push_back(
                    Box(IntVect(m_nr * p / pi_best, m_p.n * s / pj, 0),
                        IntVect(m_nr * (p + 1) / pi_best - 1,
                                m_p.n * (s + 1) / pj - 1, 0)));
                procs.push_back(p * pj + s);
            }
        const Box domain_box(IntVect::Zero, IntVect(m_nr - 1, m_p.n - 1, 0));
        const bool periodic[CH_SPACEDIM] = {false, true, false};
        const ProblemDomain domain(domain_box, periodic);
        m_grids.define(boxes, procs, domain);

        const IntVect ghost(num_guard, num_guard, 0);
        m_u.define(m_grids, num_vars, ghost);
        m_u0.define(m_grids, num_vars, ghost);
        m_w.define(m_grids, num_vars, ghost);
        m_slope.define(m_grids, num_vars, ghost);
        // a zone's entry is the flux through its lower face
        m_fr.define(m_grids, num_vars, ghost);
        m_fp.define(m_grids, num_vars, ghost);
        m_du.define(m_grids, num_vars, ghost);
        m_torque.define(m_grids, 1, ghost);
    }

    static std::array<View, num_vars> views(FArrayBox &f)
    {
        return {{View(f, 0), View(f, 1), View(f, 2)}};
    }
    static Gas get(const std::array<View, num_vars> &v, int i, int j)
    {
        return {{{v[0](i, j), v[1](i, j), v[2](i, j)}}};
    }

    EquatorialKerrSchild::Tide tide(double r, double phi, double t) const
    {
        return tide(r, std::cos(phi), std::sin(phi), t);
    }
    EquatorialKerrSchild::Tide tide(double r, double c, double s,
                                    double t) const
    {
        const double angle = m_omega * t;
        return m_metric.tide(r, c, s, m_p.a * std::cos(angle),
                             m_p.a * std::sin(angle));
    }
    static double lapse(double alone, double potential)
    {
        return std::sqrt(alone * alone + 2.0 * potential);
    }

    // The Eulerian primitives of gas with the given coordinate velocities
    Primitive<double> primitive(const Gas &g, double r, double temperature,
                                const CellGeometry &geom) const
    {
        Primitive<double> p;
        p.rho = g.w[0];
        p.pressure = p.rho * temperature;
        p.eps = m_eos.eps(temperature);
        p.velocity_U[0] = (g.w[1] + geom.shift_U[0]) / geom.lapse;
        p.velocity_U[1] = (g.w[2] / r + geom.shift_U[1]) / geom.lapse;
        p.velocity_U[2] = 0.0;
        // only a reconstruction across a very steep plunge could break this
        const double v2 =
            GRHD::compute_velocity_squared(p.velocity_U, geom.spatial_metric_LL);
        const double v2_max = 1.0 - 1e-8;
        if (v2 > v2_max)
        {
            const double s = std::sqrt(v2_max / v2);
            FOR(k) { p.velocity_U[k] *= s; }
            ++m_capped;
        }
        return p;
    }

    Gas initial_gas(const Ring &ring) const
    {
        const double r = ring.r;
        Gas g;
        g.w[0] = m_p.sigma0;
        if (m_p.initial == infall_flow)
        {
            double vr, vp;
            m_metric.infall(r, 1.0, 0.0, vr, vp);
            const double W = lorentz(vr, vp, ring.cell);
            // rho W sqrt(gamma) dr/dt is the same at every radius
            g.w[0] = m_p.sigma0 * m_p.rg() /
                     (W * m_metric.sqrt_det_gamma(r) * std::abs(vr));
            g.w[1] = vr;
            g.w[2] = r * vp;
            return g;
        }
        const double r_isco = m_metric.isco();
        if (r >= r_isco)
        {
            g.w[1] = 0.0;
            g.w[2] = r * m_metric.orbital_frequency(r);
            if (m_p.initial == radial_kick)
                g.w[1] = m_p.kick * g.w[2];
        }
        else
        {
            double energy, ang_mom, vr, vp;
            m_metric.circular_orbit(r_isco, energy, ang_mom);
            m_metric.infall(r, energy, ang_mom, vr, vp);
            g.w[1] = vr;
            g.w[2] = r * vp;
        }
        return g;
    }

    double lorentz(double vr, double vp, const CellGeometry &geom) const
    {
        Tensor<1, double> v;
        v[0] = (vr + geom.shift_U[0]) / geom.lapse;
        v[1] = vp / geom.lapse;
        v[2] = 0.0;
        return GRHD::compute_lorentz_factor(v, geom.spatial_metric_LL);
    }

    void initialize()
    {
        for (DataIterator d = m_u.dataIterator(); d.ok(); ++d)
        {
            const Box &b = m_grids[d()];
            const auto u = views(m_u[d()]);
            for (int i = b.smallEnd(0); i <= b.bigEnd(0); ++i)
            {
                const Ring &ring = m_rings[i + num_guard];
                const Gas g = initial_gas(ring);
                for (int j = b.smallEnd(1); j <= b.bigEnd(1); ++j)
                {
                    CellGeometry geom = ring.cell;
                    geom.lapse =
                        lapse(geom.lapse,
                              tide(ring.r, zone_angle(j), 0.0).potential);
                    const auto c = GRHD::compute_conserved(
                        primitive(g, ring.r, ring.temperature, geom), m_eos,
                        geom.spatial_metric_LL);
                    u[0](i, j) = c.D;
                    u[1](i, j) = c.S_L[0];
                    u[2](i, j) = c.S_L[1];
                }
            }
        }
        for (int i = -num_guard; i < m_nr + num_guard; ++i)
            m_initial.push_back(initial_gas(m_rings[i + num_guard]));
    }

    // m_w from m_u, in the zones, their neighbours and the guard rings
    void primitives(double t)
    {
        m_u.exchange();
        for (DataIterator d = m_u.dataIterator(); d.ok(); ++d)
        {
            const Box &b = m_grids[d()];
            const auto u = views(m_u[d()]);
            const auto w = views(m_w[d()]);
            const int ilo = b.smallEnd(0), ihi = b.bigEnd(0);
            const int jlo = b.smallEnd(1), jhi = b.bigEnd(1);
            for (int j = jlo - num_guard; j <= jhi + num_guard; ++j)
            {
                const double cp = std::cos(zone_angle(j));
                const double sp = std::sin(zone_angle(j));
                // neither the slopes nor the fluxes need the corners
                const int grow = (j >= jlo && j <= jhi) ? num_guard : 0;
                for (int i = std::max(0, ilo - grow);
                     i <= std::min(m_nr - 1, ihi + grow); ++i)
                {
                    const Ring &ring = m_rings[i + num_guard];
                    const double alpha = lapse(
                        ring.cell.lapse, tide(ring.r, cp, sp, t).potential);
                    Tensor<1, double> S;
                    S[0] = u[1](i, j);
                    S[1] = u[2](i, j);
                    S[2] = 0.0;
                    const auto p = GRHD::recover_primitive_isothermal(
                        u[0](i, j), S, ring.temperature, m_eos,
                        ring.cell.spatial_metric_UU);
                    w[0](i, j) = p.rho;
                    w[1](i, j) =
                        alpha * p.velocity_U[0] - ring.cell.shift_U[0];
                    w[2](i, j) =
                        ring.r * (alpha * p.velocity_U[1] - ring.cell.shift_U[1]);
                }
            }
            if (ilo == 0)
                for (int i = -num_guard; i < 0; ++i)
                    guard_ring(w, i, 0, -1.0, m_p.inner, jlo, jhi);
            if (ihi == m_nr - 1)
                for (int i = m_nr; i < m_nr + num_guard; ++i)
                    guard_ring(w, i, m_nr - 1, 1.0, m_p.outer, jlo, jhi);
        }
    }

    // A fixed edge holds the initial disk. An outflow edge copies interior
    // ring k: v_phi scaled as r^(-1/2), v_r kept only out of the mesh.
    void guard_ring(const std::array<View, num_vars> &w, int i, int k,
                    double out, Edge edge, int jlo, int jhi) const
    {
        const Gas &start = m_initial[i + num_guard];
        const double scale =
            std::sqrt(m_rings[k + num_guard].r / m_rings[i + num_guard].r);
        for (int j = jlo; j <= jhi; ++j)
        {
            if (edge == fixed_edge)
            {
                for (int c = 0; c < num_vars; ++c)
                    w[c](i, j) = start.w[c];
            }
            else
            {
                w[0](i, j) = w[0](k, j);
                w[1](i, j) = out * std::max(out * w[1](k, j), 0.0);
                w[2](i, j) = w[2](k, j) * scale;
            }
        }
    }

    Flux<double> riemann(const Gas &left, const Gas &right, double r,
                         double t_left, double t_right, int dir,
                         const CellGeometry &geom) const
    {
        const auto pl = primitive(left, r, t_left, geom);
        const auto pr = primitive(right, r, t_right, geom);
        return GRHD::compute_hlle_flux(
            pl, pr, GRHD::compute_conserved(pl, m_eos, geom.spatial_metric_LL),
            GRHD::compute_conserved(pr, m_eos, geom.spatial_metric_LL), m_eos,
            geom.spatial_metric_LL, geom.spatial_metric_UU, dir, geom.lapse,
            geom.shift_U);
    }

    static void store(const std::array<View, num_vars> &f, int i, int j,
                      const Flux<double> &x)
    {
        f[0](i, j) = x.D;
        f[1](i, j) = x.S_L[0];
        f[2](i, j) = x.S_L[1];
    }

    // The value of zone (i, j) at its lower (side = -1) or upper (+1) face
    static Gas at_face(const std::array<View, num_vars> &w,
                       const std::array<View, num_vars> &s, int i, int j,
                       double side)
    {
        Gas g;
        for (int c = 0; c < num_vars; ++c)
            g.w[c] = w[c](i, j) + 0.5 * side * s[c](i, j);
        return g;
    }

    // m_du (and m_fr, m_fp, m_torque) from m_u with the companion at time t
    void rates(double t, bool have_primitives)
    {
        if (!have_primitives)
            primitives(t);
        for (DataIterator d = m_u.dataIterator(); d.ok(); ++d)
        {
            const Box &b = m_grids[d()];
            const auto w = views(m_w[d()]);
            const auto s = views(m_slope[d()]);
            const auto fr = views(m_fr[d()]);
            const auto fp = views(m_fp[d()]);
            const auto du = views(m_du[d()]);
            const View tq(m_torque[d()], 0);
            const int ilo = b.smallEnd(0), ihi = b.bigEnd(0);
            const int jlo = b.smallEnd(1), jhi = b.bigEnd(1);

            for (int c = 0; c < num_vars; ++c)
                for (int j = jlo; j <= jhi; ++j)
                    for (int i = ilo - 1; i <= ihi + 1; ++i)
                        s[c](i, j) = GRHD::compute_limited_slope(
                            w[c](i - 1, j), w[c](i, j), w[c](i + 1, j),
                            m_p.theta);
            for (int j = jlo; j <= jhi; ++j)
            {
                const double cp = std::cos(zone_angle(j));
                const double sp = std::sin(zone_angle(j));
                for (int i = ilo; i <= ihi + 1; ++i)
                {
                    const Face &f = m_faces[i];
                    CellGeometry geom = f.geom;
                    geom.lapse =
                        lapse(geom.lapse, tide(f.r, cp, sp, t).potential);
                    store(fr, i, j,
                          riemann(at_face(w, s, i - 1, j, 1.0),
                                  at_face(w, s, i, j, -1.0), f.r,
                                  m_rings[i - 1 + num_guard].temperature,
                                  m_rings[i + num_guard].temperature, 0, geom));
                }
            }

            for (int c = 0; c < num_vars; ++c)
                for (int j = jlo - 1; j <= jhi + 1; ++j)
                    for (int i = ilo; i <= ihi; ++i)
                        s[c](i, j) = GRHD::compute_limited_slope(
                            w[c](i, j - 1), w[c](i, j), w[c](i, j + 1),
                            m_p.theta);
            for (int j = jlo; j <= jhi + 1; ++j)
            {
                const double cp = std::cos(face_angle(j));
                const double sp = std::sin(face_angle(j));
                for (int i = ilo; i <= ihi; ++i)
                {
                    const Ring &ring = m_rings[i + num_guard];
                    CellGeometry geom = ring.cell;
                    geom.lapse =
                        lapse(geom.lapse, tide(ring.r, cp, sp, t).potential);
                    store(fp, i, j,
                          riemann(at_face(w, s, i, j - 1, 1.0),
                                  at_face(w, s, i, j, -1.0), ring.r,
                                  ring.temperature, ring.temperature, 1, geom));
                }
            }

            for (int j = jlo; j <= jhi; ++j)
            {
                const double cp = std::cos(zone_angle(j));
                const double sp = std::sin(zone_angle(j));
                for (int i = ilo; i <= ihi; ++i)
                {
                    const Ring &ring = m_rings[i + num_guard];
                    const auto phi = tide(ring.r, cp, sp, t);
                    CellGeometry geom = ring.cell;
                    StaticMetricDerivatives<double> deriv = ring.d;
                    geom.lapse = lapse(ring.cell.lapse, phi.potential);
                    deriv.lapse[0] =
                        (ring.cell.lapse * ring.d.lapse[0] + phi.d_r) /
                        geom.lapse;
                    deriv.lapse[1] = phi.d_phi / geom.lapse;
                    const auto p = primitive(get(w, i, j), ring.r,
                                             ring.temperature, geom);
                    const auto src = GRHD::compute_static_metric_source_terms(
                        p,
                        GRHD::compute_conserved(p, m_eos,
                                                geom.spatial_metric_LL),
                        m_eos, geom, deriv);
                    const double source[num_vars] = {0.0, src.S_L[0],
                                                     src.S_L[1]};
                    tq(i, j) = src.S_L[1];
                    const double am = m_faces[i].area;
                    const double ap = m_faces[i + 1].area;
                    for (int c = 0; c < num_vars; ++c)
                        du[c](i, j) =
                            (fr[c](i, j) * am - fr[c](i + 1, j) * ap) /
                                ring.volume +
                            (fp[c](i, j) - fp[c](i, j + 1)) / m_dphi +
                            source[c];
                }
            }
        }
    }

    // One forward-Euler step of m_u in place, with the companion at time t
    void euler(double t, double dt, bool have_primitives)
    {
        rates(t, have_primitives);
        const double c_dt = m_p.light() * dt;
        for (DataIterator d = m_u.dataIterator(); d.ok(); ++d)
        {
            const Box &b = m_grids[d()];
            const auto u = views(m_u[d()]);
            const auto du = views(m_du[d()]);
            for (int c = 0; c < num_vars; ++c)
                for (int j = b.smallEnd(1); j <= b.bigEnd(1); ++j)
                    for (int i = b.smallEnd(0); i <= b.bigEnd(0); ++i)
                        u[c](i, j) += c_dt * du[c](i, j);
        }
    }

    static void gather(std::vector<double> &x)
    {
        MPI_Reduce(my_rank() == 0 ? MPI_IN_PLACE : x.data(),
                   my_rank() == 0 ? x.data() : nullptr, int(x.size()), MPI_DOUBLE,
                   MPI_SUM, 0, Chombo_MPI::comm);
    }

    Params m_p;
    EquatorialKerrSchild m_metric;
    IsothermalEOS m_eos;
    double m_dphi;
    int m_nr;
    double m_omega;
    double m_t = 0.0, m_dt = 0.0;
    long m_step = 0;
    mutable long m_capped = 0;
    std::vector<Ring> m_rings; // the guard rings first
    std::vector<Face> m_faces;
    std::vector<Gas> m_initial;
    DisjointBoxLayout m_grids;
    LevelData<FArrayBox> m_u, m_u0, m_w, m_slope, m_fr, m_fp, m_du, m_torque;
};

// -------------------------------------------------------- the command line

Params parse(int argc, char *argv[])
{
    Params p;
    for (int k = 1; k < argc; ++k)
    {
        const std::string key = argv[k];
        if (key == "--restart")
        {
            p.restart = true;
            continue;
        }
        check(k + 1 < argc, key + " needs a value");
        const std::string value = argv[++k];
        const auto real = [&]() { return std::stod(value); };
        const auto edge = [&]() {
            check(value == "fixed" || value == "outflow",
                  key + " is fixed or outflow");
            return value == "fixed" ? fixed_edge : outflow_edge;
        };
        if (key == "--n") p.n = std::stoi(value);
        else if (key == "--r0") p.r0 = real();
        else if (key == "--r1") p.r1 = real();
        else if (key == "--sigma0") p.sigma0 = real();
        else if (key == "--mach") p.mach = real();
        else if (key == "--cfl") p.cfl = real();
        else if (key == "--theta") p.theta = real();
        else if (key == "--q") p.q = real();
        else if (key == "--a") p.a = real();
        else if (key == "--separation-rg") p.separation_rg = real();
        else if (key == "--spin") p.spin = real();
        else if (key == "--inner") p.inner = edge();
        else if (key == "--outer") p.outer = edge();
        else if (key == "--kick") p.kick = real();
        else if (key == "--orbits") p.orbits = real();
        else if (key == "--frames") p.frames = std::stoi(value);
        else if (key == "--minutes") p.minutes = real();
        else if (key == "--out") p.out = value;
        else if (key == "--initial")
        {
            if (value == "disk") p.initial = keplerian_disk;
            else if (value == "infall") p.initial = infall_flow;
            else if (value == "kick") p.initial = radial_kick;
            else check(false, "--initial is disk, infall or kick");
        }
        else check(false, "unknown option " + key);
    }
    check(p.n >= 8 && p.r0 > 0.0 && p.r1 > p.r0 && p.a > p.r1 &&
              p.separation_rg > 0.0 && std::abs(p.spin) < 1.0 && p.frames > 0,
          "parameters out of range (r0 < r1 < a, |spin| < 1)");
    return p;
}

void make_directories(const std::string &path)
{
    for (size_t k = 1; k <= path.size(); ++k)
        if (k == path.size() || path[k] == '/')
            mkdir(path.substr(0, k).c_str(), 0755);
}

int run(int argc, char *argv[])
{
    const Params p = parse(argc, argv);
    Spirals sim(p);
    sim.describe();
    const std::string frames = p.out + "/frames";
    const std::string checkpoint = p.out + "/checkpoint.h5";
    if (my_rank() == 0)
        make_directories(frames);
    MPI_Barrier(Chombo_MPI::comm);
    const double every = 2.0 * pi * p.orbits / p.frames;
    int first = 0;
    if (p.restart)
    {
        // the checkpoint is written after each frame, so it is that frame
        sim.read_checkpoint(checkpoint);
        first = int(std::floor(sim.time() / every + 1e-9)) + 1;
        if (my_rank() == 0)
            std::cout << "restarting at t " << sim.time() << ", next frame "
                      << first << std::endl;
    }
    else
        sim.write_mesh(p.out + "/r_faces.h5");

    const double start = MPI_Wtime();
    const long step0 = sim.steps();
    for (int f = first; f <= p.frames; ++f)
    {
        while (sim.time() < f * every - 1e-12)
            sim.step();
        char name[32];
        std::snprintf(name, sizeof name, "/%04d.h5", f);
        sim.write_frame(frames + name);
        sim.write_checkpoint(checkpoint);
        double minutes = (MPI_Wtime() - start) / 60.0;
        MPI_Bcast(&minutes, 1, MPI_DOUBLE, 0, Chombo_MPI::comm);
        if (p.minutes > 0.0 && minutes > p.minutes)
        {
            if (my_rank() == 0)
                std::cout << "stopping after " << minutes << " minutes"
                          << std::endl;
            break;
        }
    }
    const double wall = MPI_Wtime() - start;
    if (my_rank() == 0)
        std::cout << "done: " << sim.steps() - step0 << " steps in " << wall
                  << " s, "
                  << (sim.steps() - step0) * sim.zones() / wall / 1e6
                  << " million zone updates per second" << std::endl;
    return 0;
}
} // namespace

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);
    int status = 0;
    try
    {
        status = run(argc, argv);
    }
    catch (const std::exception &e)
    {
        std::cerr << "GRHDSpirals, rank " << my_rank() << ": " << e.what()
                  << std::endl;
        MPI_Abort(Chombo_MPI::comm, 1);
        status = 1;
    }
    MPI_Finalize();
    return status;
}
