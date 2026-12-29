import unittest
import tempfile

import h5py
import numpy as np

from audit_minidisk_sinks import binary_units, canonical_config, decay_fit, metadata_status
from compare_minidisk_sinks import check_history_mass, cumulative_trapezoid, full_config
from minidisk_spiral_profiles import annular_profiles


class SpiralDiagnosticsTests(unittest.TestCase):
    def test_same_config_different_trajectory_is_rejected(self):
        h=dict(orbits=np.array([0.,1.,2.]),Mdisk=np.array([10.,9.,8.]))
        check_history_mass(h,[dict(orbits=1.,mass=9.)])
        with self.assertRaises(ValueError):
            check_history_mass(h,[dict(orbits=1.,mass=8.)])
        with self.assertRaises(ValueError):
            check_history_mass(h,[dict(orbits=1.01,mass=9.)])

    def test_full_config_retains_nested_and_unlisted_parameters(self):
        with tempfile.TemporaryFile() as stream, h5py.File(stream,"w") as f:
            f["mesh"]=np.bytes_("cartesian")
            f["domain"]=[1,10]
            f["outdir"]=np.bytes_("/some/output")
            f["theta"]=1.5
            f.create_group("extra")["value"]=2
            c=full_config(f)
            self.assertEqual(c["domain"],[-10,10])
            self.assertEqual(c["theta"],1.5)
            self.assertEqual(c["extra"],{"value":2})
            self.assertNotIn("outdir",c)

    def test_cartesian_domain_canonicalization(self):
        a=dict(mesh="cartesian",domain=[1,10],dx=.01)
        b=dict(mesh="cartesian",domain=[-10,10],dx=.01)
        self.assertEqual(canonical_config(a),canonical_config(b))
        self.assertEqual(a["domain"],[1,10])
        polar=dict(mesh="polar",domain=[1,10])
        self.assertEqual(canonical_config(polar),polar)

    def test_integrated_sink_mass_and_residual(self):
        t=np.array([1.,1.2,1.8,2.])
        rate=2*t
        integral=cumulative_trapezoid(rate,t)
        np.testing.assert_allclose(integral,t*t-1)
        mass=10-integral
        np.testing.assert_allclose(mass[0]-mass-integral,0,atol=1e-14)

    def test_missing_metadata_is_not_a_changed_parameter(self):
        self.assertEqual(metadata_status([dict(config=dict(dx=.01)),
                                         dict(config=dict(dx=.01,density_floor=0))]),
                         "metadata_schema_difference")
        self.assertEqual(metadata_status([dict(config=dict(dx=.01)),
                                         dict(config=dict(dx=.02))]),"mixed")

    def test_binary_units(self):
        u=binary_units(dict(a=10,mass_ratio=1,tunits=-1,rsoft=1,dx=.01,sink_size=1,sink_rate=50))
        self.assertAlmostEqual(u["rs1_a"],.05)
        self.assertAlmostEqual(u["rs2_a"],.05)
        self.assertAlmostEqual(u["sink_cells"],50)
        self.assertAlmostEqual(u["reported_time_to_orbits"],1)
        self.assertAlmostEqual(u["epsilon1_a"],.001)

    def test_decay_fit_and_window(self):
        t=np.linspace(0,4,41)
        fit=decay_fit(t,3*np.exp(-.2*t),1,3)
        self.assertAlmostEqual(fit["k_per_orbit"],.2)
        self.assertIsNone(decay_fit(t,np.exp(-t),2,8))

    def test_correlated_wave_stress(self):
        phi=np.linspace(0,2*np.pi,4096,endpoint=False)
        ones=np.ones_like(phi)
        result=annular_profiles(ones,2*ones,.1*np.cos(2*phi),
                                3+.4*np.cos(2*phi),phi,.1*ones,np.array([.05,.15]))
        self.assertAlmostEqual(result["stress"][0],.1*.4/2)
        self.assertAlmostEqual(result["alpha_reynolds"][0],.1*.4/4)
        self.assertAlmostEqual(result["mdot_in_per_orbit"][0],0)
        self.assertAlmostEqual(result["m2_amplitude"][0],0)

    def test_density_mode_and_mean_flow_subtraction(self):
        phi=np.linspace(0,2*np.pi,4096,endpoint=False)
        ones=np.ones_like(phi)
        result=annular_profiles(1+.2*np.cos(2*phi),ones,.03*ones,
                                2*ones,phi,.1*ones,np.array([.05,.15]))
        self.assertAlmostEqual(result["stress"][0],0)
        self.assertAlmostEqual(result["m2_amplitude"][0],.1)
        self.assertAlmostEqual(result["mdot_in_per_orbit"][0],-4*np.pi**2*.1*.03)


if __name__=="__main__":
    unittest.main()
