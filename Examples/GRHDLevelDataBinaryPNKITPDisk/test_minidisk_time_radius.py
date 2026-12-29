import unittest

import numpy as np

from minidisk_time_radius import (bilinear, budget, polar_moments,
                                  reference_angular_momentum, relative_acceleration, window_budget,
                                  radial_window_budget)


class TimeRadiusTests(unittest.TestCase):
    def test_radial_integral_budget(self):
        r=np.linspace(.005,.3,2000);t=np.linspace(0,2,11)
        ones=np.ones((len(t),len(r)));_,dl=reference_angular_momentum(r,.001)
        data=dict(D=3*t[:,None]*r,Fex=0*ones,Fm=-2*ones,torque=(3*r-2*dl)*ones,Sex=0*ones)
        result=radial_window_budget(data,t,r,.001,np.arange(.01,.291,.02))
        np.testing.assert_allclose(result['inferred'],result['observed'],atol=1e-12)
        np.testing.assert_allclose(result['observed'],2,rtol=3e-5)

    def test_bilinear_linear_field(self):
        x=np.arange(10)*.1;y=np.arange(12)*.1
        values=2*x[:,None]+3*y[None,:]
        xx=np.array([[.15,.27],[.44,.61]]);yy=xx+.1
        np.testing.assert_allclose(bilinear(values,xx,yy,0,0,.1),2*xx+3*yy)
        with self.assertRaises(ValueError):bilinear(values,xx+10,yy,0,0,.1)

    def test_reference_derivative(self):
        r=np.linspace(.01,.3,1000);eps=.001
        l,dl=reference_angular_momentum(r,eps)
        np.testing.assert_allclose(np.gradient(l,r,edge_order=2)[2:-2],dl[2:-2],rtol=2e-4)

    def test_frame_acceleration_cancels_uniform_companion_force(self):
        # Use a point displaced radially from BH1 so its host gravity has no y component.
        eps=0.;h=1e-6
        x=np.array([[.5]]);y=np.array([[h]])
        ax,ay=relative_acceleration(x,y,.5,0,-.5,0,eps)
        self.assertAlmostEqual(ax.item(),0,places=10)
        self.assertLess(ay.item(),0)

    def test_mode_orientation_and_sink_sources(self):
        phi=np.arange(2048)*2*np.pi/2048;r=np.array([.1,.2])
        rho=np.ones((2,len(phi)))*(1+.2*np.cos(2*(phi-.4)))
        p=np.ones_like(rho);vr=p*.03;vp=p*2
        l0,_=reference_angular_momentum(r,.001)
        d=polar_moments(rho,p,vr,vp,phi,r,p*0,p*.5,l0,.2)
        np.testing.assert_allclose(np.hypot(d['c2_real'],d['c2_imag']),.1,atol=1e-14)
        np.testing.assert_allclose(-.5*np.arctan2(d['c2_imag'],d['c2_real']),.2,atol=1e-14)
        np.testing.assert_allclose(d['stress'],0,atol=1e-14)
        np.testing.assert_allclose(d['Fm'],4*np.pi**2*r*.03)
        np.testing.assert_allclose(d['Sex'],d['Sj']-l0*d['Sm'],atol=1e-14)
        np.testing.assert_allclose(d['D'],d['J']-l0*d['mu'],atol=1e-14)

    def test_manufactured_time_dependent_budget(self):
        t=np.linspace(0,2,11);r=np.linspace(.01,.3,60)
        ones=np.ones((len(t),len(r)));D=3*t[:,None]*r
        fm=-2*ones;fex=2*r*r*ones;sex=.2*ones
        data=dict(mu=2*ones,J=2*r+D,D=D,Fm=fm,FJ=fex+r*fm,Fex=fex,
                  torque=7*r*ones-2-sex,Sm=0*ones,Sj=sex,Sex=sex)
        result=budget(data,t,r,np.ones_like(r))
        np.testing.assert_allclose(result['inferred'],2,atol=1e-12)
        np.testing.assert_allclose(result['storage_correction'],3*r*ones,atol=1e-12)
        np.testing.assert_allclose(result['steady'],2-3*r*ones,atol=1e-12)
        np.testing.assert_allclose(result['mass_residual'],0,atol=1e-12)
        np.testing.assert_allclose(result['J_residual'],0,atol=1e-12)
        interval=window_budget(data,t,r,np.ones_like(r))
        np.testing.assert_allclose(interval['inferred'],2,atol=1e-12)
        np.testing.assert_allclose(interval['storage_correction'],3*r,atol=1e-12)


if __name__=='__main__':unittest.main()
