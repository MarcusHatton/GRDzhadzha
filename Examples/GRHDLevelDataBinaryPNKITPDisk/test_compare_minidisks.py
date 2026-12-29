import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from compare_minidisks import metrics, sailfish_frame


class ComparisonTests(unittest.TestCase):
    def test_uniform_area_integral(self):
        x = np.arange(8)*.25-.875
        result, _, profile = metrics(np.ones((8,8)),x,x,[(0,0)],.5)
        self.assertAlmostEqual(result["common_density_integral"],1)
        self.assertAlmostEqual(result["full_density_integral"],4)
        self.assertTrue(np.all(profile[np.isfinite(profile)]==1))

    def product(self, path, tunits=-1, negative=False):
        xv,yv=np.meshgrid(np.linspace(-1,1,5),np.linspace(-1,1,5),indexing="ij")
        density=np.arange(16).reshape(4,4)+1.0
        if negative:
            density[0,0]=-1
        with h5py.File(path,"w") as f:
            for k,v in dict(a=1,dx=.5,minidisks_density=1,tunits=tunits,mesh="cartesian").items():
                f["__config__/"+k]=v
            for k,v in dict(x_vertices=xv,y_vertices=yv,mass_density=density,
                            __time__=0,M1_x=.5,M1_y=0,M2_x=-.5,M2_y=0).items():
                f[k]=v
        return density

    def test_orientation(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"product.h5"
            density=self.product(path)
            _,actual,x,y,_,_=sailfish_frame(path)
            np.testing.assert_array_equal(actual,density.T)
            np.testing.assert_array_equal(x,[-.75,-.25,.25,.75])
            np.testing.assert_array_equal(x,y)

    def test_invalid_reporting_units_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"product.h5"
            self.product(path,tunits=1)
            with self.assertRaisesRegex(ValueError,"tunits"):
                sailfish_frame(path)

    def test_negative_density_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"product.h5"
            self.product(path,negative=True)
            with self.assertRaisesRegex(ValueError,"density"):
                sailfish_frame(path)


if __name__=="__main__":
    unittest.main()
