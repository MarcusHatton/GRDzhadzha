#!/usr/bin/env python3
"""Regression tests for floating-point coordinates and reflection checks."""
import unittest

from validate_3d import indexed_grid, vertical_reflection_error, validate_vertical_diode


class GridIndexTests(unittest.TestCase):
    def test_nonbinary_spacing_odd_and_even(self):
        for n, nz, length in ((112, 29, 12000), (224, 58, 6000)):
            dx = length/n
            rows = {((i+0.5)*dx-n*dx/2, (k+0.5)*dx-nz*dx/2): (i, k)
                    for i in range(n) for k in range(nz)}
            self.assertTrue(any((x, -z) not in rows for x, z in rows))
            result = indexed_grid(rows, (n, nz), dx)
            self.assertEqual(len(result), n*nz)
            for i in range(n):
                for k in range(nz):
                    self.assertEqual(result[(i, nz-1-k)], (i, nz-1-k))

    def test_off_grid_coordinate_rejected(self):
        with self.assertRaises(ValueError):
            indexed_grid({(-0.4, -0.5): {}}, (2, 2), 1.0)

    def test_duplicate_cell_rejected(self):
        with self.assertRaises(ValueError):
            indexed_grid({(-0.5, -0.5): {}, (-0.5, -0.5+1e-10): {}}, (2, 2), 1.0)


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        self.plane = {}
        for k in range(5):
            row = {field: 1.0 for field in
                   ("rho", "pressure", "D", "Sx", "Sy", "tau", "vx", "vy")}
            row.update(vz=(k-2)*0.01, Sz=(k-2)*0.002)
            self.plane[(0, k)] = row

    def test_exact_symmetry(self):
        self.assertEqual(vertical_reflection_error(self.plane, 5), 0)

    def test_midplane_roundoff(self):
        self.plane[(0, 2)].update(vz=1e-16, Sz=1e-17)
        self.assertLess(vertical_reflection_error(self.plane, 5), 1e-6)

    def test_even_asymmetry_detected(self):
        self.plane[(0, 0)]["rho"] += 1e-3
        self.assertGreater(vertical_reflection_error(self.plane, 5), 1e-6)

    def test_odd_asymmetry_detected(self):
        self.plane[(0, 2)]["vz"] = 1e-8
        self.assertGreater(vertical_reflection_error(self.plane, 5), 1e-6)


class DiodeFluxTests(unittest.TestCase):
    def test_zero_and_outward_flux(self):
        validate_vertical_diode([{"top_net_out": "0", "bottom_net_out": "1e-3"}])

    def test_inward_and_nonfinite_flux_rejected(self):
        for value in ("-1e-15", "nan", "inf"):
            for field in ("top_net_out", "bottom_net_out"):
                row = {"top_net_out": "0", "bottom_net_out": "0"}
                row[field] = value
                with self.assertRaises(AssertionError):
                    validate_vertical_diode([row])


if __name__ == "__main__":
    unittest.main()
