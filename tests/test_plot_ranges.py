"""Fixed scales should be comparable across catalogues and diagram types."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
import numpy as np

import plotFMC as plot


class PlotRanges(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, 'all')
        self.addCleanup(plot.set_categorical, False)
        self.addCleanup(plot.set_plot_ranges)
        plot.set_plot_ranges((0, 40), (3, 7))

    def test_shared_colour_and_radius(self):
        for values in ([10], [0, 10, 50], [-1, 10, 20]):
            cmap, norm, ticks = plot.color_scale(values)
            self.assertIsNone(ticks)
            np.testing.assert_allclose(norm([-1, 10, 50]), [0, 0.25, 1])
        for magnitudes in ([5], [5, 7], [5, 4, 6]):
            radii, lo, hi = plot.beach_radii(magnitudes)
            self.assertEqual((lo, hi), (3, 7))
            self.assertAlmostEqual(radii[0], (plot.BEACH_RMIN + plot.BEACH_RMAX) / 2)

    def test_circles_and_legends_on_both_diagrams(self):
        for draw, args, maximum in ((plot.circles, (0,), 140), (plot.diamond_circles, (), 100)):
            fig = draw([0, 0, 0], [0, 0, 0], [[2], [5], [8]], [10, 15, 20], '', 'Depth', *args)
            scatter = next(c for c in fig.axes[0].collections
                           if isinstance(c, PathCollection) and c.get_array() is not None)
            np.testing.assert_allclose(scatter.get_sizes(), [20, (20 + maximum) / 2, maximum])
            self.assertEqual(scatter.get_clim(), (0, 40))
            labels = [t.get_text() for t in fig.axes[0].texts]
            self.assertIn('3.0', labels)
            self.assertIn('7.0', labels)

    def test_clipped_beach_radii_and_categorical_colours(self):
        radii, _, _ = plot.beach_radii([2, 8], scale=plot.DIAMOND_SCALE)
        np.testing.assert_allclose(radii, np.array([plot.BEACH_RMIN, plot.BEACH_RMAX]) * plot.DIAMOND_SCALE)
        plot.set_categorical(True)
        _, _, ticks = plot.color_scale([1, 2, 1])
        np.testing.assert_array_equal(ticks, [1, 2])

    def test_default_ranges(self):
        plot.set_plot_ranges()
        radii, lo, hi = plot.beach_radii([5, 5])
        np.testing.assert_allclose(radii, plot.BEACH_REQ)
        self.assertEqual((lo, hi), (5, 5))
        _, norm, _ = plot.color_scale([10, 20])
        self.assertEqual((norm.vmin, norm.vmax), (10, 20))

    def test_fixed_limits_with_a_single_magnitude(self):
        plot.set_plot_ranges(mw_range=(4.25, 5.75))
        fig = plot.beachballs([0], [0], [5], [plot.sdr2mt(0, 45, 90)], 'white', '', '', 0)
        labels = [t.get_text() for t in fig.axes[0].texts]
        self.assertIn('4.25', labels)
        self.assertIn('5.75', labels)

    def test_invalid_limits(self):
        for bounds in ((5, 5), (3, 1), (0, np.inf), (np.nan, 3)):
            with self.assertRaises(ValueError):
                plot.set_plot_ranges(bounds, None)
            with self.assertRaises(ValueError):
                plot.set_plot_ranges(None, bounds)


class PlotCommand(unittest.TestCase):
    def test_reject_nonnumeric_colour_before_writing_output(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, str(root / 'FMC.py'), str(root / 'jap_select.dat'),
             '-pc', 'ID', '--color-range', '0', '10'],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('numeric -pc', result.stderr)
        self.assertEqual(result.stdout, '')

    def test_both_plots_keep_the_same_output_table(self):
        root = Path(__file__).resolve().parents[1]
        cmd = [sys.executable, str(root / 'FMC.py'), str(root / 'jap_select.dat'), '-o', 'K']
        expected = subprocess.check_output(cmd)
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ('classification.png', 'source.png')]
            actual = subprocess.check_output(cmd + [
                '-p', str(paths[0]), '-pd', str(paths[1]), '-pb', '-pc', 'dep', '-pa', 'ID',
                '--color-range', '0', '100', '--mw-range', '4', '9'])
            self.assertEqual(actual, expected)
            for path in paths:
                self.assertGreater(path.stat().st_size, 0)


if __name__ == '__main__':
    unittest.main()
