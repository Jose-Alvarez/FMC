"""Regression tests for mapping beach ball fills to the displayed colour bar."""
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import plotFMC as plot


class BeachColours(unittest.TestCase):
    def check_colours(self, depths):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        n = len(depths)
        with patch.object(plot, 'colour_bar', wraps=plot.colour_bar) as bar, \
                patch.object(plot, 'beachball', wraps=plot.beachball) as draw:
            plot.draw_beachballs(ax, np.arange(n), np.zeros(n), np.ones(n),
                                 [plot.sdr2mt(0, 45, 90)] * n, depths, 'Depth')
            fig.canvas.draw()
        mappable = bar.call_args[0][0]
        self.assertEqual(draw.call_count, n)
        for event, depth in zip(draw.call_args_list, depths):
            np.testing.assert_allclose(event[1]['facecolor'], mappable.to_rgba(depth))

    def test_single_event(self):
        self.check_colours([12.0])

    def test_identical_depths(self):
        self.check_colours([0.0, 0.0])

    def test_varying_depths(self):
        self.check_colours([5.0, 10.0, 20.0])


if __name__ == '__main__':
    unittest.main()
