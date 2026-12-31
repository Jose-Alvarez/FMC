# Plotting functions for FMC
#
# FMC, Focal Mechanisms Classification
# Copyright (C) 2013  Jose A. Alvarez-Gomez
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# version 1.6
# Diamond source-type diagram included
# Some plot adjustments were done
# version 1.9
# The scale of the symbols now is adjusted to the magnitude range of the input data
# version 1.9.1
# Symbol labels (-pa) working with recent NumPy versions
# Source type diagram working with a single event or equal magnitudes
# plt.axes() replaced by plt.gca()
# Legend of magnitudes formatted as 8.0 (was 8.); 'Text label' no longer clipped in the source type diagram
# version 1.10
# Left label of the source type diagram changed to CLVD (+) (positive CLVD: tension-dominated)
# Text label of the source type diagram kept at its original position (x = 1.7) and moved to the left only when it would be cut by the edge of the figure
# Magnitude legend of the source type diagram: the symbol of maximum magnitude keeps its original position (x = 1.15), as in the classification diagram
# version 1.11
# Focal mechanisms can be drawn as beach balls (option -pb) on the classification diagram (-p) and on the source type diagram (-pd)
#  - lower hemisphere, equal area projection (the default of GMT psmeca/meca)
#  - drawn from the full moment tensor, so non double-couple mechanisms are also represented
#  - compressional quadrants filled with black, with a fixed colour, or with the colour scale (-pc / cluster ID)
#  - beach ball radius scaled with the magnitude range of the data, as the circles
# Colour palette of the symbols selectable with -pp (any matplotlib colormap name; plasma_r by default)
# Colour by cluster ID: categorical colour scale, one colour per cluster and integer labels in the colour bar
# Reference beach balls of the end-member mechanisms at the three vertices of the classification diagram,
#  with smaller labels below (Normal, Reverse) or above (Strike-slip); they do not change the scale of the diagram
# baseplot returns the figure also when the gridlines (-pg) are drawn

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import Normalize, ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
from numpy import zeros, sqrt, arcsin, pi, sin, squeeze, round, asarray
from functionsFMC import kave, pl2nd, nd2ar, ar2ha

plt.rc('pdf', fonttype=3)

BEACH_RMIN = 0.030    # radius (diagram units) of the beach ball of minimum magnitude
BEACH_RMAX = 0.065    # radius of the beach ball of maximum magnitude
BEACH_REQ = 0.050     # radius used when all the magnitudes are equal
PALETTE = 'plasma_r'  # colour palette (matplotlib colormap) of the symbols, changed with set_palette (-pp)
COLOR_RANGE = None
MW_RANGE = None
CATEGORICAL = False   # True when the colour is the cluster ID: one colour per cluster, set with set_categorical
DIAMOND_SCALE = 1.2   # the source type diagram is larger than the classification diagram
ENDMEMBER_R = 0.065   # radius of the reference beach balls of the classification diagram
ENDMEMBER_D = 0.20    # distance from the vertex of the diagram to the centre of the reference beach ball
ENDMEMBER_FONT = 10   # font size of the vertex labels (14 until version 1.10)


# ---------------------------------------------------------------- colour palette and colour scale

def palette_names():
    """Names of the colour palettes (colormaps) available in matplotlib, sorted (reversed '_r' ones included)."""
    return sorted(plt.colormaps(), key=str.lower)


def set_palette(name):
    """Selects the colour palette of the symbols with a matplotlib colormap name, as in
    plt.get_cmap(name): 'viridis', 'viridis_r', 'RdBu', 'tab10'... Raises ValueError if it does not exist."""
    global PALETTE
    if name not in plt.colormaps():
        raise ValueError(name)
    PALETTE = name


def set_categorical(flag):
    """True when the symbols are coloured by cluster ID: categorical colour scale with one colour per cluster."""
    global CATEGORICAL
    CATEGORICAL = bool(flag)


def set_plot_ranges(color_range=None, mw_range=None):
    """Set shared plot limits, or reset to per-catalogue scaling with None."""
    global COLOR_RANGE, MW_RANGE
    for flag, bounds in (('--color-range', color_range), ('--mw-range', mw_range)):
        if bounds is not None:
            lo, hi = bounds
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError('%s requires two finite limits with MIN < MAX' % flag)
    COLOR_RANGE, MW_RANGE = color_range, mw_range


def magnitude_scale(size, smallest, largest, equal):
    """Map Mw to a circle area or beach ball radius, saturating at the limits."""
    size = np.asarray(size, dtype=float).ravel()
    lo, hi = (size.min(), size.max()) if MW_RANGE is None else MW_RANGE
    if lo == hi:
        return np.full(size.shape, equal), lo, hi
    return np.interp(size, [lo, hi], [smallest, largest]), lo, hi


def magnitude_label(value):
    """Keep the usual decimal place without rounding off a custom endpoint."""
    return '%.1f' % value if MW_RANGE is None else str(float(value))


def color_scale(vals):
    """Colormap, norm and colour bar ticks for the colour values of the symbols.
    Continuous values: the palette between the minimum and maximum values.
    Cluster ID (set_categorical(True)): a categorical scale with as many colours as clusters (1..N),
    one band per cluster in the colour bar, labelled with integers. With qualitative palettes
    (tab10, Set1, Dark2...) the first N colours of the palette are used; with continuous palettes
    (viridis, plasma_r...) N colours evenly spaced along the palette."""
    vals = np.asarray(vals, dtype=float).ravel()
    cmap = plt.get_cmap(PALETTE)
    if not CATEGORICAL:
        if COLOR_RANGE is not None:
            return cmap, Normalize(*COLOR_RANGE, clip=True), None
        return cmap, Normalize(vmin=np.nanmin(vals), vmax=np.nanmax(vals)), None
    n = max(int(round(np.nanmax(vals))), 1)
    if isinstance(cmap, ListedColormap) and cmap.N < 256:     # qualitative palette (repeats if N > its colours)
        cols = [cmap(i % cmap.N) for i in range(n)]
    elif n == 1:
        cols = [cmap(0.5)]
    else:
        cols = [cmap(x) for x in np.linspace(0.0, 1.0, n)]
    return ListedColormap(cols), BoundaryNorm(np.arange(0.5, n + 1.5), n), np.arange(1, n + 1)


def colour_bar(mappable, label, ticks, **kwargs):
    """Colour bar of the symbols; with ticks (cluster ID) one integer label per band."""
    if ticks is None:
        cbar = plt.colorbar(mappable, shrink=0.5, **kwargs)
    else:
        cbar = plt.colorbar(mappable, shrink=0.5, ticks=ticks, format='%d', **kwargs)
        cbar.minorticks_off()
    cbar.set_label(label)
    return cbar



# ---------------------------------------------------------------- beach balls

def polarity_grid(mt, nr=50, nth=361):
    """P-wave first motion polarity on the lower focal hemisphere (equal area projection).
    mt: moment tensor components in the Harvard convention (mrr, mtt, mff, mrt, mrf, mtf).
    Returns x (east), y (north) on the unit disc and the radiation r.M.r
    (positive = compression, negative = dilatation)."""
    m = np.asarray(mt, dtype=float).ravel()
    mx = np.abs(m).max()
    if mx > 0:
        m = m / mx
    mrr, mtt, mff, mrt, mrf, mtf = m
    rho = np.linspace(0.0, 1.0, nr)
    az = np.linspace(0.0, 2.0 * np.pi, nth)          # azimuth, clockwise from north
    R, AZ = np.meshgrid(rho, az)
    inc = 2.0 * np.arcsin(np.clip(R / np.sqrt(2.0), 0.0, 1.0))   # take-off angle from the downward vertical
    # ray direction in (r, t, f) = (up, south, east)
    nr_ = -np.cos(inc)
    nt = -np.sin(inc) * np.cos(AZ)
    nf = np.sin(inc) * np.sin(AZ)
    pol = (mrr * nr_**2 + mtt * nt**2 + mff * nf**2 +
           2.0 * (mrt * nr_ * nt + mrf * nr_ * nf + mtf * nt * nf))
    return R * np.sin(AZ), R * np.cos(AZ), pol


def beachball(ax, x0, y0, radius, mt, facecolor='black', bgcolor='white',
              edgecolor='black', linewidth=0.6, zorder=3):
    """Draws one beach ball centred at (x0, y0), in data coordinates (the axes must have equal aspect)."""
    # not clipped by the axes: the beach balls next to the edges of the diagrams are drawn complete
    x, y, pol = polarity_grid(mt)
    ax.add_patch(Circle((x0, y0), radius, facecolor=bgcolor, edgecolor='none', zorder=zorder,
                        clip_on=False))
    pmax = pol.max()
    if pmax > 0:
        cs = ax.contourf(x0 + radius * x, y0 + radius * y, pol, levels=[0.0, pmax * 1.01 + 1e-12],
                         colors=[facecolor], zorder=zorder + 1e-5)
        if hasattr(cs, 'set_clip_on'):          # matplotlib >= 3.8
            cs.set_clip_on(False)
        else:                                    # older matplotlib: one collection per level
            for c in cs.collections:
                c.set_clip_on(False)
    ax.add_patch(Circle((x0, y0), radius, fill=False, edgecolor=edgecolor,
                        linewidth=linewidth, zorder=zorder + 2e-5, clip_on=False))


def sdr2mt(strike, dip, rake):
    """Moment tensor (mrr, mtt, mff, mrt, mrf, mtf) of a double couple, as computed by FMC for the AR input."""
    anX, anY, anZ, dx, dy, dz = pl2nd(strike, dip, rake)
    am = ar2ha(nd2ar(anX, anY, anZ, dx, dy, dz, 1.0))
    return am[2][2], am[0][0], am[1][1], am[0][2], am[1][2], am[0][1]


def beach_radii(size, scale=1.0):
    """Scale the radii and return the corresponding Mw legend limits."""
    radii, minval, maxval = magnitude_scale(size, BEACH_RMIN, BEACH_RMAX, BEACH_REQ)
    return radii * scale, minval, maxval


def draw_beachballs(ax, X, Y, size, mts, color, label, colormode='color', scale=1.0):
    """Draws the beach balls of all the events and, if needed, the colour bar. Returns the radii.
    color: 'white' (no colour parameter) or the numeric values used for the colour scale.
    colormode: 'color' -> compressional quadrants with the colour scale when there are colour values
                          (black otherwise); any other matplotlib colour -> that fixed colour."""
    X = np.asarray(X, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float).ravel()
    radii, minval, maxval = beach_radii(size, scale)
    n = X.size

    use_scale = (colormode == 'color') and not (isinstance(color, str) and color == 'white')
    if use_scale:
        vals = np.asarray(color, dtype=float).ravel()
        cmap, norm, ticks = color_scale(vals)
        faces = [cmap(norm(v)) for v in vals]
    else:
        faces = [fixed_color(colormode)] * n

    # the largest events are drawn first, so the small ones are not hidden below them
    order = np.argsort(-radii, kind='stable')
    for k, i in enumerate(order):
        beachball(ax, X[i], Y[i], radii[i], mts[i], facecolor=faces[i],
                  zorder=2.0 + k / (n + 1.0))

    if use_scale:
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array(vals)
        colour_bar(sm, label, ticks, ax=ax)
    return radii, minval, maxval


def beach_legend(ax, xs, y, xmw, minval, maxval, scale=1.0):
    """Legend of magnitudes: empty circles with the radius of the smallest, intermediate and largest beach balls."""
    if minval == maxval:
        r = BEACH_REQ * scale
        ax.add_patch(Circle((xs[1], y), r, facecolor='white', edgecolor='black', linewidth=0.6))
        ax.text(xs[1], y + r + 0.02, magnitude_label(minval), fontsize=9, ha='center')
        ax.text(xs[1] + r + 0.04, y + r + 0.02, 'Mw', fontsize=9)
        return
    rmin, rmax = BEACH_RMIN * scale, BEACH_RMAX * scale
    for xl, rl in zip(xs, (rmin, 0.5 * (rmin + rmax), rmax)):
        ax.add_patch(Circle((xl, y), rl, facecolor='white', edgecolor='black', linewidth=0.6))
    ax.text(xs[0], y + rmax + 0.02, magnitude_label(minval), fontsize=9, ha='center')
    ax.text(xs[2], y + rmax + 0.02, magnitude_label(maxval), fontsize=9, ha='center')
    ax.text(xmw, y + rmax + 0.02, 'Mw', fontsize=9)


def fixed_color(colormode):
    """Fill colour of the compressional quadrants when the colour scale is not used."""
    return 'black' if colormode in (None, 'color') else colormode


def annotate_balls(X, Y, radii, annots):
    """Text label next to each beach ball."""
    for i, txt in enumerate(annots):
        off = 0.75 * radii[i]
        plt.annotate(
            str(txt).strip(".'[]'"),
            (float(np.asarray(X[i]).ravel()[0]) + off,
             float(np.asarray(Y[i]).ravel()[0]) + off),
            horizontalalignment='left',
            verticalalignment='bottom',
            rotation=30,
            size='x-small',
            zorder=10)


def endmember_balls(ax, facecolor='black'):
    """Reference beach balls of the pure end-member mechanisms (P, B or T axis vertical) at the three
    vertices of the classification diagram, with the vertex label below (normal, reverse) or above (strike-slip).
    The three beach balls are placed in the same way: beyond the vertex, along the line from the
    centre of the diagram, at the same distance."""
    refs = (('Normal', kave(0.0, 0.0, 90.0), sdr2mt(0, 45, -90), 'below'),       # P axis vertical
            ('Reverse', kave(90.0, 0.0, 0.0), sdr2mt(0, 45, 90), 'below'),       # T axis vertical
            ('Strike-slip', kave(0.0, 90.0, 0.0), sdr2mt(0, 90, 0), 'above'))    # B axis vertical
    lim = ax.dataLim.frozen()    # the reference beach balls do not change the scale of the diagram
    for txt, (xv, yv), mt, where in refs:
        xv, yv = float(xv), float(yv)
        d = np.hypot(xv, yv)
        x0 = xv + ENDMEMBER_D * xv / d
        y0 = yv + ENDMEMBER_D * yv / d
        beachball(ax, x0, y0, ENDMEMBER_R, mt, facecolor=facecolor, zorder=2.0)
        if where == 'above':
            ax.text(x0, y0 + ENDMEMBER_R + 0.02, txt, ha='center', va='bottom', fontsize=ENDMEMBER_FONT)
        else:
            ax.text(x0, y0 - ENDMEMBER_R - 0.02, txt, ha='center', va='top', fontsize=ENDMEMBER_FONT)
    ax.dataLim.set(lim)
    ax.autoscale_view()



# ---------------------------------------------------------------- classification diagram


def baseplot(spacing, plotname, endcolor='black'):
    # border
    fig = plt.figure()
    plt.gca().set_aspect('equal')

    X = zeros((1, 101))
    Y = zeros((1, 101))
    for a in range(0, 101):
        P = arcsin(sqrt(a / 100.0)) / (pi / 180)
        B = 0.0
        T = arcsin(sqrt(1 - (a / 100.0))) / (pi / 180)
        X[0][a], Y[0][a] = kave(T, B, P)

    tickx, ticky = kave(range(90, -1, -10), zeros((1, 10)), range(0, 91, 10))
    plt.plot(X[0], Y[0], color='black', linewidth=2)
    plt.scatter(tickx, ticky, marker=3, c='black', linewidth=2)
    for i in range(0, 10):
        plt.text(
            tickx[0][i],
            ticky[0][i] - 0.04,
            i * 10,
            fontsize=8,
            verticalalignment='top')
    plt.text(
        0,
        -0.76,
     'P axis plunge',
     fontsize=9,
     horizontalalignment='center')

    X = zeros((1, 101))
    Y = zeros((1, 101))
    for a in range(0, 101):
        B = arcsin(sqrt(a / 100.0)) / (pi / 180)
        P = 0.0
        T = arcsin(sqrt(1 - (a / 100.0))) / (pi / 180)
        X[0][a], Y[0][a] = kave(T, B, P)

    tickx, ticky = kave(zeros((1, 10)), range(0, 91, 10), range(90, -1, -10))
    plt.plot(X[0], Y[0], color='black', linewidth=2)
    plt.scatter(tickx, ticky, marker=0, c='black', linewidth=2)
    for i in range(0, 10):
        plt.text(
            tickx[0][i] - 0.04,
            ticky[0][i],
            i * 10,
            fontsize=8,
            horizontalalignment='right')
    plt.text(
        -0.7,
        0.2,
     'B axis plunge',
     fontsize=9,
     horizontalalignment='center',
     rotation=60)

    X = zeros((1, 101))
    Y = zeros((1, 101))
    for a in range(0, 101):
        T = arcsin(sqrt(a / 100.0)) / (pi / 180)
        B = 0.0
        P = arcsin(sqrt(1 - (a / 100.0))) / (pi / 180)
        X[0][a], Y[0][a] = kave(T, B, P)

    tickx, ticky = kave(range(0, 91, 10), range(90, -1, -10), zeros((1, 10)))
    plt.plot(X[0], Y[0], color='black', linewidth=2)
    plt.scatter(tickx + 0.025, ticky, marker=0, c='black', linewidth=2)
    for i in range(0, 10):
        plt.text(
            tickx[0][i] + 0.04,
            ticky[0][i],
            i * 10,
            fontsize=8,
            horizontalalignment='left')
    plt.text(
        0.7,
        0.2,
     'T axis plunge',
     fontsize=9,
     horizontalalignment='center',
     rotation=-60)

    X = zeros((1, 101))
    Y = zeros((1, 101))
    for a in range(0, 101):
        P = arcsin(sqrt(a / 100.0)) / (pi / 180)
        T = 0.0
        B = arcsin(sqrt(1 - (a / 100.0))) / (pi / 180)
        X[0][a], Y[0][a] = kave(T, B, P)

    plt.plot(X[0], Y[0], color='black', linewidth=2)

    # inner lines
    # class fields
    X = zeros((1, 51))
    Y = zeros((1, 51))
    for a in range(0, 51):
        B = arcsin(sqrt((a / 50.0) * 0.14645)) / (pi / 180)
        T = 67.5
        P = arcsin(sqrt((1 - (a / 50.0)) * 0.14645)) / (pi / 180)
        X[0][a], Y[0][a] = kave(T, B, P)

    xf = X[0][25]
    yf = Y[0][25]
    plt.plot([0, xf], [0, yf], color='grey', linewidth=1)
    plt.plot(X[0][25:51], Y[0][25:51], color='grey', linewidth=1)

    X = zeros((1, 51))
    Y = zeros((1, 51))
    for a in range(0, 51):
        B = arcsin(sqrt((a / 50.0) * 0.14645)) / (pi / 180)
        P = 67.5
        T = arcsin(sqrt((1 - (a / 50.0)) * 0.14645)) / (pi / 180)
        X[0][a], Y[0][a] = kave(T, B, P)

    xf = X[0][25]
    yf = Y[0][25]
    plt.plot([0, xf], [0, yf], color='grey', linewidth=1)
    plt.plot(X[0][25:51], Y[0][25:51], color='grey', linewidth=1)

    X = zeros((1, 51))
    Y = zeros((1, 51))
    for a in range(0, 51):
        T = arcsin(sqrt((a / 50.0) * 0.14645)) / (pi / 180)
        B = 67.5
        P = arcsin(sqrt((1 - (a / 50.0)) * 0.14645)) / (pi / 180)
        X[0][a], Y[0][a] = kave(T, B, P)

    plt.plot(X[0], Y[0], color='grey', linewidth=1)

    plt.plot([0, 0], [0.555221438, -0.605810893], color='grey', linewidth=1)
    plt.plot([0, 0.52481139], [0, 0.303], color='grey', linewidth=1)
    plt.plot([0, -0.52481139], [0, 0.303], color='grey', linewidth=1)
    # Labels
    plt.text(0, -0.9, plotname, horizontalalignment='center', fontsize=16)

    plt.axis('off')
    if spacing != 0:
        grids(spacing, plotname)
    # reference beach balls and labels of the vertices (Normal, Reverse, Strike-slip)
    endmember_balls(plt.gca(), endcolor)

    return fig


def circles(X, Y, size, color, plotname, label, spacing):
    """Classification diagram with the focal mechanisms drawn as circles, size scaled with Mw and
    coloured with the palette selected with set_palette (-pp); categorical colour scale for the cluster ID."""
    symb_size, minval, maxval = magnitude_scale(size, 20, 140, 100)

    fig = baseplot(spacing, plotname)
    if str(color) == 'white':
        sc = plt.scatter(X, Y, s=symb_size, c=color, alpha=0.7, linewidth=0.5, edgecolors='black')
    else:
        vals = np.asarray(color, dtype=float).ravel()
        cmap, norm, ticks = color_scale(vals)
        sc = plt.scatter(X, Y, s=symb_size, c=vals, alpha=0.7, linewidth=0.5, edgecolors='black',
                         cmap=cmap, norm=norm)
        colour_bar(sc, label, ticks)
    # legend
    plt.scatter(0.4, 0.9, s=20, c='white', linewidth=0.5, edgecolors='black')
    plt.scatter(0.5, 0.9, s=50, c='white', linewidth=0.5, edgecolors='black')
    plt.scatter(0.6, 0.9, s=80, c='white', linewidth=0.5, edgecolors='black')
    plt.scatter(0.7, 0.9, s=110, c='white', linewidth=0.5, edgecolors='black')
    plt.scatter(0.8, 0.9, s=140, c='white', linewidth=0.5, edgecolors='black')
    plt.text(0.4, .95, magnitude_label(minval), fontsize=9, ha='center')
    plt.text(0.8, .95, magnitude_label(maxval), fontsize=9, ha='center')
    plt.text(0.9, .95, 'Mw', fontsize=9)
    return fig


def beachballs(X, Y, size, mts, color, plotname, label, spacing, colormode='color'):
    """Classification diagram with the focal mechanisms drawn as beach balls.
    mts: list of moment tensors (mrr, mtt, mff, mrt, mrf, mtf), one per event."""
    fig = baseplot(spacing, plotname, endcolor=fixed_color(colormode))
    ax = plt.gca()
    radii, minval, maxval = draw_beachballs(ax, X, Y, size, mts, color, label, colormode)
    beach_legend(ax, (0.45, 0.60, 0.78), 0.9, 0.90, minval, maxval)
    ax.autoscale_view()
    return fig


def beach_annot(X, Y, size, mts, color, plotname, label, annots, lab_param, spacing, colormode='color'):
    """As beachballs, with a text label next to each beach ball."""
    fig = beachballs(X, Y, size, mts, color, plotname, label, spacing, colormode)
    annotate_balls(X, Y, beach_radii(size)[0], annots)
    plt.text(
        1.05,
        -0.75,
        'Text label:\n' + str(lab_param).strip("'[]'").replace("_", " "),
        fontsize=10,
        horizontalalignment='center',
        verticalalignment='top')
    return fig


def annot(X, Y, size, color, plotname, label, annots, lab_param, spacing):

    fig = circles(X, Y, size, color, plotname, label, spacing)
    for i, txt in enumerate(annots):
        plt.annotate(
            str(txt).strip(".'[]'"),
            (float(asarray(X[i]).ravel()[0]) + 0.01,
             float(asarray(Y[i]).ravel()[0]) + 0.01),
            horizontalalignment='left',
            verticalalignment='bottom',
            rotation=30,
            size='x-small')
    plt.text(
        1.05,
        -0.75,
        'Text label:\n' + str(
            lab_param).strip(
             "'[]'").replace(
             "_",
             " "),
             fontsize=10,
             horizontalalignment='center',
             verticalalignment='top')

    return fig


def grids(spacing, plotname):
    for sp in range(0, 91, spacing):
        # B plunge gridlines
        compl = (sin((90 - sp) * (pi / 180)))**2
        X = zeros((1, 51))
        Y = zeros((1, 51))
        for a in range(0, 51):
            P = arcsin(sqrt((a / 50.0) * compl)) / (pi / 180)
            B = sp
            T = arcsin(sqrt((1 - (a / 50.0)) * compl)) / (pi / 180)
            X[0][a], Y[0][a] = kave(T, B, P)
        plt.plot(X[0], Y[0], color='gray', linewidth=0.5, linestyle='--')
    # P plunge gridlines
        compl = (sin((90 - sp) * (pi / 180)))**2
        X = zeros((1, 51))
        Y = zeros((1, 51))
        for a in range(0, 51):
            B = arcsin(sqrt((a / 50.0) * compl)) / (pi / 180)
            P = sp
            T = arcsin(sqrt((1 - (a / 50.0)) * compl)) / (pi / 180)
            X[0][a], Y[0][a] = kave(T, B, P)
        plt.plot(X[0], Y[0], color='gray', linewidth=0.5, linestyle='--')
    # T plunge gridlines
        compl = (sin((90 - sp) * (pi / 180)))**2
        X = zeros((1, 51))
        Y = zeros((1, 51))
        for a in range(0, 51):
            B = arcsin(sqrt((a / 50.0) * compl)) / (pi / 180)
            T = sp
            P = arcsin(sqrt((1 - (a / 50.0)) * compl)) / (pi / 180)
            X[0][a], Y[0][a] = kave(T, B, P)
        plt.plot(X[0], Y[0], color='gray', linewidth=0.5, linestyle='--')

# Source type diagram, diamond skeewed from Hudson et al. (1989)
def diamond_base(plotname):
    fig = plt.figure()
    plt.gca().set_aspect('equal')

    plt.plot([0,1.3333,0,-1.3333,0],[1,0.3333,-1,-0.3333,1],linewidth=2,color='black') # diagram limits
    plt.plot([-1,1],[0,0],linewidth=1,color='black') # horizontal line
    plt.plot([0,0],[-1,1],linewidth=1,color='black') # vertical line
    plt.plot([-1.3333,1.3333],[-0.3333,0.3333],linewidth=1,color='black',linestyle='--') # diagonal line

    plt.text(0, -1.4, plotname, horizontalalignment='center', fontsize=16) # figure title
    # Labels
    plt.text(0,-1.1,'Implosion', horizontalalignment='center', fontsize=10)
    plt.text(0,1.05,'Explosion', horizontalalignment='center', fontsize=10)
    plt.text(1.05,0,'CLVD (-)', horizontalalignment='left', verticalalignment='center', fontsize=10)
    plt.text(-1.05,0,'CLVD (+)', horizontalalignment='right', verticalalignment='center', fontsize=10)

    plt.axis('off')

    return fig

def diamond_circles(u, v, size, color, plotname, label):
    """Source type diagram with the focal mechanisms drawn as circles, size scaled with Mw and
    coloured with the palette selected with set_palette (-pp); categorical colour scale for the cluster ID."""
    symb_size, minval, maxval = magnitude_scale(size, 20, 100, 60)

    fig = diamond_base(plotname)
    if str(color) == 'white':
        sc = plt.scatter(u, v, s=symb_size, c=color, alpha=0.7, linewidth=0.5, edgecolors='black')
    else:
        vals = np.asarray(color, dtype=float).ravel()
        cmap, norm, ticks = color_scale(vals)
        sc = plt.scatter(u, v, s=symb_size, c=vals, alpha=0.7, linewidth=0.5, edgecolors='black',
                         cmap=cmap, norm=norm)
        colour_bar(sc, label, ticks)
    # legend: the symbol of maximum magnitude at x = 1.15
    plt.scatter(0.55, 0.9, s=20, c='white', linewidth=0.5, edgecolors='black')
    plt.scatter(0.70, 0.9, s=40, c='white', linewidth=0.5, edgecolors='black')
    plt.scatter(0.85, 0.9, s=60, c='white', linewidth=0.5, edgecolors='black')
    plt.scatter(1.00, 0.9, s=80, c='white', linewidth=0.5, edgecolors='black')
    plt.scatter(1.15, 0.9, s=100, c='white', linewidth=0.5, edgecolors='black')
    plt.text(0.55, .97, magnitude_label(minval), fontsize=9, ha='center')
    plt.text(1.15, .97, magnitude_label(maxval), fontsize=9, ha='center')
    plt.text(1.31, .97, 'Mw', fontsize=9)
    return fig


def label_inside(fig, x, y, txt, **kwargs):
    """Writes a text label in data coordinates at (x, y), the original position of the 'Text label'
    of the source type diagram, and moves it to the left only if it would be cut by the right edge
    of the figure (for instance when there is no colour bar and the diagram is drawn larger)."""
    ax = fig.axes[0]
    t = ax.text(x, y, txt, **kwargs)
    try:
        fig.canvas.draw()    # final position of the axes is needed to know the extent of the text
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        overflow = bb.x1 - 0.985 * fig.bbox.width
        if overflow > 0:
            pix_per_unit = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
            t.set_x(x - overflow / pix_per_unit)
    except Exception:
        pass    # backends without renderer: the label stays at its original position
    return t


def diamond_annot(X, Y, size, color, plotname, label, annots, lab_param):

        fig = diamond_circles(X, Y, size, color, plotname, label)
        for i, txt in enumerate(annots):
            plt.annotate(
                str(txt).strip(".'[]'"),
                (float(asarray(X[i]).ravel()[0]) + 0.01,
                 float(asarray(Y[i]).ravel()[0]) + 0.01),
                horizontalalignment='left',
                verticalalignment='bottom',
                rotation=30,
                size='x-small')
        label_inside(
            fig,
            1.7,
            -1.25,
            'Text label:\n' + str(
                lab_param).strip(
                "'[]'").replace(
                "_",
                " "),
                fontsize=10,
                horizontalalignment='center',
                verticalalignment='top')

        return fig


def diamond_beachballs(u, v, size, mts, color, plotname, label, colormode='color'):
    """Source type diagram (Hudson et al., 1989) with the focal mechanisms drawn as beach balls."""
    fig = diamond_base(plotname)
    ax = plt.gca()
    radii, minval, maxval = draw_beachballs(ax, u, v, size, mts, color, label, colormode,
                                            scale=DIAMOND_SCALE)
    # same place as the legend of the circles: the largest symbol at x = 1.15
    beach_legend(ax, (0.60, 0.84, 1.15), 0.9, 1.29, minval, maxval, scale=DIAMOND_SCALE)
    ax.autoscale_view()
    return fig


def diamond_beach_annot(u, v, size, mts, color, plotname, label, annots, lab_param, colormode='color'):
    """As diamond_beachballs, with a text label next to each beach ball."""
    fig = diamond_beachballs(u, v, size, mts, color, plotname, label, colormode)
    annotate_balls(u, v, beach_radii(size, DIAMOND_SCALE)[0], annots)
    label_inside(
        fig,
        1.7,
        -1.25,
        'Text label:\n' + str(lab_param).strip("'[]'").replace("_", " "),
        fontsize=10,
        horizontalalignment='center',
        verticalalignment='top')
    return fig
