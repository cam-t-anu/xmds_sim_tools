#!/usr/bin/env python3
"""
XMDS2 GEM/EIT simulation visualiser
-----------------------------------
Interactive viewer for 1D, 2D and 3D GEM / EIT XMDS2 outputs.  It combines
gem_visualiser (spatial profiles, input/output pulses and z-t heatmaps of the
probe and atomic coherences, per m_F level) with gem-probe-xsection (lazy
loading of large files, transverse cross-sections, log/linear colour scales,
click-to-jump, keyboard control, playback, blitted redraws and a browser mode).

Propagation axis (always shown as z)
    Current sims propagate along z, (t, z[, x[, y]]); runs from the x-propagation
    branch propagate along x, (t, x[, y[, z]]).  By default the propagation axis is
    read from the file (the first spatial dimension, as both branches declare it);
    --prop x / --prop z overrides that.  The file's axes are relabelled cyclically
    so the propagation axis is shown as z: with --prop x the file's y is shown as x
    and its z as y, matching the relabel between the two branches.
Datasets that a file does not have (extra m_F levels, Ni_atoms, ...) are left out.

Panels
    top-left       profiles along z at the current time (pick lines in the list)
    top-right      2D/3D only: transverse cross-section of a chosen quantity,
                   3D: the x-y plane at (t, z);  2D: the z-x plane at t
    middle row     probe input/output vs t (and the probe at the current z),
                   then z-t maps of the probe intensity and the spin-wave
                   magnitude and phase for the selected m_F level
    bottom row     controls, then z-t maps of the excited-state coherence
                   magnitude and phase, and a selectable map (control field,
                   atom density, gradient or detuning)
In 2D/3D runs the profiles, traces and z-t maps are transverse averages:
intensities and magnitudes are averages of |.|^2, phases are of the averaged field.

Controls
    t / z sliders               scrub
    click a z-t map             jump to that (t, z)
    click the profiles / 2D map move z;  click the pulse panel to move t
    left / right arrows         step t  (shift: 10 steps)
    up / down arrows            step z  (shift: 10 steps)
    space                       play / pause;  + / - change the playback step
    l                           toggle log / linear colour scale
    m                           cycle the m_F level
    a                           toggle per-frame autoscaling of the profiles
    f                           full screen (matplotlib default)

The transverse averages of a 2D/3D run need one pass over the whole file.  They
are cached under ~/.cache/xmds_visualiser, so the next start is instant (rerun
once before a talk).  Turn the cache off with --no-disk-cache.

Usage:
    python -m xmds_python_tools.xmds_visualiser FILE.h5
    xmds-visualiser FILE.h5                       # when the package is installed
    xmds-visualiser FILE.xsil | DIR               # sibling .h5, or a dir holding one
    xmds-visualiser FILE.h5 --t 3.0 --z 15        # start at t (us), z (mm)
    xmds-visualiser FILE.h5 --prop x              # the file propagates along x
    xmds-visualiser FILE.h5 --mf 0 --linear       # start on m_F = 0, linear colours
    xmds-visualiser FILE.h5 --xsec ctrl           # cross-section of the control field
    xmds-visualiser FILE.h5 --theme dark
    xmds-visualiser FILE.h5 --web --port 8990     # view in a browser
"""

import os
import sys
import time
import hashlib
import argparse
from collections import OrderedDict

import numpy as np
import h5py
import matplotlib

# --web (checked here, ahead of argparse, because the backend must be chosen
# before matplotlib.pyplot is first imported) serves the figure over local HTTP
# instead of opening a native window, which sidesteps the GUI-toolkit flakiness
# seen under WSLg / X11 forwarding.
if "--web" in sys.argv:
    matplotlib.use("WebAgg")
    matplotlib.rcParams["webagg.open_in_browser"] = False
# TkAgg's canvas paints are unreliable under WSLg / X11 forwarding (slider drags
# queue up faster than Tk flushes them, which looks like a freeze), so prefer Qt.
elif not os.environ.get("MPLBACKEND") and matplotlib.get_backend().lower() == "tkagg":
    for _qt_backend in ("QtAgg", "Qt5Agg"):
        try:
            matplotlib.use(_qt_backend)
            break
        except ImportError:
            continue

import logging
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button

# A log colour bar's label has no position until a layout pass has measured its new
# tick labels, so the first draw after a scale change logs this harmless warning (the
# viewer then redraws, see Viewer._on_draw).  Keep it out of the terminal.
logging.getLogger("matplotlib.text").addFilter(
    lambda rec: "posx and posy should be finite" not in rec.getMessage())

# ── themes ─────────────────────────────────────────────────────────────────────
THEMES = {
    "light": dict(bg="#FFFFFF", panel="#FFFFFF", widget="#F2F2F2", spine="#000000",
                  text="#000000", muted="#666666", title="#000000",
                  grid_mj="#DDDDDD", grid_mn="#F0F0F0", cursor="#00B4D8",
                  zcursor="#F72585", legend_bg="#FFFFFF"),
    "dark":  dict(bg="#1A1A2E", panel="#12122A", widget="#22223A", spine="#444466",
                  text="#CCCCDD", muted="#8888AA", title="#AABBFF",
                  grid_mj="#2A2A4A", grid_mn="#1E1E38", cursor="#FFFF88",
                  zcursor="#55FF55", legend_bg="#1A1A2E"),
}

# ── m_F levels: (label, excited-coherence dataset base, spin-wave dataset base) ──
LEVELS = [
    ("+1", "phi_ge",   "phi_gs"),
    ("0",  "phi_ge0",  "phi_gs0"),
    ("-1", "phi_gem1", "phi_gsm1"),
]

# real-valued fields: key -> (dataset name, label, colour map, kind)
REAL_FIELDS = OrderedDict([
    ("ctrl",     ("ctrl",     "Control field",  "magma",  "mag")),
    ("Ni",       ("Ni_atoms", "Atom density",   "viridis", "mag")),
    ("grad",     ("grad",     "Gradient",       "RdBu_r", "signed")),
    ("detuning", ("detuning", "Detuning",       "RdBu_r", "signed")),
])

# cross-section quantities: src is the field ("E", "gs", "ge" or a REAL_FIELDS key);
# gm converts the field's global max (max|F|^2 for complex fields) into a ceiling
XSEC_QUANTITIES = OrderedDict([
    ("|E|$^2$",   dict(src="E",  fn=lambda r, i: r * r + i * i, kind="mag", cmap="inferno",
                       cb=r"$|E|^2$  (arb.)", gm=lambda g: g, cli="intensity")),
    ("|E|",       dict(src="E",  fn=np.hypot, kind="mag", cmap="inferno",
                       cb=r"$|E|$  (arb.)", gm=np.sqrt, cli="amplitude")),
    ("Re(E)",     dict(src="E",  fn=lambda r, i: r, kind="signed", cmap="RdBu_r",
                       cb=r"$\mathrm{Re}(E)$  (arb.)", gm=np.sqrt, cli="real")),
    ("Im(E)",     dict(src="E",  fn=lambda r, i: i, kind="signed", cmap="RdBu_r",
                       cb=r"$\mathrm{Im}(E)$  (arb.)", gm=np.sqrt, cli="imag")),
    ("arg(E)",    dict(src="E",  fn=lambda r, i: np.arctan2(i, r), kind="phase",
                       cmap="twilight", cb=r"$\arg(E)$  (rad)", gm=None, cli="phase")),
    (r"$|\rho_{gs}|$", dict(src="gs", fn=np.hypot, kind="mag", cmap="inferno",
                            cb=r"$|\rho_{gs}|$  (arb.)", gm=np.sqrt, cli="spinwave")),
    (r"$|\rho_{ge}|$", dict(src="ge", fn=np.hypot, kind="mag", cmap="inferno",
                            cb=r"$|\rho_{ge}|$  (arb.)", gm=np.sqrt, cli="excited")),
    ("ctrl",      dict(src="ctrl", fn=lambda v: v, kind="mag", cmap="magma",
                       cb="control field  (arb.)", gm=lambda g: g, cli="ctrl")),
    ("N$_i$",     dict(src="Ni", fn=lambda v: v, kind="mag", cmap="viridis",
                       cb=r"$N_i$  (atoms)", gm=lambda g: g, cli="atoms")),
])

MAPS = ("linear", "log")
RANGES = ("global", "frame")
DECADES_DEFAULT = 6
DECADES_LIMITS = (1, 12)
PHASE_MASK = 1e-4      # phase maps are blanked where the magnitude is below this x its peak
CACHE_VERSION = 2
SPATIAL = ("x", "y", "z")   # cyclic order used to relabel the axes around the propagation axis


# ── small helpers ──────────────────────────────────────────────────────────────

def resolve_h5(pathlike):
    """Accept an .h5, an .xsil (its sibling .h5 is used) or a directory holding one."""
    p = os.path.abspath(pathlike)
    if os.path.isdir(p):
        cands = sorted(f for f in os.listdir(p) if f.lower().endswith((".h5", ".hdf5")))
        if not cands:
            sys.exit(f"No .h5 files found in {p}")
        if len(cands) > 1:
            print(f"{len(cands)} .h5 files in {p}; using the first:")
            for c in cands:
                print(f"   {'->' if c == cands[0] else '  '} {c}")
        return os.path.join(p, cands[0])
    if p.lower().endswith(".xsil"):
        h5 = os.path.splitext(p)[0] + ".h5"
        if not os.path.isfile(h5):
            sys.exit(f"No .h5 alongside {os.path.basename(p)}")
        return h5
    if not os.path.isfile(p):
        sys.exit(f"No such file: {p}")
    return p


def cell_edges(a):
    """Bin edges for a (possibly non-uniform) coordinate array, for imshow extents."""
    a = np.asarray(a, dtype=float)
    if a.size == 1:
        return np.array([a[0] - 0.5, a[0] + 0.5])
    d = np.diff(a)
    return np.concatenate([[a[0] - d[0] / 2], a[:-1] + d / 2, [a[-1] + d[-1] / 2]])


def extract_param(fname, key):
    """Pull a parameter value out of an XMDS output filename (dot- or underscore-separated)."""
    base = os.path.splitext(os.path.basename(fname))[0]
    if "." in base:
        import re
        for chunk in re.split(r"\.(?=[A-Za-z])", base):
            k, _, v = chunk.partition("_")
            if k == key and v:
                return v
    else:
        parts = base.split("_")
        for i, part in enumerate(parts):
            if part == key:
                vals = []
                for j in range(i + 1, len(parts)):
                    if parts[j] and parts[j][0].isalpha():
                        break
                    vals.append(parts[j])
                if vals:
                    dot = ".".join(vals)
                    try:
                        float(dot)
                        return dot
                    except ValueError:
                        return "_".join(vals)
    return None


def short_title(h5_path, keys=("De", "Omg", "Ome", "a1", "a0", "am1", "bias", "td", "temp")):
    """Compact one-line description of the run from its filename."""
    bits = [f"{k}={v}" for k in keys for v in [extract_param(h5_path, k)] if v is not None]
    base = os.path.basename(h5_path)
    return "  ".join(bits) if bits else (base if len(base) <= 80 else "…" + base[-77:])


def shaded_cmap(name, bad=None, _cache={}):
    """Colour map whose 'bad' colour (masked / non-positive under a log norm) is its low end,
    so zeros read as zero instead of punching holes in the image; or `bad` if given."""
    cm = _cache.get((name, bad))
    if cm is None:
        cm = plt.get_cmap(name).copy()
        cm.set_bad(cm(0.0) if bad is None else bad)
        _cache[(name, bad)] = cm
    return cm


def make_norm(kind, lo, hi, linthresh=None):
    if kind == "log":
        return LogNorm(vmin=lo, vmax=hi)
    if kind == "symlog":
        return SymLogNorm(linthresh=linthresh, vmin=lo, vmax=hi, base=10)
    return Normalize(vmin=lo, vmax=hi)


def norm_spec(kind, ceiling, cmap_mode, decades):
    """(norm kind, vmin, vmax, linthresh) for a field of the given kind and ceiling."""
    if kind == "phase":
        return "lin", -np.pi, np.pi, None
    top = ceiling if np.isfinite(ceiling) and ceiling > 0 else 1.0
    floor = max(top * 10.0 ** (-decades), 1e-300)
    if kind == "signed":
        if cmap_mode == "log":
            return "symlog", -top, top, floor
        return "lin", -top, top, None
    if cmap_mode == "log":
        return "log", floor, top, None
    return "lin", 0.0, top, None


def set_cb_ticks(cb, kind, lo, hi, linthresh, max_ticks=7):
    """Thin out colour-bar ticks: one per decade is far too dense for a small bar."""
    if kind == "log":
        k0, k1 = int(np.ceil(np.log10(lo))), int(np.floor(np.log10(hi)))
        step = max(1, int(np.ceil((k1 - k0 + 1) / max_ticks)))
        ticks = [10.0 ** k for k in range(k0, k1 + 1, step)]
    elif kind == "symlog":
        k0 = int(np.ceil(np.log10(linthresh)))
        k1 = max(k0, int(np.floor(np.log10(hi))))
        step = max(1, int(np.ceil((k1 - k0 + 1) / max(1, max_ticks // 2))))
        pos = [10.0 ** k for k in range(k0, k1 + 1, step)]
        ticks = [-t for t in reversed(pos)] + [0.0] + pos
    elif lo == -np.pi and hi == np.pi:
        cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        cb.set_ticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
        return
    else:
        cb.locator = ticker.MaxNLocator(5)
        cb.formatter = ticker.ScalarFormatter(useMathText=True)
        cb.formatter.set_powerlimits((-2, 3))
        cb.update_ticks()
        return
    # ticks outside [lo, hi] would stretch the bar past its colours (a blank band)
    eps = 1e-9 * (hi - lo)
    cb.set_ticks([t for t in ticks if lo - eps <= t <= hi + eps and (kind != "log" or t > 0)])


# ── data access ────────────────────────────────────────────────────────────────

class SimData:
    """Lazy access to an XMDS2 GEM output file, with the axes mapped onto
    z (propagation) and x, y (transverse) whatever layout the file uses.

    reduced[key] holds (nt, nz) arrays: the field itself for 1D runs, or the
    transverse average for 2D/3D runs.  For a complex field F (E, or a coherence
    dataset base such as phi_gs) the keys are F+'R', F+'I' (averaged components)
    and F+'2' (averaged |F|^2); real fields use their REAL_FIELDS key.
    gmax[key] is the full-resolution global max: of |F|^2 for complex fields,
    of |v| for real ones.
    """

    def __init__(self, h5_path, cache_frames=64, prop="auto"):
        self.path = h5_path
        self.f = h5py.File(h5_path, "r")
        g = self.g = self.f["1"]
        for name in ("ER", "EI"):
            if name not in g:
                sys.exit(f"{os.path.basename(h5_path)} has no '{name}' dataset")
        shape = g["ER"].shape
        self.dim = len(shape) - 1
        if self.dim not in (1, 2, 3):
            sys.exit(f"Expected a (t, z[, x[, y]]) field, got shape {shape}")

        # which file coordinate each array axis is, and which one is the propagation axis
        self.file_axes = self._file_axis_names(g, self.dim)          # e.g. ['x', 'y', 'z']
        self.prop = self.file_axes[0] if prop == "auto" else prop
        if self.prop not in self.file_axes:
            sys.exit(f"--prop {prop}: this file's spatial axes are {', '.join(self.file_axes)}")
        # relabel cyclically so the propagation axis is shown as z (x -> z, y -> x, z -> y
        # for the x-propagation branch), then order the transverse axes as shown x, y
        k = SPATIAL.index(self.prop)
        self.shown_as = {SPATIAL[k]: "z", SPATIAL[(k + 1) % 3]: "x", SPATIAL[(k + 2) % 3]: "y"}
        trans = sorted((a for a in self.file_axes if a != self.prop), key=lambda a: self.shown_as[a])
        self.trans_names = [self.shown_as[a] for a in trans]          # shown names, e.g. ['x', 'y']

        # array axes in shown order (t, z, transverse...); identity for files whose
        # propagation axis is already the first spatial dimension
        self.perm = (0,) + tuple(1 + self.file_axes.index(a) for a in [self.prop] + trans)
        self.t = g["t"][:]
        self.z = g[self.prop][:]
        self.x = g[trans[0]][:] if len(trans) > 0 else None
        self.y = g[trans[1]][:] if len(trans) > 1 else None
        self.nt, self.nz = shape[0], shape[self.perm[1]]
        self.trans_axes = tuple(i for i in range(1, len(shape)) if i != self.perm[1])  # in file order

        # which complex fields and real fields this file has
        self.complex_bases = ["E"]
        self.levels = []
        for label, ge, gs in LEVELS:
            have = [b for b in (ge, gs) if f"{b}R" in g and f"{b}I" in g and g[f"{b}R"].shape == shape]
            if have:
                self.levels.append((label, ge if ge in have else None, gs if gs in have else None))
                self.complex_bases += have
        self.real_keys = [k for k, (ds, *_rest) in REAL_FIELDS.items()
                          if ds in g and g[ds].shape == shape]

        self.reduced = {}
        self.gmax = {}
        self._frames = OrderedDict()
        self._frames_max = max(2, cache_frames)

    @staticmethod
    def _file_axis_names(g, dim):
        """Coordinate name of each spatial array axis, in array order.  XMDS2 attaches
        the coordinate datasets as HDF5 dimension scales; older files without them
        fall back on the layouts the two branches write."""
        try:
            names = [os.path.basename(d[0].name) for d in g["ER"].dims]
            if len(names) == dim + 1 and names[0] == "t" and all(n in SPATIAL for n in names[1:]):
                return names[1:]
        except Exception:
            pass
        if dim == 1:
            return ["z"] if "z" in g else ["x"]
        if dim == 2:
            return ["z", "x"] if "z" in g else ["x", "y"]
        return ["x", "y", "z"] if g["z"][0] < 0 else ["z", "x", "y"]

    # -- datasets ---------------------------------------------------------------
    def ds_names(self, src):
        """HDF5 dataset name(s) for a field source: 'E', a coherence base, or a real-field key."""
        if src == "E":
            return ("ER", "EI")
        if src in REAL_FIELDS:
            return (REAL_FIELDS[src][0],)
        return (f"{src}R", f"{src}I")

    def frame(self, name, ti):
        """One time step of a dataset at full resolution, LRU-cached."""
        key = (name, ti)
        hit = self._frames.get(key)
        if hit is not None:
            self._frames.move_to_end(key)
            return hit
        arr = self.g[name][ti]
        if self.perm != tuple(range(len(self.perm))):     # put the propagation axis first
            arr = np.transpose(arr, [p - 1 for p in self.perm[1:]])
        self._frames[key] = arr
        if len(self._frames) > self._frames_max:
            self._frames.popitem(last=False)
        return arr

    def plane(self, src, ti, zi):
        """Arrays for the cross-section: the x-y plane at (ti, zi) in 3D, or the
        whole z-x plane at ti in 2D."""
        out = []
        for name in self.ds_names(src):
            fr = self.frame(name, ti)
            out.append(fr if self.dim == 2 else fr[zi])
        return out

    # -- transverse averages ----------------------------------------------------
    def _cache_path(self):
        st = os.stat(self.path)
        tag = (f"{os.path.abspath(self.path)}|{st.st_size}|{st.st_mtime_ns}|prop={self.prop}"
               f"|v{CACHE_VERSION}")
        digest = hashlib.sha1(tag.encode()).hexdigest()[:16]
        root = os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache"))
        stem = os.path.splitext(os.path.basename(self.path))[0][:150]
        return os.path.join(root, "xmds_visualiser", f"{stem}.{digest}.npz")

    def load_reduced(self, disk_cache=True, block=16):
        """Fill self.reduced and self.gmax: read directly for 1D runs, one blocked
        pass over the file (cached on disk) for 2D/3D runs."""
        cache = self._cache_path() if (disk_cache and self.dim > 1) else None
        if cache and os.path.isfile(cache):
            try:
                with np.load(cache) as d:
                    for k in d.files:
                        if k.startswith("gmax__"):
                            self.gmax[k[6:]] = float(d[k])
                        else:
                            self.reduced[k] = d[k]
                print(f"  transverse averages loaded from cache ({cache})")
                return
            except Exception as exc:          # stale or corrupt cache: rebuild it
                print(f"  ignoring unreadable cache {cache}: {exc!r}")
                self.reduced.clear()
                self.gmax.clear()

        g = self.g
        if self.dim == 1:
            for b in self.complex_bases:
                r, i = self.ds_names(b)
                R, I = g[r][:], g[i][:]
                self.reduced[b + "R"], self.reduced[b + "I"] = R, I
                self.reduced[b + "2"] = R * R + I * I
                self.gmax[b] = float(self.reduced[b + "2"].max())
            for k in self.real_keys:
                v = g[REAL_FIELDS[k][0]][:]
                self.reduced[k] = v
                self.gmax[k] = float(np.abs(v).max())
            return

        ax = self.trans_axes
        jobs = [(b, self.ds_names(b)) for b in self.complex_bases] + \
               [(k, self.ds_names(k)) for k in self.real_keys]
        n_steps = len(jobs) * self.nt
        done = 0
        t0 = time.perf_counter()
        shown = [-1]

        def progress(n):
            pct = int(100 * n / n_steps)
            if pct != shown[0]:
                shown[0] = pct
                print(f"\r  averaging over the transverse plane … {pct:3d}%", end="", flush=True)
        for key, names in jobs:
            if len(names) == 2:
                mR = np.empty((self.nt, self.nz))
                mI = np.empty((self.nt, self.nz))
                m2 = np.empty((self.nt, self.nz))
                gm = 0.0
                for a in range(0, self.nt, block):
                    b = min(a + block, self.nt)
                    R, I = g[names[0]][a:b], g[names[1]][a:b]
                    sq = R * R + I * I
                    mR[a:b], mI[a:b], m2[a:b] = R.mean(axis=ax), I.mean(axis=ax), sq.mean(axis=ax)
                    gm = max(gm, float(sq.max()))
                    done += b - a
                    progress(done)
                self.reduced[key + "R"], self.reduced[key + "I"], self.reduced[key + "2"] = mR, mI, m2
            else:
                m = np.empty((self.nt, self.nz))
                gm = 0.0
                for a in range(0, self.nt, block):
                    b = min(a + block, self.nt)
                    v = g[names[0]][a:b]
                    m[a:b] = v.mean(axis=ax)
                    gm = max(gm, float(np.abs(v).max()))
                    done += b - a
                    progress(done)
                self.reduced[key] = m
            self.gmax[key] = gm
        print(f"   ({time.perf_counter() - t0:.1f} s)")

        if cache:
            try:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.savez(cache, **self.reduced, **{f"gmax__{k}": v for k, v in self.gmax.items()})
                print(f"  cached for next time: {cache}")
            except OSError as exc:
                print(f"  could not write cache {cache}: {exc!r}")

    # -- derived (nt, nz) maps ---------------------------------------------------
    def intensity(self, base):
        return self.reduced[base + "2"]

    def magnitude(self, base):
        return np.sqrt(self.reduced[base + "2"])

    def phase(self, base):
        """Phase of the (transverse-averaged) field, blanked where it is negligible."""
        c = self.reduced[base + "R"] + 1j * self.reduced[base + "I"]
        mag = np.abs(c)
        ph = np.angle(c)
        ph[mag < PHASE_MASK * (mag.max() if mag.max() > 0 else 1.0)] = np.nan
        return ph

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


# ── viewer ─────────────────────────────────────────────────────────────────────

class Viewer:
    """The interactive figure.  Everything that changes while scrubbing is drawn
    as an animated artist and blitted onto a cached background; anything that
    changes structure (colour scales, m_F level, visible lines) triggers a full
    redraw."""

    def __init__(self, sim, ti, zi, level=0, cmap_mode="log", decades=DECADES_DEFAULT,
                 xsec_q=None, xsec_range="global", aux=None, theme="light",
                 interp="nearest", fps=12, use_blit=True, debug_events=False):
        self.sim = s = sim
        self.th = THEMES[theme]
        self.ti, self.zi = ti, zi
        self.level = level
        self.cmap_mode = cmap_mode
        self.decades = int(decades)
        self.xsec_range = xsec_range
        self.interp = interp
        self.playing = False
        self.play_step = max(1, s.nt // 250)
        self.autoscale = False
        self.debug_events = debug_events

        self.t_us = s.t * 1e6
        self.z_mm = s.z * 1e3
        self.x_mm = None if s.x is None else s.x * 1e3
        self.y_mm = None if s.y is None else s.y * 1e3
        self.te, self.ze = cell_edges(self.t_us), cell_edges(self.z_mm)

        # cross-section quantities and bottom-right map options this file supports
        self.xsec_names = [q for q, d in XSEC_QUANTITIES.items() if self._src_available(d["src"])]
        if xsec_q not in self.xsec_names:
            xsec_q = self.xsec_names[0]
        self.xsec_q = xsec_q
        self.aux_keys = list(s.real_keys)
        self.aux = aux if aux in self.aux_keys else (self.aux_keys[0] if self.aux_keys else None)

        self._strip_default_keymaps()
        th = self.th
        self.fig = plt.figure(figsize=(17, 10), facecolor=th["bg"])
        self.fig.canvas.manager.set_window_title(f"XMDS visualiser — {os.path.basename(s.path)}")
        self.fig.text(0.5, 0.975, f"{s.dim}D   " + short_title(s.path), ha="center",
                      color=th["text"], fontsize=11.5, fontweight="bold")
        self.t_annot = self.fig.text(0.5, 0.948, "", ha="center", color=th["muted"], fontsize=10)

        self._build_profiles()
        if s.dim > 1:
            self._build_xsection()
        self._build_io()
        self._build_maps()
        self._build_controls()

        # events
        self.timer = self.fig.canvas.new_timer(interval=int(1000 / max(1, fps)))
        self.timer.add_callback(self._tick)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        if self.debug_events:
            for name in ("button_press_event", "motion_notify_event",
                         "button_release_event", "resize_event"):
                self.fig.canvas.mpl_connect(name, self._debug_event)

        self._setup_blit(use_blit)
        self._apply_level()            # sets the m_F-dependent maps and titles
        self._apply_scales()           # norms + colour bars for every map
        self._fix_profile_limits()
        self.refresh(full=True)

    # ── layout ─────────────────────────────────────────────────────────────────
    def _style(self, ax, xlabel="", ylabel="", title="", grid=False, fs=8.5):
        th = self.th
        ax.set_facecolor(th["panel"])
        ax.tick_params(colors=th["text"], labelsize=fs - 1, direction="in", top=True, right=True)
        for sp in ax.spines.values():
            sp.set_edgecolor(th["spine"])
        if xlabel:
            ax.set_xlabel(xlabel, color=th["text"], fontsize=fs)
        if ylabel:
            ax.set_ylabel(ylabel, color=th["text"], fontsize=fs)
        if title:
            ax.set_title(title, color=th["title"], fontsize=fs + 0.5, pad=4)
        if grid:
            ax.grid(True, which="major", color=th["grid_mj"], lw=0.6)
            ax.grid(True, which="minor", color=th["grid_mn"], lw=0.3)
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))

    def _colorbar(self, im, rect, label=""):
        cax = self.fig.add_axes(rect)
        cb = self.fig.colorbar(im, cax=cax)
        cb.ax.tick_params(colors=self.th["text"], labelsize=7)
        cb.outline.set_edgecolor(self.th["spine"])
        if label:
            cb.set_label(label, color=self.th["text"], fontsize=8)
        return cb

    def _build_profiles(self):
        s, th = self.sim, self.th
        if s.dim > 1:
            rect, chk_rect = [0.045, 0.60, 0.40, 0.30], [0.493, 0.60, 0.115, 0.30]
        else:
            rect, chk_rect = [0.045, 0.60, 0.70, 0.30], [0.80, 0.60, 0.17, 0.30]
        self.ax_prof = self.fig.add_axes(rect)
        self._style(self.ax_prof, xlabel="z  (mm)", ylabel="probe / coherence  (arb.)", grid=True,
                    title="Profiles along z" + (" (transverse average)" if s.dim > 1 else ""))
        self.ax_prof_r = self.ax_prof.twinx()
        self.ax_prof_r.tick_params(colors=th["muted"], labelsize=7.5, direction="in")
        self.ax_prof_r.set_ylabel("ctrl / grad / detuning / $N_i$  (arb.)", color=th["muted"], fontsize=8)
        for sp in self.ax_prof_r.spines.values():
            sp.set_edgecolor(th["spine"])
        self.ax_prof.set_xlim(self.ze[0], self.ze[-1])

        # (key, label, colour, data (nt, nz), right axis?)
        red = s.reduced
        avg = r"\langle |E|^2 \rangle_\perp" if s.dim > 1 else r"|E|^2"
        lines = [("E2", rf"${avg}$  probe intensity", "#4C9BE8", red["E2"], False),
                 ("ER", r"$\mathrm{Re}\,E$", "#2176AE", red["ER"], False),
                 ("EI", r"$\mathrm{Im}\,E$", "#57C4E5", red["EI"], False)]
        level_cols = {"+1": ("#E8734C", "#55C464"), "0": ("#E8A84C", "#55C4A8"),
                      "-1": ("#E84CA8", "#5588E8")}
        for label, ge, gs in s.levels:
            c_ge, c_gs = level_cols[label]
            if gs:
                lines.append((f"gs:{label}", rf"$|\rho_{{gs}}|^2$  $m_F={label}$ spin wave",
                              c_gs, red[gs + "2"], False))
            if ge:
                lines.append((f"ge:{label}", rf"$|\rho_{{ge}}|^2$  $m_F={label}$ excited",
                              c_ge, red[ge + "2"], False))
        real_cols = {"ctrl": "#B07FD4", "Ni": "#888888", "grad": "#E8C34C", "detuning": "#E84C6A"}
        for k in s.real_keys:
            lines.append((k, REAL_FIELDS[k][1].lower(), real_cols[k], red[k], True))

        default_on = {"E2", "gs:+1", "ge:+1"}
        self.prof = OrderedDict()
        for key, label, col, data, right in lines:
            ax = self.ax_prof_r if right else self.ax_prof
            (ln,) = ax.plot(self.z_mm, data[self.ti], color=col, lw=1.0 if right else 1.6,
                            alpha=0.9, label=label, visible=key in default_on)
            self.prof[key] = dict(line=ln, data=data, right=right, label=label)
        self.prof_z = self.ax_prof.axvline(self.z_mm[self.zi], color=th["zcursor"], lw=1.0,
                                           ls=":", alpha=0.9)

        cax = self.fig.add_axes(chk_rect, facecolor=th["widget"])
        cax.set_title("show / hide", color=th["text"], fontsize=8, pad=3)
        keys = list(self.prof)
        self.chk = CheckButtons(cax, [self.prof[k]["label"] for k in keys],
                                [self.prof[k]["line"].get_visible() for k in keys])
        for lbl in self.chk.labels:
            lbl.set_color(th["text"])
            lbl.set_fontsize(6.8)
        self._chk_keys = keys
        self.chk.on_clicked(self._on_check)
        self._refresh_legend()

    def _build_xsection(self):
        s, th = self.sim, self.th
        if s.dim == 3:
            xe, ye = cell_edges(self.x_mm), cell_edges(self.y_mm)
            ext, shape, aspect, xl, yl = [xe[0], xe[-1], ye[0], ye[-1]], (s.y.size, s.x.size), \
                "equal", "x  (mm)", "y  (mm)"
        else:
            xe = cell_edges(self.x_mm)
            ext, shape, aspect, xl, yl = [self.ze[0], self.ze[-1], xe[0], xe[-1]], \
                (s.x.size, s.nz), "auto", "z  (mm)", f"{s.trans_names[0]}  (mm)"
        self.ax_xs = self.fig.add_axes([0.715, 0.60, 0.215, 0.30])
        self._style(self.ax_xs, xlabel=xl, ylabel=yl)
        q = XSEC_QUANTITIES[self.xsec_q]
        self.im_xs = self.ax_xs.imshow(np.zeros(shape), origin="lower", aspect=aspect, extent=ext,
                                       interpolation=self.interp, cmap=shaded_cmap(q["cmap"]),
                                       norm=Normalize(0.0, 1.0))
        self.cb_xs = self._colorbar(self.im_xs, [0.94, 0.60, 0.008, 0.30], q["cb"])
        self.xs_z = (self.ax_xs.axvline(self.z_mm[self.zi], color=th["zcursor"], lw=1.0, alpha=0.9)
                     if s.dim == 2 else None)
        self._xs_kind = None
        self._xs_q_applied = None

        qax = self.fig.add_axes([0.622, 0.715, 0.072, 0.185], facecolor=th["widget"])
        qax.set_title("cross-section", color=th["text"], fontsize=8, pad=3)
        self.r_xq = RadioButtons(qax, self.xsec_names, active=self.xsec_names.index(self.xsec_q))
        rax = self.fig.add_axes([0.622, 0.615, 0.072, 0.065], facecolor=th["widget"])
        rax.set_title("colour range", color=th["text"], fontsize=8, pad=3)
        self.r_xr = RadioButtons(rax, list(RANGES), active=RANGES.index(self.xsec_range))
        for r in (self.r_xq, self.r_xr):
            self._style_radio(r)
        self.r_xq.on_clicked(self._on_xsec_quantity)
        self.r_xr.on_clicked(self._on_xsec_range)

    def _build_io(self):
        s, th = self.sim, self.th
        self.ax_io = self.fig.add_axes([0.045, 0.35, 0.20, 0.20])
        self._style(self.ax_io, xlabel="t  (µs)", ylabel=r"$|E|^2$  (arb.)", grid=True,
                    title="Probe in / out")
        E2 = s.reduced["E2"]
        self.ax_io.plot(self.t_us, E2[:, 0], color="#4C9BE8", lw=1.3, label=r"$z=0$ (in)")
        self.ax_io.plot(self.t_us, E2[:, -1], color="#E8734C", lw=1.3, label=r"$z=z_\mathrm{max}$ (out)")
        (self.io_at_z,) = self.ax_io.plot(self.t_us, E2[:, self.zi], color=th["zcursor"], lw=0.9,
                                          ls=":", label="at current $z$")
        self.ax_io.set_xlim(self.te[0], self.te[-1])
        top = max(E2[:, 0].max(), E2[:, -1].max())
        self.ax_io.set_ylim(0, 1.08 * top if top > 0 else 1)
        self.ax_io.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
        self.ax_io.legend(fontsize=6.5, loc="upper right", facecolor=th["legend_bg"],
                          edgecolor=th["spine"], labelcolor=th["text"], framealpha=0.85)
        self.io_t = self.ax_io.axvline(self.t_us[self.ti], color=th["cursor"], lw=1.0, ls="--")

    def _build_maps(self):
        """Five z-t maps.  self.maps[slot] = dict(ax, im, cb, t/z cursors, getter)."""
        th = self.th
        cols = [0.295, 0.54, 0.785]
        w, cw, gap = 0.165, 0.007, 0.005
        slots = [("E", 0.35, cols[0]), ("gs_mag", 0.35, cols[1]), ("gs_phase", 0.35, cols[2]),
                 ("ge_mag", 0.08, cols[0]), ("ge_phase", 0.08, cols[1]), ("aux", 0.08, cols[2])]
        self.maps = OrderedDict()
        ext = [self.te[0], self.te[-1], self.ze[0], self.ze[-1]]
        for slot, y0, x0 in slots:
            ax = self.fig.add_axes([x0, y0, w, 0.20])
            self._style(ax, xlabel="t  (µs)", ylabel="z  (mm)")
            im = ax.imshow(np.zeros((self.sim.nz, self.sim.nt)), origin="lower", aspect="auto",
                           extent=ext, interpolation="nearest", cmap=shaded_cmap("viridis"),
                           norm=Normalize(0, 1))
            cb = self._colorbar(im, [x0 + w + gap, y0, cw, 0.20])
            vt = ax.axvline(self.t_us[self.ti], color=th["cursor"], lw=1.0, ls="--", alpha=0.9)
            hz = ax.axhline(self.z_mm[self.zi], color=th["zcursor"], lw=0.8, ls=":", alpha=0.9)
            msg = ax.text(0.5, 0.5, "", transform=ax.transAxes, ha="center", va="center",
                          color=th["muted"], fontsize=8)
            self.maps[slot] = dict(ax=ax, im=im, cb=cb, vt=vt, hz=hz, msg=msg)

    def _style_radio(self, r, fs=7.5):
        for lab in r.labels:
            lab.set_fontsize(fs)
            lab.set_color(self.th["text"])
        for circ in getattr(r, "circles", []):
            circ.set_radius(0.05)

    def _build_controls(self):
        s, th = self.sim, self.th
        fig = self.fig
        # m_F level
        self.r_mf = None
        if len(s.levels) > 1:
            ax = fig.add_axes([0.012, 0.205, 0.055, 0.085], facecolor=th["widget"])
            ax.set_title("$m_F$ level", color=th["text"], fontsize=8, pad=3)
            self.r_mf = RadioButtons(ax, [f"$m_F={l[0]}$" for l in s.levels], active=self.level)
            self._style_radio(self.r_mf)
            self.r_mf.on_clicked(self._on_level)
        # colour scale
        ax = fig.add_axes([0.075, 0.225, 0.06, 0.065], facecolor=th["widget"])
        ax.set_title("colour scale", color=th["text"], fontsize=8, pad=3)
        self.r_map = RadioButtons(ax, list(MAPS), active=MAPS.index(self.cmap_mode))
        self._style_radio(self.r_map)
        self.r_map.on_clicked(self._on_map)
        # bottom-right map
        self.r_aux = None
        if self.aux_keys:
            ax = fig.add_axes([0.145, 0.19, 0.095, 0.10], facecolor=th["widget"])
            ax.set_title("bottom-right map", color=th["text"], fontsize=8, pad=3)
            self.r_aux = RadioButtons(ax, [REAL_FIELDS[k][1] for k in self.aux_keys],
                                      active=self.aux_keys.index(self.aux))
            self._style_radio(self.r_aux)
            self.r_aux.on_clicked(self._on_aux)
        # decades
        ax = fig.add_axes([0.055, 0.155, 0.075, 0.018], facecolor=th["widget"])
        self.s_dec = Slider(ax, "decades", DECADES_LIMITS[0], DECADES_LIMITS[1],
                            valinit=self.decades, valstep=1, color="#8E7DBE")
        for t in (self.s_dec.label, self.s_dec.valtext):
            t.set_fontsize(8)
            t.set_color(th["text"])
        self.s_dec.on_changed(self._on_decades)
        # buttons
        self.buttons = {}
        for i, (name, cb) in enumerate([("play", lambda _: self.toggle_play()),
                                        ("save png", lambda _: self.save()),
                                        ("autoscale", lambda _: self.toggle_autoscale())]):
            ax = fig.add_axes([0.012 + i * 0.078, 0.095, 0.072, 0.035])
            b = Button(ax, name, color=th["widget"], hovercolor=th["grid_mj"])
            b.label.set_fontsize(8)
            b.label.set_color(th["text"])
            b.on_clicked(cb)
            self.buttons[name] = b
        fig.text(0.012, 0.072, "←/→ t   ↑/↓ z   (shift ×10)   space play   +/− speed",
                 color=th["muted"], fontsize=7.2)
        fig.text(0.012, 0.056, "l log/linear   m m_F level   a autoscale   f full screen",
                 color=th["muted"], fontsize=7.2)
        fig.text(0.012, 0.040, "click a z–t map to jump there", color=th["muted"], fontsize=7.2)
        self.readout = fig.text(0.012, 0.016, "", color=th["text"], fontsize=7.5, family="monospace")

        # t and z sliders, by index so a step is exactly one sample
        ax_t = fig.add_axes([0.32, 0.017, 0.27, 0.018], facecolor=th["widget"])
        ax_z = fig.add_axes([0.665, 0.017, 0.27, 0.018], facecolor=th["widget"])
        self.s_t = Slider(ax_t, "t  (µs)", 0, s.nt - 1, valinit=self.ti, valstep=1, color=th["cursor"])
        self.s_z = Slider(ax_z, "z  (mm)", 0, s.nz - 1, valinit=self.zi, valstep=1, color=th["zcursor"])
        for sl in (self.s_t, self.s_z):
            for t in (sl.label, sl.valtext):
                t.set_color(th["text"])
                t.set_fontsize(9)
        for sl in (self.s_t, self.s_z, self.s_dec):
            if getattr(sl, "vline", None) is not None:
                sl.vline.set_visible(False)       # matplotlib's start-value marker
        self.s_t.on_changed(self._on_t)
        self.s_z.on_changed(self._on_z)

    @staticmethod
    def _strip_default_keymaps():
        """Drop matplotlib's own bindings for the keys this viewer uses (e.g. 'l' would
        also toggle a log y axis, and the arrows would step the toolbar history)."""
        ours = {"left", "right", "up", "down", "shift+left", "shift+right", "shift+up",
                "shift+down", " ", "l", "m", "a", "+", "-", "="}
        for k, v in plt.rcParams.items():
            if k.startswith("keymap.") and isinstance(v, list):
                plt.rcParams[k] = [x for x in v if x not in ours]

    # ── data selection ─────────────────────────────────────────────────────────
    def _src_available(self, src):
        s = self.sim
        if src == "E":
            return True
        if src in ("gs", "ge"):
            return any(l[1 if src == "ge" else 2] for l in s.levels)
        return src in s.real_keys

    def _level_base(self, which):
        """Dataset base for the current m_F level's 'gs' or 'ge' coherence (or None)."""
        if not self.sim.levels:
            return None
        lab, ge, gs = self.sim.levels[self.level]
        return gs if which == "gs" else ge

    def _map_spec(self, slot):
        """(data (nt, nz) or None, kind, colour map, title, colour-bar label) for a z-t slot."""
        s = self.sim
        lab = s.levels[self.level][0] if s.levels else "+1"
        mf = f"$m_F={lab}$"
        perp = r"_\perp" if s.dim > 1 else ""
        if slot == "E":
            return (s.intensity("E"), "mag", "viridis", "Probe intensity",
                    rf"$\langle|E|^2\rangle{perp}$" if s.dim > 1 else r"$|E|^2$")
        if slot in ("gs_mag", "gs_phase", "ge_mag", "ge_phase"):
            which = slot[:2]
            base = self._level_base(which)
            name = "Spin wave" if which == "gs" else "Excited coherence"
            sym = r"\rho_{gs}" if which == "gs" else r"\rho_{ge}"
            if slot.endswith("mag"):
                return (None if base is None else s.magnitude(base), "mag", "inferno",
                        f"{name} magnitude, {mf}", rf"$|{sym}|$")
            return (None if base is None else s.phase(base), "phase", "twilight",
                    f"{name} phase, {mf}", "phase  (rad)")
        if self.aux is None:
            return None, "mag", "magma", "(no control / atom data)", ""
        ds, label, cmap, kind = REAL_FIELDS[self.aux]
        return s.reduced[self.aux], kind, cmap, label + (" (transverse average)" if s.dim > 1 else ""), \
            "(arb.)" if self.aux != "Ni" else "atoms"

    def _xsec_field(self):
        q = XSEC_QUANTITIES[self.xsec_q]
        src = q["src"]
        if src in ("gs", "ge"):
            src = self._level_base(src)
            if src is None:               # this m_F level lacks that coherence
                return None, q
        return q["fn"](*self.sim.plane(src, self.ti, self.zi)), q

    def _xsec_ceiling(self, data, q):
        src = q["src"]
        if src in ("gs", "ge"):
            src = self._level_base(src)
        if self.xsec_range == "global" and q["gm"] is not None and src in self.sim.gmax:
            return float(q["gm"](self.sim.gmax[src]))
        hi = float(np.nanmax(np.abs(data))) if data is not None else 1.0
        return hi if np.isfinite(hi) and hi > 0 else 1.0

    # ── structural updates (full redraw) ───────────────────────────────────────
    def _apply_level(self):
        for slot, m in self.maps.items():
            data, kind, cmap, title, cblab = self._map_spec(slot)
            m["kind"], m["data"] = kind, data
            m["ax"].set_title(title, color=self.th["title"], fontsize=8.5, pad=4)
            # blanked phase reads as background, not as a phase value
            m["im"].set_cmap(shaded_cmap(cmap, self.th["panel"] if kind == "phase" else None))
            m["im"].set_visible(data is not None)
            m["msg"].set_text("" if data is not None else "not in this file")
            if data is not None:
                m["im"].set_data(data.T)
            m["cb"].set_label(cblab, color=self.th["text"], fontsize=8)

    def _apply_scales(self):
        for m in self.maps.values():
            if m["data"] is None:
                continue
            kind, data = m["kind"], m["data"]
            ceiling = float(np.nanmax(np.abs(data))) if kind != "phase" else np.pi
            spec = norm_spec(kind, ceiling, self.cmap_mode, self.decades)
            m["im"].set_norm(make_norm(*spec))
            m["cb"].update_normal(m["im"])
            set_cb_ticks(m["cb"], *spec, max_ticks=5)
        self._xs_kind = None           # force the cross-section norm to rebuild

    def _apply_xsec_norm(self, data, q):
        """Point the cross-section at the right cmap/norm.  Returns True when the
        change is structural (needs a full redraw so the colour bar follows)."""
        structural = False
        if self._xs_q_applied != self.xsec_q:
            self.im_xs.set_cmap(shaded_cmap(q["cmap"]))
            self.cb_xs.set_label(q["cb"], color=self.th["text"], fontsize=8)
            self._xs_q_applied = self.xsec_q
            structural = True
        spec = norm_spec(q["kind"], self._xsec_ceiling(data, q), self.cmap_mode, self.decades)
        kind, lo, hi, lt = spec
        if structural or self._xs_kind != (kind, lt):
            self.im_xs.set_norm(make_norm(*spec))
            self._xs_kind = (kind, lt)
            self.cb_xs.update_normal(self.im_xs)
            set_cb_ticks(self.cb_xs, *spec)
            return True
        norm = self.im_xs.norm
        if (norm.vmin, norm.vmax) != (lo, hi):
            norm.vmin, norm.vmax = lo, hi
            self.im_xs.changed()
            # the colour bar is not blitted: its ticks catch up at the settle redraw
            set_cb_ticks(self.cb_xs, *spec)
        return False

    def _fix_profile_limits(self):
        """Profile y limits from the whole run (so the pulse visibly grows and decays),
        or from the current frame when autoscaling."""
        for right, ax in ((False, self.ax_prof), (True, self.ax_prof_r)):
            vis = [p for p in self.prof.values() if p["right"] == right and p["line"].get_visible()]
            if not vis:
                continue
            if self.autoscale:
                lo = min(float(np.min(p["data"][self.ti])) for p in vis)
                hi = max(float(np.max(p["data"][self.ti])) for p in vis)
            else:
                lo = min(float(np.min(p["data"])) for p in vis)
                hi = max(float(np.max(p["data"])) for p in vis)
            lo = min(lo, 0.0)
            pad = 0.06 * (hi - lo) if hi > lo else 1e-30
            ax.set_ylim(lo - (pad if lo < 0 else 0), hi + pad)

    def _refresh_legend(self):
        leg = self.ax_prof.get_legend()
        if leg:
            leg.remove()
        vis = [p for p in self.prof.values() if p["line"].get_visible()]
        if vis:
            self.ax_prof.legend([p["line"] for p in vis], [p["label"] for p in vis],
                                loc="upper right", fontsize=7, facecolor=self.th["legend_bg"],
                                edgecolor=self.th["spine"], labelcolor=self.th["text"],
                                framealpha=0.85)

    # ── blitting ───────────────────────────────────────────────────────────────
    def _setup_blit(self, use_blit):
        """Redrawing the whole figure costs far more than one frame, so only the
        artists that change while scrubbing are redrawn onto a cached background.
        Axis ticks that go stale during a drag are refreshed once it settles."""
        self._blit_ok = use_blit
        self._bg = None
        self._last_render = 0.0
        self._render_cost = 0.0
        self._need_full_settle = False
        self._relayout = False
        anim = [self.t_annot, self.readout, self.prof_z, self.io_t, self.io_at_z]
        anim += [p["line"] for p in self.prof.values()]
        for m in self.maps.values():
            anim += [m["vt"], m["hz"]]
        if self.sim.dim > 1:
            anim += [self.im_xs, self.ax_xs.title]
            if self.xs_z is not None:
                anim.append(self.xs_z)
        for sl in (self.s_t, self.s_z):
            sl.drawon = False
            anim += [sl.poly, sl.valtext] + ([sl._handle] if hasattr(sl, "_handle") else [])
        self._animated = anim
        if self._blit_ok:
            for a in anim:
                a.set_animated(True)
            self.fig.canvas.mpl_connect("draw_event", self._on_draw)

        self._settle = self.fig.canvas.new_timer(interval=220)
        self._settle.single_shot = True
        self._settle.add_callback(self._on_settle)
        # Calling draw_idle / blit from inside a draw_event re-enters the backend's
        # paint machinery (Qt drops such frames), so both are deferred one tick.
        self._relayout_timer = self.fig.canvas.new_timer(interval=1)
        self._relayout_timer.single_shot = True
        self._relayout_timer.add_callback(self.fig.canvas.draw_idle)
        self._post_draw_timer = self.fig.canvas.new_timer(interval=1)
        self._post_draw_timer.single_shot = True
        self._post_draw_timer.add_callback(self._draw_animated_safe)

    def _disable_blit(self, exc=None):
        if self._blit_ok:
            print(f"[xmds_visualiser] blitting disabled after a backend error ({exc!r}); "
                  f"falling back to full redraws, which makes scrubbing slower.", file=sys.stderr)
        self._blit_ok = False
        self._bg = None
        for a in self._animated:
            a.set_animated(False)
        self.fig.canvas.draw_idle()

    def _on_draw(self, _event=None):
        if self._relayout:
            # colour-bar labels are placed from tick extents, which are only known after
            # a layout pass, so a tick change needs a second pass before caching
            self._relayout = False
            self._relayout_timer.start()
        if not self._blit_ok:
            return
        try:
            self._bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        except Exception as exc:
            self._disable_blit(exc)
            return
        self._post_draw_timer.start()

    def _draw_animated_safe(self):
        if not self._blit_ok:
            return
        try:
            self._draw_animated()
        except Exception as exc:
            self._disable_blit(exc)

    def _draw_animated(self):
        for a in self._animated:
            self.fig.draw_artist(a)
        self.fig.canvas.blit(self.fig.bbox)

    def _full_redraw(self):
        self._relayout = True
        self.fig.canvas.draw_idle()

    def _blit(self):
        if not self._blit_ok or self._bg is None:
            self.fig.canvas.draw_idle()
            return
        try:
            self.fig.canvas.restore_region(self._bg)
            self._draw_animated()
        except Exception as exc:
            self._disable_blit(exc)

    def _schedule_settle(self, full=False):
        self._need_full_settle = self._need_full_settle or full
        try:
            self._settle.stop()
            self._settle.start()
        except Exception:
            pass

    def _on_settle(self):
        if self._need_full_settle:
            self._need_full_settle = False
            self._full_redraw()
        else:
            self._render()

    def _render(self):
        t0 = time.perf_counter()
        self._blit()
        self._render_cost = time.perf_counter() - t0
        self._last_render = time.perf_counter()

    # ── per-frame update ───────────────────────────────────────────────────────
    _last_zi = None

    def refresh(self, full=False):
        s, ti, zi = self.sim, self.ti, self.zi
        t_now, z_now = self.t_us[ti], self.z_mm[zi]
        self.t_annot.set_text(f"t = {t_now:.4f} µs     z = {z_now:.3f} mm")
        self.s_t.valtext.set_text(f"{t_now:.3f}")
        self.s_z.valtext.set_text(f"{z_now:.3f}")

        for p in self.prof.values():
            p["line"].set_ydata(p["data"][ti])
        self.prof_z.set_xdata([z_now] * 2)
        self.io_t.set_xdata([t_now] * 2)
        z_changed = self._last_zi != zi
        if z_changed:
            self._last_zi = zi
            self.io_at_z.set_ydata(s.reduced["E2"][:, zi])
        for m in self.maps.values():
            m["vt"].set_xdata([t_now] * 2)
            m["hz"].set_ydata([z_now] * 2)

        needs_full = full
        xs_txt = ""
        if s.dim > 1:
            data, q = self._xsec_field()
            if data is None:
                self.im_xs.set_visible(False)
                xs_txt = "n/a for this m_F"
            else:
                self.im_xs.set_visible(True)
                self.im_xs.set_data(data.T)
                needs_full = self._apply_xsec_norm(data, q) or needs_full
                xs_txt = f"cross-section peak {np.nanmax(np.abs(data)):.4g}"
            where = f"t = {t_now:.3f} µs" + (f",  z = {z_now:.2f} mm" if s.dim == 3 else "")
            self.ax_xs.set_title(f"{self.xsec_q}   {where}", color=self.th["title"],
                                 fontsize=9, pad=4)
            if self.xs_z is not None:
                self.xs_z.set_xdata([z_now] * 2)

        self.readout.set_text(f"ti {ti}/{s.nt - 1}  zi {zi}/{s.nz - 1}   {xs_txt}")

        if self.autoscale:
            self._fix_profile_limits()

        if not self._blit_ok:
            self.fig.canvas.draw_idle()
            return
        if needs_full:
            self._full_redraw()
            return
        # Rate-limit: never accept redraws faster than they can be served, or a fast drag
        # queues events and the window stops responding.  The settle timer always renders
        # the latest state, so only intermediate frames are skipped.
        now = time.perf_counter()
        if now - self._last_render < max(0.02, 1.5 * self._render_cost):
            self._schedule_settle()
            return
        self._render()
        # axis ticks baked into the background can go stale: resync once the drag stops
        if self.autoscale or (s.dim > 1 and self.xsec_range == "frame"):
            self._schedule_settle(full=True)

    # ── callbacks ──────────────────────────────────────────────────────────────
    def _debug_event(self, event):
        print(f"[debug-events] {event.name}  x={getattr(event, 'x', None)} "
              f"y={getattr(event, 'y', None)}  inaxes={getattr(event, 'inaxes', 'n/a')}  "
              f"button={getattr(event, 'button', None)}", file=sys.stderr)

    def _on_t(self, val):
        self.ti = int(round(val))
        self.refresh()

    def _on_z(self, val):
        self.zi = int(round(val))
        self.refresh()

    def _on_check(self, label):
        key = self._chk_keys[[self.prof[k]["label"] for k in self._chk_keys].index(label)]
        ln = self.prof[key]["line"]
        ln.set_visible(not ln.get_visible())
        self._fix_profile_limits()
        self._refresh_legend()
        self.refresh(full=True)

    def _on_level(self, label):
        self.level = [f"$m_F={l[0]}$" for l in self.sim.levels].index(label)
        self._apply_level()
        self._apply_scales()
        self.refresh(full=True)

    def _on_map(self, label):
        self.cmap_mode = label
        self._apply_scales()
        self.refresh(full=True)

    def _on_decades(self, val):
        self.decades = int(round(val))
        self._apply_scales()
        self.refresh(full=True)

    def _on_aux(self, label):
        self.aux = self.aux_keys[[REAL_FIELDS[k][1] for k in self.aux_keys].index(label)]
        self._apply_level()
        self._apply_scales()
        self.refresh(full=True)

    def _on_xsec_quantity(self, label):
        self.xsec_q = label
        self.refresh(full=True)

    def _on_xsec_range(self, label):
        self.xsec_range = label
        self._xs_kind = None
        self.refresh(full=True)

    def _on_click(self, event):
        if event.xdata is None or event.button != 1:
            return
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return                        # zoom / pan in progress: leave the click to it
        ax = event.inaxes
        nearest = lambda arr, v: int(np.abs(arr - v).argmin())
        if any(ax is m["ax"] for m in self.maps.values()):
            self.s_z.set_val(nearest(self.z_mm, event.ydata))
            self.s_t.set_val(nearest(self.t_us, event.xdata))
        elif ax in (self.ax_prof, self.ax_prof_r):
            self.s_z.set_val(nearest(self.z_mm, event.xdata))
        elif ax is self.ax_io:
            self.s_t.set_val(nearest(self.t_us, event.xdata))
        elif self.sim.dim == 2 and ax is self.ax_xs:
            self.s_z.set_val(nearest(self.z_mm, event.xdata))

    def _on_key(self, event):
        k = event.key or ""
        big = k.startswith("shift+")
        base = k.split("+")[-1] if big else k
        step = 10 if big else 1
        if base in ("right", "left"):
            d = step if base == "right" else -step
            self.s_t.set_val(int(np.clip(self.ti + d, 0, self.sim.nt - 1)))
        elif base in ("up", "down"):
            d = step if base == "up" else -step
            self.s_z.set_val(int(np.clip(self.zi + d, 0, self.sim.nz - 1)))
        elif k == " ":
            self.toggle_play()
        elif k == "l":
            self.r_map.set_active(1 - MAPS.index(self.cmap_mode))
        elif k == "m" and self.r_mf is not None:
            self.r_mf.set_active((self.level + 1) % len(self.sim.levels))
        elif k == "a":
            self.toggle_autoscale()
        elif k in ("+", "="):
            self.play_step = min(self.play_step * 2, max(1, self.sim.nt // 4))
            print(f"playback step: {self.play_step} samples")
        elif k == "-":
            self.play_step = max(1, self.play_step // 2)
            print(f"playback step: {self.play_step} samples")

    def toggle_play(self):
        self.playing = not self.playing
        self.buttons["play"].label.set_text("pause" if self.playing else "play")
        (self.timer.start if self.playing else self.timer.stop)()
        self.fig.canvas.draw_idle()

    def toggle_autoscale(self):
        self.autoscale = not self.autoscale
        self.buttons["autoscale"].label.set_text("fixed scale" if self.autoscale else "autoscale")
        self._fix_profile_limits()
        self.refresh(full=True)

    def _tick(self):
        if self.playing:
            self.s_t.set_val((self.ti + self.play_step) % self.sim.nt)

    def save(self, out=None):
        if out is None:
            stem = os.path.splitext(os.path.basename(self.sim.path))[0]
            out = os.path.join(os.path.dirname(self.sim.path) or ".",
                               f"{stem}.vis_ti{self.ti:04d}_zi{self.zi:03d}.png")
        # savefig skips animated artists, so un-flag them for the render
        flagged = [a for a in self._animated if a.get_animated()]
        for a in flagged:
            a.set_animated(False)
        try:
            self.fig.savefig(out, dpi=150, facecolor=self.th["bg"])
        finally:
            for a in flagged:
                a.set_animated(True)
        print(f"Saved → {out}")
        self._full_redraw()
        return out


# ── main ───────────────────────────────────────────────────────────────────────

def _force_onscreen(fig, x=40, y=40):
    """Move the native window to a known on-screen position.  Under WSLg the window
    manager has been seen placing it partly off-screen, which can also leave it
    without input focus (widgets look dead).  No-op in --web mode."""
    window = getattr(fig.canvas.manager, "window", None)
    if window is None:
        return
    try:
        window.move(x, y)                 # Qt
        return
    except AttributeError:
        pass
    try:
        window.geometry(f"+{x}+{y}")      # Tk
    except Exception:
        pass


def build_parser():
    xsec_cli = {d["cli"]: name for name, d in XSEC_QUANTITIES.items()}
    ap = argparse.ArgumentParser(
        description="Interactive viewer for 1D/2D/3D GEM / EIT XMDS2 output: profiles, "
                    "input/output pulses, z-t maps per m_F level and (2D/3D) transverse "
                    "cross-sections.")
    ap.add_argument("file", nargs="?", default=".",
                    help="an .h5 file (or its .xsil, or a directory holding one)")
    ap.add_argument("--prop", default="auto", choices=["auto", "x", "y", "z"],
                    help="which of the file's axes is the propagation direction; it is always "
                         "shown as z (default: auto, the file's first spatial dimension: z for "
                         "current sims, x for x-propagation-branch outputs)")
    ap.add_argument("--t", type=float, default=None, metavar="US",
                    help="initial time in µs (default: the brightest point of the probe)")
    ap.add_argument("--z", type=float, default=None, metavar="MM",
                    help="initial z position in mm (default: the brightest point)")
    ap.add_argument("--mf", default="+1", choices=["+1", "1", "0", "-1"],
                    help="initial m_F level for the coherence maps (default: +1)")
    ap.add_argument("--linear", action="store_true",
                    help="start with linear colour scales (default: log); toggle with 'l'")
    ap.add_argument("--decades", type=int, default=DECADES_DEFAULT, metavar="N",
                    choices=range(DECADES_LIMITS[0], DECADES_LIMITS[1] + 1),
                    help=f"dynamic range of the log colour scales (default: {DECADES_DEFAULT})")
    ap.add_argument("--xsec", default="intensity", choices=list(xsec_cli),
                    help="initial cross-section quantity, 2D/3D only (default: intensity)")
    ap.add_argument("--range", dest="xsec_range", default="global", choices=list(RANGES),
                    help="cross-section colour ceiling from the whole run or the shown slice "
                         "(default: global)")
    ap.add_argument("--aux", default=None, choices=list(REAL_FIELDS),
                    help="initial bottom-right map (default: ctrl, when present)")
    ap.add_argument("--theme", default="light", choices=list(THEMES),
                    help="colour theme (default: light)")
    ap.add_argument("--cache", type=int, default=64, metavar="N",
                    help="time frames per dataset kept in RAM for the cross-section (default: 64)")
    ap.add_argument("--no-disk-cache", action="store_true",
                    help="do not read or write the cached transverse averages of 2D/3D runs")
    ap.add_argument("--interp", default="nearest",
                    choices=["nearest", "bilinear", "bicubic", "gaussian"],
                    help="cross-section interpolation (default: nearest)")
    ap.add_argument("--fps", type=int, default=12, help="playback frame rate (default: 12)")
    ap.add_argument("--no-blit", action="store_true",
                    help="disable blitting (slower); only if the display misbehaves")
    ap.add_argument("--web", action="store_true",
                    help="serve over local HTTP (WebAgg) and open the printed URL in a browser; "
                         "use this if the native window misbehaves (WSL / X11 forwarding)")
    ap.add_argument("--port", type=int, default=None, metavar="N",
                    help="with --web, serve on this port (fails if it is taken)")
    ap.add_argument("--debug-events", action="store_true",
                    help="print every mouse/resize event and slider callback to stderr")
    return ap, xsec_cli


def main(argv=None):
    ap, xsec_cli = build_parser()
    args = ap.parse_args(argv)
    if args.port is not None:
        if not args.web:
            ap.error("--port only applies with --web")
        matplotlib.rcParams["webagg.port"] = args.port
        matplotlib.rcParams["webagg.port_retries"] = 1
    print(f"matplotlib {matplotlib.__version__}, backend {matplotlib.get_backend()}")

    h5_path = resolve_h5(args.file)
    print(f"Opening {os.path.basename(h5_path)}")
    sim = SimData(h5_path, cache_frames=args.cache, prop=args.prop)
    shown = ["t", "z"] + sim.trans_names
    dims = "  ".join(f"{n}={len(a)}" for n, a in zip(shown, (sim.t, sim.z, sim.x, sim.y)))
    print(f"  {sim.dim}D run:  {dims}")
    print(f"  propagation axis: file '{sim.prop}' ({'auto-detected' if args.prop == 'auto' else '--prop'})"
          + ("" if sim.dim == 1 else "   shown as: " +
             ", ".join(f"{a}->{sim.shown_as[a]}" for a in sim.file_axes)))
    print(f"  t: {sim.t[0] * 1e6:.3f} … {sim.t[-1] * 1e6:.3f} µs    "
          f"z: {sim.z[0] * 1e3:.3f} … {sim.z[-1] * 1e3:.3f} mm")
    print(f"  m_F levels: {', '.join(l[0] for l in sim.levels) or 'none'}    "
          f"real fields: {', '.join(sim.real_keys) or 'none'}")
    try:
        sim.load_reduced(disk_cache=not args.no_disk_cache)

        E2 = sim.reduced["E2"]
        ti, zi = np.unravel_index(int(np.argmax(E2)), E2.shape)
        ti, zi = int(ti), int(zi)
        if args.t is not None:
            ti = int(np.abs(sim.t * 1e6 - args.t).argmin())
        if args.z is not None:
            zi = int(np.abs(sim.z * 1e3 - args.z).argmin())
        mf = "+1" if args.mf == "1" else args.mf
        level = next((i for i, l in enumerate(sim.levels) if l[0] == mf), 0)
        print(f"  starting at t = {sim.t[ti] * 1e6:.3f} µs, z = {sim.z[zi] * 1e3:.3f} mm")

        viewer = Viewer(sim, ti, zi, level=level, cmap_mode="linear" if args.linear else "log",
                        decades=args.decades, xsec_q=xsec_cli[args.xsec], xsec_range=args.xsec_range,
                        aux=args.aux, theme=args.theme, interp=args.interp, fps=args.fps,
                        use_blit=not args.no_blit, debug_events=args.debug_events)
        if args.web:
            print("Web mode: open the URL printed below in a browser (Ctrl+C here to stop).")
        else:
            _force_onscreen(viewer.fig)
        plt.show()
    finally:
        sim.close()


if __name__ == "__main__":
    main()
