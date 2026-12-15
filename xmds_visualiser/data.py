"""
Data access for the XMDS2 GEM/EIT visualiser.

SimData gives lazy access to one XMDS2 output file, with the axes mapped onto z
(propagation) and x, y (transverse) whatever layout the file uses.  On top of it
this module defines the *quantities* a demo layout can ask for (|E|^2, spin-wave
magnitude, control field, ...) and the arrays the web front end draws:

    zt_map        (nt, nz)   the quantity vs t and z (transverse average in 2D/3D)
    plane         2D: the z-x plane at one time;  3D: the x-y plane at (t, z)
    transverse    1D line across the beam at (t, z), or integrated over a t window
    efficiency    recall efficiency, with the same pulse-window detection as
                  xmds_python_tools.analysis_sim_utils
"""

import os
import re
import time
import hashlib
from collections import OrderedDict

import numpy as np
import h5py

# ── m_F levels: (label, excited-coherence dataset base, spin-wave dataset base) ──
LEVELS = [
    ("+1", "phi_ge",   "phi_gs"),
    ("0",  "phi_ge0",  "phi_gs0"),
    ("-1", "phi_gem1", "phi_gsm1"),
]
LEVEL_LABELS = [l[0] for l in LEVELS]

# real-valued fields: key -> (dataset name, label, colour map, kind)
REAL_FIELDS = OrderedDict([
    ("ctrl",     ("ctrl",     "Control field", "magma",   "mag")),
    ("Ni",       ("Ni_atoms", "Atom density",  "viridis", "mag")),
    # 'grad' is the two-photon detuning δ(z, t) (bias + GEM gradient); 'detuning' is the
    # single-photon detuning Δ(t) (constant except where a sim changes it during storage)
    ("grad",     ("grad",     "Two-photon detuning δ", "RdBu_r",  "signed")),
    ("detuning", ("detuning", "Single-photon detuning Δ", "RdBu_r",  "signed")),
])

# quantities a layout can ask for: name -> (source, operation)
#   source "E"        the probe
#          "gs", "ge" the spin wave / excited coherence of an m_F level
#          a REAL_FIELDS key
#   op     abs2 | abs | phase | re | im | val
QUANTITIES = OrderedDict([
    ("E2",       ("E",  "abs2")),
    ("Eabs",     ("E",  "abs")),
    ("Ephase",   ("E",  "phase")),
    ("ER",       ("E",  "re")),
    ("EI",       ("E",  "im")),
    ("gs",       ("gs", "abs")),
    ("gs2",      ("gs", "abs2")),
    ("gs_phase", ("gs", "phase")),
    ("gsR",      ("gs", "re")),
    ("gsI",      ("gs", "im")),
    ("ge",       ("ge", "abs")),
    ("ge2",      ("ge", "abs2")),
    ("ge_phase", ("ge", "phase")),
    ("ctrl",     ("ctrl", "val")),
    ("Ni",       ("Ni", "val")),
    ("grad",     ("grad", "val")),
    ("detuning", ("detuning", "val")),
])

_SYM = {"E": "E", "gs": "ρ_gs", "ge": "ρ_ge"}
_NAME = {"E": "probe", "gs": "spin wave", "ge": "excited coherence"}


def quantity_info(q):
    """Display metadata for a quantity: label, kind (mag | signed | phase), default colour map."""
    src, op = QUANTITIES[q]
    if src in REAL_FIELDS:
        _ds, label, cmap, kind = REAL_FIELDS[src]
        symbol = {"grad": "δ", "detuning": "Δ"}.get(src, label.lower())       # short, for axis labels
        return dict(label=label, symbol=symbol, kind=kind, cmap=cmap, src=src, op=op)
    s = _SYM[src]
    symbol = {"abs2": f"|{s}|²", "abs": f"|{s}|", "phase": f"arg {s}",
              "re": f"Re {s}", "im": f"Im {s}"}[op]
    kind = {"abs2": "mag", "abs": "mag", "phase": "phase", "re": "signed", "im": "signed"}[op]
    if kind == "phase":
        cmap = "twilight"
    elif kind == "signed":
        cmap = "RdBu_r"
    else:
        cmap = "viridis" if src == "E" else "inferno"
    label = {"abs2": f"{_NAME[src]} intensity" if src == "E" else f"{_NAME[src]} |·|²",
             "abs": f"{_NAME[src]} magnitude", "phase": f"{_NAME[src]} phase",
             "re": f"{_NAME[src]} (real part)", "im": f"{_NAME[src]} (imag. part)"}[op]
    return dict(label=label[0].upper() + label[1:], symbol=symbol, kind=kind, cmap=cmap, src=src, op=op)


PHASE_MASK = 1e-4      # phase maps are blanked where the magnitude is below this x its peak
CACHE_VERSION = 2      # same cache files as the old matplotlib viewer
SPATIAL = ("x", "y", "z")   # cyclic order used to relabel the axes around the propagation axis


class DataError(Exception):
    """A request the file cannot satisfy (missing dataset, bad index, ...)."""


# ── small helpers ──────────────────────────────────────────────────────────────

def parse_params(fname):
    """All key_value parameters XMDS appended to an output filename, as strings.
    Handles dot-separated (key_val.key_val) and underscore-only names."""
    base = os.path.splitext(os.path.basename(fname))[0]
    out = OrderedDict()
    if "." in base:
        for chunk in re.split(r"\.(?=[A-Za-z])", base):
            k, _, v = chunk.partition("_")
            if v:
                out[k] = v
    else:
        parts = base.split("_")
        i = 0
        while i < len(parts):
            if parts[i] and parts[i][0].isalpha() and i + 1 < len(parts) \
                    and parts[i + 1] and not parts[i + 1][0].isalpha():
                vals = []
                j = i + 1
                while j < len(parts) and parts[j] and not parts[j][0].isalpha():
                    vals.append(parts[j])
                    j += 1
                dot = ".".join(vals)
                try:
                    float(dot)
                    out[parts[i]] = dot
                except ValueError:
                    out[parts[i]] = "_".join(vals)
                i = j
            else:
                i += 1
    return out


def param_float(params, key):
    v = params.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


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
                raise DataError(f"{os.path.basename(h5_path)} has no '{name}' dataset")
        shape = self.shape = g["ER"].shape
        self.dim = len(shape) - 1
        if self.dim not in (1, 2, 3):
            raise DataError(f"Expected a (t, z[, x[, y]]) field, got shape {shape}")

        # which file coordinate each array axis is, and which one is the propagation axis
        self.file_axes = self._file_axis_names(g, self.dim)          # e.g. ['x', 'y', 'z']
        self.prop = self.file_axes[0] if prop == "auto" else prop
        if self.prop not in self.file_axes:
            raise DataError(f"prop={prop}: this file's spatial axes are {', '.join(self.file_axes)}")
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

        self.params = parse_params(h5_path)
        self.disk_cache = True          # set by the server: cache 2D/3D transverse averages on disk
        self.log = print
        self.reduced = {}
        self.gmax = {}
        self._frames = OrderedDict()
        self._frames_max = max(2, cache_frames)
        self._eff = None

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

    # -- description --------------------------------------------------------------
    def meta(self):
        """What the front end needs to know about the file (axes in µs / mm)."""
        trans = []
        for name, arr in zip(self.trans_names, (self.x, self.y)):
            if arr is not None:
                trans.append(dict(name=name, values=(arr * 1e3).tolist()))
        return dict(
            name=os.path.basename(self.path), dim=self.dim, nt=int(self.nt), nz=int(self.nz),
            t=(self.t * 1e6).tolist(), z=(self.z * 1e3).tolist(), trans=trans,
            levels=[l[0] for l in self.levels], real=list(self.real_keys),
            quantities=[q for q in QUANTITIES if self.has_quantity(q)],
            params=dict(self.params),
        )

    def has_quantity(self, q, level="+1"):
        src, _op = QUANTITIES[q]
        if src == "E":
            return True
        if src in REAL_FIELDS:
            return src in self.real_keys
        return self.level_base(src, level) is not None

    def level_base(self, which, level):
        """Dataset base of the 'gs' or 'ge' coherence of an m_F level, or None."""
        for lab, ge, gs in self.levels:
            if lab == level:
                return gs if which == "gs" else ge
        return None

    def _base(self, q, level):
        src, op = QUANTITIES[q]
        if src in ("gs", "ge"):
            base = self.level_base(src, level)
            if base is None:
                raise DataError(f"{os.path.basename(self.path)}: no {src} coherence for m_F={level}")
            return base, op
        if src in REAL_FIELDS and src not in self.real_keys:
            raise DataError(f"{os.path.basename(self.path)}: no {REAL_FIELDS[src][0]} dataset")
        return src, op

    # -- datasets -----------------------------------------------------------------
    def ds_names(self, src):
        """HDF5 dataset name(s) for a field source: 'E', a coherence base, or a real-field key."""
        if src == "E":
            return ("ER", "EI")
        if src in REAL_FIELDS:
            return (REAL_FIELDS[src][0],)
        return (f"{src}R", f"{src}I")

    def _to_shown(self, arr):
        """Reorder the spatial axes of an array read from the file into (z, transverse...)."""
        if self.perm != tuple(range(len(self.perm))):
            lead = arr.ndim - (len(self.perm) - 1)        # leading (time) axes kept in place
            arr = np.transpose(arr, list(range(lead)) + [lead + p - 1 for p in self.perm[1:]])
        return arr

    def frame(self, name, ti):
        """One time step of a dataset at full resolution, LRU-cached."""
        key = (name, ti)
        hit = self._frames.get(key)
        if hit is not None:
            self._frames.move_to_end(key)
            return hit
        arr = self._to_shown(self.g[name][ti])
        self._frames[key] = arr
        if len(self._frames) > self._frames_max:
            self._frames.popitem(last=False)
        return arr

    # -- transverse averages ------------------------------------------------------
    def _cache_path(self):
        st = os.stat(self.path)
        tag = (f"{os.path.abspath(self.path)}|{st.st_size}|{st.st_mtime_ns}|prop={self.prop}"
               f"|v{CACHE_VERSION}")
        digest = hashlib.sha1(tag.encode()).hexdigest()[:16]
        root = os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache"))
        stem = os.path.splitext(os.path.basename(self.path))[0][:150]
        return os.path.join(root, "xmds_visualiser", f"{stem}.{digest}.npz")

    @property
    def loaded(self):
        return "E2" in self.reduced

    @property
    def nbytes(self):
        """Memory held by this file's cached arrays."""
        return (sum(a.nbytes for a in self.reduced.values())
                + sum(getattr(a, "nbytes", 0) for a in self._frames.values()))

    def need(self, base):
        """Make one field's (nt, nz) arrays available.  1D runs read just that field
        (float32: plenty for display, half the memory); 2D/3D runs make one cached pass
        over the file for every field."""
        if self.dim > 1:
            if not self.loaded:
                self.load_reduced(disk_cache=self.disk_cache, log=self.log)
            return
        if base in self.gmax:
            return
        g = self.g
        if base in REAL_FIELDS:
            v = g[REAL_FIELDS[base][0]][:].astype(np.float32)
            self.reduced[base] = v
            self.gmax[base] = float(np.abs(v).max())
        else:
            r, i = self.ds_names(base)
            R, I = g[r][:].astype(np.float32), g[i][:].astype(np.float32)
            self.reduced[base + "R"], self.reduced[base + "I"] = R, I
            self.reduced[base + "2"] = R * R + I * I
            self.gmax[base] = float(self.reduced[base + "2"].max())

    def load_reduced(self, disk_cache=True, block=16, log=print):
        """Fill self.reduced and self.gmax: read directly for 1D runs, one blocked
        pass over the file (cached on disk) for 2D/3D runs."""
        if self.loaded:
            return
        name = os.path.basename(self.path)
        cache = self._cache_path() if (disk_cache and self.dim > 1) else None
        if cache and os.path.isfile(cache):
            try:
                with np.load(cache) as d:
                    for k in d.files:
                        if k.startswith("gmax__"):
                            self.gmax[k[6:]] = float(d[k])
                        else:
                            self.reduced[k] = d[k].astype(np.float32)
                return
            except Exception as exc:          # stale or corrupt cache: rebuild it
                log(f"  ignoring unreadable cache {cache}: {exc!r}")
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
        t0 = time.perf_counter()
        log(f"  averaging {name} over the transverse plane (one pass, cached afterwards) …")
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
                self.reduced[key + "R"], self.reduced[key + "I"], self.reduced[key + "2"] = mR, mI, m2
            else:
                m = np.empty((self.nt, self.nz))
                gm = 0.0
                for a in range(0, self.nt, block):
                    b = min(a + block, self.nt)
                    v = g[names[0]][a:b]
                    m[a:b] = v.mean(axis=ax)
                    gm = max(gm, float(np.abs(v).max()))
                self.reduced[key] = m
            self.gmax[key] = gm
        log(f"  … {name} done in {time.perf_counter() - t0:.1f} s")

        if cache:
            try:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.savez(cache, **self.reduced, **{f"gmax__{k}": v for k, v in self.gmax.items()})
            except OSError as exc:
                log(f"  could not write cache {cache}: {exc!r}")
        for k in list(self.reduced):
            self.reduced[k] = self.reduced[k].astype(np.float32)

    # -- (nt, nz) maps ------------------------------------------------------------
    def zt_map(self, q, level="+1"):
        """The quantity vs (t, z): the field itself in 1D, the transverse average in 2D/3D
        (intensities and magnitudes average |.|^2; phases and components average the field)."""
        base, op = self._base(q, level)
        self.need(base)
        r = self.reduced
        if op == "val":
            return r[base]
        if op == "abs2":
            return r[base + "2"]
        if op == "abs":
            return np.sqrt(r[base + "2"])
        if op == "re":
            return r[base + "R"]
        if op == "im":
            return r[base + "I"]
        c = r[base + "R"] + 1j * r[base + "I"]                      # phase
        mag = np.abs(c)
        ph = np.angle(c)
        ph[mag < PHASE_MASK * (mag.max() if mag.max() > 0 else 1.0)] = np.nan
        return ph

    def global_max(self, q, level="+1"):
        """Full-resolution max of the quantity over the whole run (for fixed colour scales
        of cross-sections), or None for phases."""
        base, op = self._base(q, level)
        self.need(base)
        g = self.gmax.get(base)
        if g is None or op == "phase":
            return None
        return float(g if op in ("abs2", "val") else np.sqrt(g))

    # -- full-resolution slices ---------------------------------------------------
    @staticmethod
    def _apply(op, parts):
        if op == "val":
            return parts[0]
        R, I = parts
        if op == "abs2":
            return R * R + I * I
        if op == "abs":
            return np.hypot(R, I)
        if op == "re":
            return R
        if op == "im":
            return I
        ph = np.arctan2(I, R)
        mag = np.hypot(R, I)
        ph[mag < PHASE_MASK * (mag.max() if mag.max() > 0 else 1.0)] = np.nan
        return ph

    def plane(self, q, level, ti, zi):
        """2D: the (z, x) plane at ti.  3D: the (x, y) plane at (ti, zi)."""
        if self.dim < 2:
            raise DataError("cross-sections need a 2D or 3D run")
        ti, zi = self._check_tz(ti, zi)
        base, op = self._base(q, level)
        parts = [self.frame(n, ti) for n in self.ds_names(base)]
        if self.dim == 3:
            parts = [p[zi] for p in parts]
        return self._apply(op, parts)

    def transverse(self, q, level, zi, ti=None, t_window=None):
        """The quantity along the (first) transverse axis at z index zi: at one time ti,
        or integrated over t_window = (t0_us, t1_us).  Integration sums op(field) over
        time for magnitudes/components; for phases it gives arg ∫E dt.  Phases (at one time
        or integrated) are relative to their value at the amplitude peak, unwrapped, and
        blank below 5% of the peak amplitude.  3D runs use the line through the centre of
        the other axis."""
        if self.dim < 2:
            raise DataError("transverse profiles need a 2D or 3D run")
        base, op = self._base(q, level)
        names = self.ds_names(base)
        zi = self._check_tz(0, zi)[1]
        mid = None if self.dim == 2 else int(np.abs(self.y).argmin())
        pick = (lambda a: a[..., zi, :]) if self.dim == 2 else (lambda a: a[..., zi, :, mid])
        if t_window is None:
            ti = self._check_tz(ti, 0)[0]
            parts = [pick(self.frame(n, ti)) for n in names]
            if op == "phase":                      # same convention as the integrated phase
                return self._relative_phase(parts[0] + 1j * parts[1])
            return self._apply(op, parts)
        t_us = self.t * 1e6
        i0 = int(np.searchsorted(t_us, t_window[0], side="left"))
        i1 = int(np.searchsorted(t_us, t_window[1], side="right"))
        i0, i1 = max(0, i0), min(self.nt, max(i1, i0 + 1))
        acc = None
        for a in range(i0, i1, 32):
            b = min(a + 32, i1)
            parts = [pick(self._to_shown(self.g[n][a:b])) for n in names]
            if op == "phase":
                chunk = np.stack([parts[0].sum(axis=0), parts[1].sum(axis=0)])
            else:
                chunk = self._apply(op, parts).sum(axis=0)
            acc = chunk if acc is None else acc + chunk
        if op == "phase":
            return self._relative_phase(acc[0] + 1j * acc[1])
        return acc * (self.t[1] - self.t[0] if self.nt > 1 else 1.0) * 1e6     # ∫ … dt, t in µs

    @staticmethod
    def _relative_phase(S, floor=0.05):
        """Phase of a summed field across the beam, as in the thesis figures: relative to its
        value at the amplitude peak, unwrapped, and blank where |S| < floor x its maximum."""
        mag = np.abs(S)
        out = np.full(S.shape, np.nan)
        if not mag.max() > 0:
            return out
        k = int(mag.argmax())
        ph = np.angle(S * np.conj(S[k]))
        ok = np.where(mag >= floor * mag.max())[0]
        out[ok] = np.unwrap(ph[ok])
        return out - out[k]

    def _check_tz(self, ti, zi):
        ti, zi = int(ti), int(zi)
        if not (0 <= ti < self.nt and 0 <= zi < self.nz):
            raise DataError(f"index out of range: ti={ti} (nt={self.nt}), zi={zi} (nz={self.nz})")
        return ti, zi

    # -- figures of merit -----------------------------------------------------------
    def efficiency(self, in_end_us=None, out_start_us=None):
        """Recall efficiency ∫|E_out|² / ∫|E_in|²: the input integrated at z = 0 up to the end of
        the input pulse, the output at z = z_max from the start of the recalled pulse, as in
        xmds_python_tools.analysis_sim_utils.calc_efficiency.  Window edges not given (µs) are
        auto-detected the same way.  Uses the transverse average in 2D/3D, which gives the
        same ratio as summing over the transverse plane."""
        if self._eff is None:
            self._eff = {}
        key = (in_end_us, out_start_us)
        if key not in self._eff:
            from xmds_python_tools.analysis_sim_utils import auto_detect_pulse_times
            self.need("E")
            E2 = self.reduced["E2"].astype(np.float64)
            t_in_end, t_out_start = auto_detect_pulse_times(np.sqrt(E2), self.t)
            if in_end_us is not None:
                t_in_end = in_end_us * 1e-6
            if out_start_us is not None:
                t_out_start = out_start_us * 1e-6
            i_end = int(np.abs(self.t - t_in_end).argmin())
            i_start = int(np.abs(self.t - t_out_start).argmin())
            p_in = float(np.sum(E2[:i_end, 0]))
            p_out = float(np.sum(E2[i_start:, -1]))
            self._eff[key] = dict(efficiency=p_out / p_in if p_in > 0 else 0.0,
                                  t_in_end=float(t_in_end) * 1e6, t_out_start=float(t_out_start) * 1e6,
                                  auto=[in_end_us is None, out_start_us is None])
        return self._eff[key]

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass
