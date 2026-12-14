"""
Web server for the XMDS2 GEM/EIT visualiser: one browser tab per demo.

    xmds-visualiser LAYOUT.xml [MORE.xml ...]     # one tab per demo layout
    xmds-visualiser DIR                           # every *.xml in DIR (sorted), or, with
                                                  # no XML there, its .h5 files as one tab
    xmds-visualiser FILE.h5 [FILE2.h5 ...]        # explorer tab (the old single-file viewer)

Then open the printed URL.  Options: --port, --host, --open (launch a browser),
--warm (precompute every transverse average and efficiency before serving, e.g.
before a talk), --check (validate the layouts and exit).

Endpoints (all GET; arrays are little-endian float32, shape in the X-Shape header):
    /api/demos                          tab list
    /api/demo?id=                       a demo's spec, with metadata for every file
    /api/colormaps                      256-entry RGB tables from matplotlib
    /api/zt?key=&q=&level=              (nt, nz) map
    /api/plane?key=&q=&level=&ti=&zi=   cross-section (X-Global-Max: run-wide ceiling)
    /api/transverse?key=&q=&level=&zi=&ti=   or  &t0=&t1=  or  &window=recall
    /api/efficiency?key=                JSON
"""

import os
import sys
import json
import time
import socket
import argparse
import threading
import traceback
import webbrowser
from collections import OrderedDict
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import numpy as np

from .data import SimData, DataError, QUANTITIES, quantity_info, LEVEL_LABELS
from .layout import (parse_layout, parse_layout_string, explorer_spec, layout_for_saving,
                     LayoutError, REGISTRY, PANEL_TYPES)
from .data import parse_params

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
CMAP_NAMES = ("viridis", "inferno", "magma", "plasma", "cividis", "twilight", "RdBu_r",
              "coolwarm", "Greys", "turbo")


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# ── open files ──────────────────────────────────────────────────────────────────

class Store:
    """Open SimData objects by registry key, least-recently-used ones closed beyond a limit.
    h5py serialises file access internally anyway, so one lock around every read keeps
    things simple and safe with the threaded server."""

    def __init__(self, max_open=48, prop="auto", disk_cache=True, max_bytes=1.5e9):
        self.lock = threading.RLock()
        self.sims = OrderedDict()
        self.max_open = max_open
        self.max_bytes = max_bytes
        self.prop = prop
        self.disk_cache = disk_cache

    def get(self, key):
        path = REGISTRY.get(key)
        if path is None:
            raise DataError(f"unknown file key {key!r}")
        with self.lock:
            sim = self.sims.get(key)
            if sim is None:
                sim = SimData(path, prop=self.prop)
                sim.disk_cache, sim.log = self.disk_cache, log
                self.sims[key] = sim
            self.sims.move_to_end(key)
            self._trim(keep=key)
            return sim

    def _trim(self, keep):
        """Close least-recently-used files beyond max_open, or while their cached arrays
        exceed max_bytes (they are re-read if needed again)."""
        total = sum(s.nbytes for s in self.sims.values())
        for k in list(self.sims):
            if len(self.sims) <= self.max_open and total <= self.max_bytes:
                break
            if k == keep:
                continue
            old = self.sims.pop(k)
            total -= old.nbytes
            old.close()

    def memory(self):
        with self.lock:
            return dict(open_files=len(self.sims), cached_mb=round(sum(s.nbytes for s in self.sims.values()) / 1e6, 1),
                        limit_mb=round(self.max_bytes / 1e6))

    def reduced(self, key):
        """The file's SimData; its arrays load on demand (see SimData.need)."""
        return self.get(key)


# ── demos ───────────────────────────────────────────────────────────────────────

class Demos:
    """The tabs (specs, in order) plus unsaved drafts from the layout builder."""

    def __init__(self, specs):
        self.lock = threading.RLock()
        self.specs = OrderedDict()
        self.drafts = OrderedDict()
        self._n = 0
        for s in specs:
            self.add(s)

    def _unique(self, sid, taken):
        base, n = sid, 2
        while sid in taken:
            sid = f"{base}-{n}"
            n += 1
        return sid

    def add(self, spec, replace=None):
        """Add a tab, or put it in place of tab `replace` (same position).  Returns its id."""
        with self.lock:
            items = list(self.specs.items())
            pos = next((i for i, (k, _v) in enumerate(items) if k == replace), None)
            if pos is not None:
                items.pop(pos)
            spec["id"] = self._unique(spec["id"], {k for k, _v in items})
            items.insert(len(items) if pos is None else pos, (spec["id"], spec))
            self.specs = OrderedDict(items)
            return spec["id"]

    def add_draft(self, spec):
        with self.lock:
            self._n += 1
            did = f"draft-{self._n}"
            spec["id"] = did
            self.drafts[did] = spec
            while len(self.drafts) > 30:
                self.drafts.popitem(last=False)
            return did

    def get(self, did):
        with self.lock:
            return self.specs.get(did) or self.drafts.get(did)

    def by_path(self, path):
        with self.lock:
            return next((k for k, s in self.specs.items() if s.get("path") == path), None)

    def keys(self, spec):
        return [m["key"] for src in spec["sources"].values() for m in src["members"]]


def collect_specs(paths):
    """Turn the command-line paths into demo specs."""
    specs, h5s = [], []
    for p in paths:
        p = os.path.abspath(os.path.expanduser(p))
        if os.path.isdir(p):
            xmls = sorted(f for f in os.listdir(p) if f.lower().endswith(".xml"))
            if xmls:
                specs += [parse_layout(os.path.join(p, f)) for f in xmls]
            else:
                found = sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith((".h5", ".hdf5")))
                if not found:
                    raise LayoutError(f"{p}: no .xml layouts or .h5 files")
                specs.append(explorer_spec(found, dims=_dims(found[0])))
        elif p.lower().endswith(".xml"):
            specs.append(parse_layout(p))
        elif p.lower().endswith(".xsil"):
            h5s.append(os.path.splitext(p)[0] + ".h5")
        elif os.path.isfile(p):
            h5s.append(p)
        else:
            raise LayoutError(f"no such file or directory: {p}")
    for h in h5s:
        if not os.path.isfile(h):
            raise LayoutError(f"no such file: {h}")
        specs.append(explorer_spec([h], dims=_dims(h)))
    return specs


def _dims(h5):
    try:
        import h5py
        with h5py.File(h5, "r") as f:
            return len(f["1/ER"].shape) - 1
    except Exception:
        return 1


# ── HTTP ────────────────────────────────────────────────────────────────────────

class App:
    def __init__(self, demos, store, theme="light", save_dir=None, browse_roots=()):
        self.demos, self.store, self.theme = demos, store, theme
        self.save_dir = os.path.abspath(save_dir or os.getcwd())
        roots = [os.path.expanduser("~"), self.save_dir] + list(browse_roots)
        self.roots = list(dict.fromkeys(os.path.realpath(r) for r in roots))
        self._cmaps = None

    # -- layout builder -------------------------------------------------------------
    def schema(self):
        """What the layout builder offers in its menus."""
        return dict(panel_types={k: dict(quantity=v[0], lines=v[1]) for k, v in PANEL_TYPES.items()},
                    quantities={q: quantity_info(q) for q in QUANTITIES},
                    levels=LEVEL_LABELS, cmaps=list(CMAP_NAMES), save_dir=self.save_dir)

    def _allowed(self, path):
        real = os.path.realpath(path)
        return any(real == r or real.startswith(r.rstrip(os.sep) + os.sep) for r in self.roots)

    def browse(self, path):
        """Subfolders and HDF5 files of a folder, with each file's filename parameters."""
        path = os.path.abspath(os.path.expanduser(path or self.save_dir))
        if not os.path.isdir(path):
            raise DataError(f"not a folder: {path}")
        if not self._allowed(path):
            raise DataError(f"{path} is outside the folders this server may browse "
                            f"({', '.join(self.roots)}); start it with --browse-root to add one")
        dirs, files = [], []
        try:
            names = sorted(os.listdir(path), key=lambda n: n.lower())
        except OSError as exc:
            raise DataError(f"cannot list {path}: {exc}")
        for n in names:
            if n.startswith("."):
                continue
            full = os.path.join(path, n)
            if os.path.isdir(full):
                try:
                    nh5 = sum(1 for f in os.listdir(full) if f.lower().endswith((".h5", ".hdf5")))
                except OSError:
                    nh5 = 0
                dirs.append(dict(name=n, h5=nh5))
            elif n.lower().endswith((".h5", ".hdf5")):
                files.append(dict(name=n, path=full, size=os.path.getsize(full), params=dict(parse_params(n))))
        keys = list(dict.fromkeys(k for f in files for k in f["params"]))
        varying = [k for k in keys if len({f["params"].get(k) for f in files}) > 1]
        parent = os.path.dirname(path)
        return dict(path=path, parent=parent if parent != path and self._allowed(parent) else None,
                    dirs=dirs, files=files, varying=varying, roots=self.roots)

    def _base(self, base):
        return base if base and os.path.isdir(base) and self._allowed(base) else self.save_dir

    def preview(self, xml, base=None):
        spec = parse_layout_string(xml, self._base(base), name="draft.xml")
        return dict(id=self.demos.add_draft(spec), errors=spec["errors"])

    def xml_of(self, did):
        spec = self.demos.get(did)
        if spec is None:
            raise DataError(f"no demo {did!r}")
        return dict(xml=spec.get("xml", ""), path=spec.get("path"), title=spec["title"],
                    explorer=bool(spec.get("explorer")))

    def save(self, xml, filename, overwrite=False, replace=None, base=None):
        """Write a layout from the builder and make it a tab.  Returns its id and path, or
        dict(exists=path) if the file exists and overwrite is not set."""
        name = (filename or "").strip()
        if not name:
            raise DataError("give a file name")
        if not name.lower().endswith(".xml"):
            name += ".xml"
        target = os.path.abspath(os.path.join(self.save_dir, os.path.expanduser(name)))
        if not self._allowed(os.path.dirname(target)):
            raise DataError(f"cannot save outside {', '.join(self.roots)}")
        old = self.demos.get(replace) if replace else None
        if os.path.exists(target) and not overwrite and not (old and old.get("path") == target):
            return dict(exists=target)
        text = layout_for_saving(xml, target, base_dir=self._base(base))
        parse_layout_string(text, os.path.dirname(target), name=os.path.basename(target))   # validate first
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, target)
        spec = parse_layout(target)
        if replace not in self.demos.specs:
            replace = self.demos.by_path(target)
        did = self.demos.add(spec, replace=replace)
        log(f"saved layout {target} (tab '{spec['title']}')")
        return dict(id=did, title=spec["title"], path=target)

    def colormaps(self):
        if self._cmaps is None:
            import matplotlib
            out = {}
            for name in CMAP_NAMES:
                try:
                    cm = matplotlib.colormaps[name] if hasattr(matplotlib, "colormaps") \
                        else matplotlib.cm.get_cmap(name)
                except (KeyError, ValueError):
                    continue
                rgb = (np.asarray(cm(np.linspace(0, 1, 256)))[:, :3] * 255).round().astype(int)
                out[name] = rgb.flatten().tolist()
            self._cmaps = out
        return self._cmaps

    def demo(self, did):
        spec = self.demos.get(did)
        if spec is None:
            raise DataError(f"no demo {did!r}")
        files, errors = {}, list(spec["errors"])
        with self.store.lock:
            for key in self.demos.keys(spec):
                if key in files:
                    continue
                try:
                    files[key] = self.store.get(key).meta()
                except Exception as exc:              # unreadable file: report it in the tab
                    errors.append(f"{os.path.basename(REGISTRY.get(key, key))}: {exc}")
        out = dict(spec)
        out["files"] = files
        out["errors"] = errors
        out["quantities"] = {q: quantity_info(q) for q in QUANTITIES}
        out["level_labels"] = LEVEL_LABELS
        return out


def _num(v, name):
    """A finite float from a query parameter, or DataError (a 400, not a crash)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise DataError(f"bad value for {name}: {str(v)[:30]!r}")
    if not np.isfinite(x):
        raise DataError(f"bad value for {name}: {v!r}")
    return x


def _arg(qs, name, default=None, conv=str):
    v = qs.get(name, [default])[0]
    if v is None:
        raise DataError(f"missing parameter {name!r}")
    try:
        return conv(v)
    except ValueError:
        raise DataError(f"bad value for {name}: {v!r}")


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60                    # drop idle or half-sent connections instead of holding a thread

        def handle(self):
            try:
                super().handle()
            except (ConnectionError, TimeoutError, socket.timeout):
                pass                    # the browser went away (tab closed, page reloaded): normal

        def log_message(self, fmt, *args):       # keep the terminal for useful messages
            pass

        def _send(self, code, body, ctype, headers=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, allow_nan=False, default=_json_default).encode(),
                       "application/json")

        def _array(self, arr, extra=None):
            a = np.ascontiguousarray(np.asarray(arr, dtype="<f4"))
            hdr = {"X-Shape": ",".join(str(n) for n in a.shape)}
            hdr.update({k: str(v) for k, v in (extra or {}).items()})
            self._send(200, a.tobytes(), "application/octet-stream", hdr)

        def do_GET(self):
            url = urlparse(self.path)
            qs = parse_qs(url.query)
            try:
                if url.path in ("/", "/index.html"):
                    return self._static("index.html")
                if url.path.startswith("/static/"):
                    return self._static(url.path[len("/static/"):])
                if url.path == "/favicon.ico":
                    return self._send(204, b"", "image/x-icon")
                if url.path.startswith("/api/"):
                    return self._api(url.path[5:], qs)
                self._send(404, b"not found", "text/plain")
            except (DataError, LayoutError) as exc:
                self._json(dict(error=str(exc)), 400)
            except (ConnectionError, TimeoutError, socket.timeout):
                pass                    # the browser stopped listening
            except Exception as exc:
                traceback.print_exc()
                try:
                    self._json(dict(error=f"{type(exc).__name__}: {exc}"), 500)
                except Exception:
                    pass

        def do_POST(self):
            url = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 5_000_000:
                    raise DataError("request too large")
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise DataError("expected a JSON object")
                for k in ("xml", "filename", "base", "replace"):
                    if body.get(k) is not None and not isinstance(body[k], str):
                        raise DataError(f"'{k}' must be a string")
                if url.path == "/api/preview":
                    return self._json(app.preview(body.get("xml", ""), body.get("base")))
                if url.path == "/api/save":
                    return self._json(app.save(body.get("xml", ""), body.get("filename"),
                                               bool(body.get("overwrite")), body.get("replace"), body.get("base")))
                self._send(404, b"not found", "text/plain")
            except (DataError, LayoutError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                self._json(dict(error=str(exc)), 400)
            except (ConnectionError, TimeoutError, socket.timeout):
                pass
            except Exception as exc:
                traceback.print_exc()
                try:
                    self._json(dict(error=f"{type(exc).__name__}: {exc}"), 500)
                except Exception:
                    pass

        def _static(self, rel):
            path = os.path.normpath(os.path.join(STATIC, rel))
            if not path.startswith(STATIC) or not os.path.isfile(path):
                return self._send(404, b"not found", "text/plain")
            ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                     ".css": "text/css; charset=utf-8"}.get(os.path.splitext(path)[1], "application/octet-stream")
            with open(path, "rb") as fh:
                self._send(200, fh.read(), ctype)

        def _api(self, name, qs):
            store = app.store
            if name == "demos":
                with app.demos.lock:
                    tabs = [dict(id=s["id"], title=s["title"], path=s.get("path"),
                                 explorer=bool(s.get("explorer"))) for s in app.demos.specs.values()]
                return self._json(dict(theme=app.theme, demos=tabs, schema=app.schema()))
            if name == "health":
                return self._json(dict(ok=True, tabs=len(app.demos.specs), drafts=len(app.demos.drafts),
                                       **app.store.memory()))
            if name == "xml":
                return self._json(app.xml_of(_arg(qs, "id")))
            if name == "browse":
                return self._json(app.browse(qs.get("path", [None])[0]))
            if name == "demo":
                return self._json(app.demo(_arg(qs, "id")))
            if name == "colormaps":
                return self._json(app.colormaps())

            key = _arg(qs, "key")
            level = _arg(qs, "level", "+1")
            level = "+1" if level in ("1", " 1") else level
            if level not in LEVEL_LABELS:
                raise DataError(f"unknown m_F level {level[:20]!r}; expected one of {', '.join(LEVEL_LABELS)}")
            if name == "efficiency":
                fl = lambda n: _num(qs[n][0], n) if n in qs and qs[n][0] not in ("", "auto") else None
                with store.lock:
                    return self._json(store.reduced(key).efficiency(fl("in_end"), fl("out_start")))
            q = _arg(qs, "q")
            if q not in QUANTITIES:
                raise DataError(f"unknown quantity {q!r}")
            with store.lock:
                if name == "zt":
                    return self._array(store.reduced(key).zt_map(q, level))
                if name == "plane":
                    sim = store.reduced(key)
                    arr = sim.plane(q, level, _arg(qs, "ti", conv=int), _arg(qs, "zi", "0", int))
                    gm = sim.global_max(q, level)
                    return self._array(arr, {"X-Global-Max": gm if gm is not None else "nan"})
                if name == "transverse":
                    sim = store.get(key)
                    zi = _arg(qs, "zi", conv=int)
                    if "window" in qs:
                        eff = store.reduced(key).efficiency()
                        win = (eff["t_out_start"], sim.t[-1] * 1e6)
                        return self._array(sim.transverse(q, level, zi, t_window=win),
                                           {"X-Window": f"{win[0]:.6g},{win[1]:.6g}"})
                    if "t0" in qs or "t1" in qs:
                        win = (_num(_arg(qs, "t0", str(sim.t[0] * 1e6)), "t0"),
                               _num(_arg(qs, "t1", str(sim.t[-1] * 1e6)), "t1"))
                        return self._array(sim.transverse(q, level, zi, t_window=win),
                                           {"X-Window": f"{win[0]:.6g},{win[1]:.6g}"})
                    gm = store.reduced(key).global_max(q, level)
                    return self._array(sim.transverse(q, level, zi, ti=_arg(qs, "ti", conv=int)),
                                       {"X-Global-Max": gm if gm is not None else "nan"})
            raise DataError(f"unknown endpoint /api/{name}")

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError, socket.timeout)):
            return                      # a client hung up; nothing to report
        log(f"error while handling a request from {client_address[0]}:")
        traceback.print_exc()


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


# ── command line ────────────────────────────────────────────────────────────────

def build_parser():
    ap = argparse.ArgumentParser(
        prog="xmds-visualiser",
        description="Browser-based viewer for XMDS2 GEM/EIT output, with one tab per demo layout "
                    "(XML) or an explorer tab per .h5 file.")
    ap.add_argument("paths", nargs="*", default=["."],
                    help="demo layout .xml files, .h5 files, or directories of either (default: .)")
    ap.add_argument("--port", type=int, default=8765, help="port to serve on (default: 8765)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="interface to listen on (default: 127.0.0.1, this machine only)")
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    ap.add_argument("--theme", default="light", choices=["light", "dark"], help="initial colour theme")
    ap.add_argument("--prop", default="auto", choices=["auto", "x", "y", "z"],
                    help="which file axis is the propagation direction (default: auto)")
    ap.add_argument("--max-memory", type=float, default=1500, metavar="MB",
                    help="memory for cached arrays before the least recently used files are closed "
                         "(default: 1500 MB; they are re-read if needed again)")
    ap.add_argument("--no-disk-cache", action="store_true",
                    help="do not read or write the cached transverse averages of 2D/3D runs")
    ap.add_argument("--warm", action="store_true",
                    help="before serving, compute every transverse average and efficiency the demos "
                         "need, so nothing is slow during a talk")
    ap.add_argument("--layouts-dir", metavar="DIR",
                    help="where the layout builder saves new layouts (default: the first folder of "
                         "layouts given, else the folder of the first layout, else the current folder)")
    ap.add_argument("--browse-root", action="append", default=[], metavar="DIR",
                    help="extra folder the layout builder may browse (your home folder is always allowed)")
    ap.add_argument("--check", action="store_true",
                    help="validate the layouts (and that their files open), print a summary and exit")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        specs = collect_specs(args.paths)
    except LayoutError as exc:
        sys.exit(f"layout error: {exc}")
    demos = Demos(specs)
    store = Store(prop=args.prop, disk_cache=not args.no_disk_cache, max_bytes=args.max_memory * 1e6)

    problems = 0
    for s in demos.specs.values():
        keys = demos.keys(s)
        log(f"tab '{s['title']}': {len(s['rows'])} rows, "
            f"{sum(len(r['panels']) for r in s['rows'])} panels, {len(set(keys))} files")
        for e in s["errors"]:
            problems += 1
            log(f"   ! {e}")
        if args.check or args.warm:
            for k in dict.fromkeys(keys):
                try:
                    with store.lock:
                        sim = store.get(k)
                        if args.warm:
                            store.reduced(k)
                            sim.efficiency()
                except Exception as exc:
                    problems += 1
                    log(f"   ! {os.path.basename(REGISTRY[k])}: {exc}")
    if args.check:
        log("layouts OK" if not problems else f"{problems} problem(s) found")
        sys.exit(1 if problems else 0)

    save_dir = args.layouts_dir
    if not save_dir:
        for p in args.paths:
            p = os.path.abspath(os.path.expanduser(p))
            if os.path.isdir(p) and any(f.lower().endswith(".xml") for f in os.listdir(p)):
                save_dir = p
                break
            if p.lower().endswith(".xml"):
                save_dir = os.path.dirname(p)
                break
    app = App(demos, store, theme=args.theme, save_dir=save_dir, browse_roots=args.browse_root)
    log(f"layout builder saves to {app.save_dir}")
    try:
        server = Server((args.host, args.port), make_handler(app))
    except OSError as exc:
        sys.exit(f"could not listen on {args.host}:{args.port}: {exc}  (try --port)")
    server.daemon_threads = True
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}/"
    log(f"serving {len(demos.specs)} tab(s) at {url}   (Ctrl+C to stop)")
    if args.open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("stopping")
    finally:
        server.server_close()
        for sim in store.sims.values():
            sim.close()


if __name__ == "__main__":
    main()
