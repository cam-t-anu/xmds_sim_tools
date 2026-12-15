"""
Demo layouts: one XML file per demo (one browser tab each).

A layout names the HDF5 files a demo uses and arranges panels in rows.  See
README.md ("Demo layouts") for the full reference; in short:

    <demo id="ctrl" title="Control beam width">
      <description>Shown above the panels (HTML allowed).</description>
      <settings scale="log" decades="6" t="2.0" z="out" fps="12"/>

      <file id="wide" path="../data/02/…cbsd_0.01….h5" label="wide control"/>
      <fileset id="sweep" glob="../data/02/*.h5" sort="cbsd" label="σc = {cbsd} m"
               title="Control width" select="0"/>

      <row height="1">
        <panel type="zt" source="sweep" quantity="E2"/>
        <panel type="trace" title="Output pulses">
          <line source="sweep" quantity="E2" z="out"/>
          <line source="wide"  quantity="E2" z="out" label="wide"/>
        </panel>
      </row>
    </demo>

Paths are relative to the XML file.  parse_layout() returns a plain dict (sent to
the browser as JSON) with every file resolved to a registry key; problems that
only affect part of a demo (a missing file, a glob that matches nothing) are
collected in spec["errors"] and shown in the tab instead of stopping the server.
"""

import os
import glob as globmod
import hashlib
import re
import copy
import xml.etree.ElementTree as ET
from xml.sax.saxutils import quoteattr

from .data import QUANTITIES, LEVEL_LABELS, parse_params, param_float

PANEL_TYPES = {
    # type: (default quantity, takes <line>/<series> children)
    "zt":         ("E2", False),
    "xsec":       ("Eabs", False),
    "trace":      ("E2", True),
    "profile":    ("E2", True),
    "transverse": ("Eabs", True),
    "sweep":      (None, True),
    "fourier":    (None, False),
    "text":       (None, False),
}
Z_WORDS = ("in", "out", "cursor")
SCALES = ("log", "linear")


class LayoutError(Exception):
    pass


# ── file registry: every HDF5 file the server may read gets a short opaque key ──
REGISTRY = {}           # key -> absolute path


def register(path):
    p = os.path.abspath(path)
    key = hashlib.sha1(p.encode()).hexdigest()[:12]
    REGISTRY[key] = p
    return key


def _natural_key(s):
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", s)]


def _fmt_label(template, path, index):
    """Fill {param} placeholders from the filename; {index} and {name} are also available.
    {param*k} multiplies a numeric parameter by k, {param*k:.2f} formats it."""
    params = parse_params(path)

    def repl(m):
        key, mult, fmt = m.group(1), m.group(2), m.group(3)
        if key == "index":
            return str(index)
        if key == "name":
            return os.path.basename(path)
        v = params.get(key)
        if v is None:
            return "?"
        if mult or fmt:
            try:
                x = float(v) * (float(mult) if mult else 1.0)
                return format(x, fmt or "g")
            except ValueError:
                return v
        return v
    return re.sub(r"\{([A-Za-z_][\w]*)(?:\*([0-9.eE+-]+))?(?::([^}]+))?\}", repl, template)


# ── parsing helpers ─────────────────────────────────────────────────────────────

def _where(el, xml_path):
    return f"{os.path.basename(xml_path)}: <{el.tag}{''.join(f' {k}={v!r}' for k, v in list(el.attrib.items())[:3])}>"


def _float(el, name, xml_path, default=None):
    v = el.get(name)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        raise LayoutError(f"{_where(el, xml_path)}: {name}={v!r} is not a number")


def _choice(el, name, options, xml_path, default=None):
    v = el.get(name, default)
    if v is not None and v not in options:
        raise LayoutError(f"{_where(el, xml_path)}: {name}={v!r}; expected one of {', '.join(options)}")
    return v


def _z_attr(el, xml_path, default):
    v = el.get("z", default)
    if v in Z_WORDS:
        return v
    try:
        return float(v)
    except (TypeError, ValueError):
        raise LayoutError(f"{_where(el, xml_path)}: z={v!r}; expected in, out, cursor or a position in mm")


def _inner_html(el):
    """The element's content as an HTML string (text plus serialised children)."""
    parts = [el.text or ""]
    for child in el:
        parts.append(ET.tostring(child, encoding="unicode", method="html"))
    return "".join(parts).strip()


# ── sources: <file> and <fileset> ───────────────────────────────────────────────

def _parse_file(el, base, xml_path, errors):
    sid = el.get("id")
    if not sid:
        raise LayoutError(f"{_where(el, xml_path)}: needs an id")
    path = el.get("path")
    if not path:
        raise LayoutError(f"{_where(el, xml_path)}: needs a path")
    full = os.path.normpath(os.path.join(base, os.path.expanduser(path)))
    if os.path.isdir(full):
        cands = sorted(f for f in os.listdir(full) if f.lower().endswith((".h5", ".hdf5")))
        if len(cands) != 1:
            errors.append(f"file '{sid}': {path} is a directory with {len(cands)} .h5 files (need exactly 1)")
            return sid, dict(kind="file", id=sid, label=el.get("label", sid), members=[])
        full = os.path.join(full, cands[0])
    if not os.path.isfile(full):
        errors.append(f"file '{sid}': not found: {full}")
        return sid, dict(kind="file", id=sid, label=el.get("label", sid), members=[])
    label = _fmt_label(el.get("label", sid), full, 0)
    return sid, dict(kind="file", id=sid, label=label,
                     members=[dict(key=register(full), label=label, name=os.path.basename(full))])


def _parse_fileset(el, base, xml_path, errors):
    sid = el.get("id")
    if not sid:
        raise LayoutError(f"{_where(el, xml_path)}: needs an id")
    paths, labels = [], []
    if el.get("glob"):
        pattern = os.path.join(base, os.path.expanduser(el.get("glob")))
        found = [p for p in globmod.glob(pattern) if p.lower().endswith((".h5", ".hdf5"))]
        if not found:
            errors.append(f"fileset '{sid}': glob matched no .h5 files: {pattern}")
        paths += found
        labels += [None] * len(found)
    for m in el.findall("member"):
        p = m.get("path")
        if not p:
            raise LayoutError(f"{_where(m, xml_path)}: needs a path")
        full = os.path.normpath(os.path.join(base, os.path.expanduser(p)))
        if os.path.isdir(full):                        # a folder holding exactly one run
            cands = sorted(f for f in os.listdir(full) if f.lower().endswith((".h5", ".hdf5")))
            if len(cands) != 1:
                errors.append(f"fileset '{sid}': {p} is a directory with {len(cands)} .h5 files (need exactly 1)")
                continue
            full = os.path.join(full, cands[0])
        if not os.path.isfile(full):
            errors.append(f"fileset '{sid}': not found: {full}")
            continue
        paths.append(full)
        labels.append(m.get("label"))
    sort = el.get("sort")
    if el.get("glob") or sort:
        order = list(range(len(paths)))
        if sort:
            vals = [param_float(parse_params(p), sort) for p in paths]
            missing = [os.path.basename(paths[i]) for i, v in enumerate(vals) if v is None]
            if missing:
                errors.append(f"fileset '{sid}': sort='{sort}' not in the filename of {missing[0]}"
                              + (f" (+{len(missing) - 1} more)" if len(missing) > 1 else ""))
            order.sort(key=lambda i: (vals[i] is None, vals[i] if vals[i] is not None else 0,
                                      _natural_key(os.path.basename(paths[i]))))
        elif el.get("glob") and not el.findall("member"):
            order.sort(key=lambda i: _natural_key(os.path.basename(paths[i])))
        paths = [paths[i] for i in order]
        labels = [labels[i] for i in order]
    if el.get("reverse", "false").lower() in ("1", "true", "yes"):
        paths.reverse()
        labels.reverse()
    template = el.get("label", "{name}")
    members = [dict(key=register(p), name=os.path.basename(p), explicit=bool(lab) or "label" in el.attrib,
                    label=lab if lab else _fmt_label(template, p, i))
               for i, (p, lab) in enumerate(zip(paths, labels))]
    select = el.get("select", "0")
    initial = 0
    if select.lstrip("-").isdigit():
        initial = int(select) % len(members) if members else 0
    else:
        hits = [i for i, m in enumerate(members) if select in m["name"]]
        if hits:
            initial = hits[0]
        else:
            errors.append(f"fileset '{sid}': select={select!r} matches no member")
    return sid, dict(kind="set", id=sid, label=el.get("title", sid), members=members,
                     initial=initial, follow=el.get("follow"))


# ── panels ──────────────────────────────────────────────────────────────────────

def _check_quantity(el, q, xml_path):
    if q not in QUANTITIES:
        raise LayoutError(f"{_where(el, xml_path)}: unknown quantity {q!r}; "
                          f"choose from {', '.join(QUANTITIES)}")
    return q


def _level(el, xml_path):
    lv = el.get("level", "tab")
    if lv == "1":
        lv = "+1"
    if lv != "tab" and lv not in LEVEL_LABELS:
        raise LayoutError(f"{_where(el, xml_path)}: level={lv!r}; expected tab, {', '.join(LEVEL_LABELS)}")
    return lv


def _parse_line(el, panel, xml_path, sources, ptype):
    src = el.get("source", panel.get("source"))
    if not src:
        raise LayoutError(f"{_where(el, xml_path)}: needs a source")
    if src not in sources:
        raise LayoutError(f"{_where(el, xml_path)}: source {src!r} is not a <file> or <fileset> id")
    line = dict(source=src, label=el.get("label"), color=el.get("color"),
                dash=el.get("dash", "false").lower() in ("1", "true", "yes"))
    if ptype == "sweep":
        if sources[src]["kind"] != "set":
            raise LayoutError(f"{_where(el, xml_path)}: a sweep series needs a <fileset> source")
        line["metric"] = _choice(el, "metric", ("efficiency",), xml_path, "efficiency")
        line["in_end"] = _float(el if "in-end" in el.attrib else panel, "in-end", xml_path)
        line["out_start"] = _float(el if "out-start" in el.attrib else panel, "out-start", xml_path)
        return line
    q = el.get("quantity", panel.get("quantity", PANEL_TYPES[ptype][0]))
    line["quantity"] = _check_quantity(el, q, xml_path)
    line["level"] = _level(el if "level" in el.attrib else panel, xml_path)
    line["normalise"] = _choice(el, "normalise", ("none", "peak"), xml_path,
                                panel.get("normalise", "none"))
    if ptype == "trace":
        line["z"] = _z_attr(el if "z" in el.attrib else panel, xml_path, "out")
    if ptype == "transverse":
        line["z"] = _z_attr(el if "z" in el.attrib else panel, xml_path, "out")
        t = el.get("t", panel.get("t", "cursor"))
        if t not in ("cursor", "integrate"):
            raise LayoutError(f"{_where(el, xml_path)}: t={t!r}; expected cursor or integrate")
        line["t"] = t
        frm = el.get("from", panel.get("from", "recall" if t == "integrate" else None))
        to = el.get("to", panel.get("to"))
        line["from"] = frm if frm in (None, "recall", "start") else float(frm)
        line["to"] = None if to in (None, "end") else float(to)
    return line


def _parse_panel(el, xml_path, sources, errors):
    ptype = el.get("type")
    if ptype not in PANEL_TYPES:
        raise LayoutError(f"{_where(el, xml_path)}: type={ptype!r}; expected one of {', '.join(PANEL_TYPES)}")
    p = dict(type=ptype, title=el.get("title"), width=_float(el, "width", xml_path, 1.0),
             scale=_choice(el, "scale", SCALES, xml_path),
             cmap=el.get("cmap"), note=el.get("note"))
    if ptype == "text":
        p["html"] = _inner_html(el)
        return p
    if ptype == "fourier":
        src = el.get("source")
        if not src or src not in sources:
            raise LayoutError(f"{_where(el, xml_path)}: source {src!r} is not a <file> or <fileset> id")
        p["source"] = src
        p["z"] = _z_attr(el, xml_path, "in")
        p["xscale"] = _float(el, "x-scale", xml_path)          # µs per MHz; None = fit automatically
        p["xoffset"] = _float(el, "x-offset", xml_path)        # µs
        if (p["xscale"] is None) != (p["xoffset"] is None):
            raise LayoutError(f"{_where(el, xml_path)}: give both x-scale and x-offset, or neither (automatic)")
        p["show_input"] = el.get("show-input", "true").lower() not in ("0", "false", "no")
        return p
    if ptype in ("zt", "xsec"):
        src = el.get("source")
        if not src or src not in sources:
            raise LayoutError(f"{_where(el, xml_path)}: source {src!r} is not a <file> or <fileset> id")
        p["source"] = src
        p["quantity"] = _check_quantity(el, el.get("quantity", PANEL_TYPES[ptype][0]), xml_path)
        p["level"] = _level(el, xml_path)
        if ptype == "xsec":
            p["range"] = _choice(el, "range", ("global", "frame"), xml_path, "global")
        return p
    # panels with lines / series
    tag = "series" if ptype == "sweep" else "line"
    children = el.findall(tag)
    if not children:
        if not el.get("source"):
            raise LayoutError(f"{_where(el, xml_path)}: give a source attribute or <{tag}> children")
        children = [el]
    p["lines"] = [_parse_line(c, el, xml_path, sources, ptype) for c in children]
    if ptype == "sweep":
        p["x"] = el.get("x")
        if not p["x"]:
            raise LayoutError(f"{_where(el, xml_path)}: a sweep needs x='<filename parameter>'")
        p["xscale"] = _float(el, "x-scale", xml_path, 1.0)
        p["xlabel"] = el.get("x-label", p["x"])
        p["xlog"] = el.get("x-log", "false").lower() in ("1", "true", "yes")
        p["ylabel"] = el.get("y-label", "efficiency")
    else:
        p["ylog"] = el.get("y-log", "false").lower() in ("1", "true", "yes")
    return p


# ── the whole demo ──────────────────────────────────────────────────────────────

def parse_layout(xml_path):
    """Parse one demo XML file into a spec dict.  Raises LayoutError for mistakes in
    the layout itself; collects missing data files in spec['errors']."""
    try:
        with open(xml_path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        raise LayoutError(f"cannot read {xml_path}: {exc}")
    return parse_layout_string(text, os.path.dirname(os.path.abspath(xml_path)),
                               name=os.path.basename(xml_path), path=os.path.abspath(xml_path))


def parse_layout_string(text, base_dir, name="layout.xml", path=None):
    """Parse a demo layout given as text.  Relative paths resolve against base_dir; name is
    used in messages (and for the default id/title); path is the file it came from, if any."""
    xml_path = name                                 # only used for messages from here on
    try:
        root = ET.fromstring(text.encode("utf-8") if isinstance(text, str) else text)
    except ET.ParseError as exc:
        raise LayoutError(f"{name}: XML syntax error: {exc}")
    if root.tag != "demo":
        raise LayoutError(f"{name}: the root element must be <demo>, not <{root.tag}>")
    base = os.path.abspath(base_dir)
    errors = []
    stem = os.path.splitext(os.path.basename(name))[0]
    spec = dict(id=root.get("id", stem), title=root.get("title", stem), path=path, xml=text)

    desc = root.find("description")
    spec["description"] = _inner_html(desc) if desc is not None else ""

    st = root.find("settings")
    st = st if st is not None else ET.Element("settings")
    z = st.get("z")
    spec["settings"] = dict(
        scale=_choice(st, "scale", SCALES, xml_path, "log"),
        decades=int(_float(st, "decades", xml_path, 6)),
        t=_float(st, "t", xml_path),
        z=(z if z in ("in", "out") else _float(st, "z", xml_path)),
        level=_level(st, xml_path) if st.get("level") else "+1",
        fps=_float(st, "fps", xml_path, 12),
        play_step=int(_float(st, "play-step", xml_path, 1)),
    )

    sources = {}
    for el in root:
        if el.tag == "file":
            sid, s = _parse_file(el, base, xml_path, errors)
        elif el.tag == "fileset":
            sid, s = _parse_fileset(el, base, xml_path, errors)
        else:
            continue
        if sid in sources:
            raise LayoutError(f"{_where(el, xml_path)}: duplicate id {sid!r}")
        sources[sid] = s
    for sid, s in sources.items():
        f = s.get("follow")
        if f is not None:
            if f not in sources or sources[f]["kind"] != "set":
                raise LayoutError(f"{os.path.basename(xml_path)}: fileset '{sid}' follows {f!r}, "
                                  f"which is not a <fileset>")
            if len(sources[f]["members"]) != len(s["members"]):
                errors.append(f"fileset '{sid}' has {len(s['members'])} files but '{f}' has "
                              f"{len(sources[f]['members'])}; selections are matched by position")
    # a follower without its own labels shows its leader's (same position), not filenames
    for sid, s in sources.items():
        lead, seen = s.get("follow"), {sid}
        while lead and sources[lead].get("follow") and lead not in seen:
            seen.add(lead)
            lead = sources[lead]["follow"]
        if lead:
            for i, m in enumerate(s["members"]):
                if not m["explicit"] and i < len(sources[lead]["members"]):
                    m["label"] = sources[lead]["members"][i]["label"]
    spec["sources"] = sources

    rows = []
    for el in root:
        if el.tag == "row":
            panels = [_parse_panel(p, xml_path, sources, errors) for p in el.findall("panel")]
            if panels:
                rows.append(dict(height=_float(el, "height", xml_path, 1.0), panels=panels))
        elif el.tag == "panel":
            rows.append(dict(height=1.0, panels=[_parse_panel(el, xml_path, sources, errors)]))
        elif el.tag not in ("description", "settings", "file", "fileset"):
            raise LayoutError(f"{_where(el, xml_path)}: unknown element")
    if not rows:
        raise LayoutError(f"{os.path.basename(xml_path)}: no <row> or <panel> elements")
    spec["rows"] = rows
    spec["errors"] = errors
    return spec


# ── default layout for plain .h5 files (the old single-file viewer, as a demo) ──

def explorer_xml(h5_paths, title=None, dims=None):
    """XML for a layout like the old matplotlib viewer: profiles, in/out pulses, z–t maps of
    the probe, spin wave and excited coherence (following the tab's m_F level), the control
    field and, for 2D/3D runs, a cross-section.  Several files become one fileset with a
    selector, labelled by the filename parameters that differ between them.  dims: the
    dimensionality of the first file (adds the cross-section).  Paths are absolute."""
    paths = [os.path.abspath(p) for p in h5_paths]
    params = [parse_params(p) for p in paths]
    keys = list(dict.fromkeys(k for ps in params for k in ps))
    varying = [k for k in keys if len({ps.get(k) for ps in params}) > 1]
    if title:
        name = title
    elif len(paths) == 1:
        p0 = params[0]
        bits = [f"{k}={p0[k]}" for k in ("De", "Omg", "Ome", "a1", "a0", "am1", "td", "cbsd", "temp") if k in p0]
        stem = os.path.basename(paths[0]).split(".")[0]
        name = f"{stem}  {' '.join(bits[:5])}" if bits else os.path.basename(paths[0])
    else:
        name = f"{os.path.basename(os.path.dirname(paths[0]))} ({len(paths)} runs)"
    q = lambda v: quoteattr(str(v))
    out = [f'<demo id={q("explore-" + register(paths[0]))} title={q(name)}>']
    if len(paths) == 1:
        out.append(f'  <file id="run" path={q(paths[0])} label=""/>')
    else:
        out.append('  <fileset id="run" title="Run">')
        for p, ps in zip(paths, params):
            lab = " ".join(f"{k}={ps[k]}" for k in varying if k in ps) or os.path.basename(p)
            out.append(f'    <member path={q(p)} label={q(lab)}/>')
        out.append('  </fileset>')
    out += ['  <row>',
            '    <panel type="profile" title="Profiles along z" width="1.4">',
            '      <line source="run" quantity="E2"/>',
            '      <line source="run" quantity="gs2"/>',
            '      <line source="run" quantity="ge2"/>',
            '    </panel>']
    if dims and dims > 1:
        out.append('    <panel type="xsec" source="run" quantity="Eabs"/>')
    out += ['    <panel type="trace" title="Probe in / out">',
            '      <line source="run" quantity="E2" z="in" label="in"/>',
            '      <line source="run" quantity="E2" z="out" label="out"/>',
            '      <line source="run" quantity="E2" z="cursor" label="at z cursor" dash="true"/>',
            '    </panel>',
            '  </row>',
            '  <row>',
            '    <panel type="zt" source="run" quantity="E2"/>',
            '    <panel type="zt" source="run" quantity="gs"/>',
            '    <panel type="zt" source="run" quantity="gs_phase"/>',
            '  </row>',
            '  <row>',
            '    <panel type="zt" source="run" quantity="ge"/>',
            '    <panel type="zt" source="run" quantity="ge_phase"/>',
            '    <panel type="zt" source="run" quantity="ctrl"/>',
            '  </row>',
            '</demo>', '']
    return "\n".join(out)


def explorer_spec(h5_paths, title=None, dims=None):
    """The explorer layout (see explorer_xml), parsed."""
    paths = [os.path.abspath(p) for p in h5_paths]
    spec = parse_layout_string(explorer_xml(paths, title, dims), os.path.dirname(paths[0]),
                               name=os.path.basename(paths[0]))
    spec["explorer"] = True
    return spec


# ── saving layouts written in the browser ───────────────────────────────────────

def layout_for_saving(text, save_path, base_dir=None):
    """Tidy a layout for writing to save_path: file paths and globs become relative to the
    file's folder (so the layouts folder can be moved with its data), and the XML is
    re-indented.  Relative paths in `text` are taken as relative to base_dir (default: the
    file's folder), so a layout can be saved somewhere new.  Comments are kept."""
    try:
        root = ET.fromstring(text.encode("utf-8"),
                             parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    except ET.ParseError as exc:
        raise LayoutError(f"XML syntax error: {exc}")
    base = os.path.dirname(os.path.abspath(save_path))
    src_base = os.path.abspath(base_dir) if base_dir else base
    for el in root.iter():
        for attr in ("path", "glob"):
            v = el.get(attr) if isinstance(el.tag, str) else None
            if v:
                full = os.path.normpath(os.path.join(src_base, os.path.expanduser(v)))
                # relative unless the two only share the filesystem root (then "../../.." is no help)
                shared = os.path.commonpath([full, base])
                keep_abs = shared == os.path.dirname(shared)
                el.set(attr, full if keep_abs else os.path.relpath(full, base).replace(os.sep, "/"))
    # HTML inside descriptions and text panels is kept exactly as written
    html_els = [el for el in root.iter() if el.tag == "description" or (el.tag == "panel" and el.get("type") == "text")]
    inside = {id(d) for el in html_els for d in el.iter() if d is not el}
    saved = [(el, el.text, [copy.deepcopy(c) for c in el]) for el in html_els]
    for el in root.iter():                         # drop indentation from earlier saves
        if id(el) in inside:
            continue
        if isinstance(el.tag, str) and len(el) and (el.text or "").strip() == "" and el not in html_els:
            el.text = None
        if (el.tail or "").strip() == "":
            el.tail = None
    ET.indent(root, space="  ")
    for el, inner_text, kids in saved:
        el.text = inner_text
        el[:] = kids
    head = text[:text.find("<demo")] if "<demo" in text else ""
    comments = "".join(c + "\n" for c in re.findall(r"<!--.*?-->", head, re.S))   # notes above <demo>
    return '<?xml version="1.0" encoding="utf-8"?>\n' + comments + ET.tostring(root, encoding="unicode") + "\n"
