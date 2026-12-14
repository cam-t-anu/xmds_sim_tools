# xmds_visualiser

A browser-based viewer for XMDS2 GEM/EIT output. A small local web server reads the HDF5
files; the page shows **one tab per demo**, and each demo's panels, files and starting view
are defined in an **XML layout**. Scrubbing time and position, playback and file switching
all happen in the browser, so it stays responsive during a talk, and it needs no internet
connection (no external JavaScript libraries).

```bash
xmds-visualiser ~/Thesis/demos/layouts            # every *.xml in the folder, one tab each, in name order
xmds-visualiser a.xml b.xml                       # chosen layouts
xmds-visualiser run.h5                            # explorer tab for one file (like the old viewer)
xmds-visualiser some_dir_of_h5_files/             # explorer tab with a file selector
xmds-visualiser ~/Thesis/demos/layouts --warm     # precompute everything first (do this before a talk)
xmds-visualiser ~/Thesis/demos/layouts --check    # validate layouts and files, then exit
```

Then open the printed URL (default <http://localhost:8765/>), or add `--open`.
Without installing the package, run it from the repository root as
`python -m xmds_visualiser …` (or set `PYTHONPATH` to the repository root).

| Option | |
|---|---|
| `--port N`, `--host H` | where to serve (default `127.0.0.1:8765`, this machine only) |
| `--open` | open the page in the default browser |
| `--warm` | before serving, compute every transverse average and efficiency the demos need |
| `--check` | validate the layouts, open every file, report problems, exit (status 1 on problems) |
| `--layouts-dir DIR` | where the layout builder saves (default: the folder of layouts you gave, else the current folder) |
| `--browse-root DIR` | another folder the builder's file browser may open (your home folder always can) |
| `--theme light\|dark` | initial theme (the ◐ button toggles it; the choice is remembered) |
| `--prop auto\|x\|y\|z` | which file axis is the propagation direction (always shown as z) |
| `--max-memory MB` | memory for cached arrays before the least recently used files are closed (default 1500; they are re-read when needed) |
| `--no-disk-cache` | don't read or write cached transverse averages |

2D/3D runs need one pass over the file to average over the transverse plane. The result is
cached in `~/.cache/xmds_visualiser/` (the same cache as the old matplotlib viewer), so only the
first load of each file is slow; `--warm` does them all up front.

## Using the page

| Key | |
|---|---|
| ← / → | step time (Shift: ×10) |
| ↑ / ↓ | step z (Shift: ×10) |
| Space | play / pause; **+ / −** change playback speed |
| Home / End | first / last time |
| [ / ] | previous / next file in the tab's first file selector |
| L | log / linear colour scales |
| M | cycle the m_F level (panels with `level="tab"`) |
| PageUp / PageDown, 1–9 | previous / next tab (presentation clickers send PageUp/PageDown), tab by number |
| F | full screen;  **?** shows this list |

Click a z–t map to jump to that (t, z); click a time trace to set t, a z profile to set z, a sweep
point to select that file. Hovering shows values in the panel footer. ⤓ saves a panel as PNG.
The URL remembers the open tab (`…/#gradient-order`).

## Building layouts in the browser

**＋ New demo** (top right) opens the layout builder in a new tab; **✎ Edit layout** in any demo's
toolbar opens that demo in it. The left side edits the layout, the right side is a live preview
(the same view as the demo, updated about half a second after each change, keeping your time,
position and file selections).

- **Files**: *📂 Add files from a folder…* browses folders on this machine and lists their `.h5`
  files with the filename parameters that differ between them. Tick files and add them either
  **as a fileset** (one selector steps through them: choose the parameter to sort by, the label
  template and the selector's title; with *use every .h5 in this folder* it is saved as a glob, so
  runs added later appear too) or **as separate files** (each with its own id, e.g. to compare two
  runs side by side). A first set of panels is added for you. Each file/fileset card edits ids
  (renaming updates every panel that uses it), labels, sorting, the starting file and `follow`.
- **Panels**: rows of panel chips; ◀ ▶ reorder, × delete, ＋ panel / ＋ row add. Click a chip to
  edit that panel below: its type (switching keeps the source and quantity where it can), title,
  width, colour scale and map, source, quantity, m_F level, and the type's own settings: lines of
  traces and profiles (source, quantity, z, label, colour, dashed), integration window of
  transverse profiles, x parameter and efficiency windows of sweeps, HTML of text panels. You can
  also move it to another row or duplicate it.
- **XML**: the layout as text; edit it and *Apply XML* for anything the forms don't cover.
- **Save** writes the file name shown (relative to the layouts folder, or an absolute path) and
  adds the demo as a tab, or refreshes the tab you were editing. Saving tidies the indentation,
  keeps comments, and makes data paths relative to the layout file (absolute if the two share no
  folder). It asks before replacing a different existing file. **Revert** goes back to the last
  saved version. Unsaved builders are marked • and ask before closing.

Layout mistakes show above the preview (the preview keeps the last version that worked), so you can
type through an incomplete state.

## Demo layouts

One XML file per demo. Paths are relative to the XML file.

```xml
<demo id="control-width" title="Control beam width">
  <description>Shown above the panels. <b>HTML</b> allowed.</description>
  <settings scale="log" decades="5" z="out"/>

  <file id="wide" path="../data/run_wide.h5" label="widest control"/>
  <fileset id="ctrl" glob="../data/*.h5" sort="cbsd" label="σc/σp = {cbsd*9434:.1f}"
           title="Control width" select="cbsd_0.0005."/>

  <row height="1.1">
    <panel type="xsec" source="ctrl" quantity="ctrl" scale="linear"/>
    <panel type="transverse" t="integrate" from="recall" z="out">
      <line source="ctrl" quantity="Eabs" label="selected"/>
      <line source="wide" quantity="Eabs" label="widest" dash="true"/>
    </panel>
  </row>
  <row>
    <panel type="zt" source="ctrl" quantity="gs"/>
    <panel type="sweep" x="cbsd" x-scale="9434" x-log="true" x-label="σc / σp">
      <series source="ctrl"/>
    </panel>
  </row>
</demo>
```

### `<demo>`
`id` (tab id, used in the URL; default: file name), `title` (tab label; default: file name).

### `<settings>` (optional)
| Attribute | Default | |
|---|---|---|
| `scale` | `log` | colour scale of maps: `log` or `linear` (toggle with L) |
| `decades` | `6` | dynamic range of log colour scales |
| `t` | brightest point | starting time, µs |
| `z` | brightest point | starting position: mm, `in` or `out` |
| `level` | `+1` | starting m_F level for panels with `level="tab"` |
| `fps`, `play-step` | `12`, `1` | playback frame rate and samples per frame |

### Sources
Every panel reads from a *source* id.

- **`<file id path label>`**: one run. `path` may be a folder holding exactly one `.h5`.
- **`<fileset id …>`**: several runs with a selector in the tab's toolbar (buttons for ≤ 8
  files, a slider beyond). Members come from `glob="…"` and/or `<member path label/>` children.
  - `sort="param"`: order by a numeric filename parameter (otherwise natural filename order;
    explicit `<member>`s keep their order). `reverse="true"` flips it.
  - `label="…"`: member label template: `{param}`, `{param*k}`, `{param*k:.2f}`, `{name}`, `{index}`.
  - `title`: the selector's label. `select`: initial member, an index (negative counts from
    the end) or a substring of the filename.
  - `follow="other_set"`: no selector of its own; picks the member at the **same position** as
    `other_set`. Use it to step several filesets together (e.g. increasing and decreasing
    gradient order at the same detuning).

### Layout
`<row height="w">` holds `<panel>`s side by side; `width="w"` on a panel sets its share of the
row (both default 1). A `<panel>` outside a row takes a whole row.

Common panel attributes: `type`, `title` (default: generated), `width`, `scale` (override the
tab's log/linear), `cmap` (any of viridis, inferno, magma, plasma, cividis, twilight, RdBu_r,
coolwarm, Greys, turbo), `level` (`+1`, `0`, `-1`, or `tab` = follow the tab's level selector,
the default).

| `type` | Shows | Attributes / children |
|---|---|---|
| `zt` | quantity vs t and z (transverse average in 2D/3D), with t/z cursors | `source`, `quantity` (default `E2`) |
| `xsec` | 2D: the z–transverse plane at the cursor time; 3D: the x–y plane at (t, z) | `source`, `quantity` (default `Eabs`), `range` = `global` (colour ceiling from the whole run, default) or `frame` |
| `trace` | lines vs t at a fixed z | `<line>` children (or `source`/`quantity` on the panel for one line); `z` = `in`, `out` (default), `cursor` or mm; `normalise="peak"`; `y-log` |
| `profile` | lines vs z at the cursor time | `<line>` children; `normalise`, `y-log` |
| `transverse` | lines across the beam (2D/3D) at a z | `<line>` children; `z` (default `out`); `t` = `cursor` (follows the time cursor) or `integrate` (∫ dt over a window: `from` = `recall` (auto-detected recall start, default) / `start` / µs, `to` = `end` / µs) |
| `sweep` | efficiency of every file in a fileset vs a filename parameter; click a point to select that file | `x` (parameter name, required), `x-scale`, `x-label`, `x-log`, `y-label`; `in-end`, `out-start` (µs): fixed pulse windows instead of auto-detection; `<series source label/>` children (filesets) |
| `text` | HTML content | the element's content |

`<line>` / `<series>` attributes: `source`, `quantity`, `level`, `z`, `t`, `from`, `to`,
`normalise`, `label`, `color` (CSS colour), `dash="true"`. Attributes not given on a line are
taken from its panel.

Efficiency is ∫|E_out|² / ∫|E_in|² (input at z = 0 until `in-end`, output at z = z_max from
`out-start`). Windows not given are auto-detected as in
`xmds_python_tools.analysis_sim_utils.calc_efficiency`; that detection can be fooled when probe
light leaks straight through during the input (it then starts the output window during the
input), so give fixed windows when you know them.

### Quantities
| Name | | Name | |
|---|---|---|---|
| `E2` | probe intensity \|E\|² | `gs`, `gs2` | spin wave \|ρ_gs\|, \|ρ_gs\|² |
| `Eabs` | probe magnitude \|E\| | `gs_phase`, `gsR`, `gsI` | spin-wave phase, real, imaginary part |
| `Ephase` | probe phase | `ge`, `ge2`, `ge_phase` | excited coherence ρ_ge |
| `ER`, `EI` | real / imaginary part of E | `ctrl`, `Ni` | control field, atom density |
| | | `grad` | two-photon detuning δ(z, t): bias + GEM gradient (dataset `grad`) |
| | | `detuning` | single-photon detuning Δ(t) (dataset `detuning`) |

`gs`/`ge` quantities use the panel's `level` (m_F = +1, 0, −1; datasets `phi_gs`, `phi_gs0`,
`phi_gsm1`, …). In 2D/3D z–t maps and traces, intensities and magnitudes are transverse averages
of |·|²; phases and real/imaginary parts are of the averaged field.

Mistakes in a layout (unknown panel type, quantity or source id; bad attribute values) stop the
server with a message naming the element. Missing data files only affect their own tab: they
are listed at the top of it and the panels that need them say so.

## Testing

The tests are in `tests/` at the repository root (they need `pytest` and, for the browser
tests, `playwright` with Chromium: `pip install pytest playwright && playwright install chromium`).
Run them from the repository root:

```bash
python -m pytest                                              # everything but the soak test, on synthetic data (~1 min)
python -m pytest --layouts=$HOME/Thesis/demos/layouts         # the same against real layouts and data (~2 min)
python -m pytest -m soak --soak-minutes=20 --layouts=$HOME/Thesis/demos/layouts   # a long presenter session
```

(Write `--layouts=PATH` with the `=`: pytest misreads `--layouts PATH`.)

| File | Checks |
|---|---|
| `test_layouts.py` | every layout parses and finds all its data files; ids are unique; saving round-trips; layout mistakes give clear errors |
| `test_data.py` | quantities, lazy loading, phases, cross-sections, the disk cache, and efficiencies against synthetic runs with known answers |
| `test_api.py` | every panel's data for every file it can show; bad requests get 400/404 (never a crash); clients hanging up; 16 clients at once; the memory cap; the builder's preview/save/browse endpoints |
| `test_browser.py` | in headless Chromium: every tab and every fileset position loads with no errors; clicks, every keyboard shortcut, playback, colour controls, PNG export, help; dark theme and window sizes (nothing off-screen); fast tab switching and reloads; plain-`.h5` explorer tabs |
| `test_builder.py` | the layout builder on a temporary copy of the layouts: a new demo from a folder, every panel type, editing and saving an existing demo, renaming/removing files, revert, never overwriting a file silently |
| `test_soak.py` | random presenter actions for `--soak-minutes`; fails on any error or memory growth, and logs memory every 20 s to `tests/artifacts/soak_*.csv` |

Every test fails on a browser console error, and the run fails if the server process dies or
logs a Python traceback at any point. Screenshots of every tab (light and dark) are saved in
`tests/artifacts/`, which is worth a glance after a change. The synthetic data and layouts
(`tests/synth.py`) cover every panel type; when you add a feature, add it there and to the
tests. Before a talk: run the suite with `--layouts=` your demo folder, then a soak, then start
the server with `--warm`.

## Code

| File | |
|---|---|
| `data.py` | `SimData`: lazy HDF5 access, axis relabelling, transverse averages (cached), quantities, efficiency |
| `layout.py` | XML layout parser, file registry, the default explorer layout |
| `server.py` | HTTP server (standard library), JSON/binary API, command line |
| `static/` | the page: `index.html`, `style.css`, `app.js` (canvas plotting, tabs, panels), `builder.js` (layout builder, folder browser) |

To add a panel type: add it to `PANEL_TYPES` (and any attributes to `_parse_panel`) in
`layout.py`, write a `Panel` subclass in `app.js` (`load`, `draw`, `drawOverlay`, `onTZ`) and
register it in `PANELS`; for the builder, add its settings to `BuilderTab.panelSection` in
`builder.js` (anything not there can still be edited as XML).

Builder endpoints: `GET /api/browse?path=`, `GET /api/xml?id=`, `POST /api/preview {xml, base}`
(returns a temporary demo id), `POST /api/save {xml, filename, overwrite, replace, base}`.
