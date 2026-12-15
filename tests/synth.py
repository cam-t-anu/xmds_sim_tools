"""Small synthetic XMDS-like output files and demo layouts, so the tests run anywhere.

1D runs (t, x) where x is the propagation axis, like the GEM sims:
    the input pulse exists only at z = 0 and the recalled pulse only at z = L, with the same
    shape and amplitude sqrt(eff), so the recall efficiency is exactly `eff` (in the filename).
2D runs (t, x, y): the 1D field times a Gaussian across y of width set by `td`.
"""
import os
import numpy as np
import h5py

T_END, L = 5e-6, 0.03


def _gauss(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


def _fields(nt, nz, eff):
    t = np.linspace(0, T_END, nt)
    z = np.linspace(0, L, nz)
    T, Z = np.meshgrid(t, z, indexing="ij")
    u = Z / L
    amp = _gauss(T, 1.0e-6, 0.12e-6) * (1 - u) + np.sqrt(eff) * _gauss(T, 3.2e-6, 0.12e-6) * u
    E = 1e-4 * amp * np.exp(1j * 2 * np.pi * 3 * u)                 # phase winds along z
    stored = (_gauss(T, 2.0e-6, 0.6e-6) * _gauss(Z, L / 2, L / 4)) * 1e-6
    gs = stored * np.exp(1j * np.pi * u)
    ge = 0.1 * E
    ctrl = np.where((T > 1.5e-6) & (T < 2.6e-6), 0.0, 1.0e8) + 0 * Z
    grad = np.where(T < 2.0e-6, 1.0, -1.0) * (Z - L / 2) * 2e9
    det = np.full_like(T, 1.08e9)
    return t, z, E, gs, ge, ctrl, grad, det


def write_run(path, eff=0.5, dim=1, nt=400, nz=64, ny=24, td=0.5, levels=True):
    t, z, E, gs, ge, ctrl, grad, det = _fields(nt, nz, eff)
    with h5py.File(path, "w") as f:
        g = f.create_group("1")
        g["t"] = t
        g["x"] = z
        prof = None
        if dim == 2:
            y = np.linspace(-0.5e-3, 0.5e-3, ny)
            g["y"] = y
            prof = np.exp(-(y / (td * 0.4e-3)) ** 2)
        ex = (lambda a: a[..., None] * prof) if dim == 2 else (lambda a: a)

        def cplx(name, a):
            g[name + "R"] = ex(a.real)
            g[name + "I"] = ex(a.imag)
        g["ER"] = ex(E.real)
        g["EI"] = ex(E.imag)
        cplx("phi_gs", gs)
        cplx("phi_ge", ge)
        if levels:
            cplx("phi_gs0", 0.3 * gs)
            cplx("phi_ge0", 0.3 * ge)
            cplx("phi_gsm1", 0.1 * gs)
            cplx("phi_gem1", 0.1 * ge)
        g["ctrl"] = ex(ctrl)
        g["grad"] = ex(grad)
        g["detuning"] = ex(det)
        g["Ni_atoms"] = ex(np.full_like(det, 2e10))
    return path


ONE_D = [(1, 0.8), (3, 0.6), (5, 0.45), (9, 0.3)]          # (De, eff)
TWO_D = [(0.25, 0.4), (0.5, 0.6), (1.0, 0.75)]              # (td, eff)


def make_dataset(root):
    """Write the runs and two layouts under root; returns the layouts folder."""
    d1 = os.path.join(root, "data", "oneD")
    d2 = os.path.join(root, "data", "twoD")
    lay = os.path.join(root, "layouts")
    for d in (d1, d2, lay):
        os.makedirs(d, exist_ok=True)
    for de, eff in ONE_D:
        write_run(os.path.join(d1, f"1Dtest.De_{de}.a1_10.eff_{eff}.h5"), eff=eff)
    for td, eff in TWO_D:
        write_run(os.path.join(d2, f"2Dtest.td_{td}.eff_{eff}.h5"), eff=eff, dim=2, nt=200, nz=40, td=td, levels=False)

    with open(os.path.join(lay, "01_synthetic_1d.xml"), "w") as fh:
        fh.write(f'''<?xml version="1.0" encoding="utf-8"?>
<!-- every panel type on synthetic 1D runs -->
<demo id="synthetic-1d" title="Synthetic 1D">
  <description>All panel types on synthetic <b>1D</b> runs; σ<sub>n</sub> renders.</description>
  <settings scale="log" decades="5"/>
  <fileset id="runs" glob="../data/oneD/*.h5" sort="De" label="Δ = {{De*11.5:g}} MHz" title="Detuning"/>
  <fileset id="twin" glob="../data/oneD/*.h5" sort="De" follow="runs"/>
  <file id="first" path="../data/oneD/1Dtest.De_{ONE_D[0][0]}.a1_10.eff_{ONE_D[0][1]}.h5" label="first run"/>
  <row>
    <panel type="zt" source="runs" quantity="E2"/>
    <panel type="zt" source="runs" quantity="gs_phase" level="0"/>
    <panel type="profile" title="Profiles">
      <line source="runs" quantity="E2"/>
      <line source="twin" quantity="gs2" level="-1"/>
    </panel>
  </row>
  <row>
    <panel type="trace" normalise="peak">
      <line source="runs" quantity="E2" z="in"/>
      <line source="first" quantity="E2" z="out"/>
      <line source="runs" quantity="ctrl" z="cursor"/>
    </panel>
    <panel type="sweep" x="De" x-scale="11.5" x-label="Δ/2π (MHz)"><series source="runs"/></panel>
    <panel type="sweep" x="De" in-end="1.6" out-start="2.6"><series source="runs" label="fixed windows"/></panel>
    <panel type="text" title="Notes">Some <b>HTML</b> text.</panel>
  </row>
  <row>
    <panel type="fourier" source="runs" title="Fourier, fitted"/>
    <panel type="fourier" source="first" title="Fourier, fixed mapping" x-scale="0.03" x-offset="3.0" show-input="false"/>
    <panel type="fourier" source="runs" z="cursor" title="Fourier at the z cursor"/>
  </row>
</demo>
''')
    with open(os.path.join(lay, "02_synthetic_2d.xml"), "w") as fh:
        fh.write('''<?xml version="1.0" encoding="utf-8"?>
<demo id="synthetic-2d" title="Synthetic 2D">
  <settings scale="log" decades="5" z="out"/>
  <fileset id="cloud" glob="../data/twoD/*.h5" sort="td" label="td = {td}" title="Width" select="td_0.5."/>
  <row>
    <panel type="xsec" source="cloud" quantity="Eabs"/>
    <panel type="xsec" source="cloud" quantity="Ni" scale="linear" range="frame"/>
    <panel type="transverse" t="integrate" from="recall" z="out">
      <line source="cloud" quantity="Eabs"/>
      <line source="cloud" quantity="Ephase" label="phase"/>
    </panel>
  </row>
  <row>
    <panel type="zt" source="cloud" quantity="E2"/>
    <panel type="transverse" title="At the cursor"><line source="cloud" quantity="Eabs" z="cursor"/></panel>
    <panel type="sweep" x="td"><series source="cloud"/></panel>
  </row>
</demo>
''')
    return lay
