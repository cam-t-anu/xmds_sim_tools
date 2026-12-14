"""Browser-based viewer for XMDS2 GEM/EIT output: one tab per demo layout (XML).

Run:  xmds-visualiser LAYOUT.xml | DIR | FILE.h5 ...   (or  python -m xmds_visualiser ...)
"""
from .data import SimData, QUANTITIES
from .layout import parse_layout, LayoutError
from .server import main

__all__ = ["SimData", "QUANTITIES", "parse_layout", "LayoutError", "main"]
