#!/usr/bin/env python3
"""Entry point launcher for GrandVirtuoso Studio Piano & MIDI Player."""

import os
import sys

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _root = os.path.dirname(os.path.abspath(__file__))
    for _dll_dir in (
        os.path.dirname(sys.executable),
        os.path.join(sys.prefix, "bin"),
        os.path.join(_root, "engine"),
    ):
        if os.path.isdir(_dll_dir):
            try:
                os.add_dll_directory(_dll_dir)
            except OSError:
                pass

from grandvirtuoso.app import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
