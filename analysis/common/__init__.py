"""Shared helpers for the analysis scripts: paths and the MNRAS plot style.

Scripts in analysis/<topic>/ make this importable with

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(globals().get('__file__', Path.cwd() / '_'))
                           .resolve().parents[1]))       # -> analysis/

(the globals() fallback makes the same line work in notebooks, which run
from their own folder).
"""
