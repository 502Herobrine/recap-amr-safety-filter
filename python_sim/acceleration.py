"""Optional, strict-float Numba backend for the shared numerical kernels.

AMR_NUMBA=0 selects the original NumPy/Python implementation. AMR_NUMBA=1
requires Numba; the default 'auto' uses it when installed. No fastmath, reduced
precision, parallel reductions, or changes to the physical checking grid.
Kernels compile in each process; workspaces belong to their controller owners.
"""

from __future__ import annotations

import importlib.util
import os

_selection = os.environ.get("AMR_NUMBA", "auto").lower()
if _selection not in ("0", "1", "auto"):
    raise ValueError("AMR_NUMBA must be 0, 1, or auto")
AVAILABLE = importlib.util.find_spec("numba") is not None
if _selection == "1" and not AVAILABLE:
    raise ImportError('Numba requested; install with python -m pip install -e ".[accel]"')
ENABLED = AVAILABLE and _selection != "0" and os.environ.get("NUMBA_DISABLE_JIT", "0") != "1"


def environment():
    """Record the backend in experimental manifests, outside the physical protocol."""
    import numpy as np

    result = {"backend": "numba" if ENABLED else "python", "numpy": np.__version__}
    if ENABLED:
        import llvmlite
        import numba

        result.update(
            numba=numba.__version__,
            llvmlite=llvmlite.__version__,
            fastmath=False,
        )
    return result
