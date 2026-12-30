"""One at a time for the code that uses every core.

The app measures several planes at once, each call in its own thread. Numba's own thread pool, the only one in the Mac
app, ends the whole process when two threads start work on all cores together. So each compiled function with
parallel=True takes its turn here.
"""

import functools
import threading

_turn = threading.RLock()


def in_turn(kernel):
    """Put this above @njit(parallel=True). The result can't be called from other compiled code."""

    @functools.wraps(kernel)
    def wait(*args):
        with _turn:
            return kernel(*args)

    return wait
