"""ProjectX v32.1.1 Ring 1: the daily-driver workspace bridge.

Lives outside the guarded Ring 0 repository. Talks to the sealed kernel only
over loopback HTTP/JSON and never imports ``xaip.*`` to obtain behaviour.
"""

import os as _os

# Cortex-v2 decoding is a stream of small 256x256 matmuls; BLAS thread pools
# cost more in synchronisation than they save at that size. Pin the pools
# before NumPy loads so latency gates measure the model, not scheduler noise.
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_thread_var, "1")
del _os, _thread_var

__version__ = "32.1.1"
