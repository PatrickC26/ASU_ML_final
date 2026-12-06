"""RAS 585 Team 1: ensemble learning on UCI Covertype."""

import os

# Every model gets the same CPU budget so that timing comparisons are fair. This must be
# set before NumPy / scikit-learn / LightGBM initialise their thread pools.
N_JOBS = int(os.environ.get("COVTYPE_N_JOBS", "16"))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = str(N_JOBS)
