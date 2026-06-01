"""Cluster-detection and device-selection helpers used by entry scripts.

The original version printed sys.path / username / venv on import, which made
every Python invocation noisy. We keep the same module-level attributes
(``device``, ``is_cluster``) for backwards compatibility but suppress the
prints. Set ``ALA_VERBOSE=1`` to restore the diagnostic output.
"""
import os
import sys

# `sim_clr` was a per-cluster shim directory on the original training server.
# Append it for backwards compatibility with anything that still expects it on
# sys.path; it's a no-op locally if the directory doesn't exist.
sys.path.append("sim_clr")

# Server-side hdf5 locking workaround.
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import torch  # noqa: E402  (after sys.path tweak above)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
is_cluster = "miniconda3" in sys.prefix

if os.environ.get("ALA_VERBOSE"):
    import getpass
    print(f"sys.path     = {sys.path}")
    print(f"user         = {getpass.getuser()}")
    print(f"venv prefix  = {sys.prefix}")
    print(f"torch device = {device}")
