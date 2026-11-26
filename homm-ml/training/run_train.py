"""Lightweight CLI entrypoint for `torchrun`.

Because `if __name__ == "__main__":` is False when Python's `multiprocessing` `spawn`
imports the main script as `__mp_main__`, spawned VCMI C++ worker processes import
ZERO PyTorch / PyG / CUDA modules (saving ~15+ GB of host RAM across 48 workers).
"""

import os
import sys

HOMM_ROOT = os.environ.get("HOMM_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HOMM_ROOT not in sys.path:
    sys.path.insert(0, HOMM_ROOT)

if __name__ == "__main__":
    from training.train_ddp import main

    main()
