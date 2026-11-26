"""Lightweight CLI entrypoint for `train_async.py` (`torchrun --nproc_per_node=2`).

Keeping top-level imports completely empty ensures Python `spawn` subprocesses
(`worker_proc` C++ VCMI arenas) NEVER import PyTorch or CUDA when `__mp_main__`
imports this script!
"""

if __name__ == "__main__":
    from training.train_async import main

    main()
