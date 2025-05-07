"""Optional pretrained bass/drum separation comparison."""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from studio.signal import RATE, mono

GATE_PATH = Path("models/separation.json")


def available():
    try:
        import openunmix  # noqa: F401
    except ImportError:
        return False
    return True


def load_separator(sources=("bass", "drums"), cache=True):
    try:
        from openunmix import predict, umxhq
    except ImportError as error:
        raise RuntimeError("Install requirements-separation.txt to run the separation baseline.") from error
    torch.hub.set_dir(os.environ.get("BASS_TIMING_TORCH_CACHE", str(Path("data/separation_models").resolve())))
    separator = umxhq(targets=list(dict.fromkeys(sources)), niter=0, device="cpu")
    separator.eval()
    cache_dir = Path("data/separation_cache")
    if cache:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def estimate(audio):
        digest = hashlib.sha256(audio.tobytes()).hexdigest()
        path = cache_dir / f"{digest}-{'-'.join(sources)}.npz"
        if cache and path.is_file():
            with np.load(path) as saved:
                return tuple(saved[name] for name in sources)
        with torch.inference_mode():
            result = predict.separate(torch.from_numpy(audio.copy()).reshape(1, 1, -1), rate=RATE,
                                      separator=separator, device="cpu")
        estimates = {}
        for name in dict.fromkeys(sources):
            source = result[name].squeeze(0).transpose(0, 1).cpu().numpy()
            samples = mono(source, int(separator.sample_rate.item()))
            estimates[name] = np.pad(samples, (0, max(0, len(audio) - len(samples))))[:len(audio)]
        if cache:
            np.savez_compressed(path, **estimates)
        return tuple(estimates[name] for name in sources)

    return estimate
