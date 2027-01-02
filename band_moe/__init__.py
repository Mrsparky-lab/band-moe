"""Mixed 0 to 5 bit experts for mixture-of-experts models: the "band" format, its CUDA reader and an ExLlamaV3 plug-in."""
from .plugin import install

__version__ = "0.2.0"
__all__ = ["install"]
