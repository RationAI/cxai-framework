"""Model adapters. Training and attribution use one unbatched object at a time."""

from .pytorch import decompose
from .transformers import token_model

__all__ = ["decompose", "token_model"]
