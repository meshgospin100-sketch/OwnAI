"""Public self-attention module.

The trainable implementation lives alongside the Transformer components so
that the same attention code is used in isolated tests and the full model.
"""

from ownai.transformer import CausalSelfAttention

__all__ = ["CausalSelfAttention"]
