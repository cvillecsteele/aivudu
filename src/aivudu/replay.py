"""Reuse frozen layer inputs and base KV history across next-token comparisons."""

from .compiler import T
from .selection import Decision


class Replay:
    """Capture one decision on the base. Only reuse it with edits at or after first_layer."""

    def __init__(self, c, at: Decision, *, first_layer=T):
        if not isinstance(at, Decision) or at.continuation:
            raise ValueError("supply a decision with no protected continuation")
        if type(first_layer) is not int or not 0 <= first_layer <= T:
            raise ValueError("invalid first layer")
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import KVCache

        self.first_layer = first_layer
        self._cache = {}
        self.size = len(at.tokens)
        model = c.model.model
        x = model.embed_tokens(c.mx.array([at.tokens]))
        mask = create_attention_mask(x)
        for i, block in enumerate(model.layers):
            if i == first_layer:
                self._input = x
            cache = None
            if i >= first_layer:
                cache = self._cache[i] = KVCache()
            x = block(x, mask, cache)
        self.base_logits = self._readout(model, x)
        c.mx.eval(self.base_logits, self._input, [(v.keys, v.values) for v in self._cache.values()])

    @staticmethod
    def _readout(model, x):
        return model.embed_tokens.as_linear(model.norm(x[:, -1:]))[0, 0]

    def logits(self, net, *, window=None):
        """Return next-token logits. A finite window reuses *base* history before its boundary."""
        if window is not None and (type(window) is not int or window < 1):
            raise ValueError("window must be a positive integer or None")
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import KVCache

        for layer in net.model.layers[: self.first_layer]:
            if any(hasattr(module, "lora_a") for module in layer.modules()):
                raise ValueError("adapter starts before the replay boundary, lower first_layer")
        start = 0 if window is None else max(0, self.size - window)
        x = self._input[:, start:]
        for i in range(self.first_layer, len(net.model.layers)):
            cache = None
            if start:
                base = self._cache[i]
                cache = KVCache()
                cache.keys = base.keys[:, :, :start, :]
                cache.values = base.values[:, :, :start, :]
                cache.offset = start
            x = net.model.layers[i](x, create_attention_mask(x, cache), cache)
        return self._readout(net.model, x)
