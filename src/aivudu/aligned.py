"""Two separately executed histories sharing a verified suffix of supplied tokens."""

from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass

from .component_memory import masks
from .components import Component, Donor, _layer, route
from .resources import digest, fingerprint
from .schedule import Schedule, pulse


def _locate(runner, case, anchor):
    ids, boundary = runner.prompt(case)
    if isinstance(anchor, Schedule):
        positions = anchor.positions(boundary, len(ids))
        if len(positions) != 1:
            raise ValueError("anchor must select one supplied token")
        return ids, boundary, positions[0]
    text = runner._template(case)
    if (
        not isinstance(anchor, str)
        or not anchor
        or anchor not in text
        or text.find(anchor) != text.rfind(anchor)
    ):
        raise ValueError("give a unique literal prompt anchor or a single-token schedule")
    prefix = runner.lab.encode(text[: text.index(anchor)], special=True)
    if prefix != ids[: len(prefix)] or len(prefix) >= boundary:
        raise ValueError("anchor cuts a token, include its leading whitespace or use a schedule")
    return ids, boundary, len(prefix)


def _offsets(indices, length):
    offsets = tuple(range(length) if indices is None else indices)
    if (
        not offsets
        or any(type(i) is not int or not 0 <= i < length for i in offsets)
        or len(set(offsets)) != len(offsets)
    ):
        raise ValueError("choose distinct offsets within the aligned suffix")
    return tuple(sorted(offsets))


@dataclass(frozen=True)
class Alignment:
    source: int
    recipient: int
    length: int
    reply: int
    digest: str

    def positions(self, offset):
        """Both absolute supplied-token positions at this zero-based suffix offset."""
        _offsets([offset], self.length)
        return self.source + offset, self.recipient + offset


class Pair:
    """The source branch is closed before the recipient prefix is opened."""

    def __init__(self, alignment, source, base, history, options, offsets):
        self.alignment, self.source, self.base = alignment, source, base
        self._history, self._options, self.offsets = history, options, offsets

        session = history._runner.session
        self.id = session._log(
            kind="relationship",
            status="observational",
            subject=dict(operation="aligned histories"),
            conditions=dict(split=base.run.split, mode=base.mode, code=digest(__file__)),
            result=dict(alignment=asdict(alignment), offsets=offsets),
            parents=[source.run.id, base.run.id],
        )
        session.commons.save()
        history._alignment_id = self.id

    def rank(
        self,
        candidates,
        assay,
        *,
        offsets=None,
        peers=1,
        norm_tolerance=0.25,
        weight_tolerance=0.25,
        seed=0,
        trace_token=None,
        threshold=0.01,
    ):
        """Measure necessity, transfer gain, peer specificity, conditional loss and persistence."""
        from .contribution import rank

        return rank(
            self,
            candidates,
            assay,
            offsets,
            peers,
            norm_tolerance,
            weight_tolerance,
            seed,
            trace_token,
            threshold,
        )

    def branch(self, *, events=None, transplant=None, mode=None):
        """Edit at suffix-relative offsets. Memory transfers happen once before offset zero."""
        events = {} if events is None else events
        if not isinstance(events, Mapping) or (
            transplant is not None and not isinstance(transplant, Mapping)
        ):
            raise ValueError("events and transplant must be mappings")

        def check(action, offset):
            if isinstance(action, Donor) and (action.source, action.position) not in (
                (self.source.run.id, self.source.position + offset),
                (self.base.run.id, self.base.position + offset),
            ):
                raise ValueError("use a source or baseline donor at the same aligned offset")

        translated = {}
        for i, edits in events.items():
            _, p = self.alignment.positions(i)
            if not isinstance(edits, Mapping) or any(not isinstance(k, Component) for k in edits):
                raise ValueError("each event must map components to actions")
            for action in edits.values():
                check(action, i)
            if i not in self.offsets or any((p, k.layer) not in self.base.observations for k in edits):
                raise ValueError("watch the edited component layers and offsets in both histories")
            translated[p] = edits
        if transplant and not set(transplant) <= set(self._options["states"]):
            raise ValueError("observe each memory address in both histories")
        for action in (transplant or {}).values():
            check(action, 0)
        options = self._options.copy()
        if mode is not None:
            options["mode"] = mode
        return self._history.branch(events=translated, transplant=transplant, **options)

    def transfer(self, site, *, offsets=None):
        """Replace one write across observed offsets. Missing source writes are errors."""
        use = self.offsets if offsets is None else _offsets(offsets, self.alignment.length)
        return self.branch(
            events={i: {site: self.source.donor(site, position=self.alignment.source + i)} for i in use}
        )

    def transplant(self, *addresses):
        """Transfer selected pieces of the pre-update bank once, then release."""
        if not addresses or len(set(addresses)) != len(addresses):
            raise ValueError("choose distinct memory addresses")
        return self.branch(transplant={k: self.source.donor(k) for k in addresses})

    def reroute(self, layer, *, weights, offsets=None):
        """Run the donor's expert IDs on recipient inputs at the chosen offsets."""
        use = self.offsets if offsets is None else _offsets(offsets, self.alignment.length)
        return self.branch(
            events={
                i: {
                    route(layer): self.source.route_donor(
                        layer, position=self.alignment.source + i, weights=weights
                    )
                }
                for i in use
            }
        )


@contextmanager
def align(
    runner,
    source,
    recipient,
    *,
    anchor,
    watch=(),
    states=(),
    offsets=None,
    tokens=(),
    timeline=False,
    generate=False,
    mode="restore",
    adapters=(),
    split="discovery",
    max_bytes=512 << 20,
):
    """Align from a unique literal, a Schedule or a pair of one-token Schedules."""
    source, recipient = deepcopy(source), deepcopy(recipient)
    anchors = anchor if isinstance(anchor, tuple) else (anchor, anchor)
    if len(anchors) != 2:
        raise ValueError("expected a pair of anchors")
    a, ab, i = _locate(runner, source, anchors[0])
    b, bb, j = _locate(runner, recipient, anchors[1])
    if ab - i != bb - j or a[i:] != b[j:]:
        raise ValueError("suffix token IDs and relative reply boundaries must match exactly")
    alignment = Alignment(i, j, len(a) - i, ab - i, fingerprint(a[i:]))
    offsets = _offsets(offsets, alignment.length)
    watch, states, tokens, adapters = tuple(watch), tuple(states), tuple(tokens), tuple(adapters)
    if mode not in ("full", "split", "restore"):
        raise ValueError("mode must be full, split or restore")
    if mode == "restore" and max(i, j) and not max_bytes:
        raise ValueError("restore requires a snapshot")
    masks(states, {}, mode)
    for layer in watch:
        if _layer(layer) == 39 and offsets != (alignment.length - 1,):
            raise ValueError("layer 39 requires the last supplied token")
    if len(set(watch)) * len(offsets) > 256:
        raise ValueError("choose fewer aligned observations (limit 256 layer-position pairs)")

    def options(p):
        return dict(
            watch=watch if 0 in offsets else (),
            later={p + o: watch for o in offsets if o},
            tokens=tokens,
            generate=generate,
            mode=mode,
            vectors=True,
            states=states,
            timeline=timeline,
        )

    def open_at(case, pos, boundary):
        before = pulse("prompt", pos, 1) if pos < boundary else pulse("reply", pos - boundary, 1)
        return runner.history(
            case,
            before=before,
            adapters=adapters,
            split=split,
            max_bytes=max_bytes if mode == "restore" else 0,
        )

    with open_at(source, i, ab) as h:
        donor = h.branch(**options(i))
    with open_at(recipient, j, bb) as h:
        opts = options(j)
        base = h.branch(**opts)
        yield Pair(alignment, donor, base, h, opts, offsets)
