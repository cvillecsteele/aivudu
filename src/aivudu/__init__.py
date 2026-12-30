"""Python tools for constructing and testing mechanisms inside pretrained models.

Start with demos.load_workshop() and composition.conditional_write() to build
a real Qwen4 GGUF adapter offline. See latch for recurrent storage, resources
for allocation, dynamics for specifications and dynamics_qwen for synthesis.
Compiler and the top-level editing operations target the optional MLX backend.
"""

from . import (
    check,
    components,
    composition,
    demos,
    discovery,
    dynamics,
    dynamics_qwen,
    governor,
    lab,
    labels,
    latch,
    probe,
    resources,
    schedule,
    spectrum,
    subspaces,
)
from .compiler import Compiler
from .core import (
    Constraints,
    Pair,
    Program,
    Reader,
    Relay,
    Report,
    Suite,
    SynthesisError,
    Trial,
    VerificationError,
    Writer,
    automatic_contrasts,
    export_lora,
)
from .evaluation import Generation, compare, export_candidate, frame, generate, load_candidate
from .operations import (
    Channel,
    Effect,
    Step,
    bind,
    compose,
    decision,
    from_selector,
    guard,
    inhibit,
    modulate,
    sequence,
)
from .policy import Example, Native, compile_policy
from .replay import Replay
from .routing import Route, chat_decision, protected_router
from .selection import Decision, DecisionReader, Selector, discover_decision, select
from .spectrum import InterferenceSpectrum
from .state_sequence import SequencePlan, Trace, compile_sequence

__all__ = [
    "check",
    "components",
    "composition",
    "demos",
    "discovery",
    "dynamics",
    "dynamics_qwen",
    "governor",
    "lab",
    "labels",
    "latch",
    "probe",
    "resources",
    "schedule",
    "subspaces",
    "spectrum",
    "InterferenceSpectrum",
    "Channel",
    "Effect",
    "Step",
    "bind",
    "compose",
    "decision",
    "from_selector",
    "guard",
    "inhibit",
    "modulate",
    "sequence",
    "Decision",
    "DecisionReader",
    "Selector",
    "discover_decision",
    "select",
    "Example",
    "Native",
    "compile_policy",
    "SequencePlan",
    "Trace",
    "compile_sequence",
    "Route",
    "chat_decision",
    "protected_router",
    "Generation",
    "compare",
    "export_candidate",
    "frame",
    "generate",
    "load_candidate",
    "Replay",
    "Compiler",
    "Constraints",
    "Pair",
    "Program",
    "Reader",
    "Relay",
    "Report",
    "Suite",
    "SynthesisError",
    "Trial",
    "VerificationError",
    "Writer",
    "automatic_contrasts",
    "export_lora",
]
