# Aivudu: Engineering cognitive ecologies

*Construct mechanisms of cognition that live inside pretrained models.*

December 30, 2026

## The proposition

A pretrained model contains interacting processes of cognition. It remembers,
discriminates, associates, attends, combines information and generates
responses. These activities need not reside in discrete architectural
components, nor need they be independent of one another.

We propose to investigate the model as a cognitive ecology: a community of
interacting processes, their relationships, and the conditions under which
they operate. The ecology is the object of engineering. Its members and
relationships are objects of discovery.

An important intellectual influence is Michael Levin's work on developmental
bioelectricity and the competencies of living systems. In experiments on
planarian regeneration, [Durant et al. (2017)][durant] showed that a temporary
perturbation of bioelectric signaling could persistently change the anatomy
to which the animal regenerated. The researchers did not program how to
construct a second head. They altered control signals and recruited the
existing competencies of the tissue to accomplish the work.

[Levin's Technological Approach to Mind Everywhere (2022)][levin] extends
this perspective into a research program for investigating agency, memory
and goal-directed behavior at different organizational scales. It motivates
an engineering question: at what level can an intervention most effectively
harness the capabilities of a system?

A related investigation of language models, [Kocabay (2026)][kocabay],
found redundancy, dependency, competition and context-dependent changes in
component interactions through ablation experiments on Qwen3.5-0.8B.
The [accompanying implementation][atlas] also explores repairing damaged
computation by exploiting those relationships.

Neither biological work nor this preliminary study establishes that language
models are living systems or that they share the adaptive competencies of
tissue. Cognitive ecology is a functional and experimental perspective,
not a claim about consciousness or biological equivalence.

Aivudu asks whether that perspective can be made operational.

Aivudu exists to enable a capable AI model to investigate a pretrained model,
discover enough about its cognitive ecology to design an intervention, and
construct that intervention directly in weight space.

Our central hypothesis is that robust discovery is upstream of successful
intervention, and that the quality of discovery predicts the quality of the
interventions that follow. This is a dependency, not a prescribed sequence
of work. Intervention and validation are themselves sources of discovery.
Understanding and modification of the ecology develop together.

The objective is not comprehensive interpretability. It is narrow,
engineering-oriented comprehension: understanding enough of the relevant
cognitive ecology to predictably influence it.

## Discovery is the long pole

Direct weight-space modification began as an alternative to the expense and
labor of fine-tuning. Experience with Aivudu has revealed a different
bottleneck.

Once a suitable site, direction, invocation policy and intervention
architecture are known, synthesis can often be surprisingly straightforward.
Finding those things is not.

A model is not an empty machine awaiting instructions. It is already doing
work. Introducing a mechanism may alter the very processes that provide its
inputs, depend on state that other processes change, or affect native
capabilities through relationships we have not yet characterized.

To borrow from the meme: "One does not simply produce an effect."

The challenge is to produce an intended effect under intended circumstances,
while keeping unintended consequences within acceptable bounds.

This is a system identification problem, but the system of interest is a
cognitive ecology. The very act of changing it can change what we need to
understand.

## The work is iterative

Aftermarket modification is not a pipeline that begins with a complete
specification, discovers a mechanism, synthesizes an intervention, and
validates the result. That deceptively simple sequence assumes that we
already understand the problem well enough to solve it.

In practice, each investigation changes the next one. Discovery may show
that a specification is incoherent, that an intended behavior is poorly
measured, or that a seemingly attractive mechanism has no useful leverage.
An intervention may reveal a dependency that no observation had exposed.
Validation may show that invoking the right process at the wrong moment
does more harm than good.

These are discoveries, not merely setbacks in synthesis. They cause the
investigator to revise the specification, the local model of the ecology,
the intervention architecture, or the experimental method.

Our work on broad personality modification illustrates this. Distributed
steering could induce the intended trait but produced interference and
runaway repetition. Progress required clarifying the intended trait,
protecting prompt processing and protected responses, introducing a brake,
and changing when the intervention began to act. Increasing strength was
not the principal solution. A later candidate passed its finite behavioral,
accuracy and preservation tests, but important failure modes remained.
Neither the generality of the method nor the necessity of every part had
been established.

We learned what to build partly by observing what we broke.

This is the art of intervention in a cognitive ecology: deciding what
change is appropriate in a system whose processes are already active and
interdependent, and whose response to modification is only partly known.

There are recurring activities, but no mandatory order:

- Specify or revise the desired behavior and its context of use.
- Discover relevant signals, relationships, leverage and uncertainties.
- Propose, construct and compare intervention architectures.
- Examine invocation, downstream effects, interaction and interference.
- Validate behavior and preservation against the requirements.
- Revise the understanding of the ecology in light of the evidence.
- Decide whether to continue, accept, reject or abandon the design.

These activities form an iterative investigation, not a series of gates
through which every project must pass exactly once. A simple intervention
may require little discovery. A difficult one may require several cycles
of investigation before we know what the right question is.

Iteration is not an excuse for endless tuning or for changing the criteria
after a result is known. Exploratory work may revise a design or an assay.
A revised design must earn confirmation against fresh evidence under the
revised criteria.

## Comprehension in service of engineering

Mechanistic interpretability asks how a model works. Engineering-oriented
discovery asks what we must know about the model to intervene effectively.

These endeavors overlap, but they have different objectives and stopping
conditions. Aivudu need not explain an entire behavior, identify every neuron
that participates in it, or reconstruct the algorithms by which the model
produces it.

It needs to establish sufficient understanding of the relevant part of the
cognitive ecology, including reasonably foreseeable interactions.

Aivudu distinguishes three things:

- The physical or mathematical elements of the model: its weights, layers,
  heads, activations and recurrent state.
- Cognitive processes: activities such as discrimination, remembering,
  inhibition, attention, and the regulation of behavior.
- Mechanisms: the organization of those elements and their interactions that
  enables a process or modifies its behavior.

These distinctions are practical, not a proposed final ontology of cognition.
A cognitive process need not correspond to one head, one layer, one feature
or one direction in weight space. Its boundaries may change with context.
Mechanisms can participate in several processes and can themselves become
building blocks for higher-order mechanisms.

Understanding the ecology has several dimensions:

- Semantic: what information can be read from the model?
- Causal: what changes to the model produce an intended effect?
- Contextual: when is that effect appropriate?
- Spatial: where does leverage reside, and how distributed is it?
- Temporal: when does an intervention matter, and how do its effects evolve?
- Geometric: which directions offer selective leverage?
- Combinatorial: which interventions work together, and which do not?
- Ecological: how do native and introduced processes affect one another?
- Organizational: at what scale can existing competencies be recruited,
  rather than recreated?

These dimensions are not a checklist to exhaust on every investigation.
They are questions to ask when evidence or uncertainty makes them relevant.

A useful discovery process should have a stopping criterion. Once it has
produced enough evidence to support a design and characterize the important
risks and uncertainties, further investigation must justify its cost.

Discovery may also end because a different intervention architecture is
more promising, the assay is uninformative, exact execution is cheaper
than further prediction, or the available evidence and budget cannot
support a defensible design. Knowing when not to proceed is part of its
value.

## A model of the model

The analogy is system identification in control engineering. One need not
understand every process inside a physiological system to design a viable
controller for it. One needs a predictive description of its response to
intervention, a characterized operating envelope, and an account of the
uncertainty that matters to the controller.

Aivudu brings this orientation to pretrained models.

A local model of the model may be analytical, geometric, empirical, dynamical,
or a combination of these. It may be no more elaborate than a response curve,
a set of sufficiently selective directions, or a description of a recurrent
state and the conditions under which it can be read and written.

What matters is predictive usefulness, not completeness.

Residuals between predicted and observed behavior are evidence, not merely
noise to discard. They may expose missing dependencies, a poor assay, an
inadequate approximation or an intervention that changes the very processes
on which its design depends.

Counterfactual experiments, replay when its fidelity permits, and exact
execution allow these local models to be challenged and refined. Functional
imaging can help survey the model before committing to particular sites
or mechanisms. Observed activity, readable information and causal influence
must remain distinct.

These instruments have to earn their complexity. Our exploratory imaging
work demonstrated that a multimodal model could nominate useful intervention
sites and predict conditional effects. Prospective comparisons did not,
however, establish an advantage over simpler heuristics for locating leverage,
or over text alone for predicting the behavioral effects of one adapter.
Cheap exact execution can also make elaborate prediction uneconomic.

The relevant question is not which instrument is most sophisticated. It is
which evidence is sufficient to make the next engineering decision, and at
what cost.

A process need not have fixed properties independent of its surroundings.
Its role may depend on the task, the activity of other processes, or which
mechanisms have already been introduced. A map of relationships and their
conditions of validity may be more useful than a catalog of isolated parts.

The map is always provisional. Introducing a mechanism may change the
relationships that the map describes. Part of discovery is establishing
whether previously observed relationships still hold in the modified model.
A failed prediction is a reason to revisit the model of the ecology, not
necessarily a reason to increase the strength of the intervention.

## Leverage, invocation and interference

Three questions must remain distinct.

1. Causal leverage: where and how can we produce the intended effect?
2. Conditional invocation: under what circumstances, at what time, and with
   what strength should we produce it?
3. Interference: what else changes, and are those consequences acceptable?

A writer with strong but indiscriminate leverage is not necessarily a bad
writer. It may need a selective invocation mechanism. A semantic reader that
accurately detects a concept is not necessarily a good guard for that
writer. Even a correctly invoked intervention may have no downstream leverage
in its current context, or have unacceptable effects on other processes.

These are different failures, calling for different engineering responses.

Discovery must characterize all three to the extent warranted by the intended
use. An intervention is not acceptable simply because it shifts a logit,
changes an activation, or exhibits the desired behavior on a few examples.

Its observed behavior, preservation properties, limits and uncertainty must
be evaluated against the specification.

Interference is, in part, a question of coexistence. It must be measured
with respect to the behavior we wish to preserve, rather than inferred from
the mathematical separation of weight updates alone.

The operating envelope describes the circumstances in which an intervention
has a useful effect, has no useful effect, or causes unacceptable changes.
Both the envelope and our uncertainty about it are engineering results.
A mechanism that works under one wording or at one inference position
should not be presumed to work elsewhere.

## Validation is part of discovery

The first questions of validation are: what question are we trying to answer,
and what is the context of use?

A model that produces the intended behavior on a particular test may be
unsuitable for a different application. The evidence appropriate to an
exploratory research demonstration is not the evidence required to deploy
an always-loaded adapter in a consequential system.

For a proposed use, the investigator must define:

- The desired behavior and the circumstances in which it is wanted.
- The capabilities, instructions and behaviors that must be preserved.
- What constitutes an unacceptable effect, including rare but serious ones.
- The population of inputs, contexts and inference conditions to which the
  claims apply.
- The measurements, controls, uncertainty and acceptance criteria adequate
  to support those claims.

Validation is difficult because behavior is varied and often ambiguous.
A changed output need not be worse. An unchanged greedy answer does not
establish that its probability distribution was preserved. A favorable logit
margin need not change the answer. A passing sample does not establish
reliability throughout the intended operating envelope.

It is tempting to spend most of the effort constructing a clever mechanism.
In potentially consequential uses, demonstrating its acceptable behavior
may dominate the cost of the entire project. The toolkit must help make that
work repeatable and auditable, not pretend to make it unnecessary.

The results of validation should also inform the next investigation.
Interference may expose missing conditions for invocation, an unsuitable
actuation direction, an interaction among introduced mechanisms, or an
incorrect understanding of native capabilities. The response may be a
change in architecture rather than another adjustment of parameters.

Exploratory observations and failed candidates belong in the record, as do
frozen specifications, controls, independent tests and the limits of the
conclusions. A fresh confirmation set is necessary when earlier results
have informed the design. Confidence must be commensurate with the evidence.

The objective is a defensible stopping decision, not a claim of exhaustive
knowledge of the ecology. Aivudu may conclude that an intervention is
adequate for a specified use, that it is inadequate, or that the evidence
is insufficient to decide.

## Discovery informs architecture

We reject the assumption that every behavioral goal is best achieved by
finding a direction and adding a vector.

Some behaviors may admit a concentrated, static intervention. Others may
require distributed actuation, temporal control, conditional gates, or
mechanisms that retain and use state.

Aivudu's emerging vocabulary includes readers, writers, relays, latches,
conditional writes, accumulation, decay, inhibition, amplification, coupling
and hysteresis. These are candidate mechanisms, not a claim that every one
is reliable or that every model supports them.

Their purpose is to extend the space of possible solutions. Some may alter
activity that already exists. Others may introduce new processes altogether.

Writable recurrent state has a direct precedent. Agrawal's [Qwenputer
(2026)][qwenputer] compiled a CPU into added layers of Qwen3.5-4B and used
their recurrent state as RAM. Aivudu's latches and conditional writes follow
its directed overwrite, applied with a small LoRA inside layers the model
already uses.

An investigator should choose an intervention architecture because of what
discovery reveals about the model, not because a familiar steering
technique happens to be available. Difficult discovery results may justify
a different architecture rather than a larger dose of the same intervention.

Discovery therefore informs not just where to intervene and with what
parameters, but what kind of mechanism should be introduced into the ecology.

Synthesis may in turn become an experiment that reveals new requirements.
A broad behavior that responds to distributed steering may require selective
invocation, temporal control or feedback to make that response useful.
These requirements need not be apparent before the first intervention.

## Recruit existing competencies

This is not an attempt to reproduce a deterministic computer inside a model.
It is an attempt to construct mechanisms that work with its native cognition.

The distinction is important. Aivudu need not recreate skills that a
pretrained model already possesses. It may instead discover how to invoke,
inhibit, sequence, redirect or regulate them.

The arithmetic handshake is an early example. Aivudu constructed a mechanism
that initiates addition, detects a return of control, and initiates a
second operation on the resulting value. The pretrained model performs the
arithmetic. The intermediate result passes through ordinary generated context
in that experiment. Later experiments with recurrent registers demonstrate
an additional means of controlling native behavior through latent state.

A guiding principle follows:

**The most effective intervention may be the one that introduces the least
new computation while recruiting the greatest useful existing competency.**

This is a hypothesis, not a prescription that every mechanism must have
minimal rank or size. A more sophisticated regulatory mechanism may be
preferable to a stronger, less selective perturbation. The appropriate
level of intervention, and how much work can be left to the model, are
themselves matters for discovery.

## Engineering the ecology

The idea of an ecological niche is useful here. An opportunity for a new
mechanism might exist because the model has spare capacity, because a native
process can be redirected, or because a relationship among existing processes
can be exploited. These are different opportunities.

We may discover mechanisms that support, compete with, inhibit, or compensate
for one another. These relationships may be different in different contexts.
Whether and to what degree such interactions exist, and whether they can
be exploited, are empirical questions.

Introducing one mechanism may create an opportunity for another. It may
also eliminate an opportunity that existed before. We should not presume
that the successful composition of several interventions is equivalent to
the sum of their individually observed effects.

Composability is therefore a question of ecological compatibility.

An individually weak intervention may contribute substantially in combination.
Discovery of a useful site in isolation, construction of a useful combination,
and pruning of unnecessary contributions from that combination are different
problems. Evidence from one must not be mistaken for evidence about another.
Selective influence may reside in the organization of a set of interventions,
rather than in any of its members considered alone.

The engineering objective is not to eliminate every measurable perturbation.
It is to produce the specified behavior within acceptable constraints,
while understanding the interactions that matter to its reliability.

This perspective does not replace more prosaic engineering. We still need
to know where in the weights to make an edit, whether it works, and what
else changes. But discovery should also characterize the relationships
among the affected processes, their operating conditions, and the effects
of introducing mechanisms together.

There is no reason to expect every model to be equally amenable to this kind
of engineering. Characterizing that difference is part of the work.

## The agent as investigator and engineer

Aivudu is designed principally for a frontier AI model as its operator.

The operator brings hypotheses, judgment, experimental design, creativity
and the ability to interpret ambiguous results. Aivudu supplies reliable
instruments that the operator can compose:

- Observe and contrast the activity of internal processes.
- Perturb candidate sites, directions and temporal windows.
- Evaluate effects with caller-defined assays and credible controls.
- Screen intervention opportunities and characterize relevant mechanisms.
- Investigate causal relationships, dynamics and interference.
- Synthesize and verify mechanisms.
- Retain findings and their provenance.

The operator may invent the experiment. It should not have to reinvent the
instrumentation, discover an undocumented facility by accident, or write
bespoke infrastructure to maintain experimental records, construct controls,
or evaluate a new candidate.

There is a useful distinction between craftsmanship and art. Craftsmanship
is knowing how to do something: technique. Art is knowing when to stop.
Aivudu should embody the craftsmanship. The investigator must exercise
the art. Engineering discipline requires that a stopping decision be
defensible in light of the intended use, evidence and residual uncertainty.

A harness that supports investigation is a natural eventual development.
It should not encode a premature theory of how discovery ought to proceed,
or force the work into a linear sequence. It should help an investigator
choose instruments in light of current evidence, preserve and revisit
hypotheses, compare alternative architectures, allocate an experimental
budget, and distinguish exploration from confirmation.

The harness should make it easier to discover what needs to be measured,
not just execute a measurement. It should surface relevant prior findings,
including null results and known limitations, without presuming that a
mechanism learned in one context is appropriate in another.

The foundation is a set of reliable, discoverable instruments that have
demonstrated their usefulness in unfamiliar investigations. Progress
towards a harness can be measured by how much bespoke engineering a
frontier model needs to conduct a new investigation, and by the quality
and cost of its results, not simply by the number of available functions.

## Knowledge as a cumulative asset

Every investigation should leave something behind, even when it fails to
produce a viable intervention.

Resource maps, observed dynamical properties, causal relationships, response
curves, interference measurements, failed hypotheses and validated assays
can all contribute to an accumulating body of engineering knowledge.
Knowledge of existing competencies, their conditions of invocation, and
their interactions with introduced mechanisms belongs in that body too.

The trajectory of an investigation is itself useful evidence: what was
tried, why the hypothesis changed, which measurements were inconclusive,
which designs failed, and why the investigator stopped. The commons should
retain evidence about the process of discovery as well as its successful
outcomes.

Evidence must retain its relationship to the exact checkpoint, experimental
conditions, measurement methods and uncertainty. A result observed on one
model must not silently become a claim about another. Evidence gathered
before an intervention may also need to be revisited after it.

We hypothesize that accumulated knowledge will make subsequent discovery
cheaper and more effective. Transfer across models, even within a family,
is an opportunity to investigate, not an assumption.

Aivudu should ultimately support a commons in which independently
reproducible findings about cognitive ecologies can be contributed and
reused. Its value must be established by demonstrating that past findings
improve future work.

## Aftermarket programmability is an empirical question

Not every desired behavior will prove amenable to direct synthesis. Not
every pretrained model will offer sufficient selectively controllable
sites or processes. Mechanisms may interfere, and locally successful
interventions may cease to work when composed.

Aivudu must be able to report that it has found no acceptable intervention
within the explored space, evidence and budget. It must distinguish that
conclusion from proof that no such intervention exists.

Characterizing the limits of aftermarket programmability is as valuable as
demonstrating its possibilities. Composability is to be measured, not presumed.

Traditional training, prompting and external orchestration remain valuable.
Direct modification is a fourth modality of changing model behavior,
qualitatively distinct from the other three. Aivudu is a complementary
way of modifying and augmenting models, not an argument that the other
methods should disappear.

Its viability is not predicated on direct synthesis winning every comparison
with training or prompting. The question is whether the new modality affords
useful capabilities, properties or engineering options in particular contexts,
at acceptable cost and risk.

Where feasible, interventions should be directly synthesized, reversible
LoRAs on frozen checkpoints, deployable in ordinary inference runtimes
without special tokens, architectural modifications or external controllers.

## What would establish the thesis?

Aivudu's central proposition is a research hypothesis. The research program
should establish whether engineering-oriented discovery:

- Predicts the behavioral consequences of previously untested interventions.
- Identifies useful sites, conditions and architectures on unfamiliar tasks.
- Anticipates interference and informs effective protection strategies.
- Reduces the cost and number of failed synthesis attempts.
- Identifies infeasible or unpromising intervention opportunities early.
- Predicts whether mechanisms can coexist and how their effects change when
  introduced together.
- Identifies native competencies that can be recruited at different scales,
  and the conditions under which that recruitment works.
- Becomes more valuable through the accumulation of verified knowledge.
- Enables the investigator to revise a design or abandon an unpromising
  approach in response to discovery and validation.
- Reduces bespoke experimental engineering without compromising the
  quality of evidence.

These claims require prospective tests on fresh behaviors and contexts,
comparison with simpler discovery or intervention strategies, meaningful
behavioral measurements, and reporting of costs and negative results.

In particular, a successful synthesis is not by itself evidence that the
preceding discovery was necessary, or that a more extensive investigation
would have produced a better result. Discovery earns its place through
demonstrable predictive and engineering value.

The competency-recruitment hypothesis should also be tested. For a given
behavioral specification, can an intervention that leaves more work to the
pretrained model achieve greater selectivity or generalization, or require
less new machinery, than one that implements the behavior more directly?
How much discovery does each approach require? Intervention size, runtime
cost, preservation and observed behavior make that question concrete.

The ecological perspective must likewise earn its place. Does knowledge of
relationships among processes predict intervention outcomes better than
knowledge of isolated parts? Can it identify useful combinations or foresee
conflicts that an independent assessment of each intervention would miss?

If that perspective adds no predictive value, we should not retain the
metaphor simply because it is appealing.

## The destination

Aivudu is a constructive counterpart to mechanistic interpretability:
a workbench for experimental cognitive ecology.

Discovery characterizes the relevant part of an ecology. Intervention
introduces or modifies mechanisms within it. Validation tests whether the
resulting ecology supports the desired behavior and preserves the
capabilities that matter. Its results may change our understanding of the
ecology, and thereby the next discovery, intervention or validation task.

These are mutually informing activities. They are not an assembly line.

The eventual measure of success will not be the number of instruments
Aivudu contains, the complexity of its mechanisms, or the elegance of its
solvers.

It will be the ability of an AI investigator to take an unfamiliar behavioral
specification, acquire just enough predictive understanding of the model's
cognitive ecology, design and revise interventions, and establish whether
the resulting behavior is acceptable for the intended use. It should also
be able to recognize when continuing is not justified.

The goal is not to replace the model's cognition, but to learn how to work
with it, regulate it and extend it.

Discovery is hard. Intervention is subtle. Validation is time-consuming
and ambiguous. All three are iterative.

Discovery is not an end in itself. It is the foundation of predictable
intervention. Synthesis is how discovery is put to work. Validation is how
we decide whether the change is worth making.

## References and intellectual influences

- [Durant et al. (2017). Long-Term, Stochastic Editing of Regenerative
  Anatomy via Targeting Endogenous Bioelectric Gradients.][durant]
  Biophysical Journal, 112(10), 2231-2243.
- [Levin, M. (2022). Technological Approach to Mind Everywhere:
  An Experimentally-Grounded Framework for Understanding Diverse Bodies
  and Minds.][levin] Frontiers in Systems Neuroscience, 16, 768201.
- [Kocabay, Ş. T. (2026). Language models are secretly biological
  processes.][kocabay] alphaXiv. See also the [Neural Ecosystem Atlas
  code and results][atlas].
- [Agrawal, D. (2026). Qwenputer.][qwenputer] A CPU compiled into the weights
  of Qwen3.5-4B, with Gated DeltaNet state as RAM.

[durant]: https://doi.org/10.1016/j.bpj.2017.04.011
[levin]: https://doi.org/10.3389/fnsys.2022.768201
[kocabay]:
 https://alphaxiv.org/abs/2611.language-models-are-secretly-biological-processes
[atlas]: https://github.com/suayptalha/neural-ecosystem-atlas
[qwenputer]: https://github.com/divagr18/qwenputer
