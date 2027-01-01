# Aivudu: working bibliography

Updated 31 December 2026. Annotated research bibliography, not a systematic
review or a claim of priority. The stable keys are intended to survive
future revisions and can become BibTeX citation keys if needed.

This bibliography concerns the discovery, cultivation and validation of
cognitive processes in pretrained models, with direct weight modification
as one means of intervention. It includes contrary evidence and methods
that do not share Aivudu's constraints.

## 1. Intellectual foundations

### levin2022tame

Levin, M. (2022). *Technological Approach to Mind Everywhere: An
Experimentally-Grounded Framework for Understanding Diverse Bodies and
Minds.* Frontiers in Systems Neuroscience, 16, 768201.
<https://doi.org/10.3389/fnsys.2022.768201>

Conceptual foundation. Cognition across scales, collective agency and
the empirical study of what systems can be persuaded to do. Aivudu draws
on this perspective without claiming that LLMs are living organisms or
conscious agents. This is a theoretical perspective, not LLM evidence.

### alexander1977patterns

Alexander, C., Ishikawa, S., and Silverstein, M., with Jacobson, M.,
Fiksdahl-King, I., and Angel, S. (1977). *A Pattern Language: Towns,
Buildings, Construction.* Oxford University Press. ISBN 9780195019193.
<https://wellcomecollection.org/works/grc5zequ>

Conceptual analogy for a vocabulary of recurring dynamical motifs and
compositions of motifs that can be recognized across implementations.

### fda2023credibility

U.S. Food and Drug Administration (2023). *Assessing the Credibility of
Computational Modeling and Simulation in Medical Device Submissions.*
Final guidance, November 2023.
<https://www.fda.gov/media/154985/download>

Question of interest, context of use and risk-informed credibility
assessment. Relevant as an engineering analogy for qualifying discovery
instruments, predictive models and intervention validation. The guidance
does not directly govern standalone LLM modifications.

## 2. Cognitive ecology and context-dependent organization

### kocabay2026ecosystem

Kocabay, S. T. (2026). *Language Models Are Secretly Biological
Processes.* alphaXiv research post, 19 November.
https://alphaxiv.org/abs/2611.language-models-are-secretly-biological-processes
Code: <https://github.com/suayptalha/neural-ecosystem-atlas>

Core reference. Pairwise interactions, role reversals, cascading effects
of lesions and restoration by suppressing competitors or amplifying
helpers in Qwen3.5-0.8B. The repair experiment is particularly relevant
to parsimonious persuasion. Small-model runtime experiments; not a
demonstration of general-purpose LoRA construction.

### mohapatra2026context

Mohapatra, S., and Bassett, D. S. (2026). *Task Context Shapes Component
Roles in Language Models.* arXiv:2610.13895 (preprint).
<https://arxiv.org/abs/2610.13895>

Core reference. Interventional measurements across five models from
four families show that task context changes the influence of shared
heads. Condition-specific linear response maps predict held-out
responses better than an averaged map in two tested models. Directly
relevant to the Light the Cathedral program and local predictability.

### mcgrath2023hydra

McGrath, T., Rahtz, M., Kramar, J., Mikulik, V., and Legg, S. (2023).
*The Hydra Effect: Emergent Self-repair in Language Model Computations.*
arXiv:2307.15771.
<https://arxiv.org/abs/2307.15771>

Ablating an attention layer can increase compensating contributions
from another layer. Also identifies late MLP counterbalancing effects.
Motivates looking beyond the effect of an isolated intervention.

### rushing2024selfrepair

Rushing, C., and Nanda, N. (2024). *Explorations of Self-Repair in
Language Models.* ICML.
<https://proceedings.mlr.press/v235/rushing24a.html>

Compensation varies across prompts and architectures. Some apparent
repair arises from normalization effects rather than specialized
corrective mechanisms. Important counterweight to anthropomorphic
interpretation of the Hydra effect.

### mcdougall2024copy

McDougall, C. S., Conmy, A., Rushing, C., McGrath, T., and Nanda, N.
(2024). *Copy Suppression: Comprehensively Understanding a Motif in
Language Model Attention Heads.* BlackboxNLP.
<https://aclanthology.org/2024.blackboxnlp-1.22/>

A concrete functional motif in which later heads counteract inappropriate
copying. An example of a regulatory relationship, not merely a semantic
feature. Relevant to discovering inhibition in native model activity.

### bhandari2025communities

Bhandari, K. R., Chen, P.-Y., and Gao, J. (2025). *Unraveling the
Cognitive Patterns of Large Language Models Through Module Communities.*
arXiv:2508.18192.
<https://arxiv.org/abs/2508.18192>

Network-based characterization of distributed functional organization,
inspired by biological cognition. Useful for thinking about communities
of components; does not establish that the same communities constitute
causal mechanisms on every inference trajectory.

### urbina2026synergy

Urbina-Rodriguez, P., et al. (2026). *A Brain-like Synergistic Core in
LLMs Drives Behaviour and Learning.* arXiv:2601.06851 (preprint).
<https://arxiv.org/abs/2601.06851>

Information decomposition distinguishes synergistic and redundant
regions across architectures. Ablation and targeted RL fine-tuning
support the utility of the distinction. Not evidence for training-free
intervention in particular; relevant to where functional integration
may reside.

### ma2025mirrors

Ma, X., Wang, J., Jiang, Y., Erfani, S., Liu, T., and Bailey, J. (2025).
*Cognitive Mirrors: Exploring the Diverse Functional Roles of Attention
Heads in LLM Reasoning.* NeurIPS.
<https://arxiv.org/abs/2512.10978>

Functional specialization identified across model families, with
perturbation evidence for some roles. Useful precedent for reusable
functional assays, but not a taxonomy of dynamical motifs.

## 3. Dynamical motifs and memory

### driscoll2024motifs

Driscoll, L. N., Shenoy, K., and Sussillo, D. (2024). *Flexible Multitask
Computation in Recurrent Networks Utilizes Shared Dynamical Motifs.*
Nature Neuroscience, 27, 1349-1363.
<https://doi.org/10.1038/s41593-024-01668-6>
Code: <https://github.com/lauradriscoll/flexible_multitask>

Core intellectual precedent for patterns of patterns: networks reuse
attractors, decision boundaries and other motifs for multiple tasks.
Causal perturbations support aspects of the interpretation. These are
task-trained recurrent networks, not general-purpose pretrained LLMs.

### maheswaranathan2019universality

Maheswaranathan, N., Williams, A. H., Golub, M. D., Ganguli, S., and
Sussillo, D. (2019). *Universality and Individuality in Neural Dynamics
Across Large Populations of Recurrent Networks.* NeurIPS.
<https://arxiv.org/abs/1907.08549>

Different architectures can develop similar dynamical organization even
when their representation geometries differ. Motivates looking for
invariance at a higher level of abstraction than physical components.

### maheswaranathan2019attractor

Maheswaranathan, N., et al. (2019). *Reverse Engineering Recurrent
Networks for Sentiment Classification Reveals Line Attractor
Dynamics.* NeurIPS.
<https://arxiv.org/abs/1906.10720>

An operational example of discovering approximate evidence integration
using fixed-point analysis and local linearization of learned recurrent
dynamics. An analogy for motif discovery, not proof of LLM integration.

### airlangga2025mamba

Airlangga, M. C., AlQuabeh, H., Nwadike, M. S., and Inui, K. (2025).
*Emergence of Primacy and Recency Effect in Mamba: A Mechanistic
Point of View.* arXiv:2506.15156.
<https://arxiv.org/abs/2506.15156>

Identifies persistence, decay and adaptive memory allocation in
pretrained state-space language models. Particularly relevant to
identifying native dynamical resources rather than constructing them
from scratch.

### rimal2026memory

Rimal, N., Acharya, P., Timilsina, A., Dhakal, H., and Bhattarai, P. M.
(2026). *What Does Mamba Forget, and When? Per-Concept Memory Half-Lives
in the State of Selective State Space Models.* arXiv:2612.42536
(preprint, 26 December).
<https://arxiv.org/abs/2612.42536>

Measures concept-dependent retention and tests causality with state
transplants. The layers with the most decodable information need not
control answers. Relevant comparator for Aivudu's recurrent-state
experiments; does not itself synthesize new memory via adapters.

## 4. Causal discovery and its economics

### zhang2024patching

Zhang, F., and Nanda, N. (2024). *Towards Best Practices of Activation
Patching in Language Models: Metrics and Methods.* ICLR.
<https://arxiv.org/abs/2309.16042>

Shows that corruption methods and metrics can materially change
localization conclusions. Useful methodological foundation for matched
contexts, controls and causal interpretation.

### kramar2024atp

Kramar, J., Lieberum, T., Shah, R., and Nanda, N. (2024). *AtP\*: An
Efficient and Scalable Method for Localizing LLM Behaviour to
Components.* arXiv:2403.00745.
<https://arxiv.org/abs/2403.00745>

Gradient-based approximation to activation patching with corrections
for important false-negative modes. A comparison for economical
discovery. First-order approximations must be qualified against exact
perturbations; this is not a general interaction-map estimator.

### haklay2025position

Haklay, T., Orgad, H., Bau, D., Mueller, A., and Belinkov, Y. (2025).
*Position-Aware Automatic Circuit Discovery.* arXiv:2502.04577.
<https://arxiv.org/abs/2502.04577>

Distinguishes causal contributions at different token positions,
including variable-length semantically aligned examples. Directly
relevant to temporal discovery and the limitations of pooling causal
effects across an inference trajectory.

### ameisen2025tracing

Ameisen, E., et al. (2025). *Circuit Tracing: Revealing Computational
Graphs in Language Models.* Transformer Circuits research report.
<https://transformer-circuits.pub/2025/attribution-graphs/methods.html>

Attribution graphs derived via cross-layer transcoders, with targeted
interventions to test graph hypotheses. Useful comparator for local
ecology maps. Some analysis choices hold attention patterns fixed and
constrain propagation; those graphs cannot establish all effects of
unconstrained joint interventions.

### vaidyanathan2026hydra

Vaidyanathan, S., Urbaniak, R., Bunnapradist, E., Naim, M., and
Waxman, D. (2026). *Slaying the Hydra: Interaction-Aware Circuit
Discovery in Language Models.* arXiv:2610.04017 (preprint; reported
accepted at ICLR 2027).
<https://arxiv.org/abs/2610.04017>
Team explanation: <https://www.basis.ai/blog/hydra/>

Core reference. JuntaLearner uses set-level interventions and downstream
witnesses to uncover effects hidden by compensation. Its evaluation
includes necessity, sufficiency and specificity. Particularly relevant
to discovering relationships economically. Uses gradients in discovery,
not gradient training of the target model.

### liu2026perturbation

Liu, H., Li, T.-L., and Wu, Y. (2026). *Perturbation Probing: A
Two-Pass-per-Prompt Diagnostic for FFN Behavioral Circuits in Aligned
LLMs.* arXiv:2604.27401 (preprint).
<https://arxiv.org/abs/2604.27401>

A low-cost contrast diagnostic identifies candidates for causal tests
and distinguishes opposition from routing organization. Reports
architecture-dependent limits on directional steering and guides
intervention choice. Especially relevant to discovery-informed design
and the difference between selective edits and general-purpose pushes.

## 5. Recruitment, steering and dynamical intervention

### todd2024functions

Todd, E., Li, M. L., Sharma, A. S., Mueller, A., Wallace, B. C., and
Bau, D. (2024). *Function Vectors in Large Language Models.* ICLR.
<https://arxiv.org/abs/2310.15213>
Code and data: <https://functions.baulab.info/>

A causal vector extracted from in-context demonstrations can induce
execution of an underlying function in unfamiliar contexts. Useful
precedent for recruitment of native processes. Still an activation
intervention, not a durable stateful weight retrofit.

### turner2023actadd

Turner, A. M., et al. (2023). *Steering Language Models With Activation
Engineering.* arXiv:2308.10248.
<https://arxiv.org/abs/2308.10248>

Activation addition is the essential simple intervention comparator.
Aivudu should not presume that a more elaborate method is necessary
when a well-chosen, static direction suffices.

### rimsky2024caa

Rimsky, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., and
Turner, A. (2024). *Steering Llama 2 via Contrastive Activation
Addition.* ACL (first posted 2023).
<https://aclanthology.org/2024.acl-long.828/>

Behavioral directions constructed from matched positive and negative
examples. A relevant baseline for broad behavioral change, selective
invocation and protected behavior.

### miro2026traitcircuits

Miro Lopez-Feliu, O., and Ozbayoglu, M. (2026). *From Trait Vectors to
Circuits: Tracing Refusal and Sycophancy Through Language Models.*
arXiv:2609.22224 (preprint).
<https://arxiv.org/abs/2609.22224>

Core reference. The circuitry that naturally produces a behavior need
not coincide with the circuitry that transmits a steering intervention.
Distinguishes reconstruction from transmission and tests restoration.
Relevant to Aivudu's question of elicitation versus persuasion. The
reported findings differ by trait.

### cheng2026mechanistic

Cheng, S., Wiegreffe, S., and Manocha, D. (2026). *What Drives
Representation Steering? A Mechanistic Case Study on Steering
Refusal.* arXiv:2604.08524 (preprint).
<https://arxiv.org/abs/2604.08524>

Studies downstream circuits through which steering vectors have effects.
Relevant to intervention-specific mechanisms and sparsifying changes;
primarily a refusal case study, not a general theory of cognition.

### nguyen2025pid

Nguyen, D. V., Vu, H. M., Pham, N. Y., Zhang, L., and Nguyen, T. M.
(2025). *Activation Steering with a Feedback Controller.*
arXiv:2510.04309.
<https://arxiv.org/abs/2510.04309>

PID-inspired activation steering. A useful connection to control
engineering, with accumulation and correction across layers. Distinguish
the externally applied controller from a synthesized mechanism embedded
in the original model's recurrent state.

### skifstad2026lqr

Skifstad, J., Yang, X. A., and Chou, G. (2026). *Local Linearity of
LLMs Enables Activation Steering via Model-Based Linear Optimal
Control.* ICML, PMLR 306, 113885-113919.
<https://proceedings.mlr.press/v306/skifstad26a.html>

Core reference. Layer-wise Jacobians support locally linear,
time-varying models and feedback control. Directly relevant to testing
the validity range of Aivudu's additive response maps. Feedback steering
can tolerate model mismatch; it is not equivalent to open-loop
superposition or a fixed LoRA.

## 6. Direct weight modification and weight-space programming

### hu2022lora

Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language
Models.* ICLR (first posted 2021).
<https://arxiv.org/abs/2106.09685>

Low-rank weight adaptation format and original gradient-trained approach.
Aivudu uses the parameterization as a deployment vehicle, not a claim
to have invented low-rank adapters.

### meng2022rome

Meng, K., Bau, D., Andonian, A., and Belinkov, Y. (2022). *Locating and
Editing Factual Associations in GPT.* NeurIPS.
<https://arxiv.org/abs/2202.05262>
Project: <https://rome.baulab.info/>

Rank-one direct factual editing following causal tracing. Essential
prior art for closed-form low-rank intervention. Editing factual
associations is not the same as designing novel persistent mechanisms.

### meng2023memit

Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., and Bau, D. (2023).
*Mass Editing Memory in a Transformer.* ICLR.
<https://memit.baulab.info/>

Extends direct factual editing to many simultaneous edits. Relevant to
capacity and interference, without establishing general composability
of cognitive mechanisms.

### yao2025cake

Yao, Y., et al. (2025). *CaKE: Circuit-aware Editing Enables
Generalizable Knowledge Learners.* EMNLP.
<https://aclanthology.org/2025.emnlp-main.572/>

Circuit-aware knowledge editing aims to integrate updated facts into
reasoning pathways instead of changing isolated recall. Uses selected
data for editing; not a general gradient-free synthesis method.

### zhao2026mcircke

Zhao, T., He, Y., Zheng, W., and Chen, C. (2026). *Addressing the
Reasoning Gap: Mechanistic Circuit-Based Knowledge Editing in Large
Language Models.* Findings of EMNLP.
<https://aclanthology.org/2026.findings-emnlp.303/>

Maps storage and downstream reasoning pathways, then updates selected
parameters. An example of editing informed by organization rather than
only by the location of a factual association.

### sun2026steer2edit

Sun, C.-E., Yan, G., Wang, Z., and Weng, T.-W. (2026). *Steer2Edit:
From Activation Steering to Component-Level Editing.* NeurIPS.
<https://arxiv.org/abs/2602.09870>

Core related engineering work. Training-free rank-one edits to selected
attention heads and MLP neurons inferred from steering diagnostics;
standard inference remains intact. Important comparison for Aivudu's
closed-form translation of desired behavior into weight changes.

### takehi2026sparks

Takehi, R., Teoh, J., Zhang, A., and Khattab, O. (2026). *Sparks of
Weight-Space Programming: LLMs Can Natively Read & Write Neural
Network Weights.* MIT CSAIL research post, 2 November.
<https://rikiyat.github.io/blog/weight-space-programming/>

Direct weight-space editing by frontier models. Intellectual precedent
for an AI acting as an investigator and modifier rather than a human
writing every edit by hand. A research post, not a peer-reviewed paper.

### poindexter2026weightreading

Poindexter Labs and Kocabay, S. T. (2026). *Weight-Space Reading.*
alphaXiv research report, 13 November.
<https://alphaxiv.org/abs/2611.weight-space-reading-language-models>

Investigates the extent to which frontier models can infer properties
of other models from weights. Relevant to evaluating the investigator;
weight reading alone is not evidence of causal or intervention competence.

### li2026weightloop

Li, M., et al. (2026). *WeightLoop: Weight-Space Programming with
Experimental Feedback.* arXiv:2611.07319 (preprint).
<https://arxiv.org/abs/2611.07319>
Code: <https://github.com/limengran98/WeightLoop>

Direct weight modification driven by experimental feedback, including
scientific predictors. Important adjacent research on iterative
discovery, intervention and evaluation; not specific evidence of
language-model cognitive ecology.

### li2026weightcode

Li, B., et al. (2026). *WeightCode: Installing New Capabilities into
Neural Networks via Weight-Space Programming.* arXiv:2611.25476
(preprint).
<https://arxiv.org/abs/2611.25476>
Code: <https://github.com/Gen-Verse/WeightCode>

Core related work. Executable weight programs install new capabilities
without gradient training, and the resulting mechanisms run without the
authoring LLM. Includes causal tests of selectively activated gates in
vision transformers, sequential capability installation and transfer
of weight programs across independently trained models. The reported
transfer concerns reusable programs, not copying fixed weight edits.
Do not claim novelty for those broad ideas merely because Aivudu
targets a different architecture, adapter format or class of behavior.

### srivastava2026extinguishing

Srivastava, L., and Nandwani, H. (2026). *Extinguishing the Sparks of
Weight-Space Programming: What Frontier LLMs Actually Do When They
Read and Edit Neural Network Weights.* arXiv:2612.07194 (preprint).
<https://arxiv.org/abs/2612.07194>

Contrary evidence. Editors can confidently misidentify the behavior of
networks after changes that preserve recognizable weight structures.
Successful edits can rely on familiar algorithms; direct editing
also fails under some tested conditions. Supports evaluating actual
causal understanding rather than plausibility of an agent's account.

### bolik2026strategies

Bolik, N., and Andrzejak, A. (2026). *Weight-Space Programming as
Knowledge Editing: An Exploratory Study of Agent Strategies.*
arXiv:2612.36214 (preprint).
<https://arxiv.org/abs/2612.36214>

Reports that agents tend to reuse known editing recipes in knowledge
editing rather than derive new ones through empirical investigation.
Relevant to the distinction between a toolkit, an autonomous agent
and a harness for a human gardener.

## 7. Interference and validation

### ong2026sideeffects

Ong, C. Y., Sim, A. W. J., Zhang, P., and Sun, J. (2026).
*Forecasting Side Effects of Activation Steering.* arXiv:2608.11227
(preprint).
<https://arxiv.org/abs/2608.11227>

Core reference. A cross-effect matrix over 67 behaviors finds structured,
asymmetric effects, some predictable from unmodified representations.
Relevant baseline for interference mapping and predictive validation.
Does not establish that the operating envelope of an arbitrary
stateful intervention is predictable.

### xiong2025oplora

Xiong, Y., and Xie, X. (2025). *OPLoRA: Orthogonal Projection LoRA
Prevents Catastrophic Forgetting during Parameter-Efficient
Fine-Tuning.* arXiv:2510.13003.
<https://arxiv.org/abs/2510.13003>

Constrains learned updates to protect dominant singular directions.
Relevant to constrained synthesis and capacity management. Algebraic
protection of weight subspaces does not itself guarantee preservation
of unrelated model behavior in deployment.

## 8. Research tools and reference implementations

These are projects, not necessarily peer-reviewed scientific evidence.

### demiurge2026

Aero-by-AI (2026). *Demiurge: Runtime Manipulation System for Language
Models.* Open-source project.
<https://github.com/Aero-by-AI/demiurge>

Related instrumentation: runtime editing, component-level interventions,
debugging and reversible experiments. Useful source of ideas for
discovery and intervention instruments. Claims about demonstrated
capabilities need independent verification before citation as evidence.

### aivudu2026

Steele, C. (2026). *Aivudu.* Open-source exploratory research project.
Repository URL and release identifier to be confirmed before submission.

For formal publication, cite an immutable tagged release or commit and
the specific report, assay and artifact hashes supporting each claim.
Keep the project's evidence separate from external prior art.

## Maintenance

When adding a reference, record:

- Stable key, authors, year, exact title and primary-source link.
- Publication status: peer-reviewed, preprint, research post, standard,
  book, software or other.
- The actual finding or method, and the question it bears on.
- Where the overlap with Aivudu ends.
- Whether the relevant evidence was read in full or only the abstract
  and excerpts were consulted.

The current entries consolidate the 29 December dynamical thesis and
subsequent research searches. Several recent papers have been assessed
from abstracts or selected passages only. Titles and links have been
checked against available primary sources or author pages, except the
repository identifier flagged above; publication
metadata should be refreshed before submission. No exhaustive novelty
search or independent reproduction was performed.

Useful next reading: Mohapatra and Bassett, Kocabay, JuntaLearner,
Perturbation Probing, Skifstad et al., Miro Lopez-Feliu and Ozbayoglu,
WeightCode and Forecasting Side Effects of Activation Steering.

Do not cite this bibliography as evidence. Cite the underlying work.
