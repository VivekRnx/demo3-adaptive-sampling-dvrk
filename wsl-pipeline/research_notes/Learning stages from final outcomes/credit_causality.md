# Terminal outcome credit and causal milestones

## What existing methods are closest to discovering crucial steps from final outcomes?

### Takeaway
There is strong prior art. Align-RUDDER explicitly discovers subgoals without intermediate task rewards; VACERL even has a predefined top-M crucial-step selection parameter. Neither guarantees exactly K universally necessary, ordered robotic stages.

### Cited Findings
- **RUDDER (NeurIPS 2019)** predicts episode return from state-action sequences and redistributes reward using contributions, including changes in consecutive return predictions. Its theory concerns return-equivalent reward redistribution, not identifying a fixed number of semantic stages. No exact-K mechanism is the central method. [Paper](https://proceedings.neurips.cc/paper/2019/hash/16105fb9cc614fc29e1bda00dab60d41-Abstract.html), [author explanation](https://ml-jku.github.io/rudder/).
- **Align-RUDDER (ICML 2022)** uses multiple sequence alignment of high-return demonstrations to construct a profile for reward redistribution. In Minecraft ObtainDiamond, it explicitly discards intermediate challenge rewards and gives only diamond reward. Profile positions whose mean redistributed reward exceeds a threshold become subgoals; intervening demonstration sections train BC/PPO subagents. Ten shortest successful demonstrations were aligned; inputs include images and inventory changes clustered into events. Count is threshold-derived, not a requested K. Assumes demonstrations share an underlying strategy. Strong terminal-only feedback precedent, but structured inventory observations aid it. [Paper, Sec 3 and Minecraft implementation pp 5–6](https://proceedings.mlr.press/v162/patil22a/patil22a.pdf).
- **VACERL / Variable-Agnostic Causal Exploration for Reinforcement Learning (ECML-PKDD 2024)** learns crucial observation-action steps without specifying environmental causal variables. It first requires a buffer of successful trajectories. A Transformer predicts their final observation-action pair from earlier pairs; attention ranks candidate steps. The **top-M** distinct steps form a crucial set, using similarity grouping for continuous states. It learns a graph among candidates, extracts goal ancestors, then shapes intrinsic rewards or uses nodes as HRL subgoals. Thus M gives an explicit count control over candidates, but pruning/branching does not establish exactly M linear stages. This is exceptionally close conceptual prior work. [Paper Sec 3.2](https://arxiv.org/html/2407.12437v1), [official author page](https://thaihungle.github.io/publications/2024-05-28-VARCEL), [code](https://github.com/mhngu23/Variable-Agnostic-Causal-Exploration-for-Reinforcement-Learning-VACERL).
- **HRC / Hierarchical Reinforcement Learning with Targeted Causal Interventions (2025)** learns causal dependencies and prioritizes interventions by impact on final success. However, it assumes observed disentangled environment variables and resource-based candidate subgoals; main analysis assumes achievement persists. It discovers relationships among candidates rather than raw-image semantic predicates. [Paper Sec 3–4](https://arxiv.org/html/2507.04373v1).
- **ISA / Induction and Exploitation of Subgoal Automata (JAIR 2021; AAAI 2020 precursor)** learns automata from high-level event traces, with success and failure terminal states. It seeks a minimum-state automaton, and requires propositional high-level events; this is not end-to-end discovery of those events from pixels or a chosen K stages. [Paper abstract](https://arxiv.org/abs/2009.03855).
- **Hindsight Credit Assignment (NeurIPS 2019)** assigns credit based on how likely actions were to lead to observed future outcomes. It is a credit-estimation tool, not an ordered K-stage learner. [Paper](https://papers.nips.cc/paper/2019/hash/195f15384c2a79cedf293e4a847ce85c-Abstract.html).
- **COCOA / Would I have gotten that reward? (NeurIPS 2023)** asks whether reward would still have occurred under another action. Its counterfactual contribution analysis addresses spurious action contributions and uses rewards/learned rewarding-object representations. Relevant to validating “crucial,” not a fixed-K decomposition method. [Paper](https://papers.nips.cc/paper/2023/hash/d8bd445c2abe1343cce0e14b361b2fb3-Abstract-Conference.html).

### Inferences
- Do not claim the general idea is novel. More defensible contribution: fixed-budget ordered stage discovery from terminal outcomes integrated with a latent world-model planner, plus explicit next-stage reachability and intervention validation.
- VACERL deserves prominent comparison, especially since user explicitly wants a predefined number. Explain candidates versus final useful stages carefully.
- RUDDER-like differences are useful candidate-event scores, but top K isolated peaks may be redundant or adjacent; temporal spacing and shared cross-trajectory semantics need additional constraints.

### Gaps
- This branch did not verify an existing method satisfying every requirement simultaneously: exactly K global ordered stages, only terminal labels, raw visual manipulation, robust causal necessity, and online world-model RL.
- Avoid “first ever” assertions. Survey supports close antecedents and a possible combination, not exhaustive novelty certification.

## What does only final success or failure actually permit?

### Takeaway
Terminal labels can supervise learning if complete trajectories are available. They cannot uniquely determine the true intermediate causal structure in general.

### Cited Findings
- Align-RUDDER uses complete demonstrations and their returns, not isolated outcome bits. VACERL uses observation-action sequences of successes. Both need informative trajectories. [Align-RUDDER](https://proceedings.mlr.press/v162/patil22a), [VACERL](https://arxiv.org/abs/2407.12437).
- HRC operationalizes causal influence using interventions; its formal candidate-goal definitions and access assumptions are stronger than passive success/failure video data. [HRC Sec 3](https://arxiv.org/html/2507.04373v1).
- COCOA distinguishes true influence on reward from spurious contribution estimates associated with rewarding states. [COCOA](https://papers.nips.cc/paper/2023/hash/d8bd445c2abe1343cce0e14b361b2fb3-Abstract-Conference.html).

### Inferences
- Clarify data as D={(o_0,a_0,...,o_T,y)}, y in {0,1}, not just a list of y values. A list of terminal bits without trajectories cannot locate intermediate states.
- Successful and failed trajectories offer contrastive evidence; successes alone can reveal common structure but cannot prove a shared event was necessary. If all runs fail, outcome classification lacks positive evidence; exploration, demonstrations, resets or other priors must supply it.
- A stage can predict success merely because it correlates with a strong controller, time elapsed, camera artifact or favorable initial condition. Prediction P(Y=1|event) is different from changing success by making/preventing that event.
- Observationally identical data can support different decompositions. If only two genuine bottlenecks exist, requiring five outputs can force arbitrary subdivisions. K should be a modeling budget, not a claim that nature contains K exact stages.
- In continuous robotics, define checkpoints as regions/learned predicates in state/history space, rather than exact timestamped frames or a single coordinate.
- Strict monotonic ordering may be unsuitable when a robot drops/regrasps objects or uses multiple valid strategies; progress memory should distinguish “ever reached” from currently valid physical prerequisite.

### Gaps
- No passive terminal-only method can be promised to recover universally necessary causes without environment/data assumptions. Frame this as an identifiability limitation, not failure of a particular algorithm.

## What is a practical fixed K extension for this DEMO3 project?

### Takeaway
Proposed synthesis: learn K shared ordered milestone predicates using terminal prediction plus temporal/reachability constraints, validate them with controlled rollouts, then use them for stage-aware world-model learning. This is a proposal, not a reproduced published algorithm.

### Cited Findings
- Motivation comes from Align-RUDDER's outcome-to-event redistribution, VACERL's top-M candidate discovery and causal graph, and HRC/COCOA's intervention/contribution perspective. [Align-RUDDER](https://proceedings.mlr.press/v162/patil22a), [VACERL](https://arxiv.org/abs/2407.12437), [HRC](https://arxiv.org/abs/2507.04373), [COCOA](https://papers.nips.cc/paper/2023/hash/d8bd445c2abe1343cce0e14b361b2fb3-Abstract-Conference.html).

### Inferences
1. First fix the count convention: K stages means K segments with K-1 internal boundaries; K intermediate checkpoints plus final success means K+1 stages. User likely wants the latter but make convention explicit.
2. Record full successful/failed rollouts, including early failures and diverse starting conditions. For a proof of concept use simulator numerical states before images, so visual representation failure does not obscure stage learning.
3. Train a terminal success predictor using a causal prefix encoder. Extract candidate changes in prediction, while preventing time/index or final-frame leakage.
4. Fit K shared milestone slots/predicates or an ordered latent-state model. Successful trajectories traverse them in order; failures may stop, skip, regress, or branch rather than being forced through all stages. Enforce minimum temporal separation, distinctness and cross-trajectory consistency, not equal-duration chopping.
5. Add next-milestone reachability prediction P(reach g_{i+1} within H | current latent state, stage i, continuation policy). Labels come from learned predicate hits in held-out trajectories; this circularity requires alternating fitting, stable target models and anti-collapse constraints. This estimates policy-dependent reachability, not intrinsic causal necessity.
6. Compare chosen candidates against nearby matched states: resume simulator rollouts before/after milestones under the same continuation policy; perturb/remove a prerequisite where physically valid. Evaluate change in next-stage/final success. Resetting to a later state alone mixes all physical changes and does not establish isolated causality.
7. Initially freeze discovered predicates and integrate into DEMO3 as pseudo-stage indicators, replacing hand-coded grasp/success intermediate indicators. Retain actual final success as objective; avoid reward loops from repeated checkpoint crossings. If updating stages online, version/relabel replay data so stage identities do not silently drift.
8. Baselines: terminal-only TD-MPC2; original human-stage DEMO3; equal-time K segmentation; return-prediction peaks; CompILE/other temporal learner if suitable; VACERL-style discovery; learned K without transition objective; learned K with transition objective. Evaluate final success and interaction count, not just attractive segmentation images.
9. Tests for checkpoint quality: held-out next-stage probability calibration; downstream success after matched resets; stability across seeds/initial positions; coverage of different successful strategies; performance sweep K=3,4,5. Use privileged simulator predicates only for evaluation if claiming terminal-only training.

### Gaps
- No implementation or training changes were made. Architecture/objective weights and data quantity remain empirical design choices.
- Sparse terminal reward makes discovering the first successes a separate hard problem. The current dense expert can seed demonstrations, but the resulting system must disclose that extra source of successful experience.
