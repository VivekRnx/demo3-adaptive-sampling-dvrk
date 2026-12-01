# Learned milestones from trajectories

## Has fixed K ordered stage discovery already been done?

### Takeaway
Yes. The strongest direct precedent found is Paul, van Baar and Roy-Chowdhury, *Learning from Trajectories via Subgoal Discovery* (NeurIPS 2019). It explicitly lets the user set the number of subgoals, learns their definitions from demonstrations, and uses them for RL with terminal-only task rewards. The stronger requirement that these are exactly K causally indispensable checkpoints is not established.

### Cited Findings
- **Paul et al. 2019 — closest match.** Section 3.1 Definition 1 specifies user-selected `ng` state-space partitions. Section 3.2 learns an `ng`-category state-to-subgoal neural predictor: initialize temporal equal partitions, train classifier, then repeatedly relabel with order-constrained dynamic time warping. Algorithm 1 takes expert trajectories; Section 3.1 assumes initial-to-terminal trajectories, and Figure 1 treats the final terminal partition as environment-indicated, not learned. Section 3 uses predicted stages for potential-based reward shaping and a one-class estimator to gate out-of-distribution states. The learned state classifier is usable during new environment interaction. Figure 4 varies K; Figure 7 discovers maze bottlenecks but near-equally spaced navigation partitions elsewhere. Thus fixed K categories are explicit, while causal necessity and mixed success/failure discovery are not demonstrated. [Paper, especially Sections 3.1–3.3, Figures 1, 4, 7](https://papers.neurips.cc/paper_files/paper/2019/file/6f518c31f6baa365f55c38d11cc349d1-Paper.pdf)
- **CompILE — Kipf et al., ICML 2019.** Learns demonstration boundaries and reusable policies without boundary labels. Section 2.2 defines number M as a hyperparameter, but allows empty segments. Its reconstruction/behavioral-cloning objective discovers behavioral chunks; learned skills subsequently support hierarchical RL with sparse rewards. Therefore M is not a guarantee of exactly M distinct, nonempty, success-critical milestones. [Paper, Section 2.2](https://proceedings.mlr.press/v97/kipf19a/kipf19a.pdf)

### Inferences
- The basic idea “choose K, learn ordered stages, use them to improve sparse-reward RL” is established prior art, so should not be presented as novel by itself.
- If the user's data includes successful and failed trajectories, a straightforward baseline could discover partitions from the successful subset as in the 2019 approach and subsequently assess their predictive usefulness on all attempts. That combination is a proposal, not a result established by the cited paper.
- A learned stage is a reusable region/predicate over observations, not a universal exact timestamp or one exact numerical robot state.

### Gaps
- No proof found in these papers of identifiable, causally necessary stages from only endpoint outcomes.
- The 2019 method is expert-trajectory driven; I did not establish a success/failure contrastive objective for discovery. Do not claim it uses failed episodes to identify cruciality.
- A fixed model category count does not prove all categories encode physically distinct prerequisites.

## Which robotics papers learn key states without human stage labels?

### Takeaway
InfoCon and MaxMI are especially relevant robotics precedents. Both discover physically meaningful key states from unannotated demonstrations, with configurable capacity, but neither is an exact match for K indispensable stages identified solely by contrasting terminal success/failure.

### Cited Findings
- **InfoCon — Liu, Luo and Yang, ICLR 2024.** Uses a VQ-VAE codebook and generative/discriminative objectives to partition unannotated state-action demonstrations and identify subgoal/key states. Concept information predicts segment end states, discriminates segment membership and predicts actions. Appendix B.2 sets maximum concept capacity to 10; Appendix A.6 reports fewer activated concepts, varying across tasks. Thus fixed codebook capacity is not an exact K-stage guarantee. Discovery guides later imitation policies, principally CoTPC; this is not endpoint-label-driven RL stage discovery. [Paper, Section 2, Appendices A.6/B.2/C.3](https://arxiv.org/html/2404.10606v1)
- **MaxMI — Zhou and Yang, ECCV 2024.** Finds key physical states from unannotated demonstrations by maximizing mutual information between a candidate state and preceding states. Section 3.3 supplies maximum K concept candidates, adds temporal diversity regularization, then prunes redundant candidates with nonmaximum suppression. Section 3.4 trains a CoTPC imitation policy with discovered key states; experiments include peg insertion and Franka Kitchen. Capacity K can be selected, but post-pruning count may be smaller. The objective measures information/physical constraints rather than success-versus-failure separation or causal necessity. [Paper, Sections 3.1–3.4](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08845.pdf)
- **Tang et al., EMNLP 2018 — cross-domain precedent.** Subgoal Discovery Network learns segmentation/subgoal termination from successful dialogue state trajectories, then supports hierarchical RL. Experiments set maximum concept capacity D=4 and maximum segments S=4. Successful attempts came from a rule-based policy; failed attempts were filtered out. Terminal dialogue outcome is binary, although RL also includes per-turn penalties. These are maximum counts and learned termination events, not exactly K essential milestones. [Paper, Sections 3–4](https://aclanthology.org/D18-1253.pdf)

### Inferences
- For a DEMO3 research extension, Paul et al. is the clearest fixed-count ordered-stage baseline; MaxMI and InfoCon are useful robotics discovery baselines.
- Inferring a partition that reconstructs behavior, identifying a state with high mutual information, and identifying a state necessary for future success are different learning objectives. The user's stronger goal should explicitly test the last property.
- Capacity control and exact number control should be separately reported: K codebook entries, K localized candidate states, K nonempty temporal segments, and K validated prerequisites are four different claims.

### Gaps
- I did not find evidence that InfoCon or MaxMI are trained primarily on success/failure label contrasts; no such claim should be made.
- Demonstration coverage and observability may dominate results when transferring these methods from numerical states to pixels.

## What must an experiment establish beyond segmentation?

### Takeaway
A convincing extension should distinguish predictive milestones from causal prerequisites, allow incomplete failed attempts, and evaluate stages on new episodes. These are methodological recommendations rather than claims that one surveyed method already solves the full user request.

### Cited Findings
- Jain, Sachdeva and Paul, *Enabling Long(er) Horizon Imitation for Manipulation Tasks by Modeling Subgoal Transitions* (CoRL 2025), specifically addresses learned decisions about which subgoal is pursued and when to transition, including autoregressive transition likelihood and transformer cross-attention. This shows stage discovery and online stage-transition recognition are distinct issues. Only its official abstract was reviewed; do not assert exact K or terminal-label-only training for this work. [Official paper page](https://proceedings.mlr.press/v305/jain25b.html)

### Inferences
- Record full observation/action trajectories plus final binary labels. A dataset containing only one binary number per episode and no intermediate trajectory cannot localize where stages occur.
- Do not force failed episodes through all K stages: a failure after grasping may only reach a prefix; otherwise a segmenter invents later milestones.
- Compare learned stages to equal-time bins, random ordered waypoints, and the existing manually defined stages. Measure final success, sample efficiency, and held-out next-stage probability calibration, not merely visually plausible segmentation.
- In simulation, perturb or reset around candidate milestones and run continuation policies. A milestone that merely correlates with successful attempts should not be called causally necessary without intervention or stronger assumptions.
- Multiple valid routes can require a branching graph, not a single shared ordered chain. Arbitrarily demanding K stages can split one event or merge several events; K is a modeling choice.
- Avoid using future observations in the online stage detector. Retrospective trajectory segmentation can use future frames, but deployment needs a detector that uses only available history.

### Gaps
- This scoped search does not establish absence of an exact-match newer method through November 2026. It establishes substantial prior art and clearly verified closest matches, not exhaustive novelty clearance.
- Any proposed synthesis using fixed-K discovery, endpoint supervision, learned stage-transition likelihoods and causal validation should be described as a proposed experiment unless directly supported by further evidence.
