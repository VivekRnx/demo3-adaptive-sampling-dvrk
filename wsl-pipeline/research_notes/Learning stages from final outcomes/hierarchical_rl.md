# Hierarchical reinforcement learning and crucial subgoal discovery

## Can stages be learned from terminal outcomes without stage labels?

### Takeaway
Yes: automatic subgoal discovery and skill chaining have direct precedents. The strongest historical matches learn from observed trajectories and success events, but do not establish that exactly K universally necessary ordered stages can be identified from binary outcomes.

### Cited Findings
- **McGovern and Barto, ICML 2001, Automatic Discovery of Subgoals in Reinforcement Learning using Diverse Density.** Treats complete trajectories as bags and observations as unlabeled instances; successful trajectories are positive bags and unsuccessful ones negative bags. It mines observational bottlenecks and creates options to reach them. No manually labeled intermediate stages are required. The original demonstrations are gridworlds, and one experimental setup limits creation to one option. Important limitations explicitly acknowledged: initial overall successes must already occur, and failed trajectories containing genuinely useful intermediate states violate the negative-bag assumption. Therefore this is especially relevant prior art for binary-outcome subgoal mining, but the simplistic contrast between successful and failed states is unsafe for a robot that grasps correctly then fails placement. [Primary paper](https://mcgovern-fagg.org/idea_html/pubs/mcgovern_barto_icml2001.pdf)
- **Konidaris and Barto, NeurIPS 2009, Skill Discovery in Continuous Reinforcement Learning Domains using Skill Chaining.** Builds backward from a final goal event. Learns where a skill can reliably start; the previous skill targets that learned initiation region. The initial target list can contain only the final task event. The paper explicitly says it does not provide formal guarantees; its Pinball experiments include action costs alongside final reward. Skills may be skipped by the high-level policy, and trees handle multiple solutions. [Primary paper](https://proceedings.neurips.cc/paper_files/paper/2009/file/e0cf1f47118daebc5b16269099ad7347-Paper.pdf)
- **Bagaria and Konidaris, ICLR 2020, Option Discovery using Deep Skill Chaining (DSC).** Deep policies extend skill chaining to continuous domains. A learned skill terminates in its successor's learned initiation set. Original sparse experiments use final goal reward and step penalty, with no hand-specified semantic intermediate rewards; internal subgoal rewards are generated from learned conditions. The original implementation learns initiation classifiers over selected state dimensions, an important additional human choice. Goal encounters are needed to initialize backward chaining. The number of skills normally grows until the starting state is covered; an ablation caps the number, which does not enforce exactly K distinct mandatory stages. [Author-hosted paper, workshop version](https://cs.brown.edu/people/gdk/pubs/dsc_deeprl_ws.pdf)
- The authors' DSC project gives a particularly clear example: final reward is earned only after picking up a key and reaching a lock, with no extrinsic reward for the key. Learned initiation classifiers discover that the final skill requires the key. It explains classifier training using states from successful and failed executions of the learned options. These are internally obtained option-outcome labels, not human-annotated stages. [Official project](https://sites.google.com/g.hmc.edu/dsc)

### Inferences
- The closest conceptual fit to “a checkpoint establishes whether the next stage can succeed” is a learned initiation/readiness region, as used in skill chaining. It models competence relative to a particular successor policy and time budget, rather than proving a state is necessary for every possible successful policy.
- One can adapt a chain to K stage slots, but fixing chain length changes the optimization problem and is not evidence that the task naturally has K essential stages. Mark this as a proposed implementation choice.

### Gaps
- No primary source examined here demonstrates the full combination: exactly K ordered meaningful stages, learned solely from terminal binary labels plus pixels/actions, with proven causal necessity and reliable next-stage completion in DEMO3 assembly.
- The original DSC source available directly was the author-hosted 2019 workshop version; the official project identifies its ICLR 2020 publication. OpenReview required browser verification. Do not attach unverified exact final-version claims.

## Does selecting the number of options solve the fixed K requirement?

### Takeaway
Selecting K options is already standard in some algorithms, but K reusable behaviors differ from K ordered critical checkpoints.

### Cited Findings
- **Bacon, Harb, and Precup, AAAI 2017, The Option-Critic Architecture** (2016 preprint) explicitly requires specifying only the number of desired options. It learns intra-option policies, termination functions, and the policy over options without additional subgoals, intermediate rewards, or demonstrations. The experiments include discrete and continuous tasks. This directly supports fixing the number of learned behavioral modules, but its general architecture does not impose one-pass ordered execution or certify semantic bottlenecks. [Primary paper](https://arxiv.org/html/1609.05140)
- **Levy et al., ICLR 2019, Learning Multi-Level Hierarchies with Hindsight (HAC).** Learns nested goal-conditioned policies and subgoal states; hindsight action and goal relabeling stabilize learning, while subgoal testing penalizes proposals that lower-level policies cannot achieve. A three-level hierarchy is a nesting depth, not three sequential task stages. It assumes state/goal representations that permit testing whether proposed and hindsight goals were reached, which is more structure than an opaque binary terminal label. [Primary paper](https://arxiv.org/html/1712.00948v5)
- **Eysenbach et al., ICLR 2019, Diversity is All You Need (DIAYN).** Discovers diverse skills without task rewards using an information-theoretic maximum-entropy objective. Such skills can be combined for downstream sparse-reward tasks. This supports reward-free pretraining, but task-independent diversity alone does not select checkpoints crucial to a particular success event. [Primary abstract](https://arxiv.org/abs/1802.06070)

### Inferences
- A high-level policy with K options could reuse one option, skip others, or discover overlapping behaviors; an ordered latent stage model needs additional constraints if the desired result is exactly K successive task phases.
- If intermediate goals are learned, automatically generated internal rewards are compatible with the user's lack of human intermediate labels. They should not be described as an algorithm requiring zero intermediate training signals whatsoever.

### Gaps
- Option-Critic alone is not evidence of successful learning from rare final rewards in complex pixel manipulation; the objective permits sparse rewards but exploration remains difficult.

## What does newer bottleneck work contribute and what guarantees apply?

### Takeaway
Modern offline RL can identify bottleneck states and route through them. Its assumptions concern data coverage and transition structure, not unique recovery of K causal stages from arbitrary outcome-labeled videos.

### Cited Findings
- **Liang et al., ICML 2026, Bottleneck-Guided Spectral Subgoals For Offline Goal-Conditioned RL (BASS).** Applies Laplacian spectral clustering to offline transitions, finds boundary-crossing states as keypoint candidates, and constructs a directed keypoint reachability graph. A low-level controller handles transitions between keypoints. The primary proceedings page reports navigation and manipulation evaluations, including Franka-Kitchen. The theory supports approximately optimal bottleneck subgoals under a metastable decomposition assumption; it is not an unconditional guarantee of causal necessity or stage success. [Official proceedings](https://proceedings.mlr.press/v306/liang26r.html)
- The DSC authors describe a compositional construction: if every learned skill successfully executes and reaches its successor's initiation region, the resulting chain reaches the goal. This conditional compatibility is weaker than guaranteeing each estimated initiation set or controller succeeds in a stochastic robot environment. [Official project](https://sites.google.com/g.hmc.edu/dsc)

### Inferences
- A practical experimental target is to discover K ordered readiness regions and measure successor-policy success probability from each region, on held-out rollouts. This is operational and testable; “exact causal checkpoints” is a stronger claim requiring interventions, multiple policies, and comparison of alternative routes.
- A graph may represent multiple valid routes more faithfully than forcing all successful behavior into a single chain. A stage should generally be a set of physically comparable states, not an exact frame or timestamp.

### Gaps
- The BASS PDF could not be fetched through the primary proceedings PDF link (unsupported content type). Its exact clustering-count settings were not verified; do not claim that setting its K returns K ordered task stages.
- Causal necessity cannot be concluded from the observational association and learned reachability constructions reviewed here. No formal identifiability theorem for the user's complete setup was verified.
