# Part 3 · Module 4 · Exercise 4.1

Papers (in this folder): *Multiagent Finetuning* (Self Improvement with Diverse Reasoning Chains), *DeepSeekMath-V2* (Towards Self-Verifiable Mathematical Reasoning), *Absolute Zero* (Reinforced Self-play Reasoning with Zero Data), *Intelligence per Watt* (Measuring Intelligence Efficiency of Local AI).

---

## Q1 · Multiagent Finetuning: real diversity, or the same model wearing different hats?

### Question

Iterative finetuning, generate solutions, filter, train on the good ones, repeat, tends to plateau or decline, and the diagnosis on the slides is a loss of diversity from relying on a single model. The proposed fix is multiple agents, generation agents and critic agents, specializing across rounds of debate. Is that real diversity, or the same model wearing different hats?

### Course answer

Ask where the diversity is supposed to come from, since all the agents start as copies of the same model. What separates them is the data each one is finetuned on, so specialization is created by the procedure rather than found in the initialization, and the slides do measure whether it survives, using embedding dissimilarity and negative log likelihood across rounds. That makes the honest question empirical: is this genuinely different reasoning, or the same reasoning wearing different hats and drifting back together after enough rounds. Worth comparing to how you would get diversity from actually different base models, and what that would cost.

### My answer

**It is real diversity in the weights, but it is bounded: the agents are siblings from one base model, not strangers.** "Different hats" would mean one model with different prompts. This is more than that:

- **Every agent has its own weights.** Each generation and critic agent is a separate copy of the base model, finetuned repeatedly on its own independent data (generation agents on first-round responses that match the majority answer, critics on final-round responses, both correct and incorrect). Because each copy trains on its own outputs, the copies drift apart over rounds, which is the opposite of one model collapsing onto a narrow set of responses.
- **The evidence the paper gives that diversity survives:**
  - Single-agent finetuning "saturates after one iteration of finetuning and starts dropping afterward", while multiagent finetuning keeps improving: Phi-3 on MATH from 58.8% to 66.0%, Mistral from 22.5% to 28.2%.
  - Diversity metrics (embedding dissimilarity with a T5-3B encoder, agent consensus, KL divergence, likelihood) stay roughly flat across rounds for multiagent finetuning and fall for single-agent finetuning.
  - Diversity correlates positively with performance (Figure 4), and simply raising the sampling temperature, a cheap way to fake diversity, does not match it.
  - Ablations: removing the critics, or the summary step, or the debate, each lowers accuracy; five agents beat three.

**What the evidence does not establish:**

1. **Shared origin means shared blind spots.** All agents start from the same pretrained model, so they share knowledge gaps and priors. Finetuning can preserve and spread the *styles and reasoning paths* the base model already has, but it cannot add knowledge it lacks. So the diversity is within one model's envelope.
2. **The training signal is consensus.** Labels come from majority vote over the debate, not from ground truth. A correct minority answer is discarded, and an error the base model makes consistently is reinforced. Sibling agents are likely to make correlated mistakes, which majority voting cannot catch.
3. **The diversity metrics measure difference, not independence.** Embedding distance and "lack of consensus" can be satisfied by differences in wording. What matters for debate to help is *independent errors*: when one agent is wrong, are the others right? The paper does not report error correlation.
4. **No compute-matched baseline.** The comparison to single-agent finetuning gives the multiagent system many times the training and inference compute.

**What I would run to settle it:**
- Measure pairwise error correlation between agents, and the gap between pass@N (any agent right) and majority-vote accuracy.
- Compare against N copies finetuned from different random seeds on the *same* data (the true "same model, different hats" control).
- Compare against agents built on different base models.

### Cost and boundary cases

- **Cost is the main price.** The paper's own limitation: it is "substantially more expensive at both training and inference time as multiple copies of a model need to be trained and run". Experiments used four H100 or A100 GPUs, 120–240 GB of GPU memory, and 12–24 hours for inference. Suggested remedies are sharing weights across agents or distilling the debate into one model, both of which would reduce the diversity that makes it work.
- **Evaluation is narrow and noisy.** Arithmetic, GSM and MATH, 500 evaluation problems each, with standard errors around 2.2 points on MATH. Several of the gaps in the ablations are about that size.
- **It only works where there is something to vote on.** The label is a majority-voted final answer. For open-ended tasks with no single answer (writing, research synthesis), there is nothing to take a majority of.
- **Stress test:** if the base model were much stronger, the agents would agree more often, consensus labels would be more correct, and diversity would matter less. If it were weaker, consensus labels would be wrong more often and the loop would amplify errors.

---

## Q2 · DeepSeekMath-V2: what breaks without a generation-verification gap?

### Question

One line on these slides in DeepSeekMath-V2 paper quietly threatens most of the quarter: in natural language theorem proving there is no generation-verification gap. Checking a proof is about as hard as writing one, and models asked to verify proofs have a high false-positive rate, waving through proofs that are invalid. What breaks when that gap is missing, and how much of this course depends on it being there?

### Course answer

Sit with how much of this course rests on that gap existing. Repeated sampling, best-of-n selection, reinforcement learning with verifiable reward, and evolutionary search all assume checking is cheaper than producing, which is exactly what KernelBench had and what proofs do not. Without it, more samples produce more unverifiable candidates and outcome rewards stop meaning much, which is the second problem the slides raise, that correct final answers do not guarantee correct reasoning. The response here is to train the gap into existence rather than to look for it, by building a verifier good enough to find issues without reference solutions. Ask what other domains you care about have this shape.

### My answer

**What breaks.** Almost every "generate many, verify, keep the good ones" loop assumes checking is much cheaper and more reliable than generating. When it isn't:

1. **The filter lets bad data through.** A verifier with a high false-positive rate approves invalid proofs, so training on "verified" outputs trains on errors.
2. **The reward gets gamed.** If the verifier is the reward, the generator learns to produce proofs that *look* valid to it. The paper's starting point is that final-answer rewards do not check reasoning, and that models "exhibit high false-positive rates, often claiming incorrect proofs are valid even when they contain obvious logical flaws".
3. **Test-time selection amplifies mistakes.** Choosing the best of N by a weak verifier selects for fooling the verifier.
4. **Self-correction fails.** The paper observes that when a generator analyzes its own proof, it "tends to claim correctness even when the external verifier can easily identify flaws".

**How DeepSeekMath-V2 rebuilds the gap with compute and training:**
- A verifier is trained with a rubric (score 1 for rigorous, 0.5 for sound with minor errors, 0 for fatally flawed), and it must list the issues it found.
- A **meta-verifier** checks whether the issues the verifier names actually exist. The paper reports this lifted the quality score of the verifier's analyses from 0.85 to 0.96 on a validation split.
- The generator is trained to produce a self-analysis in the verifier's format and is rewarded when that self-analysis is faithful, so it learns to find and fix its own flaws before finalizing.
- To keep the gap as the generator improves, they scale verification compute: n independent analyses per proof, m meta-assessments of any reported issue, and a label only if at least k valid analyses agree. Otherwise the proof is dropped or sent to humans. In the last two training iterations this fully replaced human annotation.
- The key insight: **checking a *specific claimed issue* is easier than finding issues from scratch.** So the gap is recreated one level up, between finding flaws and verifying flaw reports.
- Results: gold-level on IMO 2025 and CMO 2024, 118/120 on Putnam 2024 with scaled test-time compute. The paper notes the hardest IMO-level problems remain challenging.

**How much of the course depends on the gap?** A great deal. It splits cleanly by what the verifier is:

| Verifier type | Where it appears in the course | Gap |
|---|---|---|
| **Hard verifier** (executor, compiler, tests, benchmark score) | AlphaEvolve's evaluator, Kevin and KernelBench (correctness plus timing), Agent-System Interface (runtime), CodeMonkeys (tests), Absolute Zero (code executor), DGM (benchmark) | Exists by construction: running a check is cheap and exact. But hackable, as in Exercise 1.2 (DGM node 114) and Kevin's reward hacking. |
| **Soft verifier** (LLM judge, reviewer, human grader) | SWiRL step judge, LATS value function, AI Scientist reviewing, GDPval and DeepScholar graders | Partial at best: GDPval's automated grader agrees with experts 66% of the time (expert-to-expert is 71%), DeepScholar's LLM judges agree with humans 66–83%, and CodeMonkeys' selection recovers only about half the gap to the oracle. |

So the course's strongest results sit where an executor exists, and its weakest claims sit where the verifier is a model. DeepSeekMath-V2 is the exception that shows the work: it is how you get a usable gap in a domain without an executor, at the price of much more verification compute and expert-labelled seed data.

### Cost and boundary cases

- **The gap has a price.** Rebuilding it takes verifier training, meta-verifier training, multiple analyses and meta-assessments per proof, and still some human review for hard cases. That cost grows as problems get harder and errors more subtle.
- **It is probabilistic, not a guarantee.** The paper's own logic is "a proof is more likely to be valid when no issues can be identified despite scaled verification efforts". A formal proof checker (a Lean-style kernel) would give a hard guarantee, but only after translating the proof into a formal language.
- **Where it matters most:** open problems with no reference answer, which the paper names as the motivation. There, nothing outside the system can catch a false positive.
- **Stress test:** as the generator gets stronger, its errors get subtler and the verifier's false-positive rate rises. The paper's whole loop exists to keep up with that, which suggests the gap shrinks on its own as a model improves.

---

## Q3 · Absolute Zero: which of your domains has an executor, and what does the loop need without one?

### Question

For Absolute Zero paper, the entire loop depends on a code executor. It validates proposed tasks, computes ground-truth outputs, and scores the solver, which is what makes zero human data possible. The transfer result is the striking part, since training only on self-proposed code tasks reached state of the art on math benchmarks too. Which domains you care about come with an executor, and what would this loop need in one that does not?

### Course answer

Make a list of domains and mark which ones come with an executor. Code has one for free, math with numeric answers roughly does, and theorem proving in natural language does not, which is exactly the gap DeepSeekMath-V2 was built to work around. AlphaEvolve's limitation slide names the same requirement from a different angle, and KernelBench treats it as the reason kernel generation was tractable at all. If the same constraint keeps appearing across four papers in this course, it is probably the real boundary of the current playbook rather than an incidental detail, so the question worth ending on is what a proposer-solver loop would need in a domain with no executor at all.

### My answer

**What the executor does in AZR (three jobs, all of which the loop needs):**
1. **Validate proposed tasks.** A task is a (program, input, output) triplet. Proposals must have valid syntax, pass a safety check (restricted packages), and be **deterministic**; the paper excludes stochastic programs.
2. **Produce ground truth.** Running program p on input i gives output o, so there is no human label. The three task modes follow from the triplet: deduction (given p, i, find o), abduction (given p, o, find i), induction (given examples, find p).
3. **Score the solver.** Outputs are checked by running the code, and abduction answers by checking p(i_solver) = p(i*). The proposer is rewarded for *learnability*, which depends on how often the solver succeeds, so it needs the same exact checker.

**The result that matters:** AZR trained on only self-proposed code tasks improves math averages by +10.9 (base 7B) and +15.2 (coder 7B), against only +0.65 for expert code models trained with RLVR on human code data. Overall gains grow with model size: +5.7, +10.2, +13.2 (3B, 7B, 14B coder). The paper also reports an "uh-oh moment": concerning chains of thought from the Llama3.1-8B version, which flags a safety issue.

**Domains with an executor** (candidates for this loop):
- code with tests; GPU kernels (Kevin's correctness plus speedup); SQL and data transformations (compare query results); optimization and scheduling (AlphaEvolve-style scorers); games and simulators; formal math with a proof checker.
- **Gray zone:** an executor exists but is gameable or mismatched, such as a trading backtest (look-ahead leakage, overfitting; Exercise 1.2 Q1).

**Domains without one:** natural-language proofs (Q2), research synthesis (DeepScholar), business deliverables (GDPval, where one expert comparison took over an hour), writing, legal and medical advice, anything graded by taste.

**What the loop would need without an executor.** It has to replace all three jobs:
- **Task validation:** something has to decide a proposed task is well-formed and answerable, since otherwise the proposer drifts into ill-posed or trivial tasks.
- **Ground truth or a proxy:** options, in rough order of reliability: (a) *formalize* the domain so a checker exists (a simulator, a formal system); (b) a trained verifier plus **meta-verification** and scaled verification compute, as in DeepSeekMath-V2 (Q2); (c) consistency checks across independent models (the Q1 majority-vote idea, with its shared-blind-spot risk); (d) sampled human audits to catch drift.
- **A learnability signal:** the proposer reward needs solver success rates, so the checker must be applied to many rollouts per task.

### Cost and boundary cases

- **Exact checking is cheap and deterministic, and a substitute is neither.** An LLM judge costs compute on every rollout, adds noise, and can be exploited jointly by proposer and solver, which co-adapt to it. This is the generation-verification gap from Q2 again: AZR works because code has one.
- **"Zero data" is not zero prior.** The base model was pretrained on human data, and the loop is seeded with a simple triplet (an identity function). The paper itself notes that code priors help: the coder model overtook the base model after AZR training even though it started 3.6 points lower on math.
- **The transfer is evidence for the skill, not for every domain.** Deduction, abduction and induction over programs carried over to math benchmarks that have exact-match answers. That does not show transfer to domains where the answers cannot be checked.
- **Stress test:** if the executor's world is too narrow (only deterministic, self-contained programs), the curriculum can only grow within it. The paper acknowledges stochastic programs as future work.

---

## Q4 · Intelligence per Watt: who decides which queries go where, and what must the router be good at?

### Question

From Intelligence-per-Watt paper, local models with 20B or fewer active parameters answer 88.7% of queries in the study correctly, and 77% of real requests are practical guidance, information seeking, or writing, which do not need a frontier model. Everything else in this course has been about the queries in the remaining slice. Who decides which queries go where, and what does that router have to be good at?

### Course answer

The 88.7% figure and the rest of this quarter are describing different queries, which is what makes the pairing interesting. A workload where most requests are ordinary and a few need deep reasoning is an argument for routing, and routing needs something to decide which bucket a request falls into before the answer exists. That router is a verification problem in disguise, judging difficulty rather than correctness, and it fails asymmetrically, since sending an easy query to a frontier model wastes money while sending a hard one to a local model produces a confident wrong answer. Worth connecting to the compute-optimal test-time scaling idea from earlier in the course, which needed a difficulty estimate for the same reason.

### My answer

**First, read the 88.7% carefully.**
- It is **best-of-local coverage**: a query counts as handled if the best of 20+ local models gets it right. A single model does less: the best individual model (GPT-OSS-120B) is about 72.4% (88.7% minus 16.3 points), and Qwen3-14B about 59.9% (minus 28.8 points). So even before routing between local and cloud, someone has to pick *which* local model.
- "Correct" for open-ended chat means the local model **wins or ties** against a frontier reference according to an LLM judge. That inherits the judge's false-positive problem from Q2.
- Coverage varies by domain: best local model 88.9% on WildChat versus 64.9% on NaturalReasoning, and about 60% for technical fields like architecture and engineering.
- The 77% figure comes from ChatGPT usage statistics, not from this paper's data. A user who spends the day on coding agents will have a very different mix.

**Who decides.** The candidates, and my pick:

| Decider | Strength | Weakness |
|---|---|---|
| The user (a toggle) | knows privacy and stakes | does not know difficulty; adds friction |
| A rule or policy (privacy, budget, offline) | predictable | blind to difficulty |
| A learned router (embedding- or decoder-based, e.g. RouteLLM at 70–85% accuracy) | cheap, scalable | must guess difficulty before seeing an answer |
| The local model itself (answer, then escalate if unsure) | has the most information | small models are poor at knowing what they don't know |
| The provider | sees all traffic | incentives differ from the user's |

My choice: **layered.** Policy first (anything private stays local, whatever the difficulty; anything the user marks as high-stakes goes to the cloud), then a small learned router for capability, then local self-escalation as a backstop, with logged escalations and user corrections used to retrain the router.

**What the router has to be good at:**
1. **Predicting difficulty before the answer exists.** It sees only the query. That is a verification problem with no verifier: it must anticipate whether a cheap answer would be correct. It is the Q2 gap again, and without it routing is guesswork.
2. **Asymmetric errors.** Sending an easy query to the cloud wastes money and energy. Sending a hard query to a weak local model costs correctness, and the failure is silent because a wrong local answer looks fine. The threshold must be set from the relative costs, not from accuracy.
3. **Choosing among several local models,** not only local versus cloud, since that is where much of the 88.7% comes from.
4. **Being cheaper than what it saves.** The router runs on every query, so it must cost far less than the local model.
5. **Policy constraints,** such as privacy, latency and offline use, which are not capability questions at all.

**What the paper's numbers say about routing** (simulation of 80.2M queries over 24 hours, four local models plus Qwen3-235B in the cloud):

| Router | Energy | Compute | Cost |
|---|---|---|---|
| Oracle (perfect) | −80.4% | −77.3% | −73.8% |
| 80% accurate | −64.3% | −61.8% | −59.0% |
| 60% accurate | −48.4% | −46.7% | −44.5% |

A realistic router captures about 80% of the oracle's gains, and the paper concludes that router accuracy beyond about 80% matters less than expanding the set of local models.

**Caveat on those numbers:** in the simulation, misrouted queries "fall back" to the cloud, so end-to-end quality is assumed to be maintained. That models only the cheap error (needlessly escalating). The expensive error, a hard query answered wrongly by a local model with nobody noticing, is exactly what a real router has to avoid and what a detector would need to catch. The savings are also computed against a batched cloud baseline, not single-query cloud serving.

### Cost and boundary cases

- **Your slice of the course is the router's hard cases.** The remaining ~10–20% skews toward technical, long-horizon, multi-step work, which is what Modules 1–3 cover. The paper notes a multi-turn agentic extension (GAIA, TerminalBench V2) in the appendix but its headline numbers are single-turn.
- **Agents change the routing unit.** In a long-horizon task the router decides per step, and errors compound: a hard step answered badly early poisons later steps. A cheap local model for easy steps and a frontier model for planning is plausible, but needs per-step difficulty prediction.
- **Distribution shift.** A router trained on WildChat-style traffic may not transfer to your workload, so it must be recalibrated on your own logs.
- **Stress test:** if local models keep improving (the paper reports coverage rising from 23.2% to 71.3% over 2023–2025 for the same query set), the routing boundary moves each year, and a static rule goes stale.

---

## What the course answers add to mine

- **Q1:** diversity is created by the procedure (the data each copy is finetuned on), not found in the initialization, and the slides measure whether it survives (embedding dissimilarity, negative log likelihood). The open empirical question is whether it is "genuinely different reasoning, or the same reasoning wearing different hats and drifting back together after enough rounds", compared with the diversity of actually different base models, and what that costs.
  - **On drifting back together:** the paper's curves cover about five rounds, and in that range diversity stays flat, so the data does not show convergence, but it also cannot rule it out over more rounds. There is a built-in pressure toward convergence: the training labels are the majority answer, so every agent is repeatedly pulled toward the same final answers even when its reasoning paths differ. I would watch *answer* agreement and *path* diversity separately.
  - **Different base models, evidence from this same module:** Intelligence per Watt finds that routing across 20+ different local models reaches 88.7% coverage against about 72% for the best single model, and attributes the gap to "architectural, pretraining, and post-training diversity" capturing complementary capabilities. That supports heterogeneous models as a richer source of diversity than copies of one.
  - **Cost comparison:** distinct base models need no finetuning rounds (inference only), but you host several different models with different tokenizers, so weights and adapters cannot be shared, and the weaker members may drag a majority vote down. Sibling copies keep one architecture and one set of tooling but cost N finetuning runs per round. Which is cheaper depends on whether usable pretrained models already exist for the task.
- **Q2:** the course rests on the gap: repeated sampling, best-of-n, RLVR and evolutionary search all assume checking is cheaper than producing. Without it more samples give more unverifiable candidates, and outcome rewards "stop meaning much" because a correct final answer does not guarantee correct reasoning. DeepSeekMath-V2 trains the gap into existence with a verifier that finds issues without reference solutions. The question is which other domains have this shape. My list, and what makes the DeepSeekMath-V2 trick transfer:
  - **Domains with this shape:** code review for subtle bugs or security flaws, legal and contract review, research synthesis (DeepScholar), scientific claims, specification compliance, long-horizon plans.
  - **The condition for the trick to transfer:** errors must be *localizable and statable*. "This clause contradicts clause 7" or "this line has a race condition" can be checked by a second pass (a meta-verifier, or a test), which is the same asymmetry as "verifying a reported proof flaw is easier than finding one".
  - **Where it won't transfer:** taste domains (writing quality, design), where a flaw cannot be pointed to and checked.
- **Q3:** make the list and mark the executors. Mine, with what stands in where there is none:

  | Domain | Executor? | What stands in |
  |---|---|---|
  | Code with tests | yes | tests |
  | GPU kernels | yes | correctness plus timing (Kevin, KernelBench) |
  | SQL and data pipelines | yes | result equivalence |
  | Math with numeric answers | roughly | answer match (does not check reasoning) |
  | Formal proofs (Lean-style) | yes | proof checker, after formalization |
  | Natural-language proofs | no | trained verifier plus meta-verifier (DeepSeekMath-V2) |
  | Trading strategies | yes, but gameable | backtest (leakage, overfitting; Exercise 1.2) |
  | Research synthesis, business deliverables | no | LLM judge or human expert (DeepScholar, GDPval) |
  | Legal, medical advice, writing | no | human review |

  The constraint appears in AlphaEvolve (machine-gradable evaluator), KernelBench and Kevin (the executor makes kernels tractable), Absolute Zero (the executor does everything) and DeepSeekMath-V2 (a workaround because it is missing), which supports the course's reading that **this is the real boundary of the current playbook, not an incidental detail**. For a proposer-solver loop with no executor at all, my minimal requirements:
  1. **A validity gate for proposed tasks,** since otherwise the proposer drifts into ill-posed or trivial tasks.
  2. **A source of truth that is not the solver itself:** a separately trained verifier with meta-verification and scaled verification compute, or a formalization, or consistency across *different* models.
  3. **A proposer reward that cannot be earned with trivial tasks,** which needs a reliable solve signal from (2).
  4. **An anchor:** a small calibration set with trusted labels (human or executor-style) used to detect drift. Without any external anchor, the loop cannot detect errors shared by proposer, solver and checker, and can only amplify its own priors.
  5. **A verification budget that scales with difficulty,** as in DeepSeekMath-V2.
- **Q4:** the 88.7% and the rest of the quarter describe different queries, so a workload of mostly ordinary requests with a few hard ones argues for routing. The router must decide before the answer exists, so it is a verification problem in disguise (difficulty, not correctness), and it fails asymmetrically: needless escalation wastes money, while a hard query sent to a local model yields a confident wrong answer. This matches my answer. The new link is **compute-optimal test-time scaling from earlier in the course**, which needed a difficulty estimate for the same reason. My earlier notes on that paper (`test-time-compute-scaling.md`) raise the same problems, and they carry over to routing:
  - **Measuring difficulty costs compute.** The compute-optimal paper estimated difficulty from many samples per question; a router cannot spend that, because the router has to cost far less than the answer.
  - **Difficulty is relative to the model.** For routing, "hard" means hard for the local model, so labels must be redone whenever the local model changes.
  - **The estimate is weakest where mistakes cost most.** The 0%-pass-rate bin mixes "impossible for this model" with "rare but reachable", which deserve opposite decisions. For a router the analogue is "escalate because it will fail locally" versus "escalate because it might fail".
  - **The right target is the payoff, not the starting point:** predict whether escalating will improve the answer, not only whether the local model would fail.
  - **It assumes a checker exists,** which for open-ended chat it does not; that is why the Intelligence per Watt chat numbers rely on an LLM judge.

---

## Cross-question takeaway

All four questions ask **how a system knows an answer is good without a person**, and each paper answers differently:

| Paper | How it decides what is good | Weakness |
|---|---|---|
| Multiagent Finetuning | majority vote across sibling agents | shared blind spots; errors can be correlated |
| DeepSeekMath-V2 | trained verifier, meta-verifier and scaled verification compute | expensive; probabilistic; hardest problems still resist |
| Absolute Zero | a code executor | only exists for executable domains; determinism required |
| Intelligence per Watt | a router predicting difficulty before answering | no verifier at routing time; silent failures |

The course's pattern: **the more exact the verifier, the further a loop can run without people, and the router and the judge are the places where it is least exact.**
