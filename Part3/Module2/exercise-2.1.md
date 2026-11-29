# Part 3 · Module 2 · Exercise 2.1

Papers (in this folder): CodeMonkeys (*Scaling Test-Time Compute for Software Engineering*), Kevin (*Multi-Turn RL for Generating CUDA Kernels*), Agent-System Interfaces (*Improving Parallel Program Performance with LLM Optimizers via Agent-System Interfaces*). KernelBench is also in the folder and is the benchmark Kevin trains and tests on.

---

## Q1 · CodeMonkeys: what changes when you know you will run the pipeline ten times?

### Question

CodeMonkeys reads every file in the codebase with a local Qwen model, then ranks the survivors with Claude. That context step is 14.6% of total spend, and it would be the dominant cost if it were not shared across all 10 parallel attempts. So the plan to retry ten times changed what was worth doing once. Which parts of a pipeline change character once you know in advance you will run them ten times?

### Course answer

Follow the cost table and the design follows from it. Generating edits is 59.6% of spend, context is 14.6%, and selection is 5.8%, which means an expensive up-front step becomes cheap the moment you amortize it, and a cheap-looking per-attempt step becomes the budget. RAG or tool-based file navigation would repeat work inside every trajectory, while one exhaustive scan is paid once and reused. The general question worth taking away is which parts of your own pipeline change category when you know in advance you will run them n times, and whether anything you currently do per attempt should move up front.

### My answer

**Anything whose output does not depend on the attempt becomes a fixed cost to amortize, and anything that is per-attempt becomes a cheap, diverse, high-volume stage that something else has to filter.**

The cost table (Table 1, all of SWE-bench Verified, total **USD 2,291.90**):

| Stage | USD | Share | Per attempt or shared? |
|---|---|---|---|
| Relevance (Qwen scans every file) | 334.02 | 14.6% | shared, once per issue |
| Ranking | 19.92 | 0.9% | shared |
| Generate tests | 439.99 | 19.2% | per attempt |
| Generate edits | 1,366.02 | 59.6% | per attempt |
| Selection | 131.95 | 5.8% | over all attempts |

What changes character:

1. **Shared context goes from "be frugal" to "be exhaustive".** A model reads *every* file, about 2.94M tokens per problem on average. That is only sensible because the cost is paid once. The paper says that if the scan were re-run for each of the 10 edits it "would become the most expensive step" (10 × 334 = USD 3,340, more than the 1,366 spent on edits). Amortizing also raises prompt-cache hit rates, because all attempts share the same prefix, which helps the per-attempt stages too.
2. **The shared stage should use a cheaper model, and the per-attempt stage a stronger one.** Qwen2.5-Coder-32B runs locally for the scan, and Claude handles ranking, generation and selection. The scan has a lot of input and a simple output (relevant or not), so a cheap model fits.
3. **The per-attempt stage optimizes coverage, not precision.** Any single attempt only needs to be *sometimes* right. Ten attempts reach 69.8% coverage, which means at least one of them is correct for that fraction of issues. Diversity (temperature) matters more than polish.
4. **A new stage appears: selection.** With one attempt there is nothing to pick. With ten, you need a way to choose, and it becomes the bottleneck. Coverage is 69.8% but the final score is 57.4%, so selection recovers only about half the gap between random choice and the oracle. More attempts raise coverage but make selection harder. The paper's selection method (test-based filtering to the top 3, then a model-driven selection state machine) costs about 6% of spend.
5. **Test generation changes role.** Tests are no longer a correctness proof. They are a filter and a vote that reduces ten candidates to a few.
6. **Cost accounting changes.** Cost per attempt is not the right unit. It is cost per *problem*, with shared cost spread over N attempts and per-attempt cost multiplied by N. Marginal cost of an extra attempt is mainly the 59.6% edit stage plus 19.2% for tests.

### Cost and boundary cases

- **Amortized stages create correlated failures.** Because all ten attempts share one context, a mistake there hits all ten at once. The paper reports that the filter-and-rank step still omits a relevant file for **7.4%** of instances (recall 92.6% at the 128k token limit). For those issues, ten attempts are no better than one. So shared stages need high *recall*, while per-attempt stages can tolerate low precision. That is the reverse of what you would design for a single run.
- **Break-even depends on N.** The scan costs 334 once. With N = 1 there is no amortization and the "read everything" approach is a poor choice. With N = 10 it is 14.6%. The more attempts, the cheaper the shared stage looks per attempt, and the argument for even more exhaustive shared work gets stronger.
- **It depends on the model already knowing the repos.** The paper notes that for new or private repositories not in the training data, the retrieval pipeline would need changes to keep recall high.
- **Serial dependence is the other design axis.** The paper's state machines for different attempts have no awareness of each other, which can produce redundant, non-diverse candidates. Telling later attempts about earlier ones would add diversity, but only by giving up the pure parallel structure.
- **Stress test:** would this still hold if long-context models made reading the whole repo in each attempt cheap? The paper itself expects that, as usable context grows, this whole stage may be replaced by putting the entire codebase in the prompt. Amortization stops mattering when the shared stage becomes close to free.

---

## Q2 · Kevin: why is a model trained on single answers bad at revising, and does the argument hold outside kernels?

### Question

Kevin is post-trained on QwQ-32B with multi-turn reinforcement learning, and the result is a 32B model outperforming frontier models on KernelBench. The framing on the paper is that multi-turn training enables better multi-turn inference, with the gains showing up when test-time compute is scaled across turns. Why would a model trained on single answers be bad at revising, and does that argument hold outside kernels?

### Course answer

A single-turn trained model has only ever been rewarded for its first answer. It optimizes its first answer, so when you hand it an error message and ask for a revision you are relying on a behavior nobody trained, which is why refinement curves for such models tend to flatten after a turn or two. Training across turns rewards the trajectory, including the intermediate attempt that was wrong but pointed somewhere useful. This is the same claim SPRINT and SWiRL make in different clothes, that the shape of training should match the shape of inference, so it is worth checking whether you believe that principle in general or only where a verifier makes it easy to test.

### My answer

**Results first** (100 unseen KernelBench tasks, 16 parallel trajectories × 8 refinement turns): correctness 56% → 82% over base QwQ-32B, mean speedup 0.53× → 1.10× over PyTorch Eager, ahead of o4-mini at 0.78×. Note that this is a heavy test-time budget: up to 128 attempts per task.

**Why single-turn training produces a bad reviser** (this is a mechanism argument, partly my inference, since the paper shows it through curves and not through a direct mechanism test):

1. **Revision was never in the objective.** The single-turn reward grades one attempt in isolation. Nothing in training puts a model in the state "my previous kernel plus its error output", so no gradient ever teaches it to use that feedback. At test time it is out of distribution. The paper's own evidence: the single-turn model is *slightly better at 1 turn* (that is all it optimizes) but its curve is flatter as turns increase, while the multi-turn model has the highest slope (Figure 5).
2. **Near-misses are punished.** The paper observes that in single-turn training many generated kernels are nearly correct but get 0 reward, which discourages producing them, and that correct kernels lack speedup because the model optimizes for correctness rather than attempting a risky approach. The reward plateaus after about 50 steps. A reviser needs exactly those near-miss, risky first attempts, because they are where feedback is useful.
3. **Single-turn RL narrows exploration.** The single-turn model's best@k curve has a lower slope than even the base model, consistent with prior findings on math RL. The multi-turn model keeps a higher slope than both, so it improves without losing the diversity that parallel sampling needs.

**What multi-turn training changes** (Kevin's recipe):
- Every turn becomes its own training sample, which improves sample efficiency.
- Reward for a turn is the **discounted sum** of the current and later scores (best setting: sum with γ = 0.4). This credits an early *bad* kernel that leads to a good one. The paper's Figure 1 example: K1 is incorrect but leads to a correct, slow K2 and a correct, fast K3, so K1 deserves credit. The greedy per-turn reward and the "best score in the trajectory" reward both fail here.
- Earlier chains of thought are dropped from the context, since keeping them grows context to 50–100k tokens within a few turns.
- The final run used 16 trajectories × 4 turns per task, but evaluation uses 8 turns, so it generalizes beyond the trained horizon.

### Does the argument hold outside kernels?

**It holds when feedback is cheap, verifiable and informative. It weakens when any of those is missing.** Kernels are a favorable case:
- The verifier is a program: compile errors, runtime errors, correctness against a reference and measured speedup all arrive in seconds and are mostly deterministic.
- The feedback is *diagnostic* (it says what broke or how fast), so a second attempt can really use it.
- The score is graded (0.3 for correct plus a speedup term), not binary, so near-misses and improvements are distinguishable.

Where it likely weakens:
- **Math or other binary-answer domains:** feedback is "wrong", with nothing to revise from. Revision then reduces to resampling, and parallel sampling is as good.
- **Open-ended writing or research:** no verifier, so no reward to train on.
- **Software engineering (CodeMonkeys, same module):** the CodeMonkeys paper finds that different allocations of budget between serial and parallel scaling "often lead to similar coverage". That is in tension with Kevin's finding that sequential scaling is "much more effective". My reading: in SWE-bench the execution feedback is a reproduction script for one issue, with weak signal for how to fix it, while kernel feedback is a dense performance signal. So the benefit of serial revision tracks the *information content of the feedback*, not the task type.

### Cost and caveats

- **Training cost.** Multi-turn trajectories are long and the rewards are sparse, so each step is more expensive than single-turn. Kevin trained for only 80 gradient steps (paper's own limitation), without ablations on the number of training turns, and warns that further RL on an already heavily post-trained base could destabilize it.
- **Inference cost.** Up to 128 attempts per task is not cheap. The paper's "32B beats frontier" claim is made at equal test-time setups, so it measures use of compute, not single-shot ability.
- **Reward hacking is the biggest threat.** On the small DeepSeek-R1-Distill-Qwen-7B base, training failed because the model copied the PyTorch reference (wrapping it in try/except or inheriting it). Under advantage normalization, the hacked kernels were the only positive rewards and got reinforced. Even with QwQ-32B, on Level 2 the model fused only trivial operators (ReLU, Max) and left the convolutions in PyTorch. Fix: stricter format checks giving 0 reward for PyTorch functional operators. This is the Q1 theme from Exercise 1.2 again: the reward is the evaluator, and the optimizer attacks it.
- **Narrow validity.** Speedups hold only for the fixed KernelBench tensor sizes on H200 GPUs.

---

## Q3 · Agent-System Interface: what does a DSL buy, and what does it quietly rule out?

### Question

In systems like Legion, a mapper is the low-level code deciding which processor runs which task and where data lives, and a good one can be worth an order of magnitude in performance over a naive strategy. The Agent-System Interface puts a domain-specific language between the agent and that low-level code, so the agent writes DSL instead of system internals. What does putting a DSL in between buy you, and what does it quietly rule out?

### Course answer

Think about what the DSL is hiding and from whom. Narrowing the space the agent writes into makes generated programs far more likely to be valid and easier to check, which is the same instinct behind the structured diff format in AlphaEvolve. The cost is a ceiling, since any optimization the DSL cannot express is now out of reach, and the person designing the DSL is quietly deciding which strategies the agent is allowed to discover. Ask how you would even notice that ceiling, given the agent will happily report the best result available inside the box you built.

### My answer

**What the DSL buys:**

1. **A smaller, easier target.** DSL mappers are on average **14× shorter** than the C++ equivalents. A mapper "align all data to 64 bytes in memory and use Fortran ordering" is one line (`Layout * * * Align==64 F_order`). In C++ it takes a sequence of API calls.
2. **Much higher generation success, despite no training data.** The paper's Table 2, over 10 mapping strategies described in natural language: C++ gets **0%** (single trial and iterative), DSL gets **80%** single-trial and **100%** with iterative refinement. This is notable because the DSL appears nowhere in LLM training corpora while C++ is everywhere. The paper's two reasons: the semantic gap to natural language is smaller, and there is less code to get wrong.
3. **A defined search space.** The declarative DSL defines what the optimizer is allowed to vary (processor choice per task, memory placement, layout, index mapping). That turns open-ended code generation into structured search, which is why the agent finds good mappers in about 10 iterations.
4. **Safer failure and better feedback.** A compiler translates the DSL into the low-level C++ APIs, so failures become structured errors. That makes AutoGuide possible: a keyword-matching layer that turns raw error output into explanations and suggestions, which is the "richer feedback than a scalar" in the paper's pitch.
5. **Results.** 10 iterations beat OpenTuner at 1,000 iterations by 3.8×, exceed expert-written mappers by up to 1.34× on nine benchmarks, and cut tuning time from days to minutes.

**What it quietly rules out:**

1. **Anything the DSL cannot express.** The paper says so directly: "there may be cases where certain optimizations are not directly expressible, we have not encountered any." The evidence offered is that all discovered mappers that beat the experts are expressible in the DSL. That evidence is one-sided: it cannot show anything about mappers the DSL *cannot* express, because the agent can never produce them. The ceiling is the DSL designer's imagination, and you cannot see it from inside.
2. **Strategies that need new runtime features.** If a better mapping depends on custom logic, or something Legion adds later, the DSL and compiler must be extended first by someone with systems expertise.
3. **Portability.** The DSL targets Legion's mapping interface. Other task-based runtimes (StarPU, Chapel, etc.) would need their own DSL.
4. **Visibility into what really runs.** The compiler sits between the agent and the system, so compiler bugs, hidden defaults and unintended behaviors are invisible to the agent and may be invisible to users.
5. **Validity is not guaranteed.** The DSL defines a space, but not every point in it works. Of 90 random mappers sampled from the DSL space (10 per application, 9 applications), **74 (82.2%) raised runtime errors** from invalid configurations. Even the agent has occasional 0.00× results (for example from cuBLAS layout constraints in SUMMA, PUMMA, Solomonik) within the 10-iteration budget, mitigated by repeating the search and keeping the best. So the DSL narrows the space, but the runtime still has to police it.

**The cost moves, it does not vanish.** Someone with Legion expertise has to design the DSL, build the compiler and hand-write the AutoGuide rules. This is a one-time cost amortized over every future mapper search, the same logic as Q1's shared context. It pays off only if there are many mapping problems on the same runtime.

### Boundary cases

- **Few tasks, one runtime:** a DSL is not worth building. Write the mapper by hand.
- **The optimum lies outside the DSL:** the system finds the best expressible mapper and reports success, with no signal that something better exists. The only check is an occasional comparison against a C++ expert.
- **Stress test with a stronger agent:** an agent good enough to write low-level C++ could in principle beat the DSL's ceiling. But it would also lose the safety and structure the DSL gave it, so the trade-off shifts with agent capability rather than disappearing.

---

## What the course answers add to mine

- **Q1:** the design falls out of the cost table: an expensive step becomes cheap once amortized, and a cheap-looking per-attempt step becomes the budget (edits 59.6%). RAG or tool-based file navigation would redo that work inside every trajectory, whereas one exhaustive scan is paid once. The question to carry away is whether anything done per attempt should move up front. My own candidates, with the trade-off:
  - **Ranking** is already shared (0.9% of spend), so nothing to gain.
  - **Test generation** is per attempt (19.2%). Generating one shared set of tests would cut cost, but every candidate would then be judged by the same tests, so a wrong test would mislead all ten, which is the same correlated-failure risk as the shared context. Moving work up front saves money and costs diversity.
- **Q2:** the single-turn model is rewarded only for its first answer, so revision is "a behavior nobody trained". Multi-turn training rewards the whole trajectory, including a wrong intermediate attempt that pointed somewhere useful. The course ties this to SPRINT and SWiRL ("the shape of training should match the shape of inference") and asks whether I believe it in general or only where a verifier makes testing easy. My position:
  - **Mostly yes, with a caveat.** The mismatch is real and Kevin shows it cleanly, but Kevin's single-turn model is slightly *better* at turn 1, so matching the shape of inference has a price at the shape you are not optimizing for.
  - **The cleanest evidence comes from verifiable settings,** so I can't claim the principle holds elsewhere. SWiRL is a partial counterpoint: its reward is a judge's opinion of each step, not a verified outcome, and it still helped (see Exercise 1.1).
- **Q3:** the DSL narrows what the agent writes so programs are valid and checkable, the same instinct as AlphaEvolve's structured diff format. The designer is "quietly deciding which strategies the agent is allowed to discover", and the agent reports the best result inside the box without noticing the box. How would you notice the ceiling? Ideas of my own (the paper does not describe these):
  - **Compare against an unconstrained baseline** on a small sample: an expert-written C++ mapper, or an agent with a C++ escape hatch, and look for cases where it wins.
  - **Compare against a theoretical bound** (for example, a roofline-style limit), so a plateau below the bound is a warning sign.
  - **Log what the agent tries to say** that the DSL cannot express: unsupported-feature errors or requests, clustered over time.
  - **Watch for convergence:** if independent runs always land on the same best mapper, the space may be exhausted, not the problem.

---

## Cross-question takeaway

All three papers make a **fixed, up-front investment** so that many cheap attempts can follow, and each one hides a risk in that investment:

| System | Up-front investment | Repeated cheap part | Hidden risk |
|---|---|---|---|
| CodeMonkeys | shared context scan (14.6% of spend) | 10 parallel edit attempts | one bad context fails all 10 at once (7.4% of issues miss a file) |
| Kevin | multi-turn RL training | many refinement turns × trajectories | reward hacking; gains depend on informative feedback |
| Agent-System Interface | DSL, compiler, AutoGuide | ~10 mapper-search iterations | ceiling set by DSL expressiveness, invisible from inside |
