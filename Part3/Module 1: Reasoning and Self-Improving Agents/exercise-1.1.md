# Part 3 · Module 1 · Exercise 1.1

Papers (in this folder): LATS (*Language Agent Tree Search*), SPRINT (*Interleaved Planning and Parallelized Execution*), SWiRL (*Synthetic Data Generation & Multi-Step RL for Reasoning & Tool Use*).

---

## Q1 · LATS: what does verbal reflection add that backpropagation cannot?

### Question

LATS runs six operations in a loop, and five of them, selection, expansion, evaluation, simulation, and backpropagation, are standard Monte Carlo Tree Search. The sixth, reflection, is the one MCTS does not have: after a rollout fails, the model writes out in words what went wrong and carries that text into later iterations. Backpropagation already pushes the failure back through the tree as a number, so what is the verbal reflection adding that the number cannot?

### Course answer

Notice that the two forms of feedback travel differently. Backpropagation updates a value and a visit count, which tells the search that a branch was bad but not why, and it only affects nodes that were actually on that path. The reflection text is a diagnosis the model can apply to a branch it has never visited, which is why the lecture frames LATS as ReAct extended with planning rather than as MCTS with a language model attached. Push on the cost side too, since every reflection is another generation, and ask whether you would still pay for it in a domain where failures are all basically the same failure.

### My answer

Backpropagation tells the search **where** a failure happened. Reflection tells the model **why** it happened and **what to do differently**.

1. **The number changes the tree. The words change the model.** Backpropagation updates N and Q, which only affects *selection*. The LLM's weights are frozen, so *expansion* still proposes the same kinds of moves and can repeat the same mistake in another branch. Reflection goes into the prompts for later expansion and evaluation steps. The paper calls it a "semantic gradient signal," a way to learn from trial and error without RL.
2. **Credit assignment.** A reward of 0 gives every ancestor on the path the same blame. A reflection can name the one step that failed.
3. **Transfer to unvisited branches.** Q-values are tied to specific nodes. A reflection is a general lesson that applies to branches that don't exist yet, and it also helps the value function judge them.
4. **The scalar only pushes the search away. Words suggest a fix.**
5. **Rollouts are expensive.** LATS can afford only a few LLM rollouts, not the thousands classic MCTS relies on, so pulling more information out of each failure matters.

### Follow-up: would you still pay for reflection if every failure is basically the same failure?

**The cost is bigger than one extra generation.** Each failed trajectory and its reflection are stored in memory and added as context to *every later* expansion and value call. Input tokens therefore grow with every iteration, not just once per failure.

**The paper's own numbers show the benefit is modest:**
- On HotPotQA, removing reflection drops accuracy only from 0.63 to 0.58. Reflexion gains 0.19 over ReAct, so the paper concludes that reflection and search fix many of the same questions.
- On WebShop, reflections were "often generic," Reflexion did no better than ReAct, and the agent tended to get stuck in local minima.

**When failures are all the same, the answer is to pay once, then stop.** In that domain the *first* reflection is worth the most, because one diagnosis covers every branch, which is exactly what the scalar can't do. Every later reflection is a near-duplicate that adds cost and context without adding information. In practice:
- **Only reflect on new failures.** Skip reflection when a failure matches one already in memory (same failure signature or high embedding similarity), and cap the memory size.
- **If the failure keeps happening with the reflection already in context,** the model can't act on that diagnosis. More reflection won't help, so spend the budget on more rollouts or more children per node.
- **If the failure really is constant,** write the fix into the system prompt once. At that point it's prompt engineering, not reflection.

Reflection is worth its cost when failures vary and the lesson from one carries over to others.

---

## Q2 · SPRINT: would you accept an LLM-built dependency graph?

### Question

SPRINT turns a sequential reasoning trace into parallel work by building a dependency graph over the steps, and that graph is produced by an LLM, GPT-4o mini, rather than by program analysis. If the graph drops a real dependency, two steps that needed to run in order get launched at the same time. Is that a risk you would accept for the speedup, and how would you find out it was happening?

### Course answer

A good way in is to ask who is qualified to say that two reasoning steps are independent. Program analysis on code can prove it, but natural language reasoning has no such guarantee, so SPRINT is trusting one model's reading of another model's trace, first to split the trajectory into steps, then to sort them into plans and executions, then to draw the graph. The design does hedge, since planning and execution are interleaved over multiple rounds rather than planned once at the start, so a later round can still condition on what earlier executions produced. Worth discussing how you would even detect a missed dependency, given the symptom is a slightly worse answer rather than an error.

### My answer

**Yes, accept it, but with checks. A missed dependency costs more than an extra one.**

The graph is used **offline, to build fine-tuning data.** DeepSeek-R1 traces on MATH are split into steps by GPT-4o, and each step into a plan and an execution. GPT-4o-mini then draws the graph, the steps are packed into stages, and the result is used for SFT. So a dropped dependency causes harm in two places:
- **Training data:** an executor example's target text uses a result that was never in its context, which teaches executors to **make up missing inputs**.
- **Inference:** the fine-tuned planner repeats those bad independence judgments.

Why I'd still accept it:
- **There's no alternative.** Natural language has no def-use chains to analyze, so the choice is between imperfect parallelism and none.
- **The errors aren't equal.** An extra edge only costs speed. A missing edge costs correctness. So I'd tune extraction to keep edges when unsure: take the union of edges across several samples or models.
- **Interleaving limits the damage.** The planner sees earlier execution results before planning the next round, so it can repair mistakes.
- **The real test is end-to-end:** same accuracy as sequential with fewer sequential tokens.

### Follow-up: how do you detect a missed dependency when the symptom is only a slightly worse answer?

The paper's only stated filter checks that R1's **final answer** is correct. That says nothing about whether the graph is right. And average accuracy is too weak a signal to catch a small effect. So **test the graph's claim directly, rather than the final outcome.** Each edge set claims: "step *j* can be produced from the problem and its ancestors alone."

*Offline, on the curated data:*
- **Trace where values come from.** Every number, symbol or named intermediate result in step *j* should appear in the problem or an ancestor, or be newly derived in *j*. If it first appears in a sibling, an edge is missing. This is cheap and fully automatic.
- **Counterfactual re-execution.** Regenerate step *j* with only its ancestors in context and compare it to the original. If it can't reproduce the result, an edge was dropped.
- **Agreement between graphs.** Draw the graph several times, or with a stronger model. Edges the runs disagree on are uncertain.
- **Human audit of a sample,** scored on **recall** of real dependencies, since precision isn't the problem.

*At inference, the symptom shows up as behavior, not as an error:*
- **Signs the executor lacked an input:** it hedges ("assuming X = …"), uses values it couldn't have derived, or parallel executors contradict each other.
- **The planner re-issues a subtask in the next round.** That's the interleaving hedge doing its job. A missed dependency often costs a **wasted round**, not a wrong answer, so it shows up as lost speedup and redundant work. Track how often this happens.
- **Paired comparison with a sequential baseline** on the same problems. Look at the individual problems that flip from right to wrong, not at average accuracy, and check whether each failure starts in a parallel stage.
- **Accuracy against parallel width.** If accuracy drops as more steps run per stage, missed dependencies are the likely cause.
- **Deliberately drop edges** at known rates to measure how sensitive the system is.

---

## Q3 · SWiRL: grading the move instead of the result

### Question

SWiRL never calls a tool during training. Tool responses were captured offline during data generation, and the reward model scores each action, the query or the final response, given the prior context, without golden labels. So the model is graded on whether its move looked reasonable, not on what came back. What does grading the move rather than the result buy you, and what does it cost?

### Course answer

Consider what the reward model can and cannot see. Grading the action keeps training fast and cheap, avoids slow and flaky tool calls, and rewards the skill you actually want, which is knowing when to reach for a tool and what to ask it. The cost is that a query which looks excellent and returns nothing useful is scored the same as one that lands, so the model never learns the empirical quirks of the specific tool. The transfer results are the interesting counterweight here, since training on multi-hop question answering lifted GSM8K by 16.9% and training on GSM8K lifted HotPotQA by 9.2%, which suggests what is being learned is procedure rather than tool trivia. Ask whether that trade still looks good for a tool with sharp edges, like a flaky API or a search index that changes weekly.

### My answer

**Grading the move buys cheap, label-free credit that transfers. What it gives up is any connection to what the action actually returns.**

What it buys:
1. **Dense, per-step credit** instead of one reward at the end.
2. **It separates skill from luck.** A sensible query that retrieved junk isn't penalized, and a lucky guess isn't rewarded. Trajectories with wrong final answers are still useful: filtering only for step quality gave the best results, and filtering for correct outcomes usually did *worse* than no filtering.
3. **No golden labels needed.**
4. **Transfer** (Table 2): training on HotPotQA took GSM8K from 0.65 to 0.76, a 16.9% relative gain. Training on GSM8K took HotPotQA from 0.65 to 0.71, a 9.2% relative gain.
5. **Practical gains:** tool latency never slows training, and the fixed dataset makes runs reproducible.

What it costs:
1. **The policy never sees what its own action returns.** The next state comes from the original trajectory, so each step is effectively a separate one-step decision. The model never learns "this query looked fine but returned nothing," and never practices recovering from states its own choices create.
2. **The judge (Gemini 1.5 Pro) sets the ceiling,** and its preferences can be gamed.
3. **Looking reasonable is not the same as working.** Tool-specific quirks are invisible to it.
4. **Final answers aren't checked for correctness.** A well-argued wrong answer gets rewarded.
5. **The reward is short-sighted.** An exploratory move that looks odd now but pays off later gets penalized.

### Follow-up: does the trade still look good for a tool with sharp edges?

**Search index that changes weekly: mostly yes, with periodic data regeneration.**
- The stored tool responses go stale, but that affects the *contexts* the model trains on, not the reward, which grades the move.
- The transfer results suggest the procedure (break the problem down, query, combine the findings) survives a change of corpus.
- An outcome reward would arguably be *worse* here, because it bakes in answers that may now be wrong.
- Fix: regenerate the synthetic trajectories on a schedule. That's cheap because generation runs in parallel and offline.

**Flaky API with sharp edges: noticeably worse.**
- With a tool like this, the quirks become a large share of the difficulty: strict schemas, rate limits, partial results, errors that need retry or fallback logic.
- The offline data contains only the failures that happened to occur during generation. The judge can score whether a reaction to an error *looks* sensible, but the model never feels the consequence of retrying or not.
- A well-formed call with one wrong field name looks just as good to the judge as a correct one.
- Fixes, from cheapest to most expensive:
  - **Add a verifiable signal next to the judge:** does the call validate against the schema and execute?
  - **Inject synthetic failures** (timeouts, 4xx errors, empty pages) during data generation.
  - **Give the judge the tool's documentation.**
  - **Add a short online phase with real calls.**

**Rule of thumb:** grading the move works best when the tool is forgiving and the hard part is deciding *what to ask*. It gets worse as the tool's quirks make up more of the difficulty.
