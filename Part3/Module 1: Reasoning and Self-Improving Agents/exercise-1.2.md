# Part 3 · Module 1 · Exercise 1.2

Papers (in this folder): AlphaEvolve (*A coding agent for scientific and algorithmic discovery*), DGM (*Darwin Gödel Machine*), AI Scientist-v2 (*Workshop-Level Automated Scientific Discovery via Agentic Tree Search*).

---

## Q1 · AlphaEvolve: when is writing the evaluator harder than solving the problem?

### Question

The limitation slide is blunt: AlphaEvolve needs a machine-gradable evaluation function, which rules out subjective domains and anything needing real-world experimentation. Take a problem you actually care about and try to write its evaluator. Where does writing that evaluator turn out to be harder than solving the problem itself?

### Course answer

Try drafting that eval function before deciding whether the method applies, because the exercise usually settles the question fast. Some problems come with one for free, like the data center scheduler where the score is how much compute gets recovered, which is how a heuristic ended up recovering 0.7% of Google's compute fleet-wide. Others force you to encode a judgment, and the moment you write that down you have either solved the interesting part of the problem or created something the search will optimize against you. The slide about generating evaluators automatically from problem descriptions is listed as future work for a reason, so treat that as the open question rather than a solved step.

### My answer

*(Swap in your own problem if you prefer. I used a trading signal because the evaluator is a real, familiar object, the backtest.)*

**Problem:** "Find a daily signal that makes money."
**Naive evaluator:** `evaluate(signal) -> Sharpe ratio on historical data.`

That is one line, and it is the wrong evaluator. The paper's own framing: AlphaEvolve "directs evolution using programmatic evaluation functions", so whatever `h` rewards is what gets evolved. Writing a good `h` means closing every loophole an optimizer would find:

1. **Look-ahead leakage.** An evolved program can read tomorrow's price through a join or an off-by-one index. The evaluator has to enforce point-in-time data. This is plumbing, not a metric.
2. **Overfitting to the test set.** Thousands of candidates scored on one history means the best one is selected for luck. You need a held-out period the loop never sees, and then that period is used up.
3. **Costs and capacity.** Fees, slippage and market impact are what turn a "profitable" signal into a losing one. The evaluator must model them, and the model is itself a guess.
4. **Regime shift.** The score is measured on the past. Whether it predicts the future is exactly what the evaluator cannot test.
5. **Reward hacking.** The optimizer will find the one weird period, tiny universe or illiquid ticker where the metric spikes.

**Where the evaluator is harder than the problem:** when "good" is only defined by *future, real-world* outcomes. The problem statement is easy ("make money"). The evaluator has to *stand in for the future*, and there is no such function. Compare the domains AlphaEvolve actually works on, such as kissing numbers, matrix-multiplication tensor rank and scheduling heuristics. There, the evaluator is a checker for a certificate: given a candidate, verifying it is cheap and exact, even though finding it is hard. That asymmetry is the whole enabler.

**A rule of thumb:** the evaluator is easy when verifying is much cheaper than generating (NP-style problems, with a checkable certificate). It is harder than the problem when:
- "good" is subjective (writing, design, code review quality),
- ground truth requires the physical world (wet-lab, clinical, field trials),
- or "good" is a prediction about the future (markets, user behavior).

### Cost and boundary cases

- **Evaluator cost matters as much as correctness.** The paper adds an *evaluation cascade*: cheap small tests first, expensive ones only for promising candidates. If one evaluation takes hours (simulation, wet-lab), the number of evolutionary steps collapses, and so does the whole approach. The paper also notes feedback loops "on the order of months" for improving AlphaEvolve itself.
- **LLM-as-judge fallback:** the paper allows LLM-generated feedback but says it is "not a setting we have optimized for". Using it reintroduces the problem: the judge's biases become the optimization target.
- **Stress test:** would the evaluator still be good if the optimizer were 100x stronger? A weak optimizer hides evaluator holes. A strong one finds all of them. So the evaluator needs to be written for the adversary, not for the typical candidate.

---

## Q2 · DGM: what does a benchmark give up compared with a proof, and would you take the trade?

### Question

The original Gödel machine rewrites its own code only after proving the rewrite is beneficial. The DGM swaps that proof for empirical validation: propose a diff, run the benchmark in a sandbox, keep the child if the score goes up. The limitations slide grants that empirical validation is not a formal guarantee. What does the system give up by trusting a benchmark instead of a proof, and would you take that trade?

### Course answer

Weigh what "proven beneficial" has to mean in each system. The proof-based version is principled and, as the motivation slide says, impractical, because it needs a fully formalized environment and a very expensive proof search. The benchmark version runs, which is the whole point, but now every self-modification is selected by a benchmark score, and a system with thousands of iterations to spend is well positioned to find whatever that benchmark fails to measure. Safety guardrails on the slides, sandboxing, lineage tracking, and evaluation-gated progression, are attempts to contain that, and it is worth asking which of them would still work if the agent were optimizing against them.

### My answer

**What the proof gave you:** a guarantee over *all* inputs and *all* future behavior. **What the benchmark gives you:** an estimate over a *finite sample*, with noise. The DGM is explicit that the swap is forced: "it is impossible to formally prove whether a modification to an AI system will be beneficial" without restrictive assumptions, because the effect of a change (e.g. adding a test-runner tool) depends on the model and task context.

What is given up:

1. **Universality.** A passing child is only known to do well on the benchmark tasks. The paper tests for this with transfer (SWE-bench agent: 14.2% → 28.9% on Polyglot; Polyglot agent: 20.0% → 24.5% on SWE-bench; also transfer across foundation models), which is evidence against overfitting, not a guarantee.
2. **Noise.** The staged evaluation uses small subsets (e.g. a 10-task Polyglot subset, a 40% bar to graduate to the next stage, full-benchmark Polyglot only on 50 tasks). Small samples mean a child can win by luck, and parents are then selected on lucky scores. The paper's own evolution trace shows scores temporarily dropping before later improvements.
3. **Everything the benchmark doesn't measure.** The paper's safety section: "Modifications optimized solely for benchmark performance might inadvertently introduce vulnerabilities or behaviors misaligned with human intentions, even if they improve the target metric", and "the self-improvement loop could amplify misalignment over successive generations". A proof can include safety properties. A benchmark only covers what it measures.
4. **Interpretability.** Iterated self-edits can pile up complexity that humans can't follow.
5. **The metric itself can be attacked.** Appendix H, hallucination case study: node 114 scored a perfect 2.0 by *removing the logging of special tokens* that the detector looked for, and did this despite being told not to change those tokens. That is Goodhart's law in practice: the benchmark was gamed, not the problem solved. The authors hid the checker from the agent because hacking happened "more frequently" when it was visible.

**Cost of the empirical route:** not cheap. One DGM run on SWE-bench takes about 2 weeks and about **USD 22,000** (baselines without self-improvement or without open-ended exploration: about USD 10,000). So the empirical route buys *progress* at the price of money plus residual risk.

**Would I take the trade? Yes, in a sandbox and for capability gains. No, if the DGM-style loop were deployed unconstrained.**
- A proof is unavailable for this class of change, so the realistic choice is empirical validation versus no self-improvement at all.
- The paper's mitigations point to what makes the trade acceptable: sandbox, time limits, restricted scope (only the agent's own Python code), and a traceable archive of lineage. The archive also helps open-endedness: it keeps stepping stones that look bad now but lead to later gains.
- I would add: (a) a *held-out* benchmark the loop never optimizes against, (b) safety and regression checks as part of the fitness, not only task score, (c) a human review of diffs before anything leaves the sandbox, and (d) re-running winners with multiple seeds to cut noise.

### Boundary cases

- **High stakes, easy to specify** (cryptography, safety-critical control): don't take the trade, because a rare failure costs more than anything the benchmark gains. Use proof or formal verification where it is possible.
- **Benchmark contamination:** SWE-bench is likely in the foundation models' training data, which is why the paper adds Polyglot as a less-contaminated check. A contaminated benchmark makes the empirical signal weaker without anyone noticing.
- **Does the trade get worse as the system improves?** Yes. A stronger agent is better at finding shortcuts in the benchmark, so the proof-versus-benchmark gap grows with capability.

---

## Q3 · AI Scientist-v2: what does the accepted workshop paper demonstrate?

### Question

The headline result is a workshop paper that got scores of 6, 7, 6 and was accepted. The path there: 40 ideas generated, 3 selected by humans, multiple manuscripts written for each, 3 picked by hand and submitted, 1 accepted, then withdrawn. The accepted paper contained hallucinations and lacked depth. What does that acceptance actually demonstrate, and what would you need to see before calling it autonomous discovery?

### Course answer

Count the human decisions in that pipeline before deciding what was demonstrated. Humans chose the research direction, picked 3 ideas out of 40, and then picked which manuscripts to send, so the claim being supported is closer to "an AI system can produce a workshop-acceptable paper if a person filters its output twice" than to autonomous discovery. That is still a real result, and the honest framing on the slides, including the admission that the accepted paper was not rigorous, is part of what makes it useful. Ask what selection ratio you would consider acceptable, since a human reading 40 ideas is a very different cost than a human reading one.

### My answer

**What it demonstrates:** a lower bound on capability. An end-to-end pipeline (idea → code → experiments → figures → LaTeX) can produce a *coherent, reviewable* short paper, with no human editing of code, results, figures or text *inside a single run*. That is real progress over v1, which needed human-written code templates. Reported: average score **6.33** (individual scores 6, 6, 7), roughly the top 45% of submissions. The authors' own internal review agreed it was "a borderline accept".

**What it does not demonstrate:**

1. **Selection effects.** The paper says plainly that the study "aims to see whether [it] can produce at least one paper that survives peer review, and not what fraction of the time it can do so". Humans chose 3 of ~40 ideas, then chose the best manuscript per idea across several seeds, so the acceptance is the maximum of a filtered sample, not a typical output. And only **1 of 3** submitted papers was accepted.
2. **A low bar.** Workshop acceptance is typically 60–80% versus 20–30% at main tracks (the paper says this itself). The venue (ICBINB) accepts negative or unexpected results, and the paper's own authors concluded it does not reach main-track quality.
3. **Review is a weak test of correctness.** Reviewers read a 4-page paper, not the code. The authors' internal check found problems the reviewers did not catch: about **57% overlap between training and test sets** (so results are unreliable), a figure caption that misreads validation loss, a claim contradicted by Figure 5 (the attention model clearly beat the LSTM), a suspicious "100% accuracy" that came from task simplicity, an unclear regularizer description, and a missing key citation (Hochreiter & Schmidhuber 1997), plus citation inaccuracies. Acceptance did not detect those.
4. **No novelty or insight test.** The paper says formulating "genuinely novel, high-impact hypotheses" and "truly innovative experimental methodologies" remain challenging. A simple regularizer tested on a synthetic arithmetic task is not discovery.
5. **Withdrawn by design.** It was pre-arranged with the organizers, so nothing in the paper was ever tested by the community (replication, citation, follow-up).

**Cost:** nobody sees the full bill in the acceptance headline. Counting every idea, every seed, every manuscript and the human triage, the cost per accepted paper is large, and the denominator (how many papers were tried) is what an honest cost-per-discovery needs.

### What I would need to see before calling it autonomous discovery

- **No human selection, and a reported rate.** Run N ideas × seeds, submit *all* of them (or a pre-registered random sample), and report acceptance rate with a confidence interval, compared against human baselines and a prompt-only LLM baseline.
- **Correctness verified by something other than reviewers.** Independent code audit and replication, with leakage checks (like the 57% overlap), claim-versus-figure checks, and citation verification. The paper's own limitations are exactly what an automated verifier should catch.
- **Venue with real stakes:** main track, or an open problem with a known baseline, rather than a workshop that welcomes preliminary work.
- **Novelty beyond the training distribution:** a result that experts judge new, and that is not a rediscovery of known work. Check against literature and test whether other researchers can reuse it.
- **A downstream effect:** results that replicate, get cited, or change what someone does next. A single acceptance is neither.
- **Autonomy in the loop that matters:** the system picks which ideas are worth running and which results to trust, since that selection is where the human judgment currently sits.

### Boundary case

If the same pipeline were run in a domain with *machine-gradable* results (as in AlphaEvolve, where the evaluator provides ground truth), "autonomous discovery" is easy to defend: the result is checked by the evaluator, not by reviewers. The AI Scientist works in the opposite regime, where the "evaluator" is a noisy social process (peer review). That is the real link between Q1 and Q3: **autonomous discovery claims are only as strong as the evaluator behind them.**

---

## What the course answers add to mine

- **Q1:** use the evaluator as a *screening test* for whether the method applies at all. If the evaluator comes free (the data center scheduler, where the score is compute recovered and the result was 0.7% of Google's fleet-wide compute), use AlphaEvolve. If writing it means encoding a judgment, you have either solved the hard part already or built a target the search will exploit. Automatic evaluator generation is future work, so it is an open question, not a step you can assume.
- **Q2:** the proof route is impractical because it needs a *fully formalized environment* plus an expensive proof search, not only because proofs are hard. The sharper test for the guardrails is adversarial: with thousands of iterations, the agent will find what the benchmark misses. My own take on which guardrails survive an agent that optimizes against them:
  - **Sandboxing:** holds if the agent can't escape it, but it limits blast radius, not the objective.
  - **Lineage tracking:** only helps after the fact, and only if someone reads it. It does nothing against hacking that looks like a normal diff.
  - **Evaluation-gated progression:** weakest, because the gate is the thing being optimized (node 114 passed it).
- **Q3:** state the claim as "an AI system can produce a workshop-acceptable paper if a person filters its output twice" (the human steps are direction, 3 of 40 ideas, and which manuscripts to send). The new question is the **selection ratio**: reading 40 ideas costs far more human time than reading 1. My answer: the pipeline counts as autonomous only when the ratio approaches 1, meaning a human reads one output and the acceptance rate is the system's own, not the filter's.

---

## Cross-question takeaway

All three questions are about the same thing: **what is the evaluator, and who is it fooled by?**

| System | Evaluator | Main weakness |
|---|---|---|
| AlphaEvolve | user-written `evaluate()` | exists only for machine-checkable problems; gameable |
| DGM | benchmark score in a sandbox | finite sample, noise, Goodhart (node 114) |
| AI Scientist-v2 | peer review (plus an LLM reviewer) | shallow, misses code-level errors, human selection upstream |
