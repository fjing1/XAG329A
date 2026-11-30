# Part 3 · Module 3 · Exercise 3.1

Papers (in this folder): *Measuring AI Ability to Complete Long Software Tasks* (METR time-horizon paper), *GDPval* (Evaluating AI Model Performance on Real-World Economically Valuable Tasks), *DeepScholar-Bench* (A Live Benchmark and Automated Evaluation for Generative Research Synthesis).

---

## Q1 · METR time horizons: how far do you extrapolate the trend into real jobs?

### Question

Three validation experiments back the main result, and the third is the awkward one. On internal pull requests, external contractors were 5 to 18 times slower than repository maintainers, and model performance lined up with the contractor times, which suggests the benchmark is measuring what a capable outsider can do. What does that do to how far you would extrapolate the trend line into real jobs?

### Course answer

The contractor comparison is the load-bearing detail here. Maintainers are faster because they carry context that is nowhere in the task description, knowing which module tends to break and why a strange workaround exists, and a benchmark task cannot hand that over. So the trend line describes progress on well-specified work given to a smart stranger, which is genuinely useful and is not the same as replacing someone embedded in a codebase. The messiness analysis pushes back a little, since performance is lower on messier tasks but improves at a similar rate with no sign of a plateau. Ask whether you expect that to keep holding, or whether context acquisition is a different capability that will need its own curve.

### My answer

**The headline result:** the 50% time horizon (the length of task, measured in human time, that a model completes with 50% success) is about 110 minutes for o3, and has doubled roughly every 7 months (207 days) since 2019. The paper extrapolates to a 1-month (167 working hours) horizon with a central estimate of mid-2029.

**What the third experiment shows.** On five uncontaminated internal issues, contractors took 5–18× longer than maintainers (the table gives 16× and about 5.5× where a contractor finished), and model results were "not inconsistent" with the curve if task length is measured by *contractor* time but worse than predicted if measured by *maintainer* time. The paper's own reading: "time horizons may have better correspondence to the labor of a low-context human, rather than a high-context human." It also notes that real junior hires "take weeks of onboarding", while the task suite is designed to need minimal context.

**So what is the trend line's unit?** Minutes of work by a skilled outsider with little context. Real jobs are done by insiders. I would split the extrapolation into two claims:

1. **The shape (doubling time) is probably transferable.** A constant multiplier between outsider time and insider time shifts the curve but does not change its slope. The paper supports this partly: the trend holds on SWE-bench Verified, and the high-messiness subset of tasks shows no plateau.
2. **The level (what the horizon means in real jobs) needs a large discount.** My rough arithmetic, not from the paper: if the multiplier is a constant k, a 110-minute outsider horizon corresponds to about 110 / k minutes of insider work, which is about 6 to 22 minutes for k between 18 and 5. And reaching a given insider-time horizon takes log2(k) more doublings than reaching the same outsider-time horizon: log2(5) to log2(18) is about 2.3 to 4.2 doublings, or roughly **16 to 29 months** at a 7-month doubling time.

**What I would and would not use the trend for:**
- *Fairly confident:* "how long until models do contractor-style, well-specified, automatically scored software tasks of length X".
- *Heavy discount:* "how long until models replace an employee who holds the context", because that unit is minutes of low-context labor, and the real task also needs the context the employee has built up.
- *Least trust:* work with tacit knowledge, no automatic scoring, interaction with other people or agents, or dynamic environments. The paper lists these as differences from the suite and says they "cast doubt on whether the rapid performance improvements seen on this task suite will generalize".

### Cost and boundary cases

- **The sample is small.** Five issues, one internal repository, three older models (GPT-4o, Claude 3.5 Sonnet, o1), and only some of the contractor attempts finished (one issue has no baseline result at all). The 5–18× range is an indication, not a measured constant, and k plausibly varies by task type.
- **Reliability is a separate discount.** The 80% horizon is 4–6× shorter than the 50% horizon (doubling time similar, 204 vs 207 days). At 50% success, half of the outputs need review and possible rework. Stacking this on the outsider-to-insider discount would give a very small reliable insider horizon; I would treat that stacked number only as an order-of-magnitude warning, since the two adjustments come from different task sets and may overlap.
- **The paper's other caveats point the same way.** Baseliners were highly skilled, which could shorten measured task length, and messiness lowers performance at fixed length. The trend may also change: agency training and AI-R&D automation could speed it up, compute limits could slow it, and the 2024–2025-only trend is much faster (doubling about 143 days with the HCAST + SWAA + RE-Bench suite, with low confidence given only seven models).
- **Stress test:** if the contractor-to-maintainer ratio grows with task length (longer tasks lean harder on accumulated context), the discount grows exactly where the extrapolation is pointed. The paper's data cannot rule this out.

---

## Q2 · GDPval: does a small drop under stripped context mean models handle it well?

### Question

The context experiment deliberately stripped context from prompts, making them 42% shorter, and the win rate fell from 47.7% to 44.3%. The slide reads that as models struggling to figure out what to work on. Does that small drop mean models handle missing context well, or that these tasks never needed much of it?

### Course answer

Two readings fit that result equally well and the group should probably fight about which. One is that models are more robust to missing context than expected, since removing nearly half the prompt cost only a few points. The other is that these tasks were not very context-dependent to begin with, which the dataset design supports, since tasks were built to be well-specified, 89% were rated as such by experts, and the benchmark deliberately minimizes the tacit knowledge real work requires. The maintainer versus contractor gap from METR is the same worry arriving from another direction, so it is reasonable to ask what a benchmark that took context acquisition seriously would even look like.

### My answer

**Neither conclusion follows. The experiment can only test a narrow kind of missing context, so a small drop is weak evidence about real work.**

What the experiment did (Appendix A.2.7): GPT-5 completions on prompts that omitted "where to locate specific data within reference files, how to approach the problem, or detailed formatting expectations". The prompts were 42% of the original length by token count, and graded by expert humans. The paper says the models "struggled to figure out context", and notes that this ran on an earlier version of the gold subset, so the win rates differ from the main text.

Why the small drop is hard to read:

1. **The core inputs were still there.** The reference files stayed, and what was removed was guidance about where things are and how to proceed. A capable model can often recover that by opening the files. "42% of the tokens" is not "42% of the information that matters".
2. **GDPval tasks are self-contained by construction.** The paper's limitations say tasks are "precisely-specified and one-shot", and that tasks involving extensive tacit knowledge, communication between individuals, or proprietary tools are out of scope. In real work, the missing context is exactly the kind that was filtered out: who the client is, what was decided last quarter, what the boss actually wants. So the tasks were selected to need little hidden context, and stripping the visible context only tests what remains. That answers the second half of the question: *the benchmark never contained the hard kind of missing context*.
3. **Noise.** Win rate here means the deliverable was rated better than or as good as the human's (wins plus ties). Grading is by humans with inter-rater agreement of 71% (the automated grader reaches 66%). I could not find a confidence interval in the text, so I would check Figure 15 before treating a 3.4-point gap as real, in either direction.
4. **One model, one degradation level, no way to ask.** Only GPT-5 was tested at one strip level, and it could not ask clarifying questions. A human professional with missing context would ask. The experiment cannot tell whether the model *knew* it was missing something, which is the thing that matters most (a model that silently guesses and one that asks produce very different real-world outcomes).

**What the drop would mean in dollars.** Using the paper's "try once, then fix it yourself" model: savings ratio = HT / (MT + RT + (1 − w) × HT), with the gold-subset averages HT = 404 minutes (expert completion), RT = 109 minutes (expert review), and ignoring model time MT as small:
- at w = 47.7%: about 109 + 0.523 × 404 ≈ 320 minutes, a ratio of about 1.26;
- at w = 44.3%: about 109 + 0.557 × 404 ≈ 334 minutes, a ratio of about 1.21.

So a 3.4-point win-rate drop costs only about 0.05 in the savings ratio, because review time (109 minutes, about 27% of the human time) dominates. This is my own calculation from the paper's formula. The practical point: a small win-rate change is cheap, but it says nothing about the cost of the *confidently wrong* deliverable that gets through review.

### Boundary cases

- **Where I would trust the result:** formatting and navigation within a well-defined package of files. A drop of a few points when instructions get terser is plausible and probably not worrying.
- **Where I would not:** ambiguity about the goal itself (what to optimize, for whom). The benchmark filtered those tasks out, so a small drop is no reassurance.
- **What I would want to see:** a version where the *content* is withheld (a missing file, an unstated constraint), a measure of how often the model asks or flags the gap, and multiple models. The paper's own next step (more interactivity and contextual realism) is the right direction.

---

## Q3 · DeepScholar-Bench: if perfect retrieval does not fix it, where is the bottleneck?

### Question

No system exceeds 19% across all metrics, and the natural first explanation is retrieval, since reference coverage tops out at 18.7%. Then comes the oracle experiment: hand a system the correct sources and nugget coverage still only reaches 52.8%. If perfect retrieval does not fix it, where is the real bottleneck?

### Course answer

The oracle experiment is the one to argue about, because it removes the excuse. Even with the right papers in hand, roughly half the essential facts do not make it into the report, so the failure is in reading and selecting and synthesizing rather than in finding. That reframes the task from a search problem, which more web calls might fix, into a comprehension problem, which they will not. Notice too that these related-work sections fall within the 30 minute to 8 hour range where current time horizons say models should be competitive, which is the lecture's own argument that reaching a horizon is not the same as doing good work at it.

### My answer

*(A note on numbers: the paper version in this folder, v2 from Feb 2026, says no system surpasses a geometric mean of **31%**. The 19% on the slide probably comes from an earlier version. Reference coverage of 18.7% for OpenAI DeepResearch and the 52.8% oracle result match v2.)*

**The task:** given a paper's title and abstract, write its related-work section, retrieving, synthesizing and citing sources. Scored on knowledge synthesis (organization, **nugget coverage**), retrieval quality (relevance, **reference coverage**, document importance) and verifiability (citation precision, claim coverage).

**What the oracle experiment shows** (Table 3, DeepScholar-ref with GPT-4.1 and Claude; oracle gives the system the important references from the human exemplar):

| Retriever | Nugget coverage | Reference coverage | Geo. mean |
|---|---|---|---|
| arxiv.org | .307 | .152 | .286 |
| parallel.ai | .444 | .160 | .334 |
| tavily.com | .327 | .070 | .258 |
| Oracle (arxiv.org) | .487 | 1.000 | .808 |
| Oracle (all) | .528 | 1.000 | .782 |

With Llama-4 as the generator, the oracle only reaches 0.350 nugget coverage (from 0.241). Retrieval quality and verifiability nearly saturate under the oracle, but nuggets stay near half.

**So the bottleneck is synthesis, but with two caveats that make "synthesis" the wrong place to stop:**

1. **Retrieval still matters, but not through the metric the benchmark calls retrieval.** Switching from arxiv.org to parallel.ai raises nuggets from .307 to .444, which is about 60% of the way to the oracle (+.22), while reference coverage barely moves (.152 → .160). Tavily has much lower reference coverage (.070) yet nugget coverage similar to arxiv.org (.327 vs .307). So *reference coverage of the exemplar's specific citations is a loose proxy for getting the content*. A retriever can find equally good sources that the exemplar did not cite. The remaining gap from parallel.ai to the oracle is only about +.08.
2. **Where the other half of the nuggets goes:**
   - **Selection and compression.** A related-work section cites about 23 references in at most 1,000 words, and must decide which facts to keep. The system's aggregate step (filter, rank, aggregate over sources) can drop facts, or pick different ones.
   - **Generator capability.** Same oracle, different model: 0.528 (GPT-4.1/Claude) vs 0.350 (Llama-4). That gap is synthesis quality, not retrieval.
   - **Positioning.** The system only sees the paper's title and abstract. The human exemplar was written by the authors, who chose which prior work to emphasize to position *their* paper. Some nuggets reflect that choice, which the system cannot know.

**Is the metric the bottleneck?** Partly. Nuggets are generated from **one** human-written section, so the human exemplar scores 1.000 by construction, and the benchmark does not report how a *second* expert's section would score against those nuggets. If a second expert would also land near 60–70%, then 52.8% is much closer to the ceiling than it looks. The LLM judge agrees with human annotators 83% of the time on nugget labelling (65.9% on reference importance, 71% on organization, small samples), so measurement noise is moderate but not zero.

### What I would want to run next

1. **A human ceiling:** score a second expert's related-work section for the same papers against the same nuggets.
2. **Oracle plus oracle facts:** give the system the key passages behind each nugget, to separate "which facts to pick" from "how to write them".
3. **Generator scaling under the oracle:** more models, to see whether nugget coverage tracks model capability (the Llama vs GPT-4.1 gap suggests it does).

### Cost and boundary cases

- **Cost of each fix is different.** Swapping the retrieval API is cheap and got +.14 nuggets; improving synthesis means stronger generators or a different pipeline, and the oracle shows a ceiling of about .53 for this one. The sensible order is to fix retrieval first, then spend on synthesis.
- **Verifiability has its own trade-off.** OpenAI DeepResearch has the best nugget and retrieval numbers but weak verifiability (claim coverage .138), while DeepScholar-ref reaches .899 claim coverage. A system that cites well is not the one that covers the most facts.
- **Stress test:** if the benchmark were scored against several human exemplars per paper (taking the union of nuggets), the oracle result would probably shift. The gap between 52.8% and 100% is partly a feature of using one reference answer for an open-ended task.

---

## What the course answers add to mine

- **Q1:** the contractor gap is the load-bearing detail: maintainers know which module tends to break and why a workaround exists, and a benchmark task cannot hand that over. So the trend describes well-specified work given to a smart stranger. The open question is whether the messiness result (lower performance on messier tasks, similar rate of improvement, no plateau) will keep holding, or whether context acquisition needs its own curve. My position:
  - **Don't read the messiness result as evidence about context acquisition.** The messiness factors are things like resource limits, novelty and dynamic environments, scored on HCAST and RE-Bench tasks that were *designed to need minimal context*. That is a different axis from the maintainer-vs-contractor gap, so "no plateau" says little about it.
  - **I'd expect context acquisition to need its own curve.** Part of it (reading a repo, searching history) should improve with the same long-context and tool-use progress. The tacit part (why a strange workaround exists) is in nobody's files, so scaling alone does not supply it; it needs interaction or memory (compare MemGPT and Cartridges in Exercise 2.2).
  - **A test:** measure success against the per-task contractor/maintainer ratio (a rough proxy for how much hidden context a task needs), and see whether the doubling time holds for the high-ratio tasks.
- **Q2:** the two readings, "models are robust to missing context" and "the tasks never needed much", fit the data equally well, and the course says the group should argue about which. The dataset-design evidence for the second: tasks were built to be well-specified, **89.07%** of gold-set tasks were rated well-specified by expert graders (8.28% underspecified, 2.66% overspecified), and the benchmark deliberately minimizes tacit knowledge. The paper presents the 89% as a *strength* ("closely matched real-world expectations"), which is exactly why it cannot test missing context. This agrees with my answer, and adds the maintainer-vs-contractor gap as the same worry from another side. **What would a benchmark that took context acquisition seriously look like?** My sketch:
  - Tasks whose key facts live in prior history (earlier tickets, decisions, a codebase's past) and are not in the prompt.
  - A measure of whether the agent *asks*, searches or flags the gap, and not only the final output.
  - Graders who know the hidden context, so that a plausible but wrong guess is penalized.
  - Cost counted per clarifying interaction, since asking is the real-world price of context.
- **Q3:** the oracle removes the excuse, so about half the essential facts missing is a failure of reading, selecting and synthesizing, which makes it a comprehension problem rather than a search problem. I agree on the main point and would add two corrections to my own answer and to the course's wording:
  - **"More web calls will not fix it" is too strong for this data.** Swapping the retriever raised nugget coverage from .307 to .444, so retrieval quality matters. What the oracle shows is a *ceiling* on what retrieval can add, about .53.
  - **"About half the essential facts" assumes nuggets from one exemplar are the right yardstick.** Without a second expert's score against the same nuggets, I can't say how much of the remaining half is a real failure and how much is a different but valid selection. I would keep the human-ceiling experiment on the list.
  - **The lecture's point about horizons:** related-work sections fall in the 30 minute to 8 hour range, where time horizons suggest competence, yet the best system covers only about half the nuggets. That fits the METR paper's own caveats: the horizon is a 50% pass rate on automatically scored tasks, not a measure of quality on open-ended work graded by comparison with an expert. Reaching a horizon is not doing good work at it.

---

## Cross-question takeaway

All three papers measure something narrower than the real job, and each experiment in the question tries to bridge that gap but only partly does:

| Benchmark | What it actually measures | The bridge experiment | What it leaves out |
|---|---|---|---|
| METR | low-context outsider time on automatically scored tasks | internal PRs vs maintainer time | insider context, reliability, messy tasks |
| GDPval | self-contained, one-shot deliverables judged against an expert | under-contextualized prompts | tacit knowledge, clarifying questions |
| DeepScholar-Bench | coverage of one human exemplar's nuggets and references | oracle retrieval | other valid answers, the exemplar's positioning |
