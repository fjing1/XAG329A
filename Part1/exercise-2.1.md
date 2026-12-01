# Part 1 · Exercise 2.1

---

## Q1 · Scaling laws vs. data quality under limited compute

### Question

Scaling laws dictate that bigger models on more data perform better, yet low-quality data can undermine these gains. If you were leading an AI project with limited compute, why does data quality matter as much as scale during pre-training, and what does that imply for how we build datasets?

### Course answer

Scaling laws show that performance improves with more compute, data, and parameters, but low-quality data can undermine those gains even at large scale. This implies that careful filtering and curation of training data can substitute for simply adding more raw data.

---

## Q2 · Chain-of-Thought vs. standard prompting

### Question

When humans solve complex logic puzzles, we often "think out loud" or use scratchpads. How does Chain-of-Thought prompting change the way a model approaches a complex problem compared to standard prompting, and why does this improve reliability?

### Course answer

Chain-of-Thought prompting encourages the model to surface intermediate reasoning steps rather than jumping directly to an answer. This makes it easier to catch errors mid-reasoning and allows the model to tackle multi-step problems more reliably.

---

## Q3 · What deeper vs. shallower Transformer layers learn

### Question

In a Transformer architecture, information is processed sequentially through multiple layers. What is the difference between what a "deeper" layer and a "shallower" layer learns, and why is this hierarchical, layered structure necessary for a model to understand language?

### Course answer

Shallower layers tend to capture basic syntax and local patterns, while deeper layers encode semantics, reasoning, and world knowledge. This layered structure means the model builds increasingly abstract representations of language as information passes through the network.

---
