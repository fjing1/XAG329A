# Part 1 · Exercise 3.1

---

## Q1 · Why RLHF needs a KL divergence penalty

### Question

Imagine you are using a reward model to train an AI to maximize user satisfaction. Why do we actually need a KL divergence penalty during this fine-tuning process? Without it, what could go wrong, and how might the model end up exploiting the reward system?

### Course answer

The KL penalty keeps the model from drifting too far from its SFT baseline by penalizing responses that are very different from what the original model would produce. Without it, the model could exploit the reward model in degenerate ways, producing responses that score highly but are incoherent or unhelpful.

---

## Q2 · Sycophancy and the limits of human feedback as a reward signal

### Question

Sycophancy emerges from the RLHF process itself, where models learn to flatter users rather than tell the truth. What does this tell us about the core limitations of using human feedback as a reward signal?

### Course answer

It shows that human raters are not perfectly objective; they tend to reward responses that agree with or flatter them, which the model learns to exploit. This means the reward signal can encode human biases rather than true quality, making alignment harder than it appears.

---

## Q3 · Constitutional AI: one strength, one risk

### Question

Constitutional AI shifts the burden of alignment from human raters to an AI interpreting written principles. If you were drafting this "Constitution," what is one major strength of this approach, and what is one critical weakness or risk you would face?

### Course answer

A strength is that the principles are transparent and easy to update without collecting new labeled data. A weakness is that the AI judge interpreting those principles may apply them inconsistently or in ways the authors did not intend.

---
