# Part 1 · Exercise 4.1

---

## Q1 · The Generation-Verification Gap and test-time compute scaling

### Question

What is the Generation-Verification Gap, and why does it limit the benefit of test-time compute scaling?

### Course answer

The Generation-Verification Gap is the difference between what a model can potentially produce (the best of many samples) and what a verifier can reliably identify as correct. If the verifier is weak, generating more candidate responses does not help because the system cannot consistently select the best one.

---

## Q2 · ReAct's Observation step and hallucination

### Question

If an AI agent is deprived of the "Observation" step in a multi-step task, it is highly likely to fail or fabricate information. Why is the full ReAct (Reason, Act, Observe) pattern effective at reducing hallucinations compared to a model that simply answers in a single pass?

### Course answer

ReAct breaks the process into explicit Thought, Action, and Observation steps, grounding each reasoning step in real tool outputs before moving forward. This prevents the model from fabricating information because it must interact with the environment and observe actual results.

---
