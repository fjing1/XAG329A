# From Single Answers to Long Horizon Work

Part 2 was about getting a model to produce a better answer. Part 3 was about what happens once it has to act: choose its own steps, use tools, remember what it has already done, and stay useful over hours instead of seconds.

You saw that a model plans better when it can explore several courses of action and score them before committing, rather than writing one plan and following it to the end. Some of that exploration turned out to be parallel work in disguise, since many reasoning steps were never truly sequential and a model can learn to spot the ones that can run at the same time. The training side changed as well. Rewarding every step of a trajectory that uses tools, not just the final answer, teaches an agent when to reach for a tool, how to phrase the call, and how to recover when a result comes back wrong.

From there the loop turned inward. An agent that proposes edits to its own code, tests them, and keeps what performs better can compound small gains across many rounds, and the same pattern shows up in writing faster programs and running experiments end to end. Memory raises the same question from a different angle. Once the context window fills, something has to decide what stays close, what gets written down, and what gets compressed, whether that is managed like an operating system as in MemGPT or distilled into a trained cache as in Cartridges.

Then came evaluation, where the picture is least comfortable. METR measures how long a task an agent can finish. GDPval asks whether the output holds up beside an expert's. DeepScholar-Bench finds that even on tasks well within reach, the synthesis is thin and the citations do not always support the claims. Judging a whole trajectory is much harder than judging a single answer. That is the bottleneck from Part 2 again, now spread across every step instead of one.

The course closed on where that leads. Specialized models now critique each other to keep their generated data diverse. Others verify their own reasoning, then check that verification for problems it may have invented. Some propose their own training tasks once human data runs out, and a growing body of work asks how much useful output each watt of inference actually buys. Four different problems, and underneath them the question you have been circling since Part 1. How do you know the work is good?

---

## BEFORE YOU MOVE ON

### The Final Assignment

That question is now yours to answer in code. You start with a single model call and no tools, which becomes the baseline everything else is measured against. From there you add four live tool APIs and a router to choose between them, then decomposition, fusion, and a refinement loop, then one pipeline that adapts to how hard each question is. An optional deep research agent waits at the end if you want to keep going.

The first step is the one to slow down on. Before you can improve an answer you have to grade it, and you will find that string matching cannot tell a good answer from a bad one once the wording is free-form. That is why the assignment hands you a model as the judge. The bottleneck you have been reading about all part is sitting in the first cell.

Nothing in the build is new to you. What is new is watching your own agent reach for the wrong tool, refine an answer into something worse, and spend three calls on a question that needed one.

Your repository README and notebook have the details, and the Learner Guide has the setup.

This is the last thing you'll build in this course. Good luck, and enjoy it.
