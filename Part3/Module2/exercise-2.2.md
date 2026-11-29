# Part 3 · Module 2 · Exercise 2.2

Papers (in this folder): MemGPT (*Towards LLMs as Operating Systems*), Cartridges (*Lightweight and general-purpose long context representations via self-study*).

---

## Q1 · MemGPT: how should an agent handle a fact that used to be true, and who should decide?

### Question

One weakness on the slides is easy to skim past: nothing synthesizes information when recall storage is updated, so contradictory facts can sit side by side. If a user says they live in Boston and mentions moving to Chicago a year later, both statements are stored, both are retrievable, and neither is marked stale. How should an agent handle a fact that used to be true, and who should decide?

### Course answer

This weakness is easy to skip past and is probably the hardest one on the slide. A retrieval system returns what matches the query, not what is currently true, so the agent needs some notion of when a fact was asserted and whether a later one supersedes it, which is a different problem from storing and searching. Working context helps, since it is a small read-write block the model curates deliberately, but curation is exactly the step nobody is checking. It is worth discussing whether you would rather the system overwrote confidently and occasionally erased something real, or kept everything and occasionally answered with last year's truth.

### My answer

**First, what MemGPT actually does.** The architecture has two tiers:
- **Main context** (the prompt): system instructions, a *working context* the model can edit, and a FIFO message queue with a recursive summary of evicted messages.
- **External context:** *recall storage* (the message database) and *archival storage* (a vector store).

The queue manager writes every incoming message and every model output to recall storage, with no processing. It is an append-only log. The retrieval results in the paper's figures carry dates (e.g. `[01/24/2024]`), so the timestamp is there, but nothing compares an old entry with a new one.

**But MemGPT does have a place where staleness can be handled.** The paper's Figure 4 shows the model editing its *working context* with `working_context.replace(...)`, turning "Boyfriend named James" into "Ex-boyfriend named James" when the user mentions a breakup. So the mechanism for updating a fact exists (memory edits are "entirely self-directed"), but it depends on the model noticing the change and choosing to edit. If the model doesn't notice, the Boston entry stays and the Chicago entry sits next to it. The weakness on the slide is therefore about the *recall* layer (the log), and the working context only protects the facts the model happened to curate.

**My proposed design: supersede, don't delete, and treat the log and the "current state" as different things.**

1. **Keep the log append-only.** "Lived in Boston until 2024" is still true. History is valuable (a user asks "where did I live in 2023?"). Deleting the old fact is irreversible, and if the agent wrongly decides a fact was replaced, the correct fact is lost.
2. **Keep a small current-state record** (like the working context) with one slot per *mutable* attribute (residence, employer, relationship status). The agent replaces the slot value when something changes, and the old value is written to the log with an end date ("lived in Boston, until the move to Chicago").
3. **Reconcile at write time, for slot-type facts only.** When a new fact arrives, check whether it matches a slot; if it conflicts with the stored value, update the slot and mark the old entry as superseded. Skip this for events and permanent facts ("born in Boston", "visited Chicago"), which never go stale.
4. **Tag each stored fact** with when it was said, when it was valid, and a source. Then a read-time check can also catch conflicts that were missed at write time.

**Who should decide?** Split by confidence and stakes:
- **The agent decides routine cases** ("I just moved to Chicago" is an unambiguous replacement).
- **The agent asks the user when it is unsure or the stakes are high:** "You mentioned Boston before; have you moved?" The user is the authority on their own life, and a short confirmation is cheap compared with a wrong shipping address or a wrong medical history.
- **The system policy decides what may be deleted.** The agent proposes; the user (or the operator's retention policy) controls erasure.

**Why not the alternatives:**
- *Pure read-time recency* ("take the latest statement"): free at write time, but it breaks on "I used to live in Chicago" said later, on temporary stays, and on facts about other people.
- *Pure write-time overwrite*: simple, but it loses history and bakes in any misjudgment.

### Cost and boundary cases

- **Cost of write-time reconciliation:** one retrieval plus one model call per new fact, and extra tokens in an already limited context window. The paper stresses that self-editing works only if the model manages token limits well. Restricting the check to slot-type facts keeps it from running on every message.
- **False conflicts:** "I'm in Chicago this week" is temporary, "my sister lives in Chicago" is about someone else, and "I'm moving to Chicago next month" is future-dated, so Boston is still true today. A naive "newest wins" rule gets all three wrong.
- **No explicit signal at all:** the user never mentions the move again. Then nothing triggers an update. Options: confidence that decays with age for mutable slots, and a quick confirmation before using an old value for something that matters ("Still in Boston?").
- **Right to be forgotten:** some users will want the old address *erased*, not archived. An append-only log conflicts with that, so deletion needs to be a supported, explicit operation (the "who decides" answer includes the user's rights).
- **Stress test:** with a very long conversation history, the number of contradictions grows, and write-time checks get more expensive and more error-prone. This is where periodic consolidation (summarizing the log into current state) matters more than per-message checks.

---

## Q2 · Cartridges: for which corpora is the trade worth making, and what happens when the corpus changes?

### Question

The comparison being made is against in-context learning, which the slides treat as the quality bar rather than something to beat. Cartridges match that quality at much lower memory cost, but the cost moves rather than disappearing: you pay training compute once per corpus, offline, before any query arrives. For which of your own corpora would that trade be worth making, and what happens when the corpus changes?

### Course answer

Do the arithmetic out loud for a corpus you actually have. A cartridge amortizes across every future query, so a codebase or a legal filing that a team queries all week is an easy case, while a document read once is an easy case in the other direction. The composability result complicates this pleasantly, since cartridges for separate corpora can be loaded together, which starts to look like a library you build up rather than a cache you rebuild. Worth asking what happens when the corpus changes, and whether a stale cartridge is more or less dangerous than a stale retrieval index.

### My answer

**What the paper shows.** A Cartridge is a small KV cache trained offline on one corpus (via prefix-tuning-style training with the model frozen) and loaded at query time. The training recipe, SELF-STUDY, generates synthetic conversations about the corpus and trains with a context-distillation objective. Naive next-token training on the corpus is *not* competitive with ICL. Results across the long-context benchmarks (LongHealth, QASPER, MTOB):
- Matches ICL quality with **38.6× less memory** and **26.4× higher peak throughput**.
- Extends the effective context (128k → 484k tokens on MTOB).
- Cartridges can be **concatenated at inference without retraining** (composition).

**The cost that moves.** ICL needs a KV cache that grows with input length. The paper's numbers: a 70B model needs 84 GB at 128k tokens for a single question, and 8B's peak throughput on one H100 falls 77× as context goes from 1k to 128k. Cartridges remove that memory bill but pay for it up front: with the authors' unoptimized implementation, training an ICL-quality Cartridge for Llama-8B takes **about 30 minutes on a single 8×H100 node**. The paper itself says this is "not a drop-in replacement for ICL" but a trade of compute for memory, and suggests training on idle compute, for instance at night.

**Break-even.** The trade pays off when

> queries per corpus version × (serving saving per query) > training cost per corpus version

so the two numbers that matter are *how many queries reference the same corpus* and *how long the corpus stays unchanged*. The paper's own setting is "many different user messages reference the same large corpus".

**Which corpora I would train a Cartridge for:**

| Corpus | Worth it? | Why |
|---|---|---|
| Product docs, API reference or policy manual with many users | Yes | large, stable, same corpus queried by many people; memory and throughput dominate cost |
| A codebase pinned at a release, queried by a whole team | Yes | repeated, structure-heavy queries; paper mentions repo-level context as a target use |
| One patient's record, queried across visits | Yes, if queried often | corpus is per-user, stable between visits, and long (LongHealth is the benchmark) |
| My own course folder (notes + papers, a few hundred thousand tokens, one user, a few queries a day) | No | too few queries to recoup 30 min of 8×H100 training; ICL or retrieval is cheaper |
| A rolling feed (news, chat logs, a daily-changing wiki) | No | retraining cost recurs faster than queries can amortize it |
| A short document (a few thousand tokens) | No | its ICL KV cache is already small |

*(The course-folder row is my judgment about my own use; replace it with your own corpora if you prefer.)*

**What happens when the corpus changes?** As far as I can tell, the paper does not describe an incremental update. Each Cartridge is trained once per corpus, so a change means retraining. What the paper offers is **composition**, and from that I can reason about a design (this is my inference, not a result shown in the paper):
- **Split the corpus into a stable part and a volatile part,** train a Cartridge for each, and retrain only the part that changed.
- Concatenate them at inference. The paper demonstrates composing Cartridges for different documents without joint training, but not composing a Cartridge with an edited version of itself, so the quality of this scheme would need to be tested.

### Cost and boundary cases

- **A Cartridge cannot be wrong in a labelled way.** It has absorbed the old content, and nothing marks which facts are outdated. This is the same stale-fact problem as Q1: old and new knowledge can coexist unflagged, now inside the trained weights instead of in a log.
- **Deleting one document means retraining.** If a document must be removed (legal, privacy), you cannot subtract it from the Cartridge. This matters for access control: a Cartridge trained on a corpus carries all of it, so each permission scope needs its own.
- **Training cost is per corpus, not per query,** which is why it can be "idle compute". But the cost recurs for every corpus version and every model: a Cartridge is tied to the model it was trained for, so a model upgrade retrains all of them.
- **Strong ICL baselines narrow the gap.** If a corpus is queried often by few users, a cached prefix for ICL may already be cheap, and the memory saving is not binding. The 38.6× number matters when many users with *different* corpora share a GPU.
- **Retrieval-based alternatives** (RAG, MemGPT-style archival search) need no per-corpus training, and a changing corpus is just a re-index. They trade away the ICL-level quality and structural awareness over the whole corpus that Cartridges aim to keep.
- **Stress test:** if serving a 1M-token context becomes cheap (better KV compression or hardware), the memory half of the argument shrinks, and only the quality-per-query argument is left.

---

## What the course answers add to mine

- **Q1:** the key point is that retrieval returns what *matches the query*, not what is *currently true*, so the agent needs a notion of when a fact was asserted and whether a later one supersedes it. Curation of the working context is "exactly the step nobody is checking". The discussion question is: overwrite confidently and sometimes erase something real, or keep everything and sometimes answer with last year's truth? My position: **keep everything, with supersession marks.** The two errors are not symmetric:
  - **Overwrite error:** silent and irreversible. A true fact is gone, and the current-state record looks confident, so nobody notices.
  - **Keep-everything error:** the old value still carries its date and source, so it can be spotted, checked and corrected by the user.
  - **Exception:** where last year's truth is itself harmful (a shipping address, a medication), do not rely on either; confirm with the user before use.
  - **Add an audit trail for the unchecked step:** log every working-context edit (old value, new value, trigger message), so a wrong `replace` can be reversed and sampled for review.
- **Q2:** do the arithmetic for a real corpus. My worked version, with the assumptions marked:
  - **Training cost:** about 30 min × 8 GPUs = **about 4 H100-hours** per corpus for Llama-8B (paper's figure, unoptimized). At an *assumed* USD 2–4 per H100-hour, that is roughly **USD 8–16 per corpus version**.
  - **A team querying a codebase all week:** say 500 queries per week (assumed). The training cost is about USD 0.02–0.03 per query, so the trade is easy, before counting the memory and throughput savings.
  - **My course folder:** one user, say 35 queries a week (assumed). The same training cost is about USD 0.25–0.45 per query for the first week, falling slowly, and it must be redone whenever I add a paper. The saving per query is small at this scale, so I would not do it.
  - **A hidden precondition:** training a KV cache needs access to model weights and my own serving stack, so the arithmetic applies only to open-weights models (the paper uses Llama), not to a hosted API model. I'm inferring this from how Cartridges are trained, not from a statement in the paper.
  - **Composability:** it reframes a Cartridge from "a cache I rebuild" to "a library I build up": one per repo or document set, loaded together as needed, and a change touches one entry. My caveat: the paper shows composition works without joint training, but I would still test cross-corpus questions against ICL before relying on it.
  - **Stale Cartridge vs stale retrieval index:** a stale Cartridge is the more dangerous of the two, for these reasons:
    - **Detectability:** a retrieved chunk has a source and a date, so a stale answer can be traced; stale content inside a Cartridge is blended into the model's answer with no provenance.
    - **Repair cost:** re-indexing one document takes minutes; fixing a Cartridge means retraining the corpus.
    - **Staleness window:** an index can be near-real-time; a Cartridge is as old as its last training run (bounded by a nightly retrain at best).
    - **Equal weakness:** both can be silently stale, and neither marks superseded facts, which is the Q1 problem again.

---

## Cross-question takeaway

Both questions ask **what to do about change.** MemGPT's log keeps everything and is cheap to write to, but it has no idea what is current. Cartridges bake the corpus into a trained object that is cheap to serve, but cannot absorb a change without retraining. Either way, someone has to decide *when old knowledge stops being valid*, and the design question is where that decision is paid for: at write time, at read time, or at retraining time.

| System | Where knowledge lives | Cost of change | Who knows a fact is stale |
|---|---|---|---|
| MemGPT recall log | append-only messages | cheap to add, nothing removed | nobody, unless the model edits working context |
| MemGPT working context | small editable prompt block | one `replace` call | the model, if it notices |
| Cartridge | trained KV cache | retrain the corpus (~30 min on 8×H100 for 8B) | nobody; stale content is baked in |
