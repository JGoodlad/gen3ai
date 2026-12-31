# GROW-1, Amendment 2: how gate B is read (2026-12-30, before any strength number of stage B exists)

To [`../grow1_2026-12-24/PREREG.md`](../grow1_2026-12-24/PREREG.md), after [Amendment 1](../grow1_amendment1_2026-12-29/AMENDMENT.md). It has a folder of its own because stage B is
training and nothing is committed to the registration's folder under a live driver. **It changes no launch, rule, bar, seed or file.** It fixes what each class of gate B may be called.
Written by an agent of the orchestrator's.

**What was known when it was written.** Gate A's numbers ([result](../grow1_stage_a_2026-12-30/RESULT.md): D +1.66 pp). Of stage B: that student 1's first leg started at 18:04 PST on 2026-12-30. Its first
look comes after student 1's 40M steps, so no file of stage B has played a game of any cross.

*(A draft called "Amendment 2" on the branch `grow1-lr`, a learning-rate schedule for a second 20M, was never registered and is void.)*

## Why

Gate B compares two arms that differ in **size** (6.26M parameters against 2.61M) and in **the route**: the student began as a fresh network, copied its teacher online for 13M steps on half
forum teams while the controller cut its rate about eleven to thirteen times, then trained 10M steps under a fading anchor. X76, the control, is the teacher trained on. Both differences sit in one number.
No student of the teacher's own size exists. The students' +1.66 pp over the teachers at the start of stage B carries the same two differences.

## What is fixed now

1. **`AHEAD` says: this route, with this larger network, beats training our finals on, in-house, at equal GPU hours.** It does not say that size pays, or how much of the lead is size.
2. **`NOT-AHEAD` says: this route did not beat it at +40M steps.** It does not say that size does not pay, nor that the copy was bad: gate A read that. `BEHIND` beside it says this route is worse
   than training on; it does not give the reason either.
3. **PREREG §1's first line is narrowed.** "It can say whether size pays at our plateau, on this line, when the larger network does not have to re-learn what the finals know" now reads: *it can say whether
   this route with a network 2.4 times the size beats the finals' own continuation.* Its row "question" in §0 already asks that and stands.
4. **The tier line's "its result decides whether a larger network is trained at scale" is narrowed with it.** An `AHEAD` makes the ROUTE a candidate and buys what §1 says it buys, the registration of a Kakuna
   read. By itself it is not a ground for a larger network over one of our own size, because a same-size student might do as well for less. A `NOT-AHEAD` does not close size.
5. **What would separate them** is a student of the teacher's own size, distilled by the same recipe from the same teachers. Read at the end of stage A it can split stage A's +1.66 pp. It cannot split
   gate B's number: that needs the same-size students' own 40M steps of PPO too. Whatever such a control reads, gate B's class is not re-decided.
6. **The reported rows stay reported.** The students against the 460M finals and against COOL's finals (the teachers cooled for 20M steps) are printed beside the gate and move no class. A student ahead of a cooled
   teacher would weaken the cool-down as the explanation; it would not name size, because the other parts of the route remain.
7. **Gate A's +1.66 and gate B's `D` are not subtracted.** They have different controls (the 460M finals, X76's later files) and different deals (schedule seeds 4 and 6). "The lead grew" or "the lead faded" is read, if at
   all, on the reported rows of gate B's own cross.

## The control's file

By the registered rule (PREREG §5.2), X76's first 10M mark at or after the students' mean launcher hours, computed by the driver from the hours really spent. Stage A cost 1.46, 1.50 and 1.51 h a student and not the 3.3 priced;
with 13.2 h for stage B's two launches they stand near 14.7 h, which gives X76's **520M** files, not the 530M the page names "as priced" (510M if stage B is more than about 1.3 h a student faster than priced; 530M if it
is more than about 1.2 h slower). The rule decides. Nobody picks the file, and a mark other than 530M is not a deviation.
