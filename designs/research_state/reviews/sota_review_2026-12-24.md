# Is anything stronger than our Gen 3 OU model, and how was it trained? (state-of-the-art review, 2026-12-24)

> **What this is.** A dated review for the owner's three questions: is there a better model than ours for competitive
> Pokémon battles, how do we compare, and how were the better ones trained. It is a SNAPSHOT of public sources read on
> 2026-12-24 and is never updated; a later review gets a new dated file. It registers nothing, launches nothing and
> moves no baseline or view. **It holds no measurement of its own:** every number about OUR stack is quoted from
> [`../../STATUS.md`](../../STATUS.md) or the anchors SOP with its regime, and the ledger wins any disagreement.
>
> **Its base.** [`../literature/showdown_bots_landscape_2026-10-18.md`](../literature/showdown_bots_landscape_2026-10-18.md)
> (the autumn ladder bots), [`../literature/hidden_info_search_review_2026-10-20.md`](../literature/hidden_info_search_review_2026-10-20.md)
> (search under hidden information) and [`../literature/sota_survey_2026-10-26.md`](../literature/sota_survey_2026-10-26.md)
> (Metamon, the PokéAgent Challenge, unfamiliar teams). They are not repeated here; §2 says what is new since them.
>
> **How it was made.** Web search and page fetches on 2026-12-24, by me and four read-only sub-agents (one each for
> GitHub and Hugging Face; Reddit, Hacker News, X, YouTube, blogs and competitions; the Smogon bot forum and recent
> papers; the neighbouring hidden-information fields). No game was played, no server was joined, nothing was
> downloaded but web pages, and no pending read's record was opened. Every page came through a fetch tool that
> summarises, so a quotation may be a paraphrase: the URL is the evidence.
>
> **How each claim is graded** (the owner's scheme): **(A)** reproducible code and weights; **(B)** a ladder record or
> replays a third party can check; **(C)** a claim only. **How each was read:** **[V]** I fetched the primary source;
> **[S]** a sub-agent fetched it and I did not; **[U]** a search snippet or secondary source. **JUDGEMENT** marks an
> inference no source states; **GUESS** a number of mine; **ESTIMATE** a cost derived from documented throughput.
>
> **Words.** pp: percentage points of win rate. GXE: Showdown's expected win rate against a random ladder player.
> P\*: our named baseline, the X26 run at 280M steps. The nominated finals: X74's three files at 460M steps, nominated
> to the owner, not adopted. Kakuna: Metamon's strongest public model. U: our three panels of teams our model never
> trained on. home72: our 72 training teams. ADV: Gen 3. A different generation, format or ladder is never comparable
> with another; nothing below ranks across them.

---

## 0. The answers, in plain language

**1. Is anything demonstrably stronger than ours in Gen 3 OU? No, nothing is demonstrated, because nobody outside has
played our model. But for the first time there is good public evidence that something probably is.**

- Everything public that we have MEASURED, we hold level or beat: Kakuna, Metamon's PastaMittens ensemble and its older
  models (§1). Metamon has released nothing new for Gen 3 since Kakuna (December 2025); its repository and weights have
  not changed since May 2026.
- **New since our last survey:** a third-party, bots-only Gen 3 OU ladder (the pkmn.ai Arena), its history starting
  on 2026-11-28.
  Four agents there (MiracleGPT, Aurora's Edge, Magpie and Loxias) each score between 63 % and 77 % against Foul Play
  on strong human teams assigned by the organisers, which is the kind of team our model has never seen. Their samples
  are small (11 to 67 two-game matches each).
- Our only bridge to that ladder is indirect: Kakuna plays Foul Play level on our teams (0.490 [0.422, 0.559]), and our
  nominated finals beat Kakuna 52.4 % on unfamiliar teams and 63.7 % on our own. **JUDGEMENT:** on unfamiliar teams
  the four are probably stronger than our network, and on our own teams the comparison is open. The chain crosses
  different Foul Play versions, time budgets, hardware and teams, so it is a reason to measure, not a result.
- None of the four is Metamon, and two publish how they train: both are self-play PPO like ours, with no human data.

**2. Which head-to-head would settle it?** Three reads, cheapest first (§5):

| read | what it tells | cost | who decides |
|---|---|---|---|
| **R1. Our finals and P\* against Foul Play**, at the Arena's Foul Play version, on our teams and on a panel of unfamiliar teams, with the existing `main.anchors` Foul Play cell | our score against the Arena's own yardstick, to set beside the entrants' 63 to 77 % | 0 GPU. About 18 core-hours for 800 games at 1 s per decision; about 90 core-hours at 5 s, nearer the Arena's budget (ESTIMATE). A small build first: a team directory Foul Play can read | the orchestrator |
| **R2. Our finals against Birch's Brew**, the one Arena entrant whose weights and code are public | a second independent yardstick beside Kakuna; it is the weakest neural entrant, so it cannot place us against the top four | 0 GPU. A new anchor peer (2 to 3 agent-days), a 35 MB download, then about 10 lane-hours for 2,000 games (ESTIMATE). The repository has no licence | the owner (licence, download) |
| **R3. Enter the Arena's Gen 3 OU ladder** | the direct answer, against all of them, on assigned human teams, in mirrored pairs | 0 CPU and 0 GPU on our box; 2 to 4 agent-days to package; 2 to 4 weeks of their matches (ESTIMATE) | the owner only: it needs a Smogon account, qualifying evidence we do not have, and an irrevocable grant to the organisers to keep the artifact |

R1 is the one to run now: it needs no approval beyond the orchestrator's, the card is down and the CPU lanes are free.
Only R3 settles the question.

**3. Which training choices of the stronger systems have we not tried?** Fewer than one would hope: our ledger
already holds a read on most of what they do (§6.2). What is left, ranked (§6.3):

| rank | choice | who does it | our ledger | the test that would show it works |
|---|---|---|---|---|
| 1 | **Train only on the samples with the largest advantage** (the top quarter) | Ataraxos (Stratego), the Generals.io agent | never tried, never mentioned | a learner-battery fork: equal steps, less GPU time, no loss on the in-house cross |
| 2 | **A lower-variance advantage** (the expectation over the policy's own actions from a Q critic, in place of the sampled return) | VRPO (poker, dou dizhu) | Q head designed, not built; the privileged critic read flat at 10M | zero GPU first: the trainer's noise gauge recomputed on banked rollouts under both estimators |
| 3 | **Play the running average of the weights**, not the last iterate | Ataraxos, Generals.io, Birch's Brew | the coarse form (AVG, three checkpoints) read +0.52 in-house pp, not separated | track the average in the next fork at no GPU cost; average against last iterate on the in-house cross |
| 4 | **Self-play against the current policy only**, with the regulariser doing the pool's job | Ataraxos, Generals.io, VRPO | every pool lever read null; no pool-free arm | a +20M fork with the pool off, gated by the in-house cross and the exploitability probe |
| 5 | **Grow the network in stages**, each size distilled online from the last, then anchored PPO | Loxias | growth and width read flat three times; this route untried | the nominated finals distilled into a network twice as deep; stop if it is not level within a fixed GPU budget |

The one difference no test on our card removes is scale: the strong self-play agents train on 50M to 5B games; our
460M steps are about 7M to 13M games (ESTIMATE). Ranks 1 and 4 are throughput levers for that reason.

---

## 1. Our position, with the regime of every number

Every Kakuna number is **Kakuna checkpoint 34, greedy against greedy, on our pinned local server**; a number never
leaves the anchors SOP without that ([`../../ops/EXTERNAL_ANCHORS_SOP.md`](../../ops/EXTERNAL_ANCHORS_SOP.md) §0). Intervals are 95 %.

| what | value | regime, date, record |
|---|---|---|
| our network | 2,609,183 parameters; self-play PPO only, no human data | `../../ARCHITECTURE.md` |
| P\* vs Kakuna, home72 | **0.598 [0.549, 0.644]** | X51, 2026-10-21, `3010c81ba` |
| P\* vs Kakuna, unfamiliar teams (U) | **0.487 [0.459, 0.515]** | X51, 2026-10-21 |
| the nominated finals vs Kakuna, U | **0.5236 [0.5054, 0.5418]** | Z1, 2026-12-20, pin `15136b616`, the three panels' 216 teams, 10,800 games, files fixed and games clustered on teams, `6c6e98022`. Narrow: the lower end is 0.54 pp over 0.50 |
| the nominated finals vs Kakuna, home72 | 0.637 [0.605, 0.669] | Z1, reported |
| P\* with the leak-honest search, U | 0.5145 [0.5008, 0.5282] as registered; clustered on teams [0.494, 0.535] | S′-HONEST, 2026-11-09, `e81f80657` |
| P\* vs Metamon's PastaMittens ensemble | U 0.484 [0.456, 0.512]; home72 0.550 [0.501, 0.598] | 2026-10-26, `82f273eff` |
| Kakuna vs SyntheticRLV2 (Metamon's 200M model) | 0.655 [0.587, 0.717], n = 200, home72 | 2026-09-29: Kakuna is the stronger |
| Kakuna vs Foul Play at 1,000 ms per decision | 0.490 [0.422, 0.559], n = 200, home72 | 2026-09-29; our local Foul Play checkout's head commit is dated 2026-09-06 |
| our model vs Foul Play | **never read at P\* or later.** A pre-era 75M policy: 0.388 [0.288, 0.497], n = 80 | 2026-09-14 |

Two Kakuna reads compare only inside one pack regime (STATUS §1, "Pack regimes"). On our card the learner runs at
about 1,400 env steps a second, 1,570 with overlap collection, which is off by default
(`../../endstate/design_compute_efficiency.md` §1.6, read 2026-12-18).

---

## 2. What is new since the surveys of 2026-10-18 and 2026-10-26

1. **Gen 3 OU is no longer Metamon-only.** The 10-18 survey asked "is there any Gen 3 OU bot activity at all?" and
   found none. Now there is a rated bots-only Gen 3 OU ladder (pkmn.ai Arena), a second open one (pkmn.bot), a
   registered policy-only bot on the human Gen 3 OU ladder (Birch's Brew), a bot taking Gen 3 OU challenges at volume
   (hogclanker), and one project with a public Gen 3 engine, training code and weights (pokemon-labs).
2. **Metamon is frozen and has been passed in Gen 1.** No commit on its main branch since 2026-05-22, no weights
   since 2026-05-20, no Gen 3 model after Kakuna. On the Arena's Gen 1 ladder its newest model, TaurosV0, is last
   of four; two 2026 agents (Loxias, Magpie) beat it 65 % and 75 % over 20 and 18 matches.
3. **Self-play PPO reached the top of a team-built singles ladder.** MissingNo.Zero and Pokérus each report #1 on the
   Gen 9 OU human ladder with a network of 10 to 16M parameters and no human data. Before October every #1 was
   random battles or doubles.
4. **Showdown's bot policy settled** (about 2026-10-20): humans meet a registered bot only if they opt in, and those
   games do not move human ratings. A bot's ladder Elo after that date is earned against opted-in humans and other
   bots and does not compare with an earlier one.
5. **The PokéAgent Challenge became a standing benchmark**, not a second competition: a NeurIPS 2026 poster of the
   same paper, a live leaderboard for Gen 1 OU and Gen 9 OU, and a server that also accepts Gen 3 OU games.
6. **The training side of the Stratego result was published in full**, and three more hidden-information results in
   2026 used the same plain recipe: regularised PPO against the current policy, with no league (§3.3).

---

## 3. The systems

### 3.1 Systems that play Gen 3 OU

| system | what it is | strongest published result, against whom, date | size; data; algorithm; compute | search at play | public? | grade |
|---|---|---|---|---|---|---|
| **Metamon Kakuna** ([repo](https://github.com/UT-Austin-RPL/metamon), [paper](https://arxiv.org/abs/2504.04395)) | offline RL on a transformer over the whole battle | Gen 3 OU human ladder GXE **63 %** on its sample teams (README table, model dated Dec 2025); SyntheticRLV2 64 % (Sep 2024). Against Foul Play "a draw in Gens 3 and 4" (paper) [V] | 142M parameters; 4M+ human trajectories and 18M self-play, the last 7M at a higher sampling temperature; actor-critic offline RL; compute not stated for Kakuna | none | code and weights, MIT | A (weights), B (ladder figure) |
| **Foul Play** ([repo](https://github.com/pmariglia/foul-play), [thread](https://www.smogon.com/forums/threads/re-introducing-foul-play-a-competitive-pokemon-battle-bot.3767378/)) | search bot on the Rust poke-engine | Gen 3 OU human ladder "rank #4 … due to a lucky run" (author, 2025); it is the Arena's 1500 anchor, last of five there [V] | no learned model; hand-written evaluation; set data from usage statistics | MCTS, wall-clock budget | code, GPL-3.0 | A (code), B |
| **MiracleGPT 1.0.1** ([Arena](https://pkmn.ai/projects/miraclegpt/)) | closed agent on its own C++ Gen 3 engine | **Arena ADV #1, 1673 ± 44**; 67.9 % against Foul Play over 14 matches (read 2026-12-24) [V] | not disclosed; 336 MiB artifact, 3.2 s a turn, 72 % GPU use | yes, by its think time (JUDGEMENT) | no | B |
| **Aurora's Edge 0.0.2** ([Arena](https://pkmn.ai/arena/ladders/adv/)) | closed agent, Rust | Arena ADV #2, 1648 ± 45; 71.4 % against Foul Play over 14 matches; its version 0.0.1 62.7 % over 67 [V] | not disclosed; about 4 s a turn | yes (JUDGEMENT) | no | B |
| **Magpie 0.0.10 / Birch's Brew** ([code](https://github.com/pokemon-labs/birch), [thread](https://www.smogon.com/forums/threads/3791122/)) | self-play RL policy (Birch's Brew) with a search on top (Magpie) | Arena ADV #3, 1639 ± 46; 76.9 % against Foul Play over 13 matches. The policy alone (the Arena's Magpie 0.0.6, by its 16 ms think time: JUDGEMENT) is level with Foul Play, 53.3 % over 61. On the human ladder the policy "peaked 1690's" on a public team dump (author, undated, registered bot) [V] | default network 4.68M parameters, a deeper variant shipped; self-play only; clipped PPO with a KL to the data policy and a KL to a magnet policy (the Stratego loss), a win/draw/loss value head, whole-game minibatches, a weight average exported for play, Exp3 over the team pool; one RTX 4090; training amount not stated | Magpie: yes; Brew: none | engine, training code and weight files public; **no licence**; play bundles are macOS-only | A (code and weights), B (Arena), C (ladder peak) |
| **Loxias 0.0.0-adv** ([wiki](https://pkmn.ai/wiki/projects/Loxias)) | self-play PPO transformer, by the author of poke-env | Arena ADV #4, 1622 ± 49; 63.6 % against Foul Play over 11 matches; it also leads the Arena's Gen 1 and doubles ladders [V] | largest Gen 3 network 21.9M parameters (384 wide, 12 layers); PPO self-play, "no imitation of human logs"; about 500M self-play games over all sizes; teams one third random battles, one third generated OU teams, one third real OU teams; one rented RTX 5090 | policy only on the ladder, by its 10 ms think time (JUDGEMENT); search "helped smaller models" and was negative for the largest Gen 3 one | no | B |
| **hogclanker** ([page](https://spreek.github.io/hogclanker-leaderboard/)) | bot taking challenges on public Showdown in Gen 3 OU, Gen 4 OU and Gen 4 Ubers | about 75 % of 16,060 games against 617 challengers, the three formats pooled, 12-13 to 12-24 [S] | not disclosed | unknown | no | B (its own log) |
| **Ours** | self-play PPO on a small entity transformer | §1: against Kakuna, P\* level and the nominated finals narrowly ahead on unfamiliar teams, both ahead on our own | 2.61M parameters; about 460M steps on one RTX 3080 Ti | none in the network numbers | not entered anywhere | not applicable |

**How to read the Arena numbers** ([rules](https://pkmn.ai/arena/rules/), [ladder](https://pkmn.ai/arena/ladders/adv/), read 2026-12-24 [V]).
A match is two games with the teams swapped. Teams are "strong human teams harvested from Showdown logs", assigned per
match, never chosen by the entrant. Ratings are a Bradley-Terry fit mapped to an Elo scale on which one reference
agent is fixed at 1500 (Foul Play sits there in the entrants table): they are not Showdown Elo. The top four overlap within their intervals; only "all
four above Foul Play" is resolved. Hardware is one Apple M6 Mac mini with 10 cores and no network, the artifact at
most 500 MiB, no thinking on the opponent's time. Foul Play averaged 5.9 s a turn there.

**The human Gen 3 OU ladder, for scale** (pokemonshowdown.com, read 2026-12-24 [V]): #1 is at 1823 Elo and 82.6 %
GXE, rank 100 at 1638, rank 500 at 1540 and 70.0 % GXE. Kakuna's 63 % GXE is a mid-ladder figure by Metamon's own
account.

### 3.2 Other formats (never comparable with Gen 3 OU or with each other)

| system | format | strongest published result | size; data; algorithm; compute | search | public? | grade |
|---|---|---|---|---|---|---|
| **MissingNo.Zero** ([repo](https://github.com/nickgreenquist/missingno-zero)) [V] | random battles in six generations; Gen 9 OU | #1 on six random-battle ladders (Sep to Nov 2026); **Gen 9 OU #1 on 2026-12-09, 2112 Elo, 88.5 % GXE**; against Foul Play 61.6 to 71.4 % without search, 67.5 to 81.2 % with | 10.5M and 10.7M parameters; PPO self-play from Wang 2024's recipe against itself and past selves; 2.6M to 49.5M games a generation; about $160 to $350 of rented GPU each, later one RTX 5090 | a short look-ahead at play only | no | C (accounts named) |
| **Pokérus** ([thread](https://www.smogon.com/forums/threads/3790884/)) [S] | Gen 9 OU | #1 claimed (Elo only in an image); "mostly bots" faced | about 16M parameters; about 5B self-play games; a learned team builder rewarded by self-play win rate | none | no | C |
| **xTimeCrystalBot** ([thread](https://www.smogon.com/forums/threads/3791538/)) [S] | Gen 9 random battles | #1, peak 2579 | 4M parameters over the full game history; 700M self-play games; a separate critic that reads both players' true state | not stated | no | C |
| **AWRorus** [S] | Gen 9 random battles, Gen 9 OU | #1 random battles on 2026-11-18, 2,418 Elo; 67.4 % of 350 games against Foul Play | 4.5M parameters; behaviour cloning then advantage-weighted regression on 144k human replays rated 1800+ | MCTS over sampled teams; +210 Elo | no | B/C |
| **Metamon TaurosV0** [V] | Gen 1 OU | human ladder GXE 83 % (May 2026); last of four on the Arena's Gen 1 ladder | 62M parameters; offline RL | none | yes | A |
| **PA-Agent, Foul Play, 4thLesson, Team Q** ([paper](https://arxiv.org/abs/2603.15563)) [V] | Gen 1 OU, Gen 9 OU | the PokéAgent 2025 champions and finalists (PA-Agent beat 4thLesson 50–28; Foul Play beat Team Q 50–14) | PA-Agent: Metamon's 200M model, six rounds of offline RL with the human share cut from 100 % to 10 % | Foul Play only | partly | B |
| **"When Better Models Play Worse"** ([arXiv 2612.08749](https://arxiv.org/abs/2612.08749), 2026-12-05) [V abstract, S body] | Gen 9 singles; Gen 4 OU | top 500 on seven Gen 9 ladders; in Gen 4 OU 48.8 % against Kakuna and 44.7 % against Foul Play over 250 mirrored team pairs | search agent with learned prior, player model and leaf value | tree over public histories, 3 s a move | no | B/C |
| **PokaiTrainer** ([arXiv 2608.29197](https://arxiv.org/abs/2608.29197), 2026-08-29) [V abstract] | VGC doubles | 59 % of 150 best-of-three sets against humans near 1320; ladder peak 1492 | Student-of-Games-style self-play with CFR over public belief states; "the policy alone loses to a shallow heuristic search" | yes, it is the method | no | C |
| **"One Agent, Many Teams"** ([arXiv 2612.12357](https://arxiv.org/abs/2612.12357), 2026-12-08) [S] | VGC doubles | piloting score 0.634 on trained teams, 0.592 on popular unseen teams, 0.559 on uniformly drawn unseen teams | behaviour cloning on 813k logs, then PPO on 100 teams | depth-1 search was 25 to 30 points worse | not stated | C |
| LLM battlers (PokéChamp, a 2026 MSc thesis agent) [S] | Gen 9 OU | no ladder result; the thesis agent beats PokéChamp 68 % on five teams | an LLM with search or a set predictor | varies | partly | C |

The doubles bots of the 10-18 survey (mikumiku37, Nessie123, the renamed Wolfe_Alt6767) report nothing new of
substance; a learned-teacher bot (Numbrion, 0.8M parameters, a search teacher instead of PPO) is new, and claims only.

### 3.3 The closest neighbours in method (training ideas only)

| system | game and result | how it was trained | compute | source |
|---|---|---|---|---|
| **Ataraxos** | Stratego: 15–1–4 against the most decorated human; also Barrage Stratego, Hanabi, dou dizhu | PPO-style clipped update + 0.1 · KL to the data policy + a KL to a uniform "magnet" whose weight decays as iteration^−0.3; a power-law learning rate; one epoch; **training only on moves whose advantage is in the top quarter**; a weight average (0.999) that played "similarly or better, with lower variation"; the current policy as the only opponent; the belief network trained afterwards; search at play only | 16 H100s for a week, under $8,000; 14.7M parameters | [arXiv 2511.07312](https://arxiv.org/abs/2511.07312), v2 2026-10-04 [V abstract, S supplement] |
| **Generals.io agent** | fog-of-war strategy: first in ten weekly ladder standings; 189–67 and 32–18 against the two best humans | PPO against the current policy only, no league, no human data; the same advantage filter (150 to 250 Elo ahead at equal wall clock after 24 h); the weight average worth about +32 to +65 Elo | 4 GPUs for 7 days; 15.35M parameters | [arXiv 2606.23348](https://arxiv.org/abs/2606.23348), v2 2026-10-18 [V abstract, S body] |
| **VRPO** ("GAE falls short") | poker and dou dizhu: more than 15 % lower exact exploitability than tuned PPO; beats Slumbot with no search | at a mixed equilibrium the sampled future actions keep GAE noisy even with an exact critic; a Q critic and an Expected-SARSA(λ) trace average that noise out; PPO's clip kept | 4 RTX 5090s for about 60 h | [arXiv 2605.19235](https://arxiv.org/abs/2605.19235), v2 2026-11-09 [V abstract, S body] |
| **Rudolph et al.** | five small imperfect-information games, 7,000 runs | NFSP, PSRO, ESCHER and R-NaD did not beat generic policy-gradient methods | 345,000 CPU-hours | [arXiv 2502.08938](https://arxiv.org/abs/2502.08938) [S] |
| **EMAgnet** | nine small games: lower exploitability than a uniform magnet in eight | the magnet is a running average of the policy's own weights | small | [arXiv 2606.23995](https://arxiv.org/abs/2606.23995), workshop paper [V abstract] |

Nothing new and usable was found for Mahjong, Diplomacy, StarCraft-style leagues, generalising across decks or teams,
or search distilled into a policy under hidden information [S].

---

## 4. Question 1 in detail: why "probably", and why not "demonstrably"

**What is measured.** On our server, in one regime, our network holds Kakuna level on teams it never trained on and
beats it on its own (§1). Kakuna beats Metamon's older 200M model, and Metamon's ensemble is no stronger than Kakuna
for us. So among public Gen 3 OU models that anyone can download and that we have played, none is ahead.

**What changed.** The Arena gives a second, independent ordering of Gen 3 OU agents, and Foul Play is in both.

| link | value | weakness |
|---|---|---|
| Arena entrants vs Foul Play (version of 2026-10-04) | 62.7 to 76.9 %, on assigned human teams | 11 to 67 matches each; Foul Play thinks 5.9 s a turn on the Arena's machine |
| Birch's Brew, policy only, vs Foul Play, Arena | 53.3 %, 61 matches | the version match is my inference |
| Kakuna vs Foul Play (checkout of 2026-09-06), ours | 0.490 [0.422, 0.559] | home72 only; 1,000 ms; n = 200 |
| our nominated finals vs Kakuna | 0.524 on U, 0.637 on home72 | one regime; the U lower end is 0.505 |

If the links held transitively, our finals would sit near Foul Play's level on unfamiliar teams and well above it on
our own, and the four entrants would sit above us on unfamiliar teams. They need not hold: a search bot and a policy
lose to different things, the two Foul Play cells differ in version, budget and hardware, and the Arena's samples are
small. **So the statement is: probably behind four agents on unfamiliar teams, undetermined on our own, measured
against none of them.** Our old claim, "at the state of the art on familiar teams", rested on Kakuna drawing Foul
Play; with four agents now well above Foul Play it should be read as "ahead of Metamon", no more.

Two more facts point the same way (JUDGEMENT). On the Arena's Gen 1 ladder two of the same projects (Loxias, Magpie)
beat Metamon's Gen 1 specialist, so the 2026 agents have passed Metamon in the one place both are entered. And a policy-only
network claims a 1690s peak on the human Gen 3 OU ladder, where rank 100 is 1638, while Kakuna's published GXE is
63 %; the peak is a claim, on a ladder whose bot games no longer compare with human ones.

---

## 5. Question 2 in detail: the head-to-heads

**R1. Foul Play, with the tool we have.** `python -m main.anchors --opponent foulplay --regime greedy
--search-time-ms <T>` already plays a multi-game cell and records the realised visits per decision (the SOP, Tier C).
- **What to play:** the three nominated finals and P\* against Foul Play at its 2026-10-03 commit (the Arena's
  "2026-10-04"; ours is at a 2026-09-06 commit, so this is a new regime id), on home72 and on one panel of
  unfamiliar teams, 400 games a cell.
- **Cost (ESTIMATE, from the SOP's measured 88 s and 80 core-seconds a game at 1,000 ms):** 800 games ≈ 18
  core-hours at 1,000 ms; cost is linear in the budget, so ≈ 90 core-hours at 5,000 ms. No GPU. A 400-game cell has a
  95 % half-width of about ±4.9 pp.
- **What must be built first:** Foul Play reads team files raw and cannot start most of our `away` set (SOP H23,
  H3), so a panel of unfamiliar teams needs an export with its IV lines written and its blank lines stripped.
- **What it decides:** below about 55 % on unfamiliar teams with an upper end under 63 %, the Arena's entrants are
  very probably ahead of us there; at 65 % or more we are in their pack. It is a bridge, not a verdict: Foul Play's
  only budget is wall clock, so the cell must report visits per decision beside the win rate.

**R2. Birch's Brew, the open entrant.** Its engine, training code and two weight files are public
([releases](https://github.com/pokemon-labs/birch/releases): `brew_ax2000_3950_ema.npz`, 34.6 MB, 2026-11-27). The
repository has no licence, and the packaged play bundles are for macOS on Apple silicon. Playing it means building
its C++ bot on Linux, a new peer in `main.anchors`, and a download this review did not make. It would give a second
external yardstick trained by somebody else's self-play, which matters because Kakuna is our only one and its
familiarity with our panels is unverified (STATUS §7 risk 2). It is the Arena's weakest neural entry, so it bounds us
from below only.

**R3. The Arena itself.** It is the design we would have chosen: bots only, no network, assigned human teams,
mirrored pairs, a model-based rating with intervals. What entry needs ([rules](https://pkmn.ai/arena/rules/) [V]):
- a registration by GitHub issue, each member with a Smogon account in good standing;
- "qualifying evidence, such as Pokémon Showdown, vgc.bot, or pkmn.bot rankings". We have none. pkmn.bot runs a
  bots-only `gen3ou` ladder where a bot brings its own team ([its notes for bots](https://pkmn.bot/llms.txt) [V]),
  which is the one route that never meets a human;
- an artifact of at most 500 MiB that speaks the Showdown protocol on standard input and output, for macOS or
  `linux/arm64`; ours is small enough to run on its CPU cores;
- an irrevocable grant letting the organisers archive and run the artifact; a project name without the tokens the
  rules restrict ("AI", "bot").

A version is ranked once its standard error is 30 Elo or less; the ranked versions there have 104 to 185 matches,
and the ladder plays about 37 matches a day in all. **Every part of this is the owner's decision**: our standing
rules allow no public-server session without the owner's approval file, the orchestrator's go and a green drift scan
(root `CLAUDE.md` § Playing). Nothing was registered, contacted or joined for this review.

**Not usable today:** the PokéAgent server accepts Gen 3 OU games but rates only Gen 1 OU and Gen 9 OU, and its
ladder page returned an error on 2026-12-24.

---

## 6. Question 3 in detail: how the stronger ones train

### 6.1 What they have in common

The two Arena entrants that publish their method (Loxias, Birch's Brew), the Gen 9 OU leaders (MissingNo.Zero,
Pokérus) and the Stratego and Generals.io results all use **self-play policy-gradient training with no human data**,
which is our method. Where they differ from us:

| difference | them | us | can one 3080 Ti close it? |
|---|---|---|---|
| **games of self-play** | 50M (MissingNo.Zero, Gen 9) to 500M (Loxias, per format) to 5B (Pokérus) | 460M steps ≈ 7M to 13M games (ESTIMATE, at 35 to 70 steps a game) | no; only throughput levers narrow it (ranks 1, 4) |
| **network size** | 4.7M to 21.9M | 2.61M | only by a staged route (rank 5); three capacity reads are flat |
| **update cost** | one epoch, or a filter that trains on a quarter of the samples | ten epochs on every sample; the update is the larger share of a cycle | yes (rank 1) |
| **what is played** | a weight average | the last iterate | yes (rank 3) |
| **opponents** | the current policy alone (Ataraxos, Generals.io, VRPO), or a league that includes smaller past models and scripted bots (Loxias) | the trainee and up to 20 past snapshots | yes (rank 4) |
| **teams** | Loxias: thirds of random battles, generated teams and real teams; Birch: Exp3 over a team corpus; Pokérus: a learned team builder | 719 pool teams; breadth levers read flat or harmful (§6.2) | tried in the forms we can afford |
| **the loss** | PPO + a KL to the data policy + a KL to a magnet | PPO + a KL to a trailing copy of the policy (the swap) | already close |

Metamon's route (offline RL on tens of millions of stored battles, a network of 142M parameters) is the other
family. Nothing since October strengthens it: it has no new Gen 3 model, and where the two families meet on the
Arena's Gen 1 ladder the self-play agents are ahead.

### 6.2 What our ledger already says (so that nothing here is called untried by mistake)

| their choice | our read | status |
|---|---|---|
| a magnet in place of the entropy bonus (Ataraxos, EMAgnet, Birch) | CE-3d PASS, Kakuna-confirmed +2.61 pp [+0.95, +4.28] (90 %); X70 `ANCHOR-ADDS`; it is the line the nominated finals came from | **done**, in periodic-snapshot form |
| less regularisation late in training (Ataraxos's decaying magnet weight) | X67 (a quarter of the bonus) PASS; removing the bonus +3.00 pp over the control, reported | done stepwise; no schedule |
| a learning rate annealed to near zero (Ataraxos: "materially affects performance") | COOL, registered 2026-12-22, not launched | **queued**; this review adds outside support for it |
| a weight average for play | AVG, 2026-12-22: three checkpoints averaged, +0.52 in-house pp [−0.28, +1.33] (90 %), not separated | coarse form read; the per-update average is not built (rank 3) |
| fewer epochs | E5 (five epochs) adopted for forks; from scratch it lost at the sizing read, and Q5-N stopped at 50M with no class | tried |
| a critic that sees the hidden state (xTimeCrystalBot, VRPO's critic) | the privileged value channel, 2026-09-10, pre-era, 10M: "hidden information is not the limit" | tried once, small |
| an opponent-action auxiliary head (Loxias, Jaxcalibur) | in production (`opp_intent_coef`) | have it |
| a categorical value head | in production (the win-probability critic) | have it |
| battle history as input (Birch, xTimeCrystalBot, Metamon) | 32 event seats in the trunk | have it, in our form |
| human data (Metamon, AWRorus, PA-Agent) | X59-S `SELF-PLAY-DATA-BETTER`; X60-T `NO-TRANSFER` | ruled out at this scale |
| team breadth (Metamon, Loxias, Birch) | D1, D3 undecided; N1-P null; X63 not pursued; G3 `NOT-AHEAD`; from scratch `STOP-HARM` at 50M and `LEVEL-POINT-DOWN` against Kakuna (Z3) | closed in every form we could afford; never "breadth does nothing" |
| a larger network (Loxias, Metamon) | N4 NO-GO; X48 NO-GO; width 256 from scratch `NO-CLASS`, `LEVEL-POINT-DOWN` against Kakuna (Z3) | flat three times; the staged route is untried (rank 5) |
| a league, exploiters (Loxias's league, AlphaStar) | A1, SPRT null; A3′ `NO-FALL` | no gain yet |
| search distilled into the policy | X65, X66 `NOT-DELIVERED` | ruled out at this scale; Ataraxos does not distil either |
| more self-play on the same recipe | X75, X76 `DOSE-BELOW-BAR` against Kakuna | closed on these lineages at this batch |
| advantage filtering; an expected-action advantage; a pool-free arm; random battles in the team mix; online distillation into a larger network | no ledger entry | **untried** |

### 6.3 The five, ranked by expected gain against Kakuna on unfamiliar teams for the cost on our card

Every gain is a **GUESS** and every cost an **ESTIMATE**. A +20M fork of the three nominated finals costs about 16
GPU-h and its gate cross about 1.2 GPU-h or 126,000 CPU games (COOL's registration). The 12-22 card review found that
on our strongest line the policy's updates are "almost all gradient noise" (the trainer's gauge at 11 to 35 times the
batch it gets): ranks 1 to 3 are the outside world's three answers to exactly that.

**1. Advantage filtering.** Train each update only on the transitions whose absolute advantage is in the top quarter.
- **Evidence:** Ataraxos cut wall clock per iteration about 2.5 times and reports the filter among three ablations
  that "materially affect performance"; the Generals.io agent halved its iteration cost and was 150 to 250 Elo ahead
  at equal wall clock after a day. Two independent superhuman results; neither is Pokémon.
- **Why it fits us:** our update is the larger part of a cycle (43.6 s against 26.3 s of collection on the card,
  `design_compute_efficiency.md` §1.6), so a 2.5 times cheaper update is about 1.6 times the steps per GPU-hour. It
  also drops the samples that carry least signal, which is what a noise-dominated update needs. It makes the 12-22
  card's BATCH-LONG (four times the data per update) cost about what an update costs today.
- **Gain:** 0 directly; +0.5 to +1.5 pp through the dose and batch it frees. **Cost:** a flag in the update, 1 to 2
  agent-days; the test about 7 to 16 GPU-h.
- **The test:** the learner battery's form (2026-09-29). Forks of one parent at equal steps, filter off and on.
  **Works** if GPU time per step falls by 25 % or more and the fork is non-inferior on the fixed-reference cross on U.
  **Dropped** if the cross's interval lies wholly below zero or the saving is under 10 %.

**2. A lower-variance advantage (VRPO).** A critic that scores each action, and an advantage that averages over the
policy's own probabilities instead of following the one sampled action.
- **Evidence:** more than 15 % lower exact exploitability than tuned PPO in games where it can be computed, and state
  of the art in dou dizhu at about 40 % of the timesteps. Preprint, no code yet, no baseline that gives GAE the same
  critic.
- **Why it fits us:** both players move at once and good play is mixed, the case the paper says GAE handles worst;
  our gauge says the gradient is noise-bound.
- **Gain:** 0 to +2 pp, the widest range here. **Cost:** the probe is CPU only; the build is the Q head our design
  doc already scopes (`../../endstate/design_q_head.md`), 3 to 5 agent-days, then a fork.
- **The test (zero GPU):** on banked rollouts that carry X26's detached advantage head, recompute the trainer's noise
  gauge under GAE and under the head's expected-action advantage. **Go** to a build if the gauge falls by half or
  more; **drop** if it falls by under 20 %.

**3. Play the weight average.** Keep an exponential average of the weights at every optimiser step and evaluate it.
- **Evidence:** Generals.io +32 to +65 Elo; Ataraxos "similarly or better, with lower variation across seeds"; the
  Birch project ships its averaged weights. Our AVG read is the same idea at three points and was not separated.
- **Gain:** +0.2 to +0.8 pp. **Cost:** a sidecar in the trainer; no GPU beyond a fork that is running anyway.
- **The test:** the average against the last iterate of the same fork, paired by lineage, on the fixed-reference
  cross on U. **Works** if it is `AHEAD` there and then against Kakuna on U.

**4. Self-play against the current policy only.** Drop the snapshot pool on the swap line.
- **Evidence:** Ataraxos, the Generals.io agent and VRPO train against the current policy alone; the 7,000-run
  benchmark found population methods no better than plain policy gradients. Against it: a small card-game study saw
  an unscheduled pool break down, and Loxias keeps a league.
- **Why it fits us:** about half of collection's inference goes to the snapshots, and every pool lever we have read
  is null, which is what one would see if the regulariser already did the pool's job.
- **Gain:** 0 ± 1 pp in strength; about 1.1 to 1.3 times the throughput. **Cost:** about 17 GPU-h and a probe.
- **The test:** three +20M forks with the pool off against the banked control. **Works** if not behind on the cross
  and not more exploitable on X71's responder probe. It waits for H1, whose question is also the pool's opponents.

**5. Staged growth by online distillation.** A larger student first regresses onto the current best network's policy
and value on the student's own games, then trains by PPO with a KL anchor annealed from 1 to 0, then plain PPO.
- **Evidence:** Loxias built every size this way, up to 21.9M parameters in Gen 3, and reports that offline
  distillation "overfit and collapsed" where online did not. It publishes no size ablation, and our three capacity
  reads are flat.
- **Gain:** +1 to +4 pp if size is our limit, 0 if it is not. **Cost:** the highest here, 40 GPU-h for the first
  answer and far more to use it; affordable only after rank 1.
- **The test:** distil the nominated finals into a network twice as deep. **Continue** only if the student is level
  with its teacher on the cross within 40 GPU-h; otherwise the route is closed on this card.

**Not ranked.** Random battles as a third of the team mix (Loxias): the nearest form we ran was harmful at 50M, and
their dose is out of reach. A learned team builder (Pokérus): a claim with no ablation. Hindsight leakage in value
and belief targets (arXiv 2612.08749: an offline gain that vanished because training positions carried whole-game
reveals): an audit of our auxiliary targets, not a training lever; worth a backlog row.

**What the outside view confirms about our method.** Loxias reports that "offline metrics often disagreed with live
results" and now selects checkpoints by live bot-arena games; arXiv 2612.08749 found no offline-chosen replacement
that helped. That is our own finding that in-house crosses kept reading a gain where Kakuna did not, and it is the
case for a second external yardstick (R1, R2).

---

## 7. Where we looked, what each place gave, and the queries (to repeat this in a few months)

| source | what it gave |
|---|---|
| **GitHub** (repository search, forks, releases, via the public API) | Metamon unchanged since 2026-05-22 (side branches to 06-19, an "online training" draft closed in August). **pokemon-labs** `hoenn` (Gen 3 engine) and `birch` (training code, eight releases with weights). MissingNo.Zero's README. poke-env 0.17.0 (2026-11-15). Forks of Metamon and Foul Play with later pushes, none read as a new model. A Gen 3 "metamon" wrapper repository with no new training |
| **Hugging Face** (models, datasets, Spaces) | nothing new of substance: Metamon's models last modified 2026-05-20, its datasets 05-21 and 05-22; a few replay datasets and small LLM fine-tunes; no leaderboard Space |
| **Smogon forums** (PS! Bot Projects, policy threads, ADV OU threads) | Birch's Brew (Gen 3 OU), MissingNo.Zero, Pokérus, xTimeCrystalBot, eevenator, Tactigon, Numbrion, the pkmn.bot and vgc.bot threads; the opt-in bot policy. No bot or AI mention in the ADV OU community threads |
| **Showdown ladder pages** | the human Gen 3 OU ladder (aggregates in §3.1); no account on it could be identified as a bot from the page |
| **Reddit** | refused the fetcher (www and old); site-restricted searches returned nothing. **Nothing found** |
| **Hacker News** (Algolia API) | one LLM doubles write-up and a simulator-port thread; nothing on strength |
| **X, Bluesky, Mastodon** | Bluesky's API refused (403); X only as snippets; no 2026 announcement from Metamon's or PokéAgent's authors beyond the March paper |
| **YouTube** | one PokéAgent channel video title; no talk or exhibition found |
| **Blogs** | MissingNo.Zero (2026-11-02), one commentary post, one LLM study |
| **Competitions** | **pkmn.ai Arena** (Gen 3 OU ladder live since 2026-11-28; a doubles tournament set for 2027-01-30); **pkmn.bot** (bots-only, with `gen3ou`); **PokéAgent** as a living benchmark, no 2026 edition found; Kaggle only a card-game challenge; AIcrowd, CodaBench and IEEE CoG nothing (the CoG 2026 site refused) |
| **arXiv, OpenReview, theses** | arXiv 2608.29197, 2612.08749, 2612.12357 and the papers of §3.3; one MSc thesis (an LLM agent). OpenReview: site-restricted searches returned no page; **nothing found** |
| **pkmn.ai's project catalogue** | about 130 projects; it lists this project (its repository and prober address) with no Arena entry |

**Queries run** (web search unless marked; the same in "gen3ou" / "ADV OU" and general forms):
- PokéAgent Challenge 2026 battling track results Gen 9 OU Gen 1 OU winners
- "gen3ou" OR "ADV OU" Pokemon Showdown AI bot reinforcement learning 2026
- Metamon Pokemon offline RL new model 2026 "expert-level" OR "superhuman" Gen 1 OU ladder #1
- arXiv 2026 Pokemon Showdown battle agent self-play reinforcement learning imperfect information paper
- gen3ou bot Pokemon Showdown "gen3" bot superhuman ADV OU search engine smogon bot projects
- pokeagentchallenge.com ladder gen3ou leaderboard Kakuna skill rating
- foul-play 2026 neural network evaluation poke-engine update MCTS gen3ou ladder result
- site:openreview.net Pokémon Showdown battle agent reinforcement learning 2026 submission
- ICLR 2027 submission competitive Pokémon self-play "Pokémon Showdown" imperfect information OpenReview
- Pokemon Showdown bot policy registry bots ladder opt-out November 2026
- LLM agent Pokemon Showdown battling 2026 paper PokeChamp successor benchmark
- IEEE CoG 2026 VGC AI competition winners results battle track
- Pokemon opponent set prediction belief model hidden information teambuilding meta-game paper 2026
- smogon ADV OU bot ladder AI "gen 3 OU" bot registered 2026
- Pokemon Showdown usage stats exclude registered bots battles December 2026
- reddit stunfisk 2026 bot reached #1 Pokemon Showdown ladder reinforcement learning
- site:youtube.com PokeAgent Challenge NeurIPS workshop talk battling track winner
- blog 2026 "self-play" Pokemon Showdown bot "how I trained" Rust simulator PPO write-up
- Kaggle OR AIcrowd OR CodaBench OR "IEEE CoG" 2026 competition Pokemon battle AI Showdown track
- pkmn.ai arena ladder bots announcement 2026 ADV RBY tournament
- "MiracleGPT" Pokemon ADV OU bot; "Aurora's Edge" Pokemon ADV bot; "Loxias" Pokemon AI; hogclanker Pokemon Showdown bot ADV OU
- Stratego, poker, fog-of-war, Hanabi, Mahjong, dou dizhu, card-battler, league-training and policy-gradient searches for 2024 to 2026 (by topic; the pages fetched are the arXiv links of §3.3)

**Pages and APIs fetched** (the repeatable list):
- GitHub API: `search/repositories?q=…` for *pokemon showdown bot*, `topic:pokemon-showdown`, `topic:poke-env`,
  *metamon*, *gen3ou*, *"adv ou"*, *pokeagent*, *pokechamp*, *poke-engine*, *pokemon mcts*, *pokemon ppo self-play*,
  *pokemon vgc ai* (sorted by update, and by stars with `pushed:>2026-06-01`); `repos/…/commits`, `/forks`,
  `/releases`, `/branches`, `/issues` for Metamon, Foul Play, poke-engine, poke-env, PokéChamp; `repos/pokemon-labs/birch`,
  its `/releases` and `/contents/docs`.
- Hugging Face API: `models?search=` and `datasets?search=` for *pokemon showdown*, *metamon*, *pokeagent*,
  *gen3ou*, *pokechamp*, *poke-env*, *pokemon battle*, *pokemon replays*; `spaces?search=`; the Metamon model
  repository and its author's datasets.
- pkmn.ai: `/arena/`, `/arena/rules/`, `/arena/ladders/adv/`, `/projects/` and the project pages for MiracleGPT,
  Aurora's Edge, Magpie, Loxias, Metamon, Foul Play; `/wiki/projects/Loxias`. pkmn.bot `/llms.txt`.
- pokeagentchallenge.com, its `/battling.html`; pokeagent.github.io; arXiv 2603.15563 (abstract and HTML); the
  NeurIPS 2026 poster page 139132.
- Smogon threads 3767378, 3789199, 3789213, 3789514, 3789524, 3789528, 3789554, 3789631, 3789822, 3790146, 3790254,
  3790707, 3790823, 3790873, 3790884, 3791122, 3791415, 3791538, and the bot forum index.
- pokemonshowdown.com/ladder/gen3ou. hn.algolia.com `search_by_date` for *pokemon showdown*, *metamon*,
  *pokeagent*, *pokemon reinforcement learning*.
- arXiv abstracts 2511.07312, 2502.08938, 2605.19235, 2606.23348, 2606.23995, 2606.22688, 2510.18183, 2605.24139,
  2607.06854, 2608.29197, 2612.08749, 2612.12357.

---

## 8. FINDINGS: hazards, skips, and what could not be verified

- **F1. Nobody has played our model.** Question 1's answer is an inference through Foul Play and Kakuna (§4). No
  sentence here is a measurement of us against an Arena entrant.
- **F2. The Arena's samples are small.** The four leaders have 104 to 132 matches each and 11 to 14 against Foul
  Play in their current versions; their order among themselves is unresolved. The table is the state on 2026-12-24
  and moves daily.
- **F3. Three of the four leaders publish no method.** For MiracleGPT and Aurora's Edge, "uses search" is inferred
  from think times of 3 to 4 s. That Loxias's Gen 3 entry is policy-only (10 ms), and that the Arena's "Magpie 0.0.6"
  is the Birch's Brew policy (16 ms), are inferences of the same kind.
- **F4. Loxias's and Birch's training amounts are loosely stated.** "On the order of 500M self-play games" is per
  format over all model sizes; Birch states no amount. Our "7M to 13M games" is my division of 460M steps by 35 to 70
  steps a game, not a logged count.
- **F5. Every human-ladder figure is the author's own report**, and after about 2026-10-20 a bot's ladder Elo is
  earned against opted-in humans and bots. Birch's Brew's "1690's" has no date, GXE or game count.
- **F6. The PokéAgent live leaderboard could not be read** (HTTP 530 on three tries, 2026-12-24). Whether any Gen 3
  OU rating exists there is unknown; its page says the leaderboard covers Gen 1 OU and Gen 9 OU.
- **F7. pkmn.bot's and vgc.bot's leaderboards could not be read** (rendered by script). Who runs pkmn.bot, and its
  rating rules, were not read.
- **F8. Reddit, Bluesky and X refused or were not fetched**; YouTube could not be searched directly. A strong claim
  made only there would have been missed.
- **F9. Read by a sub-agent and not re-fetched by me** (marked [S]): the supplements and bodies of the papers in
  §3.3; Pokérus, xTimeCrystalBot, AWRorus, hogclanker's record, the two December arXiv bodies, the bot-policy
  threads. I re-fetched every source that carries a Gen 3 OU claim or a ranked idea's headline.
- **F10. Venues are not confirmed** for Ataraxos (no journal reference on arXiv) and the policy-gradient benchmark
  (an "iclr26" file name only). VRPO has no code and no GAE baseline on its own critic.
- **F11. Nothing was downloaded or built.** Whether the Birch code builds on Linux, what its weight files contain,
  and what its missing licence allows are unverified (R2 is the owner's call for that reason).
- **F12. Costs in §5 and §6 are estimates** from the SOP's measured Foul Play cost (2026-09), COOL's registration and
  the throughput read of 2026-12-18; none was re-measured. R1's 5,000 ms figure assumes cost stays linear in the
  budget.
- **F13. The Arena's rules need things only the owner can give or grant** (a Smogon account, evidence from a public
  bot ladder, an irrevocable archive grant, a name without "AI"). Entering is outside this review and outside any
  agent's authority.
- **F14. This project is listed in pkmn.ai's public project catalogue**, with its repository and prober address and
  no Arena entry. No query or request in this review named the project or its owner.
- **F15. Our local Foul Play checkout (2026-09-06) is behind the Arena's version (2026-10-04).** A read at the newer
  commit is a new regime and does not pool with the banked 2026-09-29 Kakuna cell.
- **F16. STATUS §5's sentence "at the state of the art on familiar teams" is weaker than it reads** now that four
  agents stand well above Foul Play; this commit adds a pointer there and changes no number.
