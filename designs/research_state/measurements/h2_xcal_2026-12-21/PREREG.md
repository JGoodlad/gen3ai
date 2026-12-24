# H2 XCAL — is the fixed-reference cross's prediction contradicted by a banked Kakuna contrast outside the files it was calibrated on: PRE-REGISTRATION (2026-12-21)

**READ 2026-12-24: `NOT-CONTRADICTED`, `slope_z3a` `POSITIVE` (§17). The absence of a gross failure on six contrasts, not a calibration.** §0 to §16 are as registered and amended.

**Status: REGISTERED 2026-12-21, full tier, BLIND TO Z3: before Z3's second record exists and before any game of
its own.** When this file was written Z3a's record was sealed and unopened (written at 22:22 PST on 2026-12-20)
and Z3b was playing with no record (§2). NOTHING IS LAUNCHED by this file: its games wait for the orchestrator's
GO to one leased agent. Nothing below changes after the first game except by a dated amendment written before the
game or the read it governs.

**Amendment 1 (2026-12-22, §16), before any game:** the legs may be played on the CPU, one venue a leg; `heldout72_hpfix` and `p72`
first; H2 no longer waits for H1's legs or the reboot. The rule, files, classes, seed and licences are unchanged.
**Amendment 2 (2026-12-22, §16), before any game:** the play pin serves two architectures an engine and every leg holds three, so
each leg is played as TWO plays into its one request (the wide rows first, then the registered `drive`, which reads once).
**Amendment 3 (2026-12-22, §16), before any `forum72` game:** `forum72` is played on the CPU, by two engines on disjoint cells;
a reboot rule by cell COUNT (fewer than 200 of 343 recorded: it MAY be abandoned unread and played whole on the card).

**What licenses it.** The research-programme review of 2026-12-21
([`reviews/next_card_2026-12-21.md`](../../reviews/next_card_2026-12-21.md), `1efb88023`, its item H2), and the
orchestrator's dispatch of agent `h2-xcal` to register it before Z3b's record exists.

**The question.** G1 REF-CAL read `TRACKS`: among 47 files of three families, a file's score against seven frozen
references on unfamiliar teams moves with its Kakuna rate, +0.545 Kakuna pp per in-house pp. That is an in-sample
fit on recipe and dose contrasts. G3 SIXES then used the cross to close a TEAM lever without a Kakuna game. Does
the cross's prediction survive, two-sided and out of sample, against six banked Kakuna contrasts it was never
fitted on: (a) a team factor and a capacity factor in a from-scratch family (Z3's two), and (b) the four team
levers on P\* (D1, D3, N1-P, X60-T)?

**Words.**

| code | meaning |
|---|---|
| the cross | G1's fixed-reference cross: a file against seven frozen references (X67's and X70's finals), both sides piloting one unfamiliar panel, 500 mirrored pairs a cell; its units are in-house pp |
| `b_S` | G1's slope: +0.545 Kakuna pp per in-house pp, 90 % [+0.293, +0.724], 99 % [+0.183, +0.868] |
| Kakuna | Metamon's strongest public model; the goal meter is our win rate against it |
| F, H, P72; U | the panels `forum72`, `heldout72_hpfix`, `p72` (72 teams each, none trained on); U is the three together |
| P\*, C0 | `rb_x26_s2601` at 280M; C0 is its eight + 20M forks at the unchanged recipe (`rb_x35_c0_s3501`–`s3508`) |
| BOUNDARY-1 | the from-scratch 2 × 2 of 2026-11-12, three runs a cell: C (narrow, pool teams), W (width 256), Br (half procedural teams), WB (both) |
| Z3 | the Kakuna read of BOUNDARY-1's 50M files on F (Z3a) and of its C and W 100M files on U (Z3b), playing now ([PREREG](../z3_b1_factors_kakuna_2026-12-19/PREREG.md)) |
| D1, D3, N1-P, X60-T | four P\* + 20M forks with a team lever: half forum teams; 30 % set-mutated teams; half procedural teams; half human ladder teams |
| a contrast | an arm's files minus its control's, on the panels its banked Kakuna read used |
| pp | percentage points of win rate |

---

## 0. One screen

| | |
|---|---|
| lever | none: a meter on banked files |
| files | 49 rows × the 7 references ([`files.json`](files.json), every sha256): Z3's eighteen BOUNDARY-1 files, the 23 finals of D1, D3, N1-P and X60-T, and C0's eight played fresh beside them |
| games | each row on the panels of its own banked contrast: 49 rows on F, 24 on H, 24 on P72 = 97 row-legs, 679 cells × 500 mirrored pairs = 679,000 games. No pool leg |
| code | the play pin `15136b61`; `python -m main.refcal.cross --registration h2_xcal` |
| the six contrasts | `breadth_F` and `width_U` (Z3's own, Kakuna side = Z3's records), `d1_U`, `d3_U`, `n1p_F`, `x60t_F` (Kakuna side = their committed look-2 records) |
| statistic | d = the banked Kakuna contrast − `b_S` × the in-house contrast, per contrast; the files fixed, the proxy's file scatter as G1's record measures it carried in the interval |
| decides | `XCAL-CONTRADICTED` iff the 99 % interval of any d excludes 0; else `NOT-CONTRADICTED` |
| price | ≈ 4.7 GPU-h at G1's and G3's measured leg times (about 5; §9); hard stops 4.0 GPU-h for F, 2.5 each for H and P72 |
| Kakuna games | none: every Kakuna number is banked, or Z3's |

---

## 1. Why, and what it can and cannot say

- **The cross has gated a team lever and never answered to one.** G3's gate read `NOT-SEPARATED`, so no Kakuna
  game was played: nothing was contradicted and nothing confirmed. G1's own registration says `TRACKS` "is an
  in-sample fit on three swap lineages" whose out-of-sample test is owed by its users (its §1).
- **Banked contrasts exist that it was not fitted on.** Four team levers on P\* have a final Kakuna read against
  C0; and Z3 is reading a team factor and a capacity factor in a family that is not the references'. Playing
  their files on the cross costs about 5 GPU-h and no Kakuna game.
- **For another family the one existing data point leans the wrong way.** For BOUNDARY-1's dose trend the cross
  predicted +0.77 Kakuna pp per 100M where Kakuna read +0.04 (G1's d4, −0.74, 99 % [−1.95, +0.53]): not a
  contradiction, in the direction of a relatedness term.

**It cannot say** that the cross is unbiased: it is weak by construction for any single contrast (§8: a 3 pp
discrepancy is seen 60 to 89 times in 100 on the four tightest contrasts and about one time in four on D1 and D3).
`NOT-CONTRADICTED` is the absence of a gross failure on six contrasts, never a calibration. It supports no goal
claim, changes no banked verdict and no label of Z3, and does not touch G4's decision rule (Z3's Amendment 1).

---

## 2. What was looked at before this file landed

- **Read, as inputs:** Z3's PREREG, its two committed read specs, `z3_rule.py` and its `power.log`; G1's PREREG,
  rule file, manifest, committed record and ledger entry; G3's PREREG; the four levers' committed look-2 Kakuna
  records and their ledger entries; the tools' code. The archive directories of Z3a and Z3b were LISTED (file
  names, sizes, times) to establish that Z3a's record exists and Z3b's does not.
- **Not opened, by this agent:** Z3a's `record.json`, its `record.log`, either read's state, lane log or unit
  logs. Z3's status is quoted from the handoff log's lines of the Z3 lane agent ("Z3a 719/720 counted + 1
  uncounted by guard; recorded once (sealed, not opened); Z3b lane launched").
- **Not played, by anyone, as far as the records show:** an in-house game on a U panel between a reference and a
  BOUNDARY-1 file at 50M or 100M, or a D1, D3, N1-P or X60-T final. The families `h2xcal_*` do not exist. C0's
  eight files HAVE played the references on U, in G1's legs (§5, "C0").
- **Executed for this registration, on the CPU, no game:** `make_files.py` (all 49 rows and 7 references hash to
  their records); the load step at the pin on all 56 files (§3); `plan` of each leg into a scratch work dir (343,
  168 and 168 cells; `--leg pool` refused, exit 3); the rule's selfcheck and power.
- **Reviewed before landing:** one independent reviewer agent, held to the same blinding, read the rule, the
  manifest and the tool change against the committed records. Its findings are folded in (§13 item 7, §14).

---

## 3. The files ([`files.json`](files.json), sha256 `19b0942fe1a1f15b828a3483f62c8d3d185f4fe94188e198e65e8cc151561c5d`, written by [`make_files.py`](make_files.py))

**49 rows.** Each sha256 is taken from a committed record and re-hashed on disk; all agree (2026-12-21).

| family | rows | what | sha256 from | played on |
|---|---:|---|---|---|
| `b50c`, `b50w`, `b50br`, `b50wb` | 3 each | BOUNDARY-1's four cells at 50M (the files Z3a plays) | Z3's committed spec `read_spec_breadth_50m.json` | F |
| `b100c`, `b100w` | 3 each | BOUNDARY-1's C and W cells at 100M (the files Z3b plays) | Z3's committed spec `read_spec_width_100m.json` | F, H, P72 |
| `d1` | 5 | `rb_x35_d1wide_s3501`–`s3505` finals | D1's look-2 record and its assembled input | F, H, P72 |
| `d3` | 5 | `rb_x35_d3mut_s3501`–`s3505` finals | D3's look-2 record | F, H, P72 |
| `n1p` | 5 | `rb_x35_n1p_s3501`–`s3505` finals | N1-P's look-2 record | F |
| `x60t` | 8 | `rb_x60t_s3501`–`s3508` finals | X60-T's look-2 record | F |
| `c0` | 8 | `rb_x35_c0_s3501`–`s3508` finals | the four records, and G1's manifest (the same eight digests) | F, H, P72 |

**Which finals each Kakuna read used** (the review left this to the manifest): D1, D3 and N1-P each read five
finals against C0's `s3501`–`s3505`; X60-T read eight against C0's eight. Each lever's own five or eight run dirs
are the ones its record names; no other final of these levers exists.

**7 reference files:** G1's, entry for entry (`references_from`).

**Every row is played only on the panels of the banked contrast it serves**, so the in-house contrast and the
Kakuna contrast are over the same files AND the same panels. C0's eight are played on all three panels: `s3501`–
`s3505` serve `d1_U` and `d3_U` on U, all eight serve `x60t_F` on F, and `s3506`–`s3508` on H and P72 serve no
contrast and are REPORTED (they keep the control one set and are 6 of 97 row-legs).

**The six contrasts** (`files.json`'s `contrasts`; Z3's coefficients are copied from Z3's specs by `make_files.py`):

| contrast | arms | files | panels | banked Kakuna side |
|---|---|---|---|---|
| `breadth_F` | ½(Br + WB) − ½(C + W) at 50M | 6 against 6 | F | Z3a's record (not read at this registration) |
| `width_U` | W − C at 100M | 3 against 3 | U | Z3b's record (does not exist at this registration) |
| `d1_U` | D1 − C0 | 5 against 5 | U | +2.10 pp, 95 % [−0.92, +5.11] |
| `d3_U` | D3 − C0 | 5 against 5 | U | +2.33 pp, 95 % [−0.69, +5.35] |
| `n1p_F` | N1-P − C0 | 5 against 5 | F | +0.55 pp, 95 % [−1.26, +2.36] |
| `x60t_F` | X60-T − C0 | 8 against 8 | F | −0.23 pp, 95 % [−1.95, +1.49] |

[`kakuna_side.log`](kakuna_side.log) is the banked side as the rule reads it.

**They all load at the pin.** The play tool's own resolver, record checks and strict loader at `15136b61`, on the
CPU, loaded all 56 files ([`load_check_15136b61.log`](load_check_15136b61.log), `LOAD-OK`, exit 0): the review's
UNVERIFIED item 6 is settled for the load, and **no file is dropped**. The breadth forks were trained at other
pins (D1 `440b61c3`, X60-T `7fe15726`, C0 `f4b25238`); BOUNDARY-1's wide files are a second width and a later
config version.

---

## 4. The Kakuna side, and why it is read two ways

- **Z3's two contrasts** are read from Z3's `main.reads` records (rule `b1_kakuna`, pin `15136b61`), given to the
  rule when it decides. The rule holds each record to Z3's own VOID conditions (`z3_rule.void_reasons`), to the
  registered files by sha256, and to the record's own `psi_pp`.
- **The four levers' contrasts** are their committed look-2 records' points. Those reads kept wins and games a
  final a panel, not per team, so no team resample is possible: the rule draws a normal at the record's own
  FILES-FIXED game noise. For D1, D3 and N1-P (D1's Newcombe rule) that is the half-width of the record's
  unwidened 95 % interval / 1.959964 (SE 1.54, 1.54 and 0.91 pp); for X60-T (X60's two-level rule) it is the
  square root of the record's binomial term (0.72 pp, where its registered interval, which adds a seed term,
  has 0.88). [`kakuna_side.log`](kakuna_side.log) prints both.
- **The four are from earlier play pins and engines** than `15136b61`, and from TWO sets of C0 Kakuna games: D3's
  look 2 imported D1's C0 cells, and X60-T's imported N1-P's for `s3501`–`s3505` (6,000 of its 9,600 C0 games).
  So `d1_U` and `d3_U` share their control's Kakuna noise, and so do `n1p_F` and `x60t_F`: four contrasts, not
  four independent tests. Sign and size only, never pooled; no d is averaged with another.

---

## 5. The cross

**Three legs** (`python -m main.refcal.cross --registration h2_xcal`): `forum72` (49 rows, 343 cells),
`heldout72_hpfix` and `p72` (24 rows, 168 cells each). The tool refuses a manifest whose rows a leg are not 49 /
24 / 24, and refuses `--leg pool` for this registration (exit 3).

- **Cells:** every row of the leg against every reference, 500 mirrored pairs a cell (1,000 games).
- **Protocol:** G1's, unchanged (X70's deciding cross): `main.h2h play-many`, both sides greedy, batches of 500
  pairs, schedule seed 0, `--oracle-reveal-mode off`, purpose `ab`, `--panel <leg>`, label `h2_xcal`; family
  `h2xcal_<leg>_h2h`, request `h2xcal_<leg>`. A cell's score is wins plus half the draws over the games, from the
  row's side.
- **The pin:** `15136b61634b667bb9da5ccc6647ff9265238829`, at the clean checkout
  `/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61` (rev-parse and a clean tree verified at this registration).
- **Its own ledger root** (G1's Amendment 1): `/home/goodlad/gen3ai_archive/h2_xcal/_ledger`; a rehearsal goes
  into another root and never into this one.
- **One look a leg.** A work dir that holds `read.json` is finished. No top-up, no replay.
- **No pool leg.** Every banked contrast here is on unfamiliar panels; the pool leg would add 343,000 games and
  decide nothing.
- **C0.** In its own root, C0's cells derive the seed blocks G1's legs derived for the same files, references and
  panels (the request is not in a seed block's key), so they are probably largely the same games (**UNVERIFIED**
  game for game). They are played anyway, beside the arms and in one session [Amendment 2: in one REQUEST and one work dir, in two plays; C0's rows are all in the second], as the review asks; the rule
  REPORTS each C0 file's score here minus G1's.

---

## 6. The statistics ([`xcal_rule.py`](xcal_rule.py); self-check [`selfcheck.log`](selfcheck.log))

For contrast k, with H[f, panel] the unweighted mean over the seven references of file f's cell score:

| name | what it is |
|---|---|
| `K_k` | the banked Kakuna contrast, in pp (§4). For Z3: the mean over the contrast's panels of each file's wins / games, combined by the arm coefficients |
| `C_k` | the in-house contrast, in in-house pp: the same arms, files and panels on H |
| `b_S` | G1's slope with G1's own 10,000 bootstrap draws, REGENERATED from G1's committed record by G1's frozen rule file at G1's seed. The rule refuses unless the point and the four interval ends are G1's committed `verdict.json`'s |
| `p_k` | `b_S` × `C_k`: the Kakuna effect the cross predicts |
| `d_k` | `K_k` − `p_k` |

**The intervals: one draw set, 10,000 draws at seed 20261221, THE FILES FIXED on both meters.** The same files
are on both sides of `d_k`, so the question is about these files, not about a fresh sample of forks. Four
independent parts:

- `b_S`: G1's draws.
- the in-house side: each cell's 500 pairs redrawn from its own five-way pair counts (G1's).
- the Kakuna side's game noise: for Z3, per panel ONE resample with replacement of the teams we pilot, shared by
  every file of the read (G1's scheme, the one G1 used for BOUNDARY-1's trend; **not** Z3's own interval, which
  adds a seed term because Z3 asks about a factor); for the four levers, a normal at the record's point with its
  files-fixed SE (§4).
- **the proxy's file scatter.** A file's Kakuna rate is not an exact line in its in-house score. On G1's own
  record the within-read residuals of the Kakuna rate on `b_S` × the in-house score have a variance of 0.975 pp²
  over the 59 file-reads, against 0.617 pp² of game noise of both meters from G1's bootstrap: an excess SD of
  **0.598 Kakuna pp a file**. The rule regenerates that number from G1's committed record and refuses unless it
  is the registered one. Each d carries a normal with SD 0.598 × √(the sum of the contrast's squared file
  weights): 0.35 pp for `breadth_F`, 0.49 for `width_U`, 0.38 for the three five-against-five levers, 0.30 for
  `x60t_F`. Without it the rule would test "a perfect proxy, file by file", which G1 did not measure, and would
  call a cross exactly as good as G1's about twice as often as its stated rate (the independent review's
  finding, §13 item 7).

Each part has its own generator, so a contrast that is not read moves no other contrast's draws. Conditions read
percentile intervals: 99 % for a contradiction, 90 % for what is reported and for the secondary labels. The
percentile interval of a product is not centred on its point: G1's draws of `b_S` have a mean of 0.505 against
the point 0.545, so the interval of d sits about 0.04 × the in-house contrast off centre (0.12 pp at a contrast
of 3 in-house pp).

---

## 7. The classes, and what each licenses

    XCAL-CONTRADICTED         iff  for some contrast that is READ, the 99 % interval of d_k excludes 0
    NOT-CONTRADICTED          iff  all six contrasts are READ and none is contradicted
    NOT-CONTRADICTED-PARTIAL  iff  no READ contrast is contradicted and a Z3 contrast is NOT-READ
    INCONCLUSIVE              a leg is missing, not read, or not the registered leg: no statistic, no class

Rule 8: a 99 % end within 0.005 pp of 0 is AT-BOUNDARY and excludes nothing. A Z3 contrast is NOT-READ only when
its record is the registered read and is VOID by Z3's own conditions (another rule or spec; not `COMPLETE`;
`cells_inconclusive`; the rule's decision not `CLASSIFIED`). A record that is not the registered read at all
(another read's file, the two given in the wrong order), a file that is not the registered one, or a non-finite
interval is a REFUSAL (exit 3, nothing written), never a class; `decide` is not run without both records.

**The false-alarm rate.** Six tests at 99 % call a cross that is as good as G1 measured about one time in
sixteen (0.060 to 0.064 simulated, §8; the union bound is 0.060, and it holds although contrasts share C0's
in-house cells and, in pairs, C0's Kakuna cells). It is 0.036 if the proxy were perfect file by file, and 0.10
to 0.11 if the true file scatter were 0.9 pp, the upper end of what G1's record supports.

| class | what it licenses |
|---|---|
| `NOT-CONTRADICTED`, and `slope_z3a` `POSITIVE` | The cross may be REGISTERED as the gate of a fork lever in a from-scratch family (a fork of G4's kind), the gate's own rule fixed by that registration, which must state that this read is the absence of a gross failure (it passes a cross 2 pp off on `breadth_F` about two times in three, §8) and not a calibration. G3's closure of team breadth in fork form stands on a meter that has since answered to six team and capacity contrasts without a contradiction |
| `NOT-CONTRADICTED`, `slope_z3a` not `POSITIVE` | G1's licence is unchanged (recipe, dose and team forks of the swap family, as G3 used it). No extension to another family: a from-scratch fork is read on Kakuna only |
| `NOT-CONTRADICTED-PARTIAL` | As the row above, whatever the slope reads. The ledger names the contrast that was not read; it is read later by running `decide` again once Z3's read is recorded, the legs unchanged (the contrasts already read keep their draws, so their numbers do not move) |
| `XCAL-CONTRADICTED` | The cross gates nothing outside recipe and dose levers of the swap family. G3's `NOT-AHEAD` is flagged in the ledger as resting on a meter contradicted out of sample, with the contrast that fired; whether G3's Kakuna audit is then played is the orchestrator's. G1's `TRACKS` stands as what it is, an in-sample fit |
| `INCONCLUSIVE` | Nothing. A leg's look is spent: a re-play needs an amendment that names the cause, before any game |

**Two secondary labels, registered; neither changes the class.**

1. **`slope_z3a`**, the first out-of-family slope: the least-squares slope of the Kakuna rate on F on the in-house
   score on F across Z3a's twelve files, with its 90 % interval from the same draws. `POSITIVE` iff the lower end
   is above 0, `NEGATIVE` iff the upper end is below 0, else `NOT-RESOLVED` (an end within 0.005 of 0 resolves
   nothing). It is read in the first two rows above and nowhere else. REPORTED beside it: the same slope on the
   logit scale (50M files sit far below the references), and across Z3b's six files on U.
2. **Each lever's in-house lead over C0** (`C_k` of `d1_U`, `d3_U`, `n1p_F`, `x60t_F`), with a 90 % Welch
   interval over files (an arm's forks as a sample of its recipe):
   - `LEAD-RESOLVED-2PP` iff the lower end is above 0 and the point is at or above +2 in-house pp;
   - `WITHIN-1PP` iff the point is inside ±1 and the interval inside ±2 in-house pp (about ±1.1 Kakuna pp at
     `b_S`);
   - `BETWEEN` otherwise. A value within 0.005 pp of a bar counts as not clearing it.

   Under `NOT-CONTRADICTED` only: all four `WITHIN-1PP` means the precision read PR-1′ (30,000 to 38,000 new
   Kakuna games, information only) is answered on the cross and is not played; a `LEAD-RESOLVED-2PP` arm may have
   PR-1′ registered for that arm alone, and what G3's closure then means is the orchestrator's call; anything
   else leaves PR-1′ where the backlog has it. Under any other class these labels license nothing.

**Never licensed, whatever is read:** a goal claim or an adoption (Kakuna decides those); a change to any banked
verdict (the four levers', BOUNDARY-1's, G1's, G3's) or to Z3's labels; any change to G4's decision rule (Z3's
Amendment 1 stands as written); "the cross is calibrated".

---

## 8. Power, and what is REPORTED

[`power.log`](power.log): `xcal_rule.py power --sims 2000`. In each simulated world the banked Kakuna contrast is
(a draw of G1's `b_S`) × the true in-house contrast + a discrepancy δ + game noise + the files' scatter. The four
levers' game-noise SEs are their records' files-fixed ones; **Z3's two are ANTICIPATED** from the team term Z3's
own `power.log` measured on cells of the same shape in X75's record (0.88 and 0.66 pp), since Z3 is not read.

| contrast | Kakuna game-noise SE | file scatter | 99 % half-width of d | P(contradicted) at δ = 0 / 2 / 3 / 4 / 6 pp |
|---|---:|---:|---:|---|
| `breadth_F` | 0.88 (anticipated) | 0.35 | 2.5–2.7 pp | 0.01 / 0.28–0.33 / 0.64–0.73 / 0.91–0.95 / 1.00 |
| `width_U` | 0.66 (anticipated) | 0.49 | 2.1–2.4 pp | 0.01 / 0.35–0.45 / 0.77–0.85 / 0.96–0.99 / 1.00 |
| `d1_U`, `d3_U` | 1.54 | 0.38 | 4.1–4.2 pp | 0.01–0.02 / 0.09–0.11 / 0.24–0.26 / 0.45–0.49 / 0.85–0.89 |
| `n1p_F` | 0.91 | 0.38 | 2.6–2.8 pp | 0.01 / 0.24–0.28 / 0.60–0.65 / 0.89–0.93 / 1.00 |
| `x60t_F` | 0.72 | 0.30 | 2.0–2.3 pp | 0.01 / 0.40–0.48 / 0.80–0.89 / 0.97–0.99 / 1.00 |

Ranges are over a true in-house contrast of 0 and of −3 in-house pp, in worlds whose files scatter about the
conversion by the registered 0.598 pp. With no discrepancy anywhere, at least one of the six fires 0.060 to
0.064 of the time (0.036 with no file scatter; 0.10 to 0.11 at a true scatter of 0.9 pp). So the read sees a
cross that is off by 4 Kakuna pp or more on any of the four tightest contrasts, and by 6 on D1 or D3; it cannot
see 2.

**Limits of the table.** The discrepancy is an additive offset; the noises are normal stand-ins; Z3's SEs are
anticipated, not Z3's; the file scatter is an estimate on 54 degrees of freedom (the independent reviewer's 90 % range
for it: 0.3 to 0.9 pp). The uncertainty of `b_S` enters `d` in proportion to the in-house contrast: on synthetic legs
an arm 20 in-house pp ahead of C0 against a banked +2 pp is NOT contradicted (upper 99 % end +0.06 pp at 10,000
draws) and one 25 pp ahead is (−1.08 pp).

**REPORTED, decides nothing** (`decide` writes them beside the class): every `C_k`, `p_k`, `K_k` and `d_k` with
their 90 % and 99 % ends; Z3's own class and interval for its two contrasts; the Welch interval of the two Z3
contrasts' in-house side; the in-house game-noise interval of each lever's lead; each C0 file's U score here
minus G1's; every file's score.

---

## 9. Cost, stops, and what a timeout is

G1's `heldout72_hpfix` and `p72` legs took 7,773 and 7,967 s for 329,000 games each (its first leg 8,702 s); G3's
three U legs took 1.40 GPU-h for 126,000 games. A line through them is about 0.22 GPU-h a leg and 47 games/s.

| leg | cells | games | GPU-h | hard stop |
|---|---:|---:|---:|---:|
| `forum72` | 343 | 343,000 | ≈ 2.25 | 4.0 |
| `heldout72_hpfix` | 168 | 168,000 | ≈ 1.2 | 2.5 |
| `p72` | 168 | 168,000 | ≈ 1.2 | 2.5 |
| all | 679 | 679,000 | **≈ 4.7** (the review priced ≈ 5) | |

- **UNVERIFIED rate:** nine of `forum72`'s 49 rows and three of the other legs' 24 are width-256 files, and
  `forum72` serves three architectures in one engine (P\*'s family, BOUNDARY-1's narrow and wide); G1 served two.
- A leg past its hard stop is ended by its process group and resumed by re-running `drive` (recorded batches are
  skipped); it is never read short. **A timeout is never an outcome:** a cell without exactly 500 completed pairs,
  a voided pair, a second venue, pin, seed or regime is `INCONCLUSIVE` or a refusal, by the tool.
- No Kakuna game, no training step, no checkpoint created. The legs write ledger rows and three small reports.

---

## 10. The order of reads, and blinding

1. This file lands on `main` before Z3b's record exists. The rule, the manifest, the classes and the licences are
   frozen by that commit.
2. The games are scheduled by the orchestrator, under one GPU lease, and may be played before or after Z3 is read:
   no game of this registration depends on a Kakuna number. Until `decide`, a leg's `report.json` is not opened;
   the driver's closing line (a grand mean over every row of the leg) is not a look at any contrast.
3. Z3's two records are read by Z3's own rule first, together and once (Z3's PREREG §7). **`decide` is run ONCE,
   after that and after the three legs are read**, with the three reports and the two record paths. Two
   exceptions, both without a second look at anything read: a REFUSAL (exit 3) decides nothing and is re-run
   once its cause is fixed; under `NOT-CONTRADICTED-PARTIAL` it is run again for the contrast that was not read
   (§7).
4. The verdict file, the three reports and the two logs are copied byte for byte to `record/` here by the commit
   that ledgers the read.

---

## 11. Guards, and the defect genres read against this design

- **recorded ≠ effective.** A row's panels are its `legs` in the manifest; the tool plans a leg from them and
  refuses a manifest whose rows a leg are not the registered 49 / 24 / 24; the reader makes a leg `INCONCLUSIVE`
  when a cell outside its plan holds a row or its rows' team source is not its panel; the rule refuses a leg whose
  rows are not the manifest's rows of that leg in order. `src/main/refcal/spec_test.py` holds the COMMITTED
  manifest to the rule that every contrast's files are played on every panel of that contrast.
- **composition drift.** One pin for every leg; the Kakuna side of each contrast is one record.
- **the metric's model of the data.** Both sides are win-rate contrasts over the same files and panels. The
  conversion `b_S` was fitted on 39 swap file-reads that score 50.5 to 54.5 % in-house (C0's and BOUNDARY-1's
  files in G1, outside the fit, reach down to 46.6 %); BOUNDARY-1's 50M files will score far lower, where
  a pp is not the same step: the logit slope is reported, and `breadth_F` is the contrast this bears on.
- **untested intersections.** Three architectures in one engine with a panel, on the card: never played [Amendment 2: REFUSED by the play tool at the pin, on any venue; a leg is two plays]. The
  rehearsal (§12) plays one narrow and one wide BOUNDARY-1 file and one C0 file against the references first.
- **Every file is re-hashed** against `files.json` at each leg's plan and loaded by the pin's own loader before
  a family is registered.

---

## 12. Tool paths, and the commands (the leased agent's; nothing here is launched by this file)

| piece | state |
|---|---|
| the cross driver with per-row legs (`--registration h2_xcal`) | BUILT with this registration (`designs/tools/refcal_tools.md`), unit-tested on stand-in files and a written ledger; `plan` and `load-check` executed on the box's real files. **No leg has run** |
| the manifest and its builder | BUILT (`files.json`, `make_files.py`; `--check` exit 0) |
| the rule, its self-check and power | BUILT (`xcal_rule.py`). Its formula for a `b1_kakuna` contrast reproduces the `psi_pp` of X75's five committed contrasts; its Z3 reader has run only on stand-ins built from that record (the same rule and schema), never on a Z3 record |
| a window chain | NOT BUILT. The leased agent runs the commands in order and stops on the first non-zero exit |

From a checkout at this registration's landing commit (or a later one that changes no file under
`src/main/refcal` or this folder), with the GPU lease token in the environment, `PY` the `gen3ai_torch28`
interpreter and `PYTHONPATH` that checkout's `src`:

```bash
REG=designs/research_state/measurements/h2_xcal_2026-12-21
P=/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61          # the play pin's checkout
W=/home/goodlad/gen3ai_archive/h2_xcal                         # work dirs, logs, the ledger root
LR=$W/_ledger

# preconditions (CPU; each must exit 0)
"$PY" $REG/make_files.py --check
"$PY" $REG/xcal_rule.py selfcheck
"$PY" -m main.refcal.cross load-check --registration h2_xcal --pin-dir $P
# the rehearsal of the tool path: 21 cells x 2 pairs into its OWN root, never a look, its numbers never read
"$PY" -m main.refcal.cross drive --registration h2_xcal --leg forum72 --pin-dir $P \
    --work-dir $W/rehearsal_forum72 --ledger-root $W/_rehearsal_ledger --device cuda --rehearsal-pairs 2

for leg in forum72 heldout72_hpfix p72; do
  "$PY" -m main.refcal.cross drive --registration h2_xcal --leg $leg --pin-dir $P --work-dir $W/leg_$leg \
      --ledger-root $LR --device cuda || break
done

# ONCE, after Z3's own rule has read both records (§10)
"$PY" $REG/xcal_rule.py decide --legs $W/leg_forum72/report.json $W/leg_heldout72_hpfix/report.json \
    $W/leg_p72/report.json --z3a ~/gen3ai_archive/z3a_b1_breadth_50m_2026-12-19/record.json \
    --z3b ~/gen3ai_archive/z3b_b1_width_100m_2026-12-19/record.json --out $W/verdict.json
```

`drive` exits 0 read, 3 a file or the plan refused, 4 play failed (re-run resumes), 5 HOLD, 6 INCONCLUSIVE, 7
refused rows. `decide` exits 0 with a class, 6 on `INCONCLUSIVE` and 3 on a REFUSAL (§7; nothing written). The
rehearsal may run on `--device cpu` (about half an hour) if the orchestrator prefers; a leg does not start unless
it exited 0. It plays 28 games of each of two of Z3b's files (of their 7,000 a leg): its log is read for its exit
code and outcome line only.

---

## 13. Choices this registration made where the review was silent

1. **Files fixed, and Z3's Kakuna side by the team resample**, as G1 read BOUNDARY-1's trend, not by Z3's own
   interval with its seed term (which would be wider and make a contradiction harder to reach).
2. **The four levers as normals at their records' files-fixed game noise** (§4): no per-team counts are banked
   for them, and X60-T's registered interval carries a seed term the other three do not.
3. **C0's eight on all three panels** (97 row-legs, the review's count).
4. **`NOT-CONTRADICTED-PARTIAL`** for a VOID Z3 record, so that five contrasts are never reported as six.
5. **The secondary labels' exact bars** (§7): the review said "a positive out-of-family slope", "inside ±1 pp" and
   "a resolved lead of +2 in-house pp or more". Here: the slope's 90 % lower end above 0; the point inside ±1
   AND the Welch interval inside ±2; the Welch lower end above 0 AND the point at or above +2. The second is
   stricter than a reading on points alone.
6. **No pool leg**, the rehearsal's three rows, and the hard stops.
7. **The file-scatter term** (§6), added after the independent review of the rule and before landing: the
   proposal asks for a contradiction at 99 % between the cross's prediction and each banked Kakuna contrast and
   does not say what the null's noise is. With the files fixed and game noise alone, a cross exactly as good as G1 measured would
   be called about one time in nine, mostly through `width_U`'s three files against three.

---

## 14. UNVERIFIED, and hazards

1. The rate on the card with width-256 rows and three architectures in one engine (§9). [Amendment 2: no engine at the pin serves three; settled as a refusal by the rehearsal of 2026-12-22.]
2. That Z3's records carry the schema X75's committed record of the same rule carries (a team that no file of
   a read piloted is left out of the resample, as `b1_kakuna`'s own bootstrap does; the chance of one in a read
   of this size is about 1.6 %). The rule's Z3 reader has
   run only on stand-ins built from that record. A mismatch is a refusal (`RuleError`: a file that is not the
   registered one, rows that do not give the record's rate, a contrast that is not the record's `psi_pp`), never
   a wrong number; it would need an amendment written before `decide` reads anything.
3. That C0's cells replay G1's games (§5).
4. **The slope's interval is biased toward zero.** The in-house score is itself noisy (about 0.56 pp a file on
   one panel), and each draw adds that noise again, so a redrawn slope is attenuated. Across Z3a's twelve files
   the spread of scores should be several times the noise; if it is not, `slope_z3a` reads `NOT-RESOLVED` more
   often than it should, never `POSITIVE` falsely.
5. **The file scatter is an estimate**, 0.598 pp from an excess variance of 0.36 pp² on 54 degrees of freedom,
   measured on G1's files (swap, C0 and BOUNDARY-1's control between 200M and 350M), not on these. If these files
   scatter more, the false-alarm rate is above the stated one (§7 gives 0.9 pp).
6. The relatedness term (G1's §3): the references are P\*'s family and BOUNDARY-1 is not. Both arms of a Z3
   contrast are BOUNDARY-1 files, so it cancels to first order there; it does not for a comparison across
   families, which this registration does not make.
7. D1 trained on forum teams: `forum72` is not unfamiliar to it in kind (its own record says so). The in-house
   and Kakuna contrasts share that property, so `d1_U` is like for like.
8. Width is width with about half the learning rate (BOUNDARY-1's Amendment 8).
9. `files.json` holds absolute paths on this box; a moved file refuses the plan, and nothing is substituted. The
   BOUNDARY-1 checkpoints sit in protected run dirs under `models/`; the cross reads them in place.
10. X70's four references are `LR-MOVED` in their own registration: a property of the references, fixed for every
   file (G1's §13).

---

## 15. What this file does not do

It launches nothing, plays no Kakuna game, trains nothing, moves no baseline and adopts nothing. It does not read
Z3, re-read or re-score any banked Kakuna read, or change G1's or G3's verdict. It registers no gate rule for any
later fork.

## 16. The registration's record, and amendments

Registered by this file's landing commit, by agent `h2-xcal` on the orchestrator's delegation. Beside it:
`files.json`, `make_files.py`, `xcal_rule.py`, `selfcheck.log`, `power.log`, `kakuna_side.log`,
`load_check_15136b61.log`. Gate: the routine gate (`src/main/refcal` changed). The rule holds `files.json` to its
registered sha256 and refuses any other.

### Amendment 1 (2026-12-22, before any game of this registration): the venue is the CPU, the leg order, and what it no longer waits for

**The orchestrator's ruling of 2026-12-22, made while no H2 game, rehearsal or family exists** (the work dir
`/home/goodlad/gen3ai_archive/h2_xcal` did not exist when this was written). The card is FAULTED since 2026-12-21
and waits for a reboot. **The rule, the files, the classes, the licences, the draws and the schedule seed (0) do not
change.** `files.json`, `xcal_rule.py` and `make_files.py` are untouched; this amendment changes this file only.

1. **Venue.** A leg may be played on the CPU instead of the card: `--device cpu`, the tool's CPU venue (nice 19,
   `mem_cap.sh 24`, three threads, inside the CPU lane, so no play process can open the NVIDIA driver). **One venue
   a leg, and a leg started on the CPU finishes on the CPU**: the tool refuses a request that holds rows of another
   device (`venue-check`, exit 7). Each leg's `report.json` names its venue (`played_on`). Why it is admissible:
   - every contrast's arm and control files meet in the SAME leg (§3), so a venue is common to both sides of each
     in-house contrast, on every panel;
   - AVG played three finals on the CPU that G1 had played on the card on the same seed: 60 of 63 cells had
     identical pair counts and every file's score equalled G1's to 0.01 pp
     ([AVG §10](../avg_2026-12-22/PREREG.md)). The legs of one contrast may therefore differ in venue
     (`d1_U`, `d3_U` and `width_U` span three legs) without a venue term.
2. **The leg order.** `heldout72_hpfix` and `p72` first, one an engine: engine 1 on the agent cores,
   engine 2 on the trainer cores, both CPU lists read from `utils.core_split`. Engine 2 runs only while nothing
   trains and no GPU lease is held; it refuses to start otherwise, and it ends at a cell boundary when it is moved
   off its cores, when a run goes live, or on a stop file. After a reboot ONE engine on the agent cores resumes;
   engine 2 is not restarted. The two engines never share a leg, and the ledger's claim refuses a cell twice.
   `forum72` is played last, on the card or the CPU as the orchestrator then rules, on ONE venue.
3. **What it no longer waits for.** Not H1's legs and not the reboot (§10 item 2's "under one GPU lease" holds for
   a leg on the card only; a CPU leg needs and takes no lease). `decide` still runs ONCE, on the orchestrator's
   word, after the three legs are read (§10 item 3, unchanged).
4. **Stops (§9).** The hard stops there are GPU-hours of the card. A CPU leg has none: AVG's measured 7 to 8
   minutes a cell an engine puts a 168-cell leg at about 20 to 22 hours and `forum72` at about 43
   (**UNVERIFIED** for these rows: three of each short leg's 24 are width-256 files). A CPU leg ends only by an
   engine-2 stop, a reboot or the orchestrator, always between or inside cells that the ledger then holds or does
   not, and is resumed by re-running `drive`; it is never read short, and §9's "a timeout is never an outcome"
   stands as written.
5. **The checkout (§12).** §12 asks for a checkout "that changes no file under `src/main/refcal` or this folder".
   The legs are played from a later one that DOES: `src/main/refcal` gained four registrations and the
   per-registration schedule seed (`cc1fe59a3`), the venue wrapper gained the CPU lane, and this folder gains
   this amendment. **Confirmed by code and by execution on 2026-12-22 that H2's seed-0 behaviour is unchanged:**
   - `h2_xcal`'s registry entry is the one of `865f610ca` field for field; its `schedule_seed` is the default 0,
     at which the plan, the family rule's text, `report.json` and `read.json` name no seed, `play-many` is
     passed `--seed 0`, and the row check refuses any row off seed 0, as before;
   - executed on the box's real files at `865f610ca` and at this amendment's parent: `cells_plan.json`,
     `shas.json` and the family rule's text of all three legs and of their rehearsals are byte for byte the same
     (sha256), and the play argv is the same list (343 / 168 / 168 cells, 21 a rehearsal);
   - `src/main/refcal`'s and `src/main/x73`'s tests pass at this amendment's commit (its commit body names the
     run).
6. **C0's cells are not fresh, as §5 anticipated.** AVG has since shown that a file played again on one schedule
   seed replays its games. C0's eight files meet the same references on the same panels and seed as in G1, so
   their 168 cells are expected to repeat G1's (the rule already REPORTS each C0 file's score here minus G1's).
   The control's in-house side is therefore known from G1's committed record; the arms' is not. The ruling keeps
   seed 0: the rule, the bars and the files do not depend on C0's scores, and the Kakuna side is banked.

**The commands, replacing §12's `--device cuda` and its lease** (each precondition exit 0 first, in §12's order). **CORRECTED by Amendment 2: a `drive` on a whole leg, rehearsal or counted, is refused at the play tool's pre-flight; `play_wide.py` goes first:**

```bash
"$PY" -m main.refcal.cross drive --registration h2_xcal --leg forum72 --pin-dir $P \
    --work-dir $W/rehearsal_forum72 --ledger-root $W/_rehearsal_ledger --device cpu --rehearsal-pairs 2
"$PY" -m main.refcal.cross drive --registration h2_xcal --leg <leg> --pin-dir $P --work-dir $W/leg_<leg> \
    --ledger-root $LR --device cpu          # engine 2: the same drive, pinned to the trainer cores
```

### Amendment 2 (2026-12-22, before any game of this registration): a leg is two plays into its one request

**The orchestrator's ruling of 2026-12-22, made while no H2 game exists** (no row in any counted root; the root
`/home/goodlad/gen3ai_archive/h2_xcal/_ledger` did not exist when this was written). **The rule, the files, the
classes, the licences, the draws, the seed (0), the panels and one venue a leg do not change.**

**The refusal.** Amendment 1's CPU rehearsal exited 4 before any game: the play tool's pre-flight raised
`CellArchMismatch`. The play pin serves at most TWO architectures an engine (`MAX_GROUPS = 2`, `src/main/h2h/arch.py`
at `15136b61`), and H2's 56 files are THREE, sorted by the pin's own test (`EngineArch.differs`, CPU, no game):

| group | files | which |
|---|---:|---|
| 0 | 38 | the 7 references and every P\* fork (C0, D1, D3, N1-P, X60-T) |
| 1 | 9 | BOUNDARY-1 narrow: C and Br at 50M, C at 100M |
| 2 | 9 | BOUNDARY-1 wide (width 256): W and WB at 50M, W at 100M |

All three are in every leg (the 100M C and W rows play all three panels), so no leg can be played by one `drive`,
on the card or the CPU. §11 and §14 item 1 called this intersection "never played" and UNVERIFIED; it is a refusal.
G1 had two groups (0 and 1), which is why its legs ran.

**The two plays.** Each leg, into its ONE request, family, ledger root and venue:

1. **Pass 1**, [`play_wide.py`](play_wide.py) (committed here, [`play_wide_test.py`](play_wide_test.py)): the leg's
   wide rows against the 7 references: 63 cells of `forum72`'s 343, 21 of the other legs' 168. Groups 2 and 0.
2. **Pass 2**, the registered `drive`, unchanged: the pin's pre-flight sorts only the cells that hold no row yet
   (`many.py:193`, `:202`), which are then groups 0 and 1, plays them, and reads the leg ONCE over all its cells.

`play_wide.py` plays nothing of its own making: the plan, the family's rule text, the venue check, the play argv,
the wrapper and the pin's environment are `main.refcal.cross`'s. It only chooses which planned cells its play names,
and refuses (exit 3, nothing registered or played) unless the leg's wide rows, taken from the manifest by family
(`b50w`, `b50wb`, `b100w`), are the registered 9 / 3 / 3 (1 in a rehearsal); each wide row's run recorded `d_model`
256 and no other row's did; and every cell it names is a cell of the leg's plan, once. A `drive` started before
pass 1 is whole is refused by the same pre-flight (exit 4) and writes no row. §5's "in one session" is corrected:
one request and one read, two plays; C0's rows are all in pass 2, beside every P\* arm and BOUNDARY-1's narrow rows.

**What the split cannot change** (read in the pin's code):

- **The games of a cell.** Each cell is planned alone (`play.plan_edge`, called for every cell at `many.py:190`):
  its schedule key is a digest of its two files' sha256 (`play.py:241`, `:854`), and each batch's seed base is
  `cycle_seed(schedule seed, that key, the batch index)` (`play.py:247`, `:926`), handed to `eng.play_batch(pairs,
  seed)` with the leg's panel builder. Neither the other cells of the play nor the play's position enter it. The
  regime is planned from the stall threshold, the reveal mode and the panel BEFORE the engine is declared
  (`many.py:189`) and the engine's must equal it (`:211`), so both passes write one regime.
- **The players and the pairing.** An engine plays ONE cell at a time (`many.py:214`, `:218`): it loads that cell's
  two checkpoints into its two slots and verifies them bit for bit after every batch; no game of one cell shares a
  forward batch with a game of another cell, in one play or in two.
- **The record.** A batch's claim is the request, the batch, the two files and the regime (`play.py:921`): a
  recorded cell is skipped by any later play, so no cell is played twice and none is dropped; the read's checks
  (every planned cell, exactly 500 pairs, one regime, one venue, one seed) are unchanged and see both passes.

**What it can change, disclosed.** The engine a cell is served by is built from different slot groups in the two
passes (pass 1: a wide group and the references' group; pass 2: the references' group with the P\* forks in it, and
a narrow group). The pin states that a cell plays on a two-group engine the games it plays on a single-group one
(its `play_cross_integration_test.py`; not re-run here), and AVG's three finals, played in a one-group engine on
the CPU, repeated 60 of G1's 63 cells pair for pair from a two-group engine on the card, the other three within
0.1 pp. What remains is floating-point numerics of the batched forward pass (a near-tie in a greedy choice
resolved differently), of that size; it is not a function of the pass by any path found in the code, and
**UNVERIFIED** beyond that evidence: the team draw inside the eval core was not traced past `play_batch`.

**Which contrasts span the passes.** `width_U` (W − C at 100M) and `breadth_F` (½(Br + WB) − ½(C + W) at 50M)
compare wide files, played in pass 1, with narrow files, played in pass 2; `breadth_F`'s wide and narrow rows are
on both sides of its contrast in equal weight, `width_U`'s are not. `d1_U`, `d3_U`, `n1p_F` and `x60t_F` are
wholly in pass 2. `slope_z3a` runs across both. No term is added to the rule for the pass: by the above a cell's
games do not depend on it.

**Rehearsed 2026-12-22, CPU, 2 pairs a cell, fresh roots, counts and keys only (no score read):**

- the whole path on `heldout72_hpfix`'s rehearsal rows (narrow, wide, C0): pass 1 exit 0, `drive` exit 0
  (`REHEARSAL`); 21 planned cells, 21 rows, each cell one row of exactly 2 pairs, none outside the plan, one
  regime, one venue;
- a `drive` before pass 1 began: exit 4, 0 rows; a `drive` with pass 1 at 5 of its 7 cells: exit 4, the 5 rows
  unchanged;
- on `p72`'s rehearsal rows on the trainer cores, engine 2's stop at a cell boundary in the middle of pass 1 (5 of
  7 cells) and again in the middle of pass 2 (11 of 21), each resumed: at the end 21 rows for 21 cells, each
  exactly 2 pairs, no cell twice. This is also the first resume of `drive` on real rows.

Amendment 1's rehearsal root holds a registered family and no row; it is not used again.

**The commands, replacing Amendment 1's** (`$R` a fresh rehearsal root, never `$LR`; `play_wide.py` exits 0 whole, 3
refused, 4 play failed or short (re-run resumes), 5 the pin):

```bash
"$PY" $REG/play_wide.py --leg <leg> --work-dir $W/pass1_<leg> --ledger-root $LR          # pass 1
"$PY" -m main.refcal.cross drive --registration h2_xcal --leg <leg> --pin-dir $P \
    --work-dir $W/leg_<leg> --ledger-root $LR --device cpu                               # pass 2 and the ONE read
# a rehearsal: both with --rehearsal-pairs 2 and --ledger-root $R
```

### Amendment 3 (2026-12-22, before any `forum72` game): `forum72` on the CPU, a second engine on disjoint cells, and what a reboot may change

**The orchestrator's GO and ruling of 2026-12-22, made while `forum72` holds no row** (its request does not exist in
the counted root) **and while `heldout72_hpfix` and `p72` are playing, unread** (each past pass 1; no report, read or
log text of either has been opened). The rule, the files, the classes, the licences, the draws, the seed, the panels
and Amendment 2's two passes do not change.

1. **Venue and start.** `forum72` is played on the CPU (Amendment 1's venue), started when `heldout72_hpfix` is
   counted, if the box has not rebooted and no GPU lease is held and no run is live at that moment.
2. **Two engines, disjoint cells.** Engine 1 (the agent cores) plays each pass from its first cell: pass 1
   (`play_wide.py`), then the registered `drive`, which alone reads the leg, once. When `p72` is counted, engine 2
   (the trainer cores; Amendment 1's start and stop rules) plays the LAST n cells of the pass engine 1 is in, last
   cell first, with [`play_tail.py`](play_tail.py) ([`play_tail_test.py`](play_tail_test.py)): first of pass 1,
   then, once engine 1's `drive` has started, of pass 2. n is sized from the count of recorded cells (48 % of what
   is left, less 2 or 3) so that engine 2 ends before the engines meet. `play_tail.py` uses `play_wide.py`'s
   selection and refusals and `main.refcal.cross`'s plan, rule text, venue check and argv; it refuses a count that
   would leave engine 1 no cell, and any cell of pass 2 while a pass-1 cell is short. No `drive` starts before
   pass 1 is whole. Whatever the sizing does, the ledger decides: a batch is claimed once, a recorded cell is
   skipped by a later play, and a play that asks for a cell another live engine holds stops (exit 4, re-run), so
   no cell is played twice or dropped. By Amendment 2, which engine played a cell is not an input of its games;
   the residual there (forward-pass numerics) is the same and no larger.
3. **A reboot during `forum72`, decided by a COUNT of recorded cells and never by a score.** When the card is
   healthy again:
   - **fewer than 200 of the leg's 343 cells recorded:** the leg MAY be abandoned UNREAD and played whole on the
     card, both passes, in a NEW ledger root. The abandoned CPU rows are kept where they are, are never read (no
     `drive` reads them, no report is made from them) and are disclosed in the record with their count. Whether
     this happens is the orchestrator's call at that time;
   - **200 or more:** the leg finishes on the CPU.
   One venue a leg holds either way: a leg read from the card holds only card rows, in its own root. The count is
   `rows_check`'s (cells with a row in the request), read without any score. After any reboot only ONE engine
   plays on the CPU (the agent cores); engine 2 is not restarted.
4. **Not covered by a test or a rehearsal:** `play_wide.py --device cuda` (the card's pass 1) has never run; it
   differs from the CPU's by the venue wrapper alone.

**Rehearsed 2026-12-22, CPU, 2 pairs a cell, a fresh root, counts and keys only:** `forum72`'s rehearsal rows with
engine 1 from the front and engine 2 from the far end of each pass (2 of pass 1's 7 cells, 4 of pass 2's 14):
every play exit 0, `drive` `REHEARSAL`; engine 1 recorded 5 and 10 cells and engine 2 2 and 4 (engine 1's plays reached engine 2's six cells, found them recorded and skipped them); 21 rows for 21
cells, each exactly 2 pairs, none twice, none outside the plan, one regime, one venue.

```bash
"$PY" $REG/play_tail.py --leg forum72 --part pass1|pass2 --cells N --work-dir $W/tail_<part>_forum72 \
    --ledger-root $LR --cpus <the trainer cores>          # engine 2; engine 1's commands are Amendment 2's
```

## 17. The result (2026-12-24; §0 to §16 are as registered and amended)

**`NOT-CONTRADICTED`; `slope_z3a` `POSITIVE`.** `decide` ran ONCE, on the orchestrator's word, on the three complete
legs and Z3's two records, after `make_files.py --check` and `selfcheck` (each exit 0)
([`record/verdict.json`](record/verdict.json), [`record/decide.log`](record/decide.log)). All six contrasts are
READ; none is contradicted; none is at a boundary.

| contrast | in-house C (90 %) | predicted p = `b_S` × C | banked Kakuna K (90 %) | d = K − p | 99 % interval of d |
|---|---|---:|---|---:|---|
| `breadth_F` | −1.50 [−2.01, −0.99] | −0.82 | −1.13 [−2.33, +0.04] | −0.31 | [−2.55, +1.75] |
| `width_U` | −1.74 [−2.17, −1.32] | −0.95 | −0.52 [−1.50, +0.46] | +0.43 | [−1.76, +2.42] |
| `d1_U` | +0.65 [+0.32, +0.96] | +0.35 | +2.10 [−0.44, +4.61] | +1.74 | [−2.27, +5.92] |
| `d3_U` | +0.37 [+0.04, +0.70] | +0.20 | +2.33 [−0.16, +4.90] | +2.13 | [−1.98, +6.35] |
| `n1p_F` | −1.02 [−1.61, −0.43] | −0.56 | +0.55 [−0.97, +2.03] | +1.11 | [−1.56, +3.63] |
| `x60t_F` | −0.94 [−1.41, −0.47] | −0.51 | −0.23 [−1.41, +0.97] | +0.28 | [−1.82, +2.34] |

In-house values are in-house pp, files fixed, game noise; K, p and d are Kakuna pp. `b_S` = +0.545 [+0.293, +0.724]
(G1's, regenerated and checked).

**What it is, and is not.** Six tests at 99 % call a cross exactly as good as G1 measured about one time in sixteen
(0.060 to 0.064, §7), and this read can see a cross that is off by 4 Kakuna pp on the four tightest contrasts and by
6 on `d1_U` or `d3_U`; it cannot see 2 (§8: a 2 pp discrepancy is caught 9 to 48 times in 100 depending on the
contrast). So this is the absence of a gross failure on six contrasts. Nothing here says the cross is unbiased.

**The secondary labels (§7).**

- **`slope_z3a` `POSITIVE`:** across Z3a's twelve 50M files on F, +1.026 Kakuna pp per in-house pp, 90 %
  [+0.740, +1.269]. REPORTED beside it: logit scale +0.964 [+0.693, +1.207]; across Z3b's six 100M files on U +0.970
  [+0.457, +1.445]. These files score 26 to 36 % in-house at 50M and 39 to 43 % at 100M, far below the range `b_S` was
  fitted on, and both slopes are steeper than `b_S`; the registration reads the sign only.
- **The four levers' in-house leads over C0** (90 % Welch over files): `d1_U` +0.65 [+0.04, +1.25] `WITHIN-1PP`;
  `d3_U` +0.37 [−0.36, +1.11] `WITHIN-1PP`; `n1p_F` −1.02 [−1.54, −0.50] `BETWEEN`; `x60t_F` −0.94 [−1.33, −0.55]
  `WITHIN-1PP`. Not all four are `WITHIN-1PP` and none is `LEAD-RESOLVED-2PP`, so **PR-1′ stays where the backlog
  has it**: it is neither answered on the cross nor registered for an arm.

**What it licenses (§7, the first row, literally).** The cross may be REGISTERED as the gate of a fork lever in a
from-scratch family (a fork of G4's kind), the gate's own rule fixed by that registration, which must state that
this read is the absence of a gross failure (it passes a cross 2 pp off on `breadth_F` about two times in three)
and not a calibration. G3's closure of team breadth in fork form stands on a meter that has since answered to six
team and capacity contrasts without a contradiction. G1's licence for recipe, dose and team forks of the swap
family is unchanged, so H1's and COOL's gates (recipe levers of that family) stand as registered; no rule of
theirs changes, and this read adds no power to them.

**Never licensed** (§7, unchanged): a goal claim or an adoption; a change to any banked verdict (the four levers',
BOUNDARY-1's, G1's, G3's) or to Z3's labels; any change to G4's decision rule; "the cross is calibrated".

**REPORTED, deciding nothing.**

- Every lever's d is positive (+0.28 to +2.13) and no interval excludes 0. The four are not four tests: `d1_U`
  and `d3_U` share C0's Kakuna cells, as do `n1p_F` and `x60t_F` (§4), and no d is pooled with another.
- N1-P's and X60-T's finals are BEHIND C0 in-house on F with intervals that exclude 0 (−1.02 and −0.94 in-house
  pp), where their banked Kakuna reads are +0.55 and −0.23 with intervals that hold 0.
- Z3's own classes for its two contrasts: both `SPANS-ZERO` (Z3's interval, with its seed term). The Welch
  interval of their in-house side over files: `breadth_F` [−4.91, +1.91], `width_U` [−4.06, +0.58].

**How it was played (Amendments 1 to 3).** On the CPU, every cell (`played_on`: cpu / eager, 343 + 168 + 168 rows);
each leg as two plays into its one request, the wide rows first; two engines, on different legs and then on
disjoint cells of `forum72`. 679 cells, 679,000 games, each cell one row of exactly 500 pairs, none voided, one
regime a leg. **No leg was stopped, resumed or replayed**, and the box did not reboot, so Amendment 3's rule was
never used. Counted start 2026-12-22 07:40 PST, last read 2026-12-24 03:34 PST
([`record/legs_status.txt`](record/legs_status.txt); the engine scripts are in [`record/`](record/)).

**Which cells were NOT fresh (schedule seed 0; checked by key and by row, [`record/replay_check.json`](record/replay_check.json),
[`record/replay_diff.log`](record/replay_diff.log)).** Every ledger root on the box was scanned for a row of an H2
row file against a reference.

- **C0's 168 cells (8 files × 7 references × 3 panels) repeat G1's**, same files, panel and seed: 159 rows are
  identical (pair counts, wins, losses and draws, the batch's seed base) and 9 differ by one game in 1,000
  (0.1 pp), G1 on the card against the CPU here. Each C0 file's score on U equals G1's to 0.01 in-house pp. So the
  CONTROL of `d1_U`, `d3_U`, `n1p_F` and `x60t_F` was known from G1's committed record before it was played, as
  §5 anticipated and Amendment 1 disclosed; one draw of game luck in those cells is shared with G1.
- **The other 511 cells are fresh:** no row of the BOUNDARY-1 50M or 100M files or of a D1, D3, N1-P or X60-T
  final against a reference exists in any other root, under any seed or team source. The only other rows found
  are G1's 2-pair rehearsal of `c0_s3501` on `forum72` in `models/_ledger` (7 rows).

**Hazards that stand.** §14 items 2 to 10 as written. Amendment 2's residual (forward-pass numerics between the
two plays of a leg; `width_U`, `breadth_F` and `slope_z3a` compare files of different plays) is disclosed, not
measured. The Landlock lane on the play processes was confirmed indirectly (`NoNewPrivs`, no driver descriptor).
