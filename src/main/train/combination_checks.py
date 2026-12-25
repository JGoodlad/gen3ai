"""COMBINATION CHECKS — the value-conditional refusals, in ONE place, read by BOTH surfaces.

WHY THIS MODULE EXISTS. `agents.model.flag_registry`'s `requires` graph expresses one shape of
dependency — *flag A must be ENABLED for flag B to be enabled* — and `main.checkargs` reads it, so
an unsatisfiable structural combination is reported offline instead of crashing inside
`Gen3FeaturesExtractor.__init__`. But some launch-time refusals are not that shape: they are
value-conditional (*`--pfsp-scale` > 0 requires `--self-play`*), they lived in
`main.train.config.resolve_config` as `parser.error` lines, and nothing outside that function knew
them.

That gap cost launches, and the SECOND round is why this module is no longer a short list. C1
(2026-09-01) forked a parent whose recorded config carried an action-form distillation target, passed
`--distill-coef 0`, and did NOT name the target — so `_resolve` inherited it, the check fired, and the
run died at launch while `checkargs` had said "this command still launches". The fix moved *that* rule
here and left every sibling behind, so the module's own premise — "one list, both readers" — held only
for the rules that had been migrated. G5 (2026-09-06) then died three times in a row on the ones that
had not. (The distillation family those rules guarded was deleted with deletion pass L3; the lesson
stands.) A partial single-source is a single-source nobody can trust, because nothing about the output
distinguishes "checked and clean" from "never asked".

So the list is now EXHAUSTIVE over its class, and that is enforced rather than intended:
`combination_checks_test.py` walks `config.py`'s own AST — resolving local aliases, which is how
two helper predicates once hid three refusals from an earlier reading — and FAILS, naming
file:line, if any `parser.error` remains whose guard reads a second flag's value. The allowlist
carries a reason string per entry.

THE CONTRACT. A check is a pure predicate over an args-shaped namespace plus the message the LAUNCH
path prints. `resolve_config` calls `refuse_first`, which renders that message through the check's
own exit style; `main.checkargs` calls `failing_checks` on the EFFECTIVE namespace (argv overlaid
on the fork parent's recorded config) and reports every one. Neither owns the rule.

WHAT BELONGS HERE: a refusal that reads two or more RESOLVED values and says one combination is
incoherent — including a range check that only applies in a mode (`--adaptive-batch-target`
under `--adaptive-batch`), because "which flag turns this on" is itself a cross-flag fact. What does
NOT: a range check on a single value (`--rank-tripwire-drop` in (0, 1)), which argparse's caller can
answer from the one value it has; and anything needing the parser, a torch import, an env var, or a
filesystem — those stay in `resolve_config`, which has them, and are listed with
their reason in the test's allowlist.

ORDERING. `resolve_config` evaluates the whole list at ONE point, late in validation, and refuses
on the first failure in DECLARATION order — which is source order as the checks stood before the
migration. For an argv that trips exactly one rule (every real launch failure so far) the message
and the exit path are byte-identical to what shipped. For an argv broken two ways, WHICH message
comes first can differ from the pre-migration order, because the single-value range checks now all
run before the sweep; the test table pins the one-defect case, which is the contract.

EXPLICITNESS. Several refusals fire only on a value the operator actually TYPED (a knob that does
nothing without its master flag). On the launch path that is captured before
`_resolve` fills defaults, as `args._explicit_flags`; `main.checkargs` snapshots the same set before
it inherits from the parent config. `_typed` reads that marker and falls back to `is not None` when
it is absent, so a bare namespace still gets an honest answer.
"""
from __future__ import annotations

from typing import Any, Callable, List, NamedTuple, Optional, Tuple, Union



class CombinationCheck(NamedTuple):
    """One value-conditional refusal. `predicate` is TRUE when the combination is BROKEN."""

    name: str
    dests: Tuple[str, ...]          # the args attributes it reads — checkargs prints their provenance
    predicate: Callable[[Any], bool]
    #: The launch path's message: a literal, or a renderer for the ones that quote a value.
    message: Union[str, Callable[[Any], str]]
    #: How `resolve_config` refuses. "parser" = `parser.error` (exit 2); "exit1" = print + exit 1;
    #: "fatal_config" = print to stderr + exit `TrainExitCode.FATAL_CONFIG`, for a config a restart
    #: would hit identically.
    exit_style: str = "parser"
    #: Information only the LAUNCH path is guaranteed to have. A surface that lacks it reports the
    #: finding as ADVISORY rather than dropping it silently. Currently one value: "saved_config"
    #: (the resumed checkpoint's recorded `model_config.json` was read).
    needs: Tuple[str, ...] = ()
    #: The argv option(s) this check REFUSES ON A RESUME — a FRESH-run-only flag. Declared here so
    #: the launcher's restart path strips exactly what the trainer refuses (`fresh_only_flags()`),
    #: rather than keeping a second list that drifts (2026-09-26: an interval restart of a
    #: `--arch production` run re-passed `--arch` beside `--model` and crash-looped out). Every
    #: option named here takes exactly ONE value (`combination_checks_test.py` pins that against
    #: the real parser), which is what the launcher's stripper assumes.
    fresh_only: Tuple[str, ...] = ()

    def text(self, args) -> str:
        """The message as the launch path prints it."""
        return self.message(args) if callable(self.message) else self.message


# --------------------------------------------------------------------------------------------
# Predicate helpers. Each reads only the namespace, so both surfaces get the same answer.
# --------------------------------------------------------------------------------------------

def _positive(value: Any) -> bool:
    """The `value and value > 0` idiom the launch path uses, None-safe."""
    return bool(value) and float(value) > 0.0


def _typed(args, dest: str) -> bool:
    """Did the operator actually TYPE this flag? (vs. inherit it, or land on a default.)

    `resolve_config` stamps `_explicit_flags` before `_resolve` fills anything; `main.checkargs`
    stamps it before it inherits from the parent's recorded config. With no marker the honest
    fallback is the tri-state sentinel the flags themselves use.
    """
    marker = getattr(args, "_explicit_flags", None)
    if marker is None:
        return getattr(args, dest, None) is not None
    return dest in marker


def _starve_spec_error(args) -> "ValueError | None":
    """The parse error of `--supply-starve-cycles`, or None (`agents.training.lever_supply`)."""
    from agents.training.lever_supply import parse_starve_overrides
    try:
        parse_starve_overrides(getattr(args, "supply_starve_cycles", None))
    except ValueError as e:
        return e
    return None


def _val(args, dest: str, default: Any) -> Any:
    """The value a launch would RESOLVE for `dest` — the default when the flag is still unset.

    Every one of these mirrors a `_resolve(name, default)` line in `main.train.config`. On the
    LAUNCH path the resolve has already run, so this returns the value unchanged; on `checkargs`'
    namespace an unset flag is still `None`, and reading `None != "none"` as "the mode is on" is a
    FALSE POSITIVE that reported two nonexistent problems the first time this list was widened.
    """
    value = getattr(args, dest, None)
    return default if value is None else value


def _team_mix_sides(args) -> str:
    """`--team-mix-sides`, with its effective default (`both`) when untyped."""
    return getattr(args, "team_mix_sides", None) or "both"


def _human_lever(args) -> str:
    """The ``--human-data`` clause's lever head (``off`` when untyped or unparseable: argparse refuses the latter)."""
    from agents.info_levers.human_data import HumanDataError, parse
    try:
        return parse(getattr(args, "human_data", None)).lever
    except HumanDataError:
        return "off"


def _belief_mode(args) -> str:
    return _val(args, "move_belief_mode", "off")


def _adaptive_on(args) -> bool:
    return _val(args, "adaptive_batch", "off") != "off"


def _edge_families(args) -> Optional[set]:
    """The `--edge-bias-families` set, or None when the flag is off.

    The VOCABULARY check (is `q` a real family?) stays in `resolve_config`: it reads
    `agents.model.features_extractor._EDGE_FAMILIES`, which imports torch, and `main.checkargs`
    promises not to. Every CROSS-FLAG requirement of a family is here, and needs no vocabulary.
    """
    ebf = getattr(args, "edge_bias_families", None)
    if not ebf or ebf == "off":
        return None
    return {"d1", "d3"} if ebf == "d" else set(str(ebf).split(","))


def _fams(args, wanted: set) -> bool:
    fams = _edge_families(args)
    return bool(fams and (fams & wanted))


# --------------------------------------------------------------------------------------------
# THE LIST. Declaration order is the source order these refusals had inside `resolve_config`.
# --------------------------------------------------------------------------------------------

# ---- the Rust env core (M5 Lane G): the ONLY env core -----------------------------------------
# (The python-core rows — `--critic shaped`, the unported-path list, the collector flags "typed on the
# python core", the mirrored-pairs / SPRT eval-path rows — went with the Python env core, deletion pass U3.)

def _quantum(args) -> int:
    from math import gcd

    b, n = int(args.batch_size), int(args.n_envs)
    return b * n // gcd(b, n)


def _target_off_quantum(args) -> bool:
    t = int(_val(args, "rollout_target_samples", 0) or 0)
    return t > 0 and t % _quantum(args) != 0


def _adv_filter(args) -> float:
    return float(_val(args, "adv_filter_fraction", 1.0))


def _adv_filter_on(args) -> bool:
    return _adv_filter(args) < 1.0


def _adv_filter_shape_error(args) -> Optional[str]:
    """Why a filtered update's shape is refused (`adv_filter.check_shape`: it would keep every row, or its kept rows
    hold no full accumulation group), or None. Read from the argv's own sizes; a rollout that does not divide by the
    micro-batch is another check's refusal."""
    if not _adv_filter_on(args):
        return None
    from agents.training.instrumented_ppo.adv_filter import AdvFilterError, check_shape
    batch = int(_val(args, "batch_size", 0) or 0)
    target = int(_val(args, "rollout_target_samples", 0) or 0)
    rows = target if target > 0 else int(_val(args, "n_envs", 0) or 0) * int(_val(args, "n_steps", 0) or 0)
    if batch <= 0 or rows <= 0 or rows % batch:
        return None
    try:
        check_shape(rows, batch, int(_val(args, "grad_accum_steps", 1) or 1), _adv_filter(args))
    except AdvFilterError as e:
        return str(e)
    return None


COMBINATION_CHECKS: Tuple[CombinationCheck, ...] = (

    # ---- the --adaptive-batch family: range checks that only exist in a mode -------------------
    CombinationCheck(
        "adaptive_batch_target_positive", ("adaptive_batch", "adaptive_batch_target"),
        lambda a: _adaptive_on(a) and a.adaptive_batch_target <= 0.0,
        "--adaptive-batch-target must be > 0 (it is a noise-scale RATIO setpoint)"),
    CombinationCheck(
        "adaptive_batch_band_above_one", ("adaptive_batch", "adaptive_batch_band"),
        lambda a: _adaptive_on(a) and a.adaptive_batch_band <= 1.0,
        "--adaptive-batch-band must be > 1 — it is a MULTIPLICATIVE no-op band "
        "[target/band, target*band]; 1.0 would make every reading out of band"),
    CombinationCheck(
        "adaptive_batch_min_accum", ("adaptive_batch", "adaptive_batch_min_accum"),
        lambda a: _adaptive_on(a) and a.adaptive_batch_min_accum < 1,
        "--adaptive-batch-min-accum must be >= 1"),
    CombinationCheck(
        "adaptive_batch_max_ge_min",
        ("adaptive_batch", "adaptive_batch_max_accum", "adaptive_batch_min_accum"),
        lambda a: _adaptive_on(a) and a.adaptive_batch_max_accum < a.adaptive_batch_min_accum,
        "--adaptive-batch-max-accum must be >= --adaptive-batch-min-accum"),
    CombinationCheck(
        "adaptive_batch_every_min", ("adaptive_batch", "adaptive_batch_every"),
        lambda a: _adaptive_on(a) and a.adaptive_batch_every < 1,
        "--adaptive-batch-every must be >= 1 (it counts ROLLOUTS between K moves)"),

    # ---- gen3_arch_surface_guard_v1: THE ARCH UMBRELLA ---------------------------------------
    CombinationCheck(
        "arch_umbrella_is_fresh_only", ("arch", "model"),
        lambda a: getattr(a, "arch", None) is not None and bool(getattr(a, "model", None)),
        "--arch production is a FRESH-run flag and is refused on a resume. A fork or restart "
        "INHERITS its parent's architecture surface from the recorded model_config.json "
        "(main.train.config's `_resolve`), which is the ONLY value that can load its weights; "
        "writing production's values over that would either FATAL at check_compatible or train a "
        "network the parent never was. Drop --arch, and read the ARCH SURFACE block that "
        "`--dry-run` / `python -m main.checkargs` print for a fork — it is INFO there, not a gate.",
        # A restart would hit the IDENTICAL refusal, so the launcher must give up, not crash-loop.
        exit_style="fatal_config",
        fresh_only=("--arch",)),

    # ---- gen3_winprob_critic_mode_v1: THE CRITIC MODE ---------------------------------------
    # The win-prob head IS the value function (the only critic: `--critic` was deleted, P11b). Everything
    # below either CONTRADICTS that (a head that is not built, a reward whose currency is not P(win)) or
    # is a knob the mode SUBSUMES. Each one is refused rather than ignored, because a silently-inert flag
    # on a critic-route change is the failure this whole module exists to end.
    # `config.resolve_critic_mode` IMPLIES the coherent value first, so a refusal here means the operator
    # TYPED something incompatible. (The critic, the discount and the terminal's three values were refused
    # here by four more rows until deletion pass P11b made them constants of the namespace.)
    CombinationCheck(
        "winprob_critic_needs_a_head", ("win_prob_mode",),
        # unset resolves to 'shaping' (`config.resolve_critic_mode`'s implication)
        lambda a: _val(a, "win_prob_mode", "shaping") == "none",
        "--win-prob-mode none is refused: the win-prob HEAD is the critic (the only critic), and 'none' "
        "builds no head at all, so there would be no value function. (An unset --win-prob-mode is "
        "implied to 'shaping' — this fires only on an explicit 'none'.) 'read_only' is the arm where "
        "the critic's gradient does not reach the trunk."),
    CombinationCheck(
        # gen3_ridealong_rnd_variants_v1 (v127): the observation variants share base's frozen
        # target and normalisation, and base is the reference every variant is compared with —
        # the extractor raises the same thing (`flag_requires_test` pins it); this is the
        # launch-time copy `main.checkargs` can see.
        "rnd_variants_need_the_base_rnd_head",
        ("ridealong_rnd_variants", "ridealong_rnd"),
        lambda a: (str(_val(a, "ridealong_rnd_variants", "off") or "off") not in ("off", "none", "")
                   and not bool(_val(a, "ridealong_rnd", False))),
        "--ridealong-rnd-variants requires --ridealong-rnd: the observation variants share base's "
        "frozen target and normalisation, and base is the reference every variant is compared "
        "with. Pass --ridealong-rnd, or drop the variants."),
    # ---- the distributional critic --------------------------------------------------------

    # ---- gen3_supply_guard_v2: a PFSP lever with no possible supply ---------------------------
    CombinationCheck(
        # `--pfsp-scale` weights the self-play POOL by measured sentinel win-rates. Without
        # --self-play there is no pool and no sentinel, so the weighting is uniform forever while
        # the argv and the recorded config both say PFSP. FATAL_CONFIG: identical on every restart.
        "pfsp_scale_needs_self_play", ("pfsp_scale", "self_play"),
        lambda a: _positive(_val(a, "pfsp_scale", 0.0)) and not bool(_val(a, "self_play", False)),
        lambda a: (f"\n[SUPPLY] FATAL: --pfsp-scale {_val(a, 'pfsp_scale', 0.0):g} weights the "
                   f"self-play POOL by measured sentinel win-rates, but --self-play is off — there "
                   f"is no pool to weight, so sampling would stay uniform for the whole run. Pass "
                   f"--self-play, or drop --pfsp-scale."),
        exit_style="fatal_config"),
    CombinationCheck(
        "supply_starve_cycles_parses", ("supply_starve_cycles",),
        lambda a: _starve_spec_error(a) is not None,
        lambda a: str(_starve_spec_error(a))),

    # ---- exploiter mode ------------------------------------------------------------------
    CombinationCheck(
        "exploiter_excludes_self_play", ("exploiter", "self_play"),
        lambda a: bool(a.exploiter) and bool(a.self_play),
        "--exploiter trains vs ONE fixed target as the sole opponent — it is mutually "
        "exclusive with --self-play. Drop --self-play (the exploiter needs no pool)."),
    CombinationCheck(
        "exploiter_keep_bots_needs_exploiter", ("exploiter_keep_bots", "exploiter"),
        lambda a: bool(a.exploiter_keep_bots) and not a.exploiter,
        "--exploiter-keep-bots only applies in exploiter mode — pass --exploiter <target> "
        "too (it mixes the bots in ALONGSIDE that target)."),

    # ---- the TEAM MIX (gen3_team_mix_v1, `--team-mix`; designs/training/team_curriculum.md) ----------
    CombinationCheck(
        "team_mix_sides_needs_team_mix", ("team_mix_sides", "team_mix"),
        lambda a: getattr(a, "team_mix_sides", None) is not None and not getattr(a, "team_mix", None),
        "--team-mix-sides only says WHICH side --team-mix widens — pass --team-mix <corpus>[@<tier>]:<share> "
        "too (alone it would be silently inert).",
        exit_style="fatal_config"),
    CombinationCheck(
        # F-DV-3: an exploiter pilots VETTED sample teams only (`validate_exploiter_trainee_is_sample` refuses the
        # same spec at startup; this is the offline half, so checkargs reports it).
        "team_mix_trainee_side_vs_exploiter", ("team_mix", "team_mix_sides", "exploiter"),
        lambda a: bool(getattr(a, "team_mix", None)) and bool(getattr(a, "exploiter", None))
        and _team_mix_sides(a) in ("both", "trainee"),
        lambda a: (f"--team-mix on the TRAINEE side ({_team_mix_sides(a)}) cannot combine with --exploiter: an "
                   "exploiter pilots vetted sample teams only. Pass --team-mix-sides opponent to widen only the "
                   "opponents' teams."),
        exit_style="fatal_config"),
    CombinationCheck(
        "team_mix_trainee_side_vs_pinned_trainee", ("team_mix", "team_mix_sides", "trainee_team", "trainee_teams"),
        lambda a: bool(getattr(a, "team_mix", None)) and _team_mix_sides(a) in ("both", "trainee")
        and bool(getattr(a, "trainee_team", None) or getattr(a, "trainee_teams", None)),
        lambda a: (f"--team-mix on the TRAINEE side ({_team_mix_sides(a)}) cannot combine with a pinned "
                   "--trainee-team(s): a specialist pilots its pin, and a corpus mix on that side would silently "
                   "un-pin it. Pass --team-mix-sides opponent to widen only the opponents' teams."),
        exit_style="fatal_config"),

    # ---- THE HUMAN-DATA SWITCH (human_data_v1, `--human-data`; designs/endstate/human_data_architecture.md §6) ----
    CombinationCheck(
        "human_data_teams_vs_team_mix", ("human_data", "team_mix"),
        lambda a: _human_lever(a) == "teams" and bool(getattr(a, "team_mix", None)),
        lambda a: (f"--human-data {a.human_data} cannot combine with --team-mix {a.team_mix}: one team lever per run "
                   "(the teams clause IS a team mix over the human corpus, sides both)"),
        exit_style="fatal_config"),
    CombinationCheck(
        "human_data_teams_vs_trainee_side_pins", ("human_data", "exploiter", "trainee_team", "trainee_teams"),
        lambda a: _human_lever(a) == "teams" and bool(getattr(a, "exploiter", None) or getattr(a, "trainee_team", None)
                                                      or getattr(a, "trainee_teams", None)),
        lambda a: (f"--human-data {a.human_data} widens BOTH sides' team draw, so it cannot combine with --exploiter "
                   "or a pinned --trainee-team(s) (an exploiter or a specialist pilots its own teams)"),
        exit_style="fatal_config"),
    CombinationCheck(
        "human_data_opp_needs_self_play", ("human_data", "self_play"),
        lambda a: _human_lever(a) == "opp" and not getattr(a, "self_play", False),
        lambda a: (f"--human-data {a.human_data} needs --self-play: the frozen clone joins the SELF-PLAY opponents "
                   "(without it a stable opponent is eval-only, so the lever would be silently inert)"),
        exit_style="fatal_config"),
    CombinationCheck(
        "human_data_vs_oracle_reveal", ("human_data", "oracle_reveal"),
        lambda a: _human_lever(a) != "off" and _val(a, "oracle_reveal", "off") != "off",
        lambda a: (f"--human-data {a.human_data} cannot combine with --oracle-reveal {_val(a, 'oracle_reveal', 'off')}: "
                   "a human-data lever is never combined with a diagnostic reveal (human_data_architecture.md §6)"),
        exit_style="fatal_config"),

    # ---- gen3_fork_lr_pin_v1 ---------------------------------------------------------------
    CombinationCheck(
        "fork_lr_is_resume_only", ("fork_lr", "model"),
        lambda a: getattr(a, "fork_lr", None) is not None and not a.model,
        "--fork-lr is RESUME-ONLY: it pins the LR of a checkpoint being FORKED, and a "
        "fresh run has no inherited LR to override. Use --lr on a fresh run."),
    CombinationCheck(
        "fork_lr_freeze_needs_fork_lr", ("fork_lr_freeze", "fork_lr"),
        lambda a: bool(getattr(a, "fork_lr_freeze", False))
        and getattr(a, "fork_lr", None) is None,
        "--fork-lr-freeze needs --fork-lr: it freezes the KL controller AT the pinned "
        "rate, and without a pin there is no rate to freeze at (pass --fork-lr <value>)."),


    # ---- the belief stack ---------------------------------------------------------------------
    CombinationCheck(
        "move_belief_hidden_needs_species_belief", ("move_belief_mode", "opp_belief_aux_coef"),
        lambda a: _val(a, "move_belief_mode", "off") in ("unrevealed", "both")
        and not _positive(_val(a, "opp_belief_aux_coef", 0.0)),
        lambda a: (f"--move-belief-mode {_belief_mode(a)} scores the opponent's HIDDEN slots, "
                   "which are only filled with learned unknown-mon tokens when the species-belief "
                   "head is on. Add --opp-belief-aux-coef <coef> (>0), or use --move-belief-mode "
                   "revealed (seen mons only).")),
    CombinationCheck(
        "damage_op_needs_revealed_move_belief", ("damage_op", "move_belief_mode"),
        lambda a: bool(a.damage_op)
        and _val(a, "move_belief_mode", "off") not in ("revealed", "both"),
        "--damage-op requires --move-belief-mode revealed (or both): the operator is fed the opp "
        "active's predicted moves, which are only supervised for a revealed mon. Set "
        "--move-belief-mode revealed, or drop --damage-op."),
    CombinationCheck(
        "move_prior_fusion_needs_move_belief", ("move_prior_fusion", "move_belief_mode"),
        lambda a: bool(a.move_prior_fusion) and _val(a, "move_belief_mode", "off") == "off",
        "--move-prior-fusion requires --move-belief-mode != off (revealed|unrevealed|both): the "
        "prior fuses into the move-belief head's logits. Set --move-belief-mode revealed, or drop "
        "--move-prior-fusion."),
    CombinationCheck(
        "species_prior_fusion_needs_belief_coef", ("species_prior_fusion", "opp_belief_aux_coef"),
        lambda a: bool(a.species_prior_fusion)
        and not _positive(_val(a, "opp_belief_aux_coef", 0.0)),
        "--species-prior-fusion requires --opp-belief-aux-coef > 0: the team-composition prior "
        "fuses into the BeliefHead's species head, which is only built under the hidden-opponent "
        "belief slots. Set --opp-belief-aux-coef, or drop --species-prior-fusion."),

    # ---- the damage operator and its blocks ----------------------------------------------------
    CombinationCheck(
        "damage_candidate_k_needs_op", ("damage_candidate_k", "damage_op"),
        lambda a: bool(a.damage_candidate_k) and not a.damage_op,
        "--damage-candidate-k requires --damage-op (it caps the damage operator's incoming "
        "candidate sweep, which only exists when the op is built). Add --damage-op / "
        "--unified-damage, or drop --damage-candidate-k."),
    CombinationCheck(
        "damage_outgoing_needs_op", ("damage_outgoing", "damage_op"),
        lambda a: bool(a.damage_outgoing) and not a.damage_op,
        "--damage-outgoing requires --damage-op (the outgoing block is part of the damage operator). "
        "Use --unified-damage both, or add --damage-op."),
    CombinationCheck(
        "entity_topk_seats_need_op_and_latent",
        ("entity_topk_seats", "damage_op", "move_latent"),
        lambda a: bool(a.entity_topk_seats) and a.entity_topk_seats > 0
        and not (a.damage_op and a.move_latent),
        "--entity-topk-seats > 0 requires --damage-op AND --move-latent (--unified-moves): "
        "the E4 threat seats gather the op's pre-transformer candidate weights + move latents. "
        "Add those flags, or set --entity-topk-seats 0 (E3-only)."),
    CombinationCheck(
        "entity_tail_seats_need_topk", ("entity_tail_seats", "damage_op", "entity_topk_seats"),
        lambda a: bool(a.entity_tail_seats)
        and not (a.damage_op and a.entity_topk_seats and a.entity_topk_seats > 0),
        "--entity-tail-seats requires --damage-op AND --entity-topk-seats > 0 "
        "(the tail is defined relative to the E4 seats' truncation)."),
    CombinationCheck(
        "edge_families_d1s1c1c2_need_outgoing",
        ("edge_bias_families", "damage_op", "damage_outgoing"),
        lambda a: _fams(a, {"d1", "s1", "c1", "c2"}) and not (a.damage_op and a.damage_outgoing),
        "--edge-bias-families d1/s1/c1/c2 require --damage-op AND --damage-outgoing "
        "(--unified-damage both / --unified-moves both)."),
    CombinationCheck(
        "edge_families_x_needs_op", ("edge_bias_families", "damage_op"),
        lambda a: _fams(a, {"x"}) and not a.damage_op,
        "--edge-bias-families x requires --damage-op "
        "(the Pursuit belief comes from the op's pre-transformer posterior)."),
    CombinationCheck(
        "edge_families_kernels_need_op", ("edge_bias_families", "damage_op"),
        lambda a: _fams(a, {"d2", "d4", "v", "t", "g", "c4", "c3", "c5"}) and not a.damage_op,
        "--edge-bias-families d2/d4/v/t/g/c4/c3/c5 require --damage-op (the op's kernels/buffers)."),
    CombinationCheck(
        "edge_families_d3s3_need_seats", ("edge_bias_families", "entity_topk_seats"),
        lambda a: _fams(a, {"d3", "s3"})
        and not (a.entity_topk_seats and a.entity_topk_seats > 0),
        "--edge-bias-families d3/s3 require --entity-topk-seats > 0 (the bias rows "
        "ARE the E4 threat seats)."),
    CombinationCheck(
        "move_candidate_floor_needs_fusion", ("move_candidate_floor", "move_prior_fusion"),
        lambda a: _floor_is_non_default(a) and not a.move_prior_fusion,
        "--move-candidate-floor requires --move-prior-fusion (it sets the floor of the FUSED move "
        "prior, which only exists under fusion). Enable --move-prior-fusion (or --unified-damage), "
        "or drop --move-candidate-floor."),
    CombinationCheck(
        "damage_topk_needs_op", ("damage_topk_k", "damage_op"),
        lambda a: bool(a.damage_topk_k) and a.damage_topk_k > 0 and not a.damage_op,
        "--damage-topk requires --damage-op (the discrete incoming block extends the damage operator). "
        "Use --unified-damage / --unified-moves, or add --damage-op, or set --damage-topk 0."),
    CombinationCheck(
        "damage_topk_needs_move_latent", ("damage_topk_k", "move_latent"),
        lambda a: bool(a.damage_topk_k) and a.damage_topk_k > 0 and not a.move_latent,
        "--damage-topk requires --move-latent (the block gathers each move's identity latent "
        "from the MoveLatentEncoder). Use --unified-moves, or add --move-latent, or set --damage-topk 0."),
    CombinationCheck(
        "damage_topk_needs_incoming_matrix", ("damage_topk_k", "damage_matrices_incoming"),
        # Only reachable when --damage-matrices was passed EXPLICITLY as off/outgoing: with
        # the flag unset, `resolve_config` AUTO-ENABLES the incoming matrix at K>0.
        lambda a: bool(a.damage_topk_k) and a.damage_topk_k > 0
        and _typed(a, "damage_matrices") and not a.damage_matrices_incoming,
        lambda a: (f"--damage-topk {a.damage_topk_k} contradicts --damage-matrices "
                   f"{a.damage_matrices}: K is "
                   "the INCOMING matrix's width, and the lean top-K block it used to select was deleted "
                   "(gen3_op_block_trim_v1). Use --damage-matrices incoming/both, or set --damage-topk 0.")),
    CombinationCheck(
        "damage_matrices_outgoing_needs_op", ("damage_matrices_outgoing", "damage_op"),
        lambda a: bool(getattr(a, "damage_matrices_outgoing", False)) and not a.damage_op,
        "--damage-matrices outgoing requires --damage-op (the matrix is emitted by the damage operator). "
        "Use --unified-damage / --unified-moves, or add --damage-op, or set --damage-matrices off."),
    CombinationCheck(
        "damage_matrices_incoming_needs_op", ("damage_matrices_incoming", "damage_op"),
        lambda a: bool(getattr(a, "damage_matrices_incoming", False)) and not a.damage_op,
        "--damage-matrices incoming requires --damage-op (the matrix is emitted by the damage "
        "operator). Use --unified-damage / --unified-moves, or add --damage-op."),
    CombinationCheck(
        "damage_matrices_incoming_needs_move_latent",
        ("damage_matrices_incoming", "move_latent"),
        lambda a: bool(getattr(a, "damage_matrices_incoming", False)) and not a.move_latent,
        "--damage-matrices incoming requires --move-latent (the matrix header gathers each move's "
        "identity latent). Use --unified-moves, or add --move-latent."),
    CombinationCheck(
        "move_belief_latent_coef_needs_latent", ("move_belief_latent_coef", "move_latent"),
        lambda a: bool(a.move_belief_latent_coef) and not a.move_latent,
        "--move-belief-latent-coef requires --move-latent (the grading reads its per-move latent "
        "table). Enable --move-latent (or --unified-moves), or set --move-belief-latent-coef 0."),
    CombinationCheck(
        "move_belief_latent_coef_needs_revealed",
        ("move_belief_latent_coef", "move_belief_mode"),
        lambda a: bool(a.move_belief_latent_coef)
        and _val(a, "move_belief_mode", "off") not in ("revealed", "both"),
        "--move-belief-latent-coef requires --move-belief-mode revealed (or both): it grades the "
        "move belief on revealed slots. Set --move-belief-mode revealed (or --unified-moves), or set "
        "--move-belief-latent-coef 0."),
    CombinationCheck(
        "spread_belief_coef_needs_head", ("spread_belief_coef", "spread_belief"),
        lambda a: bool(a.spread_belief_coef) and not a.spread_belief,
        "--spread-belief-coef requires --spread-belief (it supervises the believed opp spread). "
        "Enable --spread-belief, or set --spread-belief-coef 0."),
    CombinationCheck(
        "spread_belief_nature_needs_head", ("spread_belief_nature", "spread_belief"),
        lambda a: bool(a.spread_belief_nature) and not a.spread_belief,
        "--spread-belief-nature requires --spread-belief (it reparameterises the SpreadBelief head). "
        "Enable --spread-belief, or drop --spread-belief-nature."),
    CombinationCheck(
        "hp_type_belief_coef_needs_move_belief",
        ("hp_type_belief_coef", "move_belief_mode"),
        lambda a: _typed(a, "hp_type_belief_coef") and bool(a.hp_type_belief_coef)
        and _val(a, "move_belief_mode", "off") == "off",
        "--hp-type-belief-coef requires a move belief (--move-belief-mode != off / --unified-moves): "
        "the HP-type head composes P(HP present) out of the move posterior. Enable the move belief, "
        "or set --hp-type-belief-coef 0."),

    # ---- the LR anneal pair: print + exit 1, never parser.error ---------------------------------
    CombinationCheck(
        "anneal_start_needs_min_lr", ("anneal_lr_start_steps", "anneal_min_lr"),
        lambda a: a.anneal_lr_start_steps is not None and a.anneal_min_lr is None,
        "[AnnealLR] ERROR: --anneal-min-lr is required when --anneal-lr-start-steps is set",
        exit_style="exit1"),
    CombinationCheck(
        "anneal_start_below_steps", ("anneal_lr_start_steps", "steps"),
        lambda a: a.anneal_lr_start_steps is not None and a.anneal_lr_start_steps >= a.steps,
        lambda a: (f"[AnnealLR] ERROR: --anneal-lr-start-steps ({a.anneal_lr_start_steps:,}) "
                   f"must be less than --steps ({a.steps:,})"),
        exit_style="exit1"),

    # ---- the compile pair: the rule itself lives in compile_flags, referenced not re-typed ------
    CombinationCheck(
        # T25 lever C (gen3_r1_graphed_route_v1): the graphed route is a second route of the COMPILED
        # learner, on CUDA. An explicit --no-compile-trainer, a cpu device or --debug (cpu, uncompiled) has
        # no compiled learner to graph — the lever would be silently inert. (An AUTO --compile-trainer that
        # its own default turns OFF is refused at startup, `lifecycle._maybe_compile_trainer`.)
        "learner_cudagraphs_needs_the_compiled_cuda_learner",
        ("learner_cudagraphs", "compile_trainer", "device", "debug"),
        lambda a: (_val(a, "learner_cudagraphs", "off") == "on"
                   and (getattr(a, "compile_trainer", None) is False
                        or _val(a, "device", "auto") == "cpu" or bool(getattr(a, "debug", False)))),
        "--learner-cudagraphs on graphs the COMPILED learner's micro-step (region R1) on CUDA, but this "
        "launch has no compiled CUDA learner (--no-compile-trainer, --device cpu or --debug) — the lever "
        "would be silently inert. Drop --learner-cudagraphs, or launch with --compile-trainer on cuda.",
        exit_style="fatal_config"),

    CombinationCheck(
        # T37 (gen3_canary_shift_max_v1): a TYPED `--canary-shift-max` moves the compiled learner's gate/canary margin. A launch
        # with no compiled CUDA learner runs neither, so the value would be silently inert — refused, like the lever
        # above. Only a TYPED value is judged: a value INHERITED from the parent's record (a CPU smoke of an X26 fork)
        # is carried, not asked for.
        "canary_shift_max_needs_the_compiled_cuda_learner",
        ("canary_shift_max", "compile_trainer", "device", "debug"),
        lambda a: (getattr(a, "canary_shift_max", None) is not None and _typed(a, "canary_shift_max")
                   and (getattr(a, "compile_trainer", None) is False
                        or _val(a, "device", "auto") == "cpu" or bool(getattr(a, "debug", False)))),
        "--canary-shift-max moves the margin of the COMPILED learner's gate and canary on CUDA, but this launch has no "
        "compiled CUDA learner (--no-compile-trainer, --device cpu or --debug) — the value would be silently inert. "
        "Drop --canary-shift-max, or launch with --compile-trainer on cuda.",
        exit_style="fatal_config"),

    # ---- the env core (M5 Lane G): what the Rust env core serves, refused by name -------------
    CombinationCheck(
        "rollout_target_on_the_quantum", ("rollout_target_samples", "batch_size", "n_envs"),
        lambda a: _target_off_quantum(a),
        lambda a: (f"--rollout-target-samples {int(_val(a, 'rollout_target_samples', 0) or 0):,} must be a "
                   f"multiple of lcm(--batch-size {a.batch_size}, --n-envs {a.n_envs}) = {_quantum(a):,}: no "
                   "ragged micro-batch may reach the compiled learner graph, and the buffer keeps its "
                   "[n_steps, n_envs] shape"),
        exit_style="fatal_config"),

    # ---- the ORACLE REVEAL (gen3_oracle_reveal_v1, v137): a diagnostic observation mode ---------------
    # The fork arm's successor rows come from search chains the reveal is not given to, so a fork row would
    # be an `off`-mode observation inside an oracle run — a silent input mismatch, refused by name.
    CombinationCheck(
        "oracle_reveal_vs_fork_arm", ("oracle_reveal", "fork_fraction"),
        lambda a: _val(a, "oracle_reveal", "off") != "off" and _positive(getattr(a, "fork_fraction", 0.0)),
        lambda a: (f"--oracle-reveal {_val(a, 'oracle_reveal', 'off')} cannot combine with --fork-fraction "
                   f"{getattr(a, 'fork_fraction', 0.0)}: the fork arm's successor rows are encoded by search chains "
                   "WITHOUT the reveal, so they would be `off`-mode observations inside an oracle run"),
        exit_style="fatal_config"),

    # ---- T17 MIRRORED TEAM PAIRS (gen3_mirrored_pairs_v1): the Python eval path's prerequisites -----
    # A mirrored pair's two games share ONE battle seed, so the Python eval path plays every game under
    # the per-GAME seed rule — which only the in-process bridge, one game in flight, can honour.

    # ---- T6 SPRT PROMOTION (gen3_sprt_promotion_v1) ------------------------------------------------
    CombinationCheck(
        "promotion_sprt_needs_self_play", ("promotion_sprt", "self_play"),
        lambda a: bool(_val(a, "promotion_sprt", False)) and not bool(_val(a, "self_play", False)),
        "--promotion-sprt decides POOL promotion — without --self-play there is no pool and nothing to promote"),
    CombinationCheck(
        "promotion_sprt_ignores_the_threshold", ("promotion_sprt", "promote_threshold"),
        lambda a: bool(_val(a, "promotion_sprt", False)) and _typed(a, "promote_threshold"),
        "--promote-threshold does nothing under --promotion-sprt (the SPRT decides; a typed threshold "
        "would be silently inert)"),

    # ---- gen3_d_model_width_v1 (v169, MF-5): the trunk FFN's floor follows the trunk width -----------------------
    CombinationCheck(
        "trunk_ffn_dim_below_the_width_base", ("trunk_ffn_dim", "d_model"),
        lambda a: _ffn_below_base(a),
        lambda a: (f"--trunk-ffn-dim {int(_val(a, 'trunk_ffn_dim', 256))} is below the base FFN of --d-model "
                   f"{int(_val(a, 'd_model', 128))} ({_ffn_base_of(a)}, 2 x the width): type --trunk-ffn-dim "
                   f"{_ffn_base_of(a)} (the base, the 2:1 ratio) or wider"),
        exit_style="fatal_config"),

    # ---- CE-3d THE TRAILING MAGNET (gen3_magnet_kl_v1, v170): the collector shapes its column cannot serve ---------
    # `RustEnvDecl.__post_init__` raises the same two (`agents.training.magnet.validate_decl`); these are the
    # launch-time copies `main.checkargs` and `--dry-run` can see.
    CombinationCheck(
        "magnet_kl_vs_fork_arm", ("magnet_kl_coef", "fork_fraction"),
        lambda a: _positive(_val(a, "magnet_kl_coef", 0.0)) and _positive(_val(a, "fork_fraction", 0.0)),
        lambda a: (f"--magnet-kl-coef {_val(a, 'magnet_kl_coef', 0.0)} cannot combine with --fork-fraction "
                   f"{_val(a, 'fork_fraction', 0.0)}: the magnet's log-probabilities are served for the buffer's "
                   "PLAYED rows only, and the fork arm appends successor rows"),
        exit_style="fatal_config"),
    CombinationCheck(
        "magnet_kl_vs_overlap_collect", ("magnet_kl_coef", "overlap_collect"),
        lambda a: _positive(_val(a, "magnet_kl_coef", 0.0)) and bool(_val(a, "overlap_collect", False)),
        lambda a: (f"--magnet-kl-coef {_val(a, 'magnet_kl_coef', 0.0)} cannot combine with --overlap-collect: the "
                   "magnet's pass over the filled buffer runs on the main thread at the fill, while the overlap's "
                   "worker thread owns the T2 flush"),
        exit_style="fatal_config"),

    # ---- THE ADVANTAGE FILTER (gen3_adv_filter_v1): one lever per arm, and a shape somebody declared -----------
    # `adv_filter.prepare` raises the first and the last again on the real buffer; these are the launch-time copies
    # `main.checkargs` and `--dry-run` can see.
    CombinationCheck(
        "adv_filter_vs_overlap_collect", ("adv_filter_fraction", "overlap_collect"),
        lambda a: _adv_filter_on(a) and bool(_val(a, "overlap_collect", False)),
        lambda a: (f"--adv-filter-fraction {_adv_filter(a):g} cannot combine with --overlap-collect: the decoupled "
                   "update normalises each micro-batch and then weights its rows, the filter normalises over the "
                   "rollout and drops rows; the two together were never built or read (one lever per arm)"),
        exit_style="fatal_config"),
    CombinationCheck(
        "adv_filter_vs_fork_arm", ("adv_filter_fraction", "fork_fraction"),
        lambda a: _adv_filter_on(a) and _positive(_val(a, "fork_fraction", 0.0)),
        lambda a: (f"--adv-filter-fraction {_adv_filter(a):g} cannot combine with --fork-fraction "
                   f"{_val(a, 'fork_fraction', 0.0)}: the fork arm's branch rows carry a policy-term mask, and "
                   "ranking masked rows by advantage was never built or read (one lever per arm)"),
        exit_style="fatal_config"),
    CombinationCheck(
        "adv_filter_vs_adaptive_batch", ("adv_filter_fraction", "adaptive_batch"),
        lambda a: _adv_filter_on(a) and _adaptive_on(a),
        lambda a: (f"--adv-filter-fraction {_adv_filter(a):g} cannot combine with --adaptive-batch "
                   f"{_val(a, 'adaptive_batch', 'off')}: the controller moves --grad-accum-steps during the run, "
                   "and a filtered update needs its kept rows to hold a full accumulation group at every update"),
        exit_style="fatal_config"),
    CombinationCheck(
        "adv_filter_needs_a_shape_it_can_filter",
        ("adv_filter_fraction", "grad_accum_steps", "batch_size", "rollout_target_samples", "n_envs", "n_steps"),
        lambda a: _adv_filter_shape_error(a) is not None,
        lambda a: str(_adv_filter_shape_error(a)),
        exit_style="fatal_config"),

    # ---- THE ANNEALED ANCHOR (gen3_magnet_anneal_v1): an anneal scales a term that must exist ----------------------
    # `magnet.attach` raises the same at startup; this is the copy `main.checkargs` and `--dry-run` can see.
    CombinationCheck(
        "magnet_anneal_needs_magnet_kl", ("magnet_anneal_steps", "magnet_kl_coef"),
        lambda a: int(_val(a, "magnet_anneal_steps", 0) or 0) > 0 and not _positive(_val(a, "magnet_kl_coef", 0.0)),
        lambda a: (f"--magnet-anneal-steps {int(_val(a, 'magnet_anneal_steps', 0))} needs --magnet-kl-coef > 0: the "
                   "anneal scales the anchor's KL term from that weight down to 0, and at 0 there is no anchor"),
        exit_style="fatal_config"),

    # ---- THE ONLINE TEACHER (gen3_online_teacher_v1, GROW-1 stage A) ------------------------------------------------
    # `online_teacher.attach` / `RustEnvDecl.__post_init__` raise the same at startup; these are the launch-time
    # copies `main.checkargs` and `--dry-run` can see. (A FORK with the flag is refused at startup only: the
    # fork-or-restart question needs the run directory.)
    CombinationCheck(
        "online_teacher_needs_sha256", ("online_teacher", "online_teacher_sha256"),
        lambda a: bool(_val(a, "online_teacher", None)) != bool(_val(a, "online_teacher_sha256", None)),
        "--online-teacher and --online-teacher-sha256 go together: the teacher is named by its file AND its bytes "
        "(pass both, or neither)",
        exit_style="fatal_config"),
    CombinationCheck(
        "online_teacher_vs_magnet_kl", ("online_teacher", "magnet_kl_coef"),
        lambda a: bool(_val(a, "online_teacher", None)) and _positive(_val(a, "magnet_kl_coef", 0.0)),
        "--online-teacher cannot combine with --magnet-kl-coef > 0: the anchor is the phase AFTER distillation, on a "
        "fork of the distilled checkpoint (which never inherits --online-teacher)",
        exit_style="fatal_config"),
    CombinationCheck(
        "online_teacher_vs_fork_arm", ("online_teacher", "fork_fraction"),
        lambda a: bool(_val(a, "online_teacher", None)) and _positive(_val(a, "fork_fraction", 0.0)),
        "--online-teacher cannot combine with --fork-fraction > 0: the teacher's columns are served for the buffer's "
        "PLAYED rows only, and the fork arm appends successor rows",
        exit_style="fatal_config"),
    CombinationCheck(
        "online_teacher_vs_adv_filter", ("online_teacher", "adv_filter_fraction"),
        lambda a: bool(_val(a, "online_teacher", None)) and _adv_filter_on(a),
        lambda a: (f"--online-teacher cannot combine with --adv-filter-fraction {_adv_filter(a):g}: the filter keeps "
                   "the rows with the largest absolute ADVANTAGE, and distillation trains no advantage term (every row "
                   "carries a teacher target of its own); ranking by a quantity the phase does not train was never "
                   "built or read. Filter the PPO phases, on the fork"),
        exit_style="fatal_config"),
    CombinationCheck(
        "online_teacher_vs_overlap_collect", ("online_teacher", "overlap_collect"),
        lambda a: bool(_val(a, "online_teacher", None)) and bool(_val(a, "overlap_collect", False)),
        "--online-teacher cannot combine with --overlap-collect: the teacher's pass over the filled buffer runs on "
        "the main thread at the fill, while the overlap's worker thread owns the T2 flush",
        exit_style="fatal_config"),
)


def _ffn_base_of(args) -> int:
    from agents.model.arch_constants import ffn_base
    return ffn_base(int(_val(args, "d_model", 128)))


def _ffn_below_base(args) -> bool:
    """A resolved `--trunk-ffn-dim` narrower than the resolved width's base FFN (`arch_constants.ffn_base`)."""
    return int(_val(args, "trunk_ffn_dim", 256)) < _ffn_base_of(args)


def _floor_is_non_default(args) -> bool:
    """A NON-DEFAULT `--move-candidate-floor`; the default is not flagged, it is just the default."""
    from agents.model.damage_tables import _PRIOR_FLOOR
    return _val(args, "move_candidate_floor", _PRIOR_FLOOR) != _PRIOR_FLOOR


BY_NAME = {c.name: c for c in COMBINATION_CHECKS}


def fresh_only_flags() -> Tuple[str, ...]:
    """Every argv option the trainer REFUSES on a resume (`--model` set), in declaration order.

    The launcher's same-run restart builds its child argv from the RESUME role, and strips these
    first: the resumed run INHERITS what they applied from its recorded `model_config.json`, so
    nothing is lost — and leaving them in makes every restart die on the refusal.
    """
    out: List[str] = []
    for check in COMBINATION_CHECKS:
        for flag in check.fresh_only:
            if flag not in out:
                out.append(flag)
    return tuple(out)


def failing_checks(args) -> List[CombinationCheck]:
    """Every check whose combination is broken on `args`, in declaration order.

    A predicate that cannot READ a value (an argv the parser never filled, a namespace missing the
    attribute) is skipped rather than guessed at: "unknown" is not a verdict, and under-reporting is
    the right failure direction for a tool whose warnings are meant to be worth acting on.
    """
    out: List[CombinationCheck] = []
    for check in COMBINATION_CHECKS:
        try:
            if check.predicate(args):
                out.append(check)
        except (TypeError, ValueError, AttributeError):
            continue
    return out


def refuse_first(args, parser) -> None:
    """THE LAUNCH PATH'S half: refuse on the first broken combination, in its own exit style.

    `parser.error` exits 2 the way argparse does; `exit1` reproduces the two `--anneal-lr-*`
    refusals, which print to stdout and exit 1; `fatal_config` reproduces the CF duty-cycle floor,
    which exits `TrainExitCode.FATAL_CONFIG` so the launcher gives up instead of restarting into
    the identical config.
    """
    import sys

    from main.exit_codes import TrainExitCode

    for check in failing_checks(args):
        text = check.text(args)
        if check.exit_style == "exit1":
            print(text)
            sys.exit(1)
        if check.exit_style == "fatal_config":
            print(text, file=sys.stderr, flush=True)
            sys.exit(int(TrainExitCode.FATAL_CONFIG))
        parser.error(text)
