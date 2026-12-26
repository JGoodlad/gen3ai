//! Whether an action can happen at all, and whether a move that does no damage can do what it is for: the
//! simulator's own gen 3 rules, restated over what the reading holds.
//!
//! The rules live in `pokesim`'s `turn/` modules as methods of its full battle state (`is_trapped`, `run_protect`,
//! `try_set_status_impl`, the status-move arms of `status_moves.rs`, `MonState::move_usable`), which the add-on does
//! not have: it has one side's reading. Each function here names the simulator's function it follows. They are held
//! to the simulator two ways: the trap rule against `BattleState::is_trapped` itself (the test below), and every
//! verdict on a move against the move USED in Showdown's simulator (`e2e/hit_fuzz.mjs`).
use crate::calc::{Field, Mon};
use pokesim::damage::type_effectiveness;
use pokesim::dex::{Dex, MoveCategory, Type};

// ------------------------------------------------------------------------------------------------ trapping
/// `turn/switch.rs` `is_trapped`, its ability arm: the foe's ability that holds a Pokemon of these types and this
/// ability in, or `None`. (The traps made by a move — Mean Look, Block, Spider Web, a partial trap, Ingrain — are firm:
/// the request itself says `trapped`, and lists no switch.)
///   - Arena Trap holds what is on the ground: not a Flying type, not a Levitate holder. A Ghost IS held in gen 3.
///   - Magnet Pull holds a Steel type, flying or not.
///   - Shadow Tag holds everything, another Shadow Tag holder included (gen 3).
pub fn ability_traps(foe_ability: &str, types: &[Type], ability: &str) -> Option<&'static str> {
    match foe_ability {
        "arenatrap" if !types.contains(&Type::Flying) && ability != "levitate" => Some("Arena Trap"),
        "magnetpull" if types.contains(&Type::Steel) => Some("Magnet Pull"),
        "shadowtag" => Some("Shadow Tag"),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ Protect, Detect, Endure
/// `status_moves.rs` `run_protect`: the three moves share one counter; each success in a row halves the chance of
/// the next, down to 1 in 8 (`PROTECT_COUNTER_MAX`), and any turn without a success starts again. `n`: the reading's
/// count of successes in a row up to the last turn (`PMon::protect_counter`).
pub fn protect_chance(n: u32) -> f64 {
    1.0 / (1u32 << n.min(3)) as f64
}

pub fn is_protect(id: &str) -> bool {
    matches!(id, "protect" | "detect" | "endure")
}

// ------------------------------------------------------------------------------------------------ moves that do no damage
/// What a move that does no damage by itself does to the Pokemon it is aimed at, and why it would not.
#[derive(Clone, Debug, PartialEq)]
pub struct Effect {
    /// What it does when it works, as "<this> it": "burns", "puts to sleep", "lowers the Defense of".
    pub does: String,
    /// Why it does nothing to this target now; `None`: it works (if it hits).
    pub fails: Option<String>,
}

fn status_word(st: &str) -> &'static str {
    match st {
        "par" => "paralysed",
        "tox" => "badly poisoned",
        "psn" => "poisoned",
        "brn" => "burned",
        "slp" => "asleep",
        "frz" => "frozen",
        _ => "statused",
    }
}

fn ability_name(dex: &Dex, id: &str) -> String {
    dex.ability(id).map(|a| a.name.clone()).unwrap_or_else(|| id.to_string())
}

/// `helpers.rs` `modeled_status_move`: the moves whose whole effect is one major status.
fn major(id: &str) -> Option<(&'static str, &'static str)> {
    Some(match id {
        "thunderwave" | "stunspore" | "glare" => ("par", "paralyses"),
        "toxic" => ("tox", "badly poisons"),
        "poisonpowder" | "poisongas" => ("psn", "poisons"),
        "willowisp" => ("brn", "burns"),
        "spore" | "sleeppowder" | "hypnosis" | "sing" | "lovelykiss" | "grasswhistle" => ("slp", "puts to sleep"),
        _ => return None,
    })
}

const STAT: [&str; 7] = ["Attack", "Defense", "Special Attack", "Special Defense", "Speed", "accuracy", "evasion"];

/// What `id` does to `def` and whether it can, for the moves this module covers; `None` for every other move (no
/// claim is made about them). The checks are the simulator's, in its order; a Substitute is the caller's
/// (`calc::damage`), and a miss is stated apart (the chance to hit).
pub fn effect(att: &Mon, def: &Mon, id: &str, field: &Field, dex: &Dex) -> Option<Effect> {
    let md = dex.moves(id)?;
    let has = |m: &Mon, v: &str| m.vols.iter().any(|x| x == v);
    let soundproof = md.is_sound && dex.ability(&def.ability).map(|a| a.blocks_sound).unwrap_or(false) && !def.ability.is_empty();
    let ok = |does: &str| Some(Effect { does: does.to_string(), fails: None });
    let no = |does: &str, why: String| Some(Effect { does: does.to_string(), fails: Some(why) });

    // ---- one major status (`status_moves.rs`, the modeled-status arm, then `status.rs` `try_set_status_impl`)
    if let Some((st, does)) = major(id) {
        if soundproof {
            return no(does, "Soundproof".into());
        }
        // (`status_move_checks_type_immunity`: only Thunder Wave and Glare are stopped by the type chart)
        if matches!(id, "thunderwave" | "glare") {
            if let Some(t) = md.move_type {
                if type_effectiveness(dex, t, &def.types, def.foresight) == 0.0 {
                    return no(does, format!("{} types are immune to it", if id == "glare" { "Ghost" } else { "Ground" }));
                }
            }
        }
        if id == "willowisp" && def.ability == "flashfire" && !def.types.contains(&Type::Fire) && def.status.is_none() {
            return no(does, "Flash Fire absorbs it".into());
        }
        if let Some(have) = def.status {
            return no(does, format!("already {}", status_word(have.id())));
        }
        // (`status_type_immune`: a burn on Fire, poison on Poison and Steel; nothing guards against paralysis or sleep)
        let immune = match st {
            "brn" => def.types.contains(&Type::Fire).then_some("Fire types cannot be burned"),
            "psn" | "tox" => (def.types.contains(&Type::Poison) || def.types.contains(&Type::Steel)).then_some("Poison and Steel types cannot be poisoned"),
            _ => None,
        };
        if let Some(why) = immune {
            return no(does, why.into());
        }
        if !def.ability.is_empty() && dex.ability(&def.ability).and_then(|a| a.status_immune.as_ref()).map(|s| s.blocks(st)).unwrap_or(false) {
            return no(does, ability_name(dex, &def.ability));
        }
        if st == "slp" && (has(att, "uproar") || has(def, "uproar")) {
            return no(does, "an Uproar keeps everyone awake".into());
        }
        if field.safeguard {
            return no(does, "Safeguard".into());
        }
        if st == "slp" && field.sleep_clause {
            return no(does, "Sleep Clause: another of that side is already asleep".into());
        }
        return ok(does);
    }

    match id {
        // ---- confusion (`status_moves.rs`, the confusion arm, then `secondaries.rs` `add_confusion`)
        "confuseray" | "supersonic" | "sweetkiss" | "teeterdance" => {
            let does = "confuses";
            if soundproof {
                no(does, "Soundproof".into())
            } else if def.ability == "owntempo" {
                no(does, "Own Tempo".into())
            } else if has(def, "confusion") {
                no(does, "already confused".into())
            } else if field.safeguard {
                no(does, "Safeguard".into())
            } else {
                ok(does)
            }
        }
        "attract" => {
            let does = "infatuates";
            let pair = matches!((att.gender, def.gender), (Some('M'), Some('F')) | (Some('F'), Some('M')));
            if !pair {
                no(does, "it works only on the other sex".into())
            } else if has(def, "attract") {
                no(does, "already infatuated".into())
            } else if def.ability == "oblivious" {
                no(does, "Oblivious".into())
            } else {
                ok(does)
            }
        }
        "leechseed" => {
            let does = "seeds";
            if def.types.contains(&Type::Grass) {
                no(does, "Grass types are immune to it".into())
            } else if has(def, "leechseed") {
                no(does, "already seeded".into())
            } else {
                ok(does)
            }
        }
        "yawn" => {
            let does = "makes drowsy (asleep a turn later)";
            if let Some(have) = def.status {
                no(does, format!("already {}", status_word(have.id())))
            } else if !def.ability.is_empty() && dex.ability(&def.ability).and_then(|a| a.status_immune.as_ref()).map(|s| s.blocks("slp")).unwrap_or(false) {
                no(does, ability_name(dex, &def.ability))
            } else if field.safeguard {
                no(does, "Safeguard".into())
            } else if has(def, "yawn") {
                no(does, "already drowsy".into())
            } else {
                ok(does)
            }
        }
        // ---- forcing out (`status_moves.rs`, the phazing arm)
        "roar" | "whirlwind" => {
            let does = "forces out";
            if soundproof {
                no(does, "Soundproof".into())
            } else if field.def_alone {
                no(does, "it has no one to bring in".into())
            } else if def.ability == "suctioncups" {
                no(does, "Suction Cups".into())
            } else if has(def, "ingrain") {
                no(does, "Ingrain".into())
            } else {
                ok(does)
            }
        }
        // ---- what limits the target's moves: only "already" is claimed (the rest depends on its last move)
        "taunt" => {
            if has(def, "taunt") {
                no("taunts", "already taunted".into())
            } else {
                ok("taunts")
            }
        }
        "torment" => {
            if has(def, "torment") {
                no("torments", "already tormented".into())
            } else {
                ok("torments")
            }
        }
        // ---- the stat drops (`statDropBoosts`: `status_moves.rs`, then `secondaries.rs` `apply_secondary_boost`)
        _ if !md.stat_drop_boosts.is_empty() => {
            let names: Vec<&str> = md.stat_drop_boosts.iter().map(|(i, _)| STAT[(*i).min(6)]).collect();
            let does = format!("lowers the {} of", names.join(" and "));
            // (`stat_drop_blocked`)
            let blocked = |i: usize| match def.ability.as_str() {
                "clearbody" | "whitesmoke" => true,
                "hypercutter" => i == 0,
                "keeneye" => i == 5,
                _ => false,
            };
            if soundproof {
                no(&does, "Soundproof".into())
            } else if md.stat_drop_boosts.iter().all(|(i, _)| blocked(*i)) {
                no(&does, ability_name(dex, &def.ability))
            } else if field.mist {
                no(&does, "Mist".into())
            } else if md.stat_drop_boosts.iter().all(|(i, _)| blocked(*i) || def.boosts[(*i).min(6)] <= -6) {
                no(&does, "it cannot go lower".into())
            } else {
                ok(&does)
            }
        }
        _ => None,
    }
}

/// A damaging move's chance to freeze does nothing while another of the target's side is frozen (`status.rs`, the
/// Freeze Clause arm): the line said beside such a move.
pub fn freeze_note(id: &str, field: &Field) -> Option<&'static str> {
    (field.freeze_clause && matches!(id, "icebeam" | "blizzard" | "icepunch" | "powdersnow" | "triattack")).then_some("cannot freeze: Freeze Clause (another of that side is frozen)")
}

// ------------------------------------------------------------------------------------------------ what lifts a status again
/// The means of its OWN by which a Pokemon lifts a major status, that this module answers for: the moves Refresh and
/// Rest, and the ability Natural Cure. (Heal Bell and Aromatherapy, Shed Skin and the berries are not answered for.)
pub const CURES: [&str; 3] = ["refresh", "rest", "naturalcure"];

/// Whether `by` (one of `CURES`) lifts the major status `st` from the Pokemon that uses or has it.
///   - Refresh (`status_moves.rs`, the `cures_self_status` arm): "cures par / psn / **tox** / brn"; it fails on a
///     Pokemon that is asleep, frozen or has no status.
///   - Rest (`status_moves.rs` `run_rest`): "SELF-SLEEP + status CURE (setStatus overrides any prior major status)":
///     the status becomes a three-turn sleep, with a full heal. A Pokemon already asleep does nothing by it, a frozen one
///     cannot move, so it lifts the same four; never sleep itself. It fails at full HP, for a holder of Insomnia or
///     Vital Spirit (`cured_by` leaves it out for those) and during an Uproar.
///   - Natural Cure (`switch.rs`, the switch-out block): a Pokemon that leaves the field alive is cured of "all of
///     brn/par/psn/tox/slp/frz", switched or forced out alike.
pub fn cures(by: &str, st: &str) -> bool {
    match by {
        "refresh" | "rest" => matches!(st, "par" | "psn" | "tox" | "brn"),
        "naturalcure" => matches!(st, "par" | "psn" | "tox" | "brn" | "slp" | "frz"),
        _ => false,
    }
}

/// For a move of ours whose whole effect is one major status (`major`): which of `CURES` would lift that status from
/// a Pokemon with this `ability` again; empty for every other move. It says what WOULD cure it, not that the Pokemon has the move or Natural Cure:
/// that is the caller's to know (the moves it has shown, the ability it has or may have).
pub fn cured_by(id: &str, ability: &str, dex: &Dex) -> Vec<&'static str> {
    let Some((st, _)) = major(id) else { return Vec::new() };
    // (`run_rest`, its sleep-immune guard: a Rest by an Insomnia or Vital Spirit holder fails before anything is cured)
    let cannot_rest = !ability.is_empty() && dex.ability(ability).and_then(|a| a.status_immune.as_ref()).map(|s| s.blocks("slp")).unwrap_or(false);
    CURES.iter().copied().filter(|by| cures(by, st) && !(*by == "rest" && cannot_rest)).collect()
}

// ------------------------------------------------------------------------------------------------ what turns a hit back
/// Counter and Mirror Coat return, doubled, the damage a move dealt their user this turn. For a move that damages its
/// target directly: which of the two ("counter", "mirrorcoat"), used by the target the same turn, turns that hit back
/// on the move's user; `None` when neither can. It says what WOULD return it, not that the target has
/// the move: that is the caller's to know (the moves it has shown, the network's belief in the others).
///
/// The simulator's rule (`turn/status.rs` `record_reactive_hit`, the gen 3 conditions' `onDamage`), by the category
/// gen 3 gives the move from its TYPE (`category`: the one the damage was calculated with):
///   - Counter      <- a Physical move, OR Hidden Power of any type ("a bare Hidden Power is countered
///     unconditionally", even when its type makes it Special). Seismic Toss, Night Shade, Sonic Boom, Super Fang,
///     Endeavor and Struggle are Physical.
///   - Mirror Coat  <- a Special move that is NOT Hidden Power. Dragon Rage and Psywave are Special.
/// Then the returning move must be able to hit the user at all: it goes through the fixed-damage path's type
/// immunity (`run_fixed_damage_move`), so Counter (Fighting) does nothing to a Ghost and Mirror Coat (Psychic)
/// nothing to a Dark type (`user_types`; `user_identified`: a Foresight or Odor Sleuth on the user lifts the Ghost's).
///
/// The caller answers for what this cannot see: a hit that does no damage never arms either ("a ZERO-damage hit
/// NEVER records"), nor does one a Substitute takes ("a sub-absorbed hit never fires the mon's Damage event").
/// Left out here because nothing of it can come back: Future Sight and Doom Desire (they land at a later turn's end:
/// "no future-resolve site calls this") and Self-Destruct and Explosion (their user has fainted: nothing is left to
/// hit). Not answered for: a several-hit move that breaks a Substitute and goes on to hit the Pokemon behind it.
pub fn returned_by(id: &str, category: MoveCategory, user_types: &[Type], user_identified: bool, dex: &Dex) -> Option<&'static str> {
    if matches!(id, "futuresight" | "doomdesire" | "selfdestruct" | "explosion") {
        return None;
    }
    let by = if category == MoveCategory::Physical || id.starts_with("hiddenpower") {
        "counter"
    } else if category == MoveCategory::Special {
        "mirrorcoat"
    } else {
        return None;
    };
    let t = dex.moves(by)?.move_type?;
    (type_effectiveness(dex, t, user_types, user_identified) > 0.0).then_some(by)
}

// ------------------------------------------------------------------------------------------------ moves that cannot be chosen
/// Why a Pokemon cannot use one of its moves this turn (`state.rs` `MonState::move_usable`, and Imprison's own gate in
/// `helpers.rs`), in a word or two; `None`: nothing the reading holds stops it.
///   m          the Pokemon
///   id         the move
///   last       the move it used last since it came in (`None`: none, or a Struggle)
///   disabled   the move a Disable is on (`None`: not known, or none)
///   imprisoned the moves the foe's Imprison forbids (the moves its caster is known to have)
pub fn cannot_use(m: &Mon, id: &str, last: Option<&str>, disabled: Option<&str>, imprisoned: &[String], dex: &Dex) -> Option<&'static str> {
    let has = |v: &str| m.vols.iter().any(|x| x == v);
    let same = |a: &str, b: &str| a == b || (a.starts_with("hiddenpower") && b.starts_with("hiddenpower"));
    if m.item == "choiceband" && last.map_or(false, |l| !same(l, id)) {
        return Some("Choice Band");
    }
    if has("encore") && last.map_or(false, |l| !same(l, id)) {
        return Some("Encore");
    }
    if has("disable") && disabled.map_or(false, |d| same(d, id)) {
        return Some("Disable");
    }
    if has("taunt") && dex.moves(id).map(|md| md.blocked_by_taunt()).unwrap_or(false) {
        return Some("Taunt");
    }
    if has("torment") && last.map_or(false, |l| same(l, id)) {
        return Some("Torment");
    }
    if imprisoned.iter().any(|x| same(x, id)) {
        return Some("Imprison");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use pokesim::battle::{BattleOptions, PackedTeam, PlayerOptions};
    use pokesim::state::{BattleState, Status};
    use pokesim::turn::{Choice, ScriptDecision};

    fn dex() -> &'static Dex {
        pokesim::trackers::dex()
    }

    /// The simulator's own verdict: `species` (with `ability`) facing `foe` (with `foe_ability`), each alone on its side
    /// but for one more Pokemon behind it.
    fn simulators(species: &str, ability: &str, foe: &str, foe_ability: &str) -> bool {
        let team = |lead: &str, ab: &str| format!("{lead}||leftovers|{ab}|tackle|Hardy|||||]Snorlax||leftovers|immunity|tackle|Hardy|||||");
        let player = |t: String| PlayerOptions { name: "x".into(), team: PackedTeam(t) };
        let opts = BattleOptions { format_id: "gen3ou".into(), seed: Some("[1,2,3,4]".to_string()), p1: player(team(species, ability)), p2: player(team(foe, foe_ability)) };
        let st = BattleState::start_with_switchins(&opts, dex()).expect("the battle starts");
        st.is_trapped(0, dex())
    }

    #[test]
    fn who_is_held_in_is_the_simulators_answer_for_every_kind_of_pokemon() {
        // one of each kind the three rules tell apart, and the abilities that are not traps at all
        let victims = [("skarmory", "keeneye"), ("magneton", "magnetpull"), ("metagross", "clearbody"), ("gengar", "levitate"), ("sableye", "keeneye"), ("zapdos", "pressure"),
            ("flygon", "levitate"), ("swampert", "torrent"), ("dugtrio", "arenatrap"), ("wobbuffet", "shadowtag"), ("weezing", "levitate"), ("forretress", "sturdy"), ("gyarados", "intimidate")];
        let foes = [("dugtrio", "arenatrap"), ("dugtrio", "sandveil"), ("magneton", "magnetpull"), ("magneton", "sturdy"), ("wobbuffet", "shadowtag"), ("trapinch", "arenatrap"),
            ("trapinch", "hypercutter"), ("snorlax", "thickfat")];
        let mut held = 0;
        for (species, ability) in victims {
            let types = dex().species(species).expect("a species").types.clone();
            for (foe, foe_ability) in foes {
                let want = simulators(species, ability, foe, foe_ability);
                let got = ability_traps(foe_ability, &types, ability).is_some();
                assert_eq!(got, want, "{species} ({ability}) facing {foe} ({foe_ability})");
                held += want as u32;
            }
        }
        assert!(held >= 30, "only {held} pairs were traps: the check lost its teeth");
        // the three rules by name: a flying Steel type is held by Magnet Pull and not by Arena Trap; a Ghost on the ground
        // is held by Arena Trap; Shadow Tag holds its own kind
        assert!(simulators("skarmory", "keeneye", "magneton", "magnetpull") && !simulators("skarmory", "keeneye", "dugtrio", "arenatrap"));
        assert!(simulators("sableye", "keeneye", "dugtrio", "arenatrap") && !simulators("gengar", "levitate", "dugtrio", "arenatrap"));
        assert!(simulators("wobbuffet", "shadowtag", "wobbuffet", "shadowtag"));
        assert!(!simulators("skarmory", "keeneye", "magneton", "sturdy"), "a Magneton with Sturdy holds nothing");
    }

    const STATUSES: [(&str, Status); 6] =
        [("par", Status::Paralysis), ("psn", Status::Poison), ("tox", Status::Toxic(1)), ("brn", Status::Burn), ("slp", Status::Sleep(6)), ("frz", Status::Freeze)];

    fn word(st: Option<Status>) -> &'static str {
        match st {
            None => "",
            Some(Status::Paralysis) => "par",
            Some(Status::Poison) => "psn",
            Some(Status::Toxic(_)) => "tox",
            Some(Status::Burn) => "brn",
            Some(Status::Sleep(_)) => "slp",
            Some(Status::Freeze) => "frz",
        }
    }

    /// One turn in the simulator: `lead` (1 HP short of full, with the status `st`) makes `choice` while the foe uses Tackle.
    /// -> the status `lead` has afterwards, and whether it was asleep BY ITS OWN REST.
    fn after(lead: &str, st: Status, choice: Choice, seed: u32) -> (&'static str, bool) {
        let player = |t: String| PlayerOptions { name: "x".into(), team: PackedTeam(t) };
        let ours = format!("{lead}]Snorlax||leftovers|immunity|tackle|Hardy||||||");
        let theirs = "Snorlax||leftovers|immunity|tackle|Hardy||||||]Skarmory||leftovers|keeneye|tackle|Hardy||||||".to_string();
        let opts = BattleOptions { format_id: "gen3ou".into(), seed: Some(format!("[{seed},2,3,4]")), p1: player(ours), p2: player(theirs) };
        let mut state = BattleState::start_with_switchins(&opts, dex()).expect("the battle starts");
        state.sides[0].pokemon[0].status = Some(st);
        state.sides[0].pokemon[0].hp = state.sides[0].pokemon[0].maxhp - 1;      // (a Rest fails at full HP)
        state.run_full_battle(&[ScriptDecision::both(choice, Choice::Move(0))], dex());
        // (a switch swaps the two in the team's list: the one that led is found by its species)
        let id = lead.split('|').next().unwrap_or_default().to_lowercase();
        let m = state.sides[0].pokemon.iter().find(|m| m.species_id == id).expect("the Pokemon that led");
        assert_eq!(state.sides[0].pokemon.len(), 2, "both of the side's Pokemon were read");
        assert!(!m.fainted, "{lead} ({st:?}, {choice:?}, seed {seed}): it is still standing, at {} of {}", m.hp, m.maxhp);
        (word(m.status), m.sleep_from_rest)
    }

    /// The simulator's answer to "does this lift that status": on some seed the status is still there after a turn of
    /// Tackle (it did not go by itself: a thaw) and is NOT there after the same turn with `choice` instead. Several
    /// seeds, because a paralysed Pokemon does not always move.
    fn lifts(lead: &str, name: &str, st: Status, choice: Choice, control: Choice) -> bool {
        (1..=8).any(|seed| after(lead, st, control, seed).0 == name && after(lead, st, choice, seed).0 != name)
    }

    #[test]
    fn refresh_cures_what_the_simulators_refresh_cures() {
        // (move 1: Refresh; move 2: Tackle, the control)
        let lead = "Swampert||leftovers|torrent|refresh,tackle|Hardy||||||";
        let mut cured = Vec::new();
        for (name, st) in STATUSES {
            let want = lifts(lead, name, st, Choice::Move(0), Choice::Move(1));
            assert_eq!(cures("refresh", name), want, "Refresh on a Pokemon that is {name}");
            if want {
                cured.push(name);
                // cured, not replaced: on the seed it worked, nothing is left
                assert!((1..=8).any(|seed| after(lead, st, Choice::Move(0), seed).0.is_empty()), "{name}: Refresh leaves no status");
            }
        }
        // the simulator's own list, by name: badly poisoned is cured; asleep and frozen are not
        assert_eq!(cured, ["par", "psn", "tox", "brn"]);
        assert_eq!(cured_by("toxic", "torrent", dex()), ["refresh", "rest", "naturalcure"]);
        assert_eq!(cured_by("spore", "torrent", dex()), ["naturalcure"]);
        assert!(cured_by("earthquake", "torrent", dex()).is_empty() && cured_by("confuseray", "torrent", dex()).is_empty());
    }

    #[test]
    fn rest_sleeps_off_what_the_simulators_rest_overrides() {
        let lead = "Swampert||leftovers|torrent|rest,tackle|Hardy||||||";
        let mut cured = Vec::new();
        for (name, st) in STATUSES {
            let want = lifts(lead, name, st, Choice::Move(0), Choice::Move(1));
            assert_eq!(cures("rest", name), want, "Rest on a Pokemon that is {name}");
            if want {
                cured.push(name);
                // what Rest does: the status becomes its own sleep
                assert!((1..=8).any(|seed| after(lead, st, Choice::Move(0), seed) == ("slp", true)), "{name}: Rest leaves it asleep by its own Rest");
            }
        }
        assert_eq!(cured, ["par", "psn", "tox", "brn"]);
        // a sleep that is already there is not Rest's own, and stays what it was
        assert_eq!(after(lead, Status::Sleep(6), Choice::Move(0), 1), ("slp", false));
        // a holder of Insomnia or Vital Spirit cannot rest: nothing is lifted, and `cured_by` leaves Rest out for it
        for (species, ability) in [("hypno", "insomnia"), ("primeape", "vitalspirit")] {
            let lead = format!("{species}||leftovers|{ability}|rest,tackle|Hardy||||||");
            assert!(!lifts(&lead, "tox", Status::Toxic(1), Choice::Move(0), Choice::Move(1)), "{species} ({ability}) cannot rest");
            assert_eq!(cured_by("toxic", ability, dex()), ["refresh", "naturalcure"]);
        }
    }

    #[test]
    fn natural_cure_lifts_what_the_simulators_switch_out_lifts() {
        // (the same Pokemon with its other ability is the control: both switch out)
        let with = "Blissey||leftovers|naturalcure|tackle|Hardy||||||";
        let without = "Blissey||leftovers|serenegrace|tackle|Hardy||||||";
        for (name, st) in STATUSES {
            let (kept, lifted) = (after(without, st, Choice::Switch(1), 1).0, after(with, st, Choice::Switch(1), 1).0);
            assert_eq!(kept, name, "without Natural Cure a switch keeps {name}");
            assert_eq!(cures("naturalcure", name), lifted.is_empty(), "Natural Cure on a Pokemon that is {name} and switches out");
            assert!(cures("naturalcure", name), "every major status is lifted");
            // and staying in lifts nothing
            assert!(!lifts(with, name, st, Choice::Move(0), Choice::Move(0)));
        }
        assert!(CURES.iter().all(|by| !cures(by, "")) && !cures("softboiled", "tox"));
    }

    const RETURNS: [&str; 2] = ["counter", "mirrorcoat"];

    /// The simulator's answer to "does `by` turn this hit back": `user` (no item, so that nothing heals it) uses its first
    /// move on a foe that uses `by` the same turn (Counter and Mirror Coat move last), and loses HP; where the foe uses a move that does nothing
    /// instead, it loses none. `sub`: the foe put a Substitute up the turn before. Several seeds: a move can miss.
    fn turned_back(user: &str, foe: &str, by: &str, sub: bool) -> bool {
        let lost = |their: usize, seed: u32| {
            let player = |t: String| PlayerOptions { name: "x".into(), team: PackedTeam(t) };
            let ours = format!("{user}]Magikarp|||swiftswim|tackle|Hardy||||||");
            let theirs = format!("{foe}|||shadowtag|counter,mirrorcoat,substitute,splash|Hardy||||||]Skarmory|||keeneye|tackle|Hardy||||||");
            let opts = BattleOptions { format_id: "gen3ou".into(), seed: Some(format!("[{seed},2,3,4]")), p1: player(ours), p2: player(theirs) };
            let mut state = BattleState::start_with_switchins(&opts, dex()).expect("the battle starts");
            let mut script = Vec::new();
            if sub {
                script.push(ScriptDecision::both(Choice::Move(1), Choice::Move(2)));
            }
            script.push(ScriptDecision::both(Choice::Move(0), Choice::Move(their)));
            state.run_full_battle(&script, dex());
            let (u, f) = (&state.sides[0].pokemon[0], &state.sides[1].pokemon[0]);
            // (what comes back is twice the hit: it may well take the user down, which is HP lost all the same)
            assert!(!f.fainted, "{user} into {foe}: the foe is still standing to answer");
            // (the hit landed on the foe itself: it is what the question is about; a Substitute's cost is a quarter)
            let hurt = f.hp < f.maxhp - if sub { f.maxhp / 4 } else { 0 };
            (u.hp < u.maxhp, hurt)
        };
        let their = if by == "counter" { 0 } else { 1 };
        assert!((1..=8).all(|seed| !lost(3, seed).0), "{user}: its own move costs it nothing (the control)");
        assert!(sub || (1..=8).any(|seed| lost(3, seed).1), "{user} into {foe}: the move does damage to it");
        (1..=8).any(|seed| lost(their, seed).0)
    }

    #[test]
    fn counter_and_mirror_coat_turn_back_what_the_simulators_turn_back() {
        // (user, its move and a move that does nothing; the category gen 3 gives the move from its type)
        let (p, s) = (MoveCategory::Physical, MoveCategory::Special);
        let cases = [
            ("Weezing", "sludgebomb", p), ("Snorlax", "bodyslam", p), ("Starmie", "surf", s), ("Zapdos", "thunderbolt", s),
            // Hidden Power: Counter whatever its type, Mirror Coat never
            ("Zapdos", "hiddenpowerice", s), ("Snorlax", "hiddenpowerfighting", p), ("Starmie", "hiddenpowergrass", s),
            // the fixed amounts go by their type as well
            ("Blissey", "seismictoss", p), ("Blissey", "nightshade", p), ("Blissey", "sonicboom", p), ("Blissey", "superfang", p),
            ("Starmie", "dragonrage", s), ("Starmie", "psywave", s),
            // a Ghost is not hit by Counter, a Dark type not by Mirror Coat; each is by the other
            ("Gengar", "sludgebomb", p), ("Gengar", "thunderbolt", s), ("Gengar", "hiddenpowerice", s), ("Houndoom", "flamethrower", s), ("Houndoom", "sludgebomb", p),
            ("Sableye", "sludgebomb", p), ("Sableye", "flamethrower", s),
        ];
        let mut said = Vec::new();
        for (species, mv, category) in cases {
            let user = format!("{species}|||keeneye|{mv},splash|Hardy||||||");
            let types = dex().species(&species.to_lowercase()).expect("a species").types.clone();
            let got = returned_by(mv, category, &types, false, dex());
            for by in RETURNS {
                assert_eq!(got == Some(by), turned_back(&user, "Wobbuffet", by, false), "{species}'s {mv} and their {by}");
            }
            said.push((species, mv, got));
        }
        // by name, so that the table above cannot lose its teeth
        let of = |sp: &str, mv: &str| said.iter().find(|(a, b, _)| *a == sp && *b == mv).expect("a case").2;
        assert_eq!([of("Weezing", "sludgebomb"), of("Starmie", "surf"), of("Zapdos", "hiddenpowerice"), of("Blissey", "seismictoss"), of("Starmie", "dragonrage")],
            [Some("counter"), Some("mirrorcoat"), Some("counter"), Some("counter"), Some("mirrorcoat")]);
        assert_eq!([of("Gengar", "sludgebomb"), of("Gengar", "thunderbolt"), of("Gengar", "hiddenpowerice"), of("Houndoom", "flamethrower"), of("Houndoom", "sludgebomb")],
            [None, Some("mirrorcoat"), None, None, Some("counter")]);
        assert_eq!([of("Sableye", "sludgebomb"), of("Sableye", "flamethrower")], [None, None], "a Ghost that is Dark as well is hit by neither");
        // a hit its Substitute takes turns nothing back (the caller's part of the rule: `calc::damage` asks only with none up)
        for (species, mv) in [("Weezing", "sludgebomb"), ("Starmie", "surf")] {
            let user = format!("{species}|||keeneye|{mv},splash|Hardy||||||");
            assert!(RETURNS.iter().all(|by| !turned_back(&user, "Wobbuffet", by, true)), "{species}'s {mv} into a Substitute");
        }
        // what lands later, and what leaves nothing to hit; a move that does no damage has no category to ask with
        for id in ["futuresight", "doomdesire", "selfdestruct", "explosion"] {
            assert_eq!(returned_by(id, if id == "futuresight" { s } else { p }, &[Type::Normal], false, dex()), None);
        }
        assert_eq!(returned_by("toxic", MoveCategory::Status, &[Type::Normal], false, dex()), None);
        // a Ghost that was identified (Foresight, Odor Sleuth) is hit by Counter again: the simulator's own type table
        assert_eq!(returned_by("sludgebomb", p, &[Type::Ghost, Type::Poison], true, dex()), Some("counter"));
    }

    #[test]
    fn protect_halves_with_each_success_in_a_row_down_to_one_in_eight() {
        assert_eq!([0, 1, 2, 3, 4, 9].map(protect_chance), [1.0, 0.5, 0.25, 0.125, 0.125, 0.125]);
        // the simulator's own constant: the counter doubles from 2 and stops at this
        let src = include_str!("../../../../rust_sim/src/turn.rs");
        assert!(src.contains("const PROTECT_COUNTER_MAX: u8 = 8;"), "the simulator's floor on Protect is no longer 1 in 8");
    }
}
