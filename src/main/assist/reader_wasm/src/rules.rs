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
use pokesim::dex::{Dex, Type};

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
    use pokesim::state::BattleState;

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

    #[test]
    fn protect_halves_with_each_success_in_a_row_down_to_one_in_eight() {
        assert_eq!([0, 1, 2, 3, 4, 9].map(protect_chance), [1.0, 0.5, 0.25, 0.125, 0.125, 0.125]);
        // the simulator's own constant: the counter doubles from 2 and stops at this
        let src = include_str!("../../../../rust_sim/src/turn.rs");
        assert!(src.contains("const PROTECT_COUNTER_MAX: u8 = 8;"), "the simulator's floor on Protect is no longer 1 in 8");
    }
}
