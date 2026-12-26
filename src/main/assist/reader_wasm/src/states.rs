//! Every temporary state of a Pokemon that the simulator holds, and what the damage numbers do about it.
//!
//! The list is the simulator's own (`pokesim::search::volatile_names`, plus the volatiles that last one turn, which that
//! function leaves out on purpose): the test at the bottom reads the simulator's source and fails when it names a
//! state this table does not. A state is either HANDLED (the numbers already account for it), SAID (the panel states
//! it beside the numbers, which do not change), MARKED (the moves it stops are marked as moves that cannot be used), GONE (it cannot be up at the moment a choice is made: it ends with the
//! turn it starts in), or NONE (it changes nothing about what a hit does or whether it lands).
use pokesim::present::dex::effect;
use pokesim::present::mon::PMon;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Handled,
    Said,
    /// It stops some of its holder's moves being chosen: those moves are marked "cannot be used" (`rules::cannot_use`),
    /// and a line beside the numbers says why (`board::lock_lines`).
    Marked,
    Gone,
    None,
}

pub struct State {
    /// The simulator's id of the volatile.
    #[allow(dead_code)] // read by the test that holds this table to the simulator's own list
    pub id: &'static str,
    pub class: Class,
    /// The reading's names for it (`present::dex` effects); empty when the reading does not hold it.
    pub effects: &'static [&'static str],
    /// What the panel says while it is up (`Said`), or what the numbers do (`Handled`), in a few words.
    pub text: &'static str,
}

const fn s(id: &'static str, class: Class, effects: &'static [&'static str], text: &'static str) -> State {
    State { id, class, effects, text }
}

pub const STATES: &[State] = &[
    // -- in the numbers
    s("substitute", Class::Handled, &["SUBSTITUTE"], "a move aimed at it hits the Substitute: whether it breaks, and no KO through it; a status move is stopped"),
    s("flashfire", Class::Handled, &["FLASH_FIRE"], "its Fire moves are 1.5 times as strong"),
    s("charge", Class::Handled, &["CHARGE"], "its next Electric move is twice as strong"),
    s("focusenergy", Class::Handled, &["FOCUS_ENERGY"], "a crit is likelier (stated with the crit)"),
    s("foresight", Class::Handled, &["FORESIGHT"], "Normal and Fighting moves hit its Ghost type; its evasion is ignored"),
    s("stockpile", Class::Handled, &["STOCKPILE", "STOCKPILE1", "STOCKPILE2", "STOCKPILE3"], "Spit Up's power"),
    s("mudsport", Class::Handled, &["MUD_SPORT"], "Electric moves are halved"),
    s("watersport", Class::Handled, &["WATER_SPORT"], "Fire moves are halved"),
    s("minimize", Class::Handled, &["MINIMIZE"], "Stomp, Astonish, Extrasensory and Needle Arm do double"),
    s("defensecurl", Class::Handled, &["DEFENSE_CURL"], "Rollout and Ice Ball do double"),
    // -- said beside the numbers
    s("mustrecharge", Class::Said, &["MUST_RECHARGE"], "must recharge: it cannot move this turn"),
    s("destinybond", Class::Said, &["DESTINY_BOND"], "Destiny Bond is up: a Pokemon that knocks it out faints too"),
    s("confusion", Class::Said, &["CONFUSION"], "confused: half the time it hits itself instead of moving"),
    s("attract", Class::Said, &["ATTRACT"], "infatuated: half the time it does not move"),
    s("twoturnmove", Class::Said, &[], "on the first turn of a two-turn move: during Fly, Dig, Dive or Bounce most moves miss it (not calculated)"),
    s("lockon", Class::Said, &["LOCK_ON", "MIND_READER"], "Lock-On: the next move at its target cannot miss (the chance to hit shown does not count it)"),
    s("bide", Class::Said, &["BIDE"], "storing damage for Bide (what it returns is not calculated)"),
    // -- over before a choice is made
    s("substitutebroken", Class::Gone, &[], "the simulator's own marker for the turn a Substitute broke"),
    s("stall", Class::Handled, &[], "Protect's repeat counter: Protect, Detect and Endure are shown with the chance they work this turn"),
    s("protect", Class::Gone, &["PROTECT"], "ends with the turn it is used in"),
    s("endure", Class::Gone, &["ENDURE"], "ends with the turn it is used in"),
    s("flinch", Class::Gone, &["FLINCH"], "ends with the turn"),
    s("focuspunch", Class::Gone, &["FOCUS_PUNCH"], "ends with the turn; the move's line says it fails if its user is hit first"),
    s("magiccoat", Class::Gone, &["MAGIC_COAT"], "ends with the turn"),
    s("snatch", Class::Gone, &["SNATCH"], "ends with the turn"),
    s("helpinghand", Class::Gone, &["HELPING_HAND"], "doubles only; ends with the turn"),
    s("followme", Class::Gone, &["FOLLOW_ME"], "doubles only; ends with the turn"),
    s("counter", Class::Gone, &[], "ends with the turn; Counter is not calculated"),
    s("mirrorcoat", Class::Gone, &[], "ends with the turn; Mirror Coat is not calculated"),
    s("pursuit", Class::Gone, &["PURSUIT"], "ends with the turn; the move's line says it doubles on a switch"),
    s("beatup", Class::Gone, &[], "ends with the move; Beat Up is not calculated"),
    // -- nothing to do with what a hit does or whether it lands
    s("choicelock", Class::Marked, &[], "the moves it stops are marked as moves that cannot be used this turn"),
    s("disable", Class::Marked, &["DISABLE"], "the moves it stops are marked as moves that cannot be used this turn"),
    s("encore", Class::Marked, &["ENCORE"], "the moves it stops are marked as moves that cannot be used this turn"),
    s("taunt", Class::Marked, &["TAUNT"], "the moves it stops are marked as moves that cannot be used this turn"),
    s("torment", Class::Marked, &["TORMENT"], "the moves it stops are marked as moves that cannot be used this turn"),
    s("imprison", Class::Marked, &["IMPRISON"], "the moves it stops are marked as moves that cannot be used this turn"),
    s("lockedmove", Class::None, &["LOCKED_MOVE"], "which move it may choose (Outrage, Thrash, Petal Dance)"),
    s("uproar", Class::None, &["UPROAR"], "which move it may choose; no one sleeps"),
    s("rage", Class::None, &["RAGE"], "its Attack rises when hit: the stages are read as they change"),
    s("rollout", Class::None, &[], "which move it may choose; the move's line is for its first turn"),
    s("iceball", Class::None, &[], "which move it may choose; the move's line is for its first turn"),
    s("furycutter", Class::None, &[], "the move's line is for its first use"),
    s("curse", Class::None, &["CURSE"], "damage at the end of the turn, not a hit's"),
    s("leechseed", Class::None, &["LEECH_SEED"], "damage at the end of the turn, not a hit's"),
    s("nightmare", Class::None, &["NIGHTMARE"], "damage at the end of the turn, not a hit's"),
    s("partiallytrapped", Class::None, &["PARTIALLY_TRAPPED", "BIND", "WRAP", "CLAMP", "FIRE_SPIN", "WHIRLPOOL", "SAND_TOMB"], "damage at the end of the turn, and no switching"),
    s("perishsong", Class::None, &["PERISH0", "PERISH1", "PERISH2", "PERISH3"], "a count, not a hit"),
    s("ingrain", Class::None, &["INGRAIN"], "healing at the end of the turn, and no switching"),
    s("yawn", Class::None, &["YAWN"], "sleep at the end of the next turn"),
    s("grudge", Class::None, &["GRUDGE"], "PP, not damage"),
    s("trapped", Class::None, &["TRAPPED"], "no switching"),
    s("toxic", Class::None, &[], "damage at the end of the turn, not a hit's"),
];

/// What the panel says about one Pokemon right now, from the reading: one line for each `Said` state that is up, and
/// its status where that decides whether it moves at all.
pub fn said(m: &PMon) -> Vec<&'static str> {
    use pokesim::present::dex::Status;
    let up = |names: &[&str]| m.effects.iter().any(|(e, _)| names.contains(&effect(*e).name));
    let mut out: Vec<&'static str> = STATES.iter().filter(|s| s.class == Class::Said && up(s.effects)).map(|s| s.text).collect();
    match m.status {
        Some(Status::Slp) => out.push("asleep: it moves only if it wakes (or with Sleep Talk or Snore)"),
        Some(Status::Frz) => out.push("frozen: it moves only if it thaws (one turn in five)"),
        Some(Status::Par) => out.push("paralysed: one turn in four it does not move"),
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The simulator's own list: every name `search::volatile_names` can return, read from its source.
    fn simulators() -> Vec<String> {
        let src = include_str!("../../../../rust_sim/src/search.rs");
        let body = &src[src.find("pub fn volatile_names").expect("volatile_names is in search.rs")..];
        let body = &body[..body.find("\n}\n").expect("the function ends")];
        body.split("v.push(\"").skip(1).map(|x| x[..x.find('"').expect("a closing quote")].to_string()).collect()
    }

    #[test]
    fn every_volatile_the_simulator_holds_is_classified() {
        let names = simulators();
        assert!(names.len() >= 30, "only {} names read from the simulator: has volatile_names moved?", names.len());
        let missing: Vec<&String> = names.iter().filter(|n| !STATES.iter().any(|s| s.id == n.as_str())).collect();
        assert!(missing.is_empty(), "the simulator holds states the damage numbers do not classify: {missing:?}");
    }

    #[test]
    fn the_table_names_each_state_once_and_real_effects_only() {
        for (i, a) in STATES.iter().enumerate() {
            assert!(!STATES[..i].iter().any(|b| b.id == a.id), "{} is listed twice", a.id);
            assert!(!a.text.is_empty());
            for e in a.effects {
                assert!(pokesim::present::dex::effect_by_name(e).is_some(), "{}: the reading has no effect named {e}", a.id);
            }
            if a.class == Class::Said && a.id != "twoturnmove" {
                assert!(!a.effects.is_empty(), "{} is said beside the numbers, so the reading must hold it", a.id);
            }
        }
    }
}
