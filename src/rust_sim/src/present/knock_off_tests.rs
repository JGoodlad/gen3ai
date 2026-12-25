//! Knock Off on Showdown master (`gen3_knock_off_switch_in_v1`): a Pokemon that was ever hit by Knock
//! Off can take a new item and loses it, with no `-enditem` line, every time it switches in. The
//! lines are a public gen3ou replay's (2026-12-24: Hariyama's Knock Off on Skarmory, Skarmory's Thief
//! on Claydol, Skarmory out and back in behind the hint), trimmed to the lines that carry the items.
//! Before the fix the reading kept the stolen Leftovers on Skarmory for the rest of the battle.

use super::*;
use crate::core_events::Line;

const OPENING: &[&str] = &[
    "|player|p1|me||",
    "|player|p2|foe||",
    "|teamsize|p1|6",
    "|teamsize|p2|6",
    "|gen|3",
    "|start",
    "|switch|p1a: Hariyama|Hariyama, M|100/100",
    "|switch|p2a: Skarmory|Skarmory, M|100/100",
    "|turn|1",
];
const KNOCK_OFF: &[&str] = &[
    "|move|p1a: Hariyama|Knock Off|p2a: Skarmory",
    "|-damage|p2a: Skarmory|93/100",
    "|-enditem|p2a: Skarmory|Chesto Berry|[from] move: Knock Off|[of] p1a: Hariyama",
    "|turn|2",
];
const THIEF: &[&str] = &[
    "|switch|p1a: Claydol|Claydol|100/100",
    "|move|p2a: Skarmory|Thief|p1a: Claydol",
    "|-damage|p1a: Claydol|90/100",
    "|-enditem|p1a: Claydol|Leftovers|[silent]|[from] move: Thief|[of] p2a: Skarmory",
    "|-item|p2a: Skarmory|Leftovers|[from] move: Thief|[of] p1a: Claydol",
    "|turn|3",
];
const OUT_AND_BACK: &[&str] = &[
    "|switch|p2a: Dusclops|Dusclops, M|100/100",
    "|turn|4",
    "|-hint|In Gens 3-4, Knock Off makes a Pokémon lose its held item every time it switches in.",
    "|switch|p2a: Skarmory|Skarmory, M|47/100",
    "|turn|5",
];

/// Skarmory's item as the spectator-style reading of `seat` (0: Skarmory is theirs, 1: ours) holds
/// it after `parts`.
fn skarmory_item(seat: usize, parts: &[&[&str]]) -> Option<String> {
    let mut t = BoardReading::new(seat, ["me", "foe"][seat], None).unwrap();
    for l in parts.iter().flat_map(|p| p.iter()) {
        t.feed(&Line::parse(l).unwrap()).unwrap_or_else(|e| panic!("{l}: {e}"));
    }
    let v = present(&t).unwrap();
    let side = if seat == 0 { &v.opp } else { &v.ours };
    side.mons.iter().find(|m| m.species == "skarmory").expect("skarmory").item.clone()
}

#[test]
fn a_knocked_off_pokemon_loses_a_new_item_when_it_switches_in() {
    for seat in 0..2 {
        assert_eq!(skarmory_item(seat, &[OPENING, KNOCK_OFF]), None, "seat {seat}: knocked off");
        assert_eq!(skarmory_item(seat, &[OPENING, KNOCK_OFF, THIEF]).as_deref(), Some("leftovers"), "seat {seat}: it stole one");
        assert_eq!(skarmory_item(seat, &[OPENING, KNOCK_OFF, THIEF, OUT_AND_BACK]), None, "seat {seat}: gone at the switch-in");
    }
}

/// The rule is Knock Off's alone: a Pokemon that was never knocked off keeps a stolen item across a switch.
#[test]
fn a_pokemon_never_knocked_off_keeps_its_item_across_a_switch() {
    for seat in 0..2 {
        assert_eq!(skarmory_item(seat, &[OPENING, THIEF, OUT_AND_BACK]).as_deref(), Some("leftovers"), "seat {seat}");
    }
}
