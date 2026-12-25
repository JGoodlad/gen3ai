//! The e-Reader berries (`gen3_ereader_berries_v1`): six held items the PUBLIC server allows in gen 3 OU since
//! Showdown master `7a11af514` (2026-12-22) and the pinned item data does not hold. The encoder refused the whole
//! decision of any battle in which a Pokemon HELD one ("Unrecognized item: drashberry"): our own team's, or the
//! opponent's once a line put one back in its hand (Recycle, Thief, Covet). It now encodes the holder as holding an
//! item of unknown identity, for these six names only, and the reading keeps the real name.
//!
//! The streams are master's own simulator's (54ec6f08; `harness/probe_ereader_berries.js`): Porygon2 holds a Drash
//! Berry, eats it under Toxic, Recycles it, eats it again.

use pokesim::encoder::layout::{OFFSET_OPP_TEAM, OFFSET_OUR_TEAM, POKEMON_ITEMS_OFFSET};
use pokesim::encoder::{EREADER_BERRIES, OBS_DIM};
use pokesim::present::present;
use pokesim::side_reader::SideReader;
use pokesim::trackers::clock::ClockConfig;

const STREAMS: [&str; 2] =
    [include_str!("vectors/ereader_berries/drash_p1.txt"), include_str!("vectors/ereader_berries/drash_p2.txt")];
const TEAMS: [&str; 2] = [
    "Porygon2||drashberry|trace|recycle,recover,thunderwave|Hardy|85,85,85,85,85,85|N||||",
    "Blissey|||naturalcure|toxic,softboiled|Hardy|85,85,85,85,85,|F||||",
];

/// Porygon2's item in the reading, and Porygon2's item cells in the encoded row, at each decision of `side`.
fn porygon2(side: usize) -> Vec<(Option<String>, Vec<f32>)> {
    let mut r = SideReader::new(side, ["me", "foe"][side], Some(TEAMS[side]), ClockConfig::default()).unwrap();
    let mut write: Vec<&str> = Vec::new();
    let mut out = Vec::new();
    for l in STREAMS[side].lines() {
        if let Some(token) = l.strip_prefix(">choice ") {
            r.note_choice(token);
            continue;
        }
        write.push(l);
        if l.starts_with("|request|") {
            let mut buf = Vec::new();
            let adv = r.advance(&write, &mut buf).unwrap_or_else(|e| panic!("seat {side}: refused: {e}"));
            if adv.decided {
                let v = r.version().expect("alive");
                let view = present(&v.stream(side).expect("the side's stream").board_reading).unwrap();
                let mons = if side == 0 { &view.ours.mons } else { &view.opp.mons };
                let item = mons.iter().find(|m| m.species == "porygon2").expect("porygon2").item.clone();
                let mut row = vec![0.0f32; OBS_DIM];
                v.encode(side, row.as_mut_slice().try_into().unwrap()).unwrap_or_else(|e| panic!("seat {side}: encode: {}", e.message()));
                // Porygon2 is the only Pokemon of its side: slot 0 of our team (seat 0) or of theirs (seat 1)
                let slot = if side == 0 { OFFSET_OUR_TEAM } else { OFFSET_OPP_TEAM };
                out.push((item, row[slot + POKEMON_ITEMS_OFFSET..slot + POKEMON_ITEMS_OFFSET + 3].to_vec()));
            }
            write.clear();
        }
    }
    out
}

#[test]
fn a_held_ereader_berry_is_read_and_encoded_as_an_item_of_unknown_identity() {
    assert!(STREAMS[0].contains("\"item\":\"drashberry\""), "precondition: our own request names the berry");
    assert!(STREAMS[1].contains("|-item|p1a: Porygon2|Drash Berry|[from] move: Recycle"), "precondition: they are shown it");
    // the holder's seat: held at turn 1 (the request), eaten, recycled, eaten
    let ours = porygon2(0);
    let held: Vec<bool> = ours.iter().map(|(item, _)| item.as_deref() == Some("drashberry")).collect();
    assert_eq!(held, [true, false, true, false, false], "the reading keeps the real name while it is held");
    for (item, cells) in &ours {
        if item.is_some() {
            assert_eq!(cells, &[0.0, 0.0, 0.0], "held: an item of unknown identity (no id, not known, not consumed)");
        }
    }
    // the other seat: unknown until eaten; held again after Recycle (the line that used to refuse)
    let theirs = porygon2(1);
    assert_eq!(theirs.len(), 5);
    assert_eq!(theirs[2].0.as_deref(), Some("drashberry"), "after Recycle the reading holds the name");
    assert_eq!(theirs[2].1, [0.0, 0.0, 0.0]);
}

/// The rule is these six names' alone: another item the data does not know still refuses the decision.
#[test]
fn another_unknown_item_still_refuses() {
    let stream = STREAMS[1].replace("Drash Berry", "Bogus Berry");
    let mut r = SideReader::new(1, "foe", Some(TEAMS[1]), ClockConfig::default()).unwrap();
    let mut write: Vec<&str> = Vec::new();
    let mut refused = None;
    for l in stream.lines() {
        if l.starts_with(">choice ") {
            continue;
        }
        write.push(l);
        if l.starts_with("|request|") {
            if let Err(e) = r.advance(&write, &mut Vec::new()) {
                refused = Some(e);
                break;
            }
            write.clear();
        }
    }
    assert!(refused.expect("the bogus item must refuse").contains("Unrecognized item: bogusberry"));
}

/// No pinned stream can reach the rule: the pinned item data holds none of the six, so no team the pinned validator
/// passes (it rejects each: `src/main/live/ereader_berries_test.py`) and no team of the pool can hold one.
/// (Our simulator itself does NOT refuse an item id its data lacks in an unvalidated Custom Game: it builds the
/// battle with the item inert. That is a property of the simulator this unit does not change; the guard is the
/// validator.)
#[test]
fn the_pinned_item_data_holds_none_of_the_six() {
    let items = &pokesim::encoder::data::tables().items;
    assert!(items.len() > 100 && items.contains_key("leftovers"));
    for name in EREADER_BERRIES {
        assert!(!items.contains_key(name), "{name} is in the item data now: drop it from EREADER_BERRIES");
    }
}
