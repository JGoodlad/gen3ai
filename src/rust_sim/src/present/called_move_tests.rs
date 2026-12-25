//! The CALLED-MOVE reading class (`gen3_called_move_reading_v1`) in the core's `BoardReading`:
//! a move another move called — `|move|<user>|<called>|<target>|[from] Metronome` (gen3's BARE
//! form; also Assist and Nature Power) — is neither revealed nor charged, and a multi-flag tail
//! after the `[from]` (`…|[from] Metronome|[miss]|[miss]`, a real gen3 shape) parses. poke-env
//! reads the same (`src/poke_env/battle/called_move_reading_test.py`); both are the SIM's
//! reading: gen3 `useMoveInner` charges no Pressure PP for a sourced move. Every shape is one
//! `harness/probe_called_move_shapes.js` saw the real sim emit.

use super::view::MonView;
use super::*;
use crate::core_events::Line;

const OWN_TEAM: &str = "Metagross|||clearbody|meteormash,earthquake,explosion,agility|Adamant|252,252,,,4,|||||]\
Suicune|||pressure|calmmind,surf,rest,icebeam|Bold|252,,252,,4,|||||";

fn request(active: &str) -> String {
    let (am, as_) = if active == "Metagross" { ("true", "false") } else { ("false", "true") };
    format!(
        "|request|{{\"active\":[{{\"moves\":[{{\"move\":\"Surf\",\"id\":\"surf\",\"pp\":24,\"maxpp\":24,\"target\":\"normal\",\"disabled\":false}}]}}],\
\"side\":{{\"name\":\"me\",\"id\":\"p1\",\"pokemon\":[\
{{\"ident\":\"p1: Metagross\",\"details\":\"Metagross\",\"condition\":\"301/301\",\"active\":{am},\"stats\":{{\"atk\":405,\"def\":296,\"spa\":203,\"spd\":216,\"spe\":214}},\"moves\":[\"meteormash\",\"earthquake\",\"explosion\",\"agility\"],\"baseAbility\":\"clearbody\",\"item\":\"leftovers\",\"pokeball\":\"pokeball\"}},\
{{\"ident\":\"p1: Suicune\",\"details\":\"Suicune\",\"condition\":\"341/341\",\"active\":{as_},\"stats\":{{\"atk\":139,\"def\":266,\"spa\":260,\"spd\":308,\"spe\":213}},\"moves\":[\"calmmind\",\"surf\",\"rest\",\"icebeam\"],\"baseAbility\":\"pressure\",\"item\":\"leftovers\",\"pokeball\":\"pokeball\"}}]}}}}"
    )
}

const PREFIX: &[&str] = &["|player|p1|me||", "|player|p2|foe||", "|teamsize|p1|2", "|teamsize|p2|2", "|gen|3", "|start"];

/// Our Suicune (Pressure, from the request) faces the opponent's Clefable; then `extra`.
fn clefable(extra: &[&str]) -> MonView {
    let mut t = BoardReading::new(0, "me", Some(OWN_TEAM)).unwrap();
    let mut lines: Vec<String> = PREFIX.iter().map(|s| s.to_string()).collect();
    lines.push(request("Suicune"));
    lines.push("|switch|p1a: Suicune|Suicune|341/341".into());
    lines.push("|switch|p2a: Clefable|Clefable, F|100/100".into());
    lines.push("|turn|1".into());
    lines.extend(extra.iter().map(|s| s.to_string()));
    for l in &lines {
        t.feed(&Line::parse(l).unwrap()).unwrap_or_else(|e| panic!("{l}: {e}"));
    }
    let v = present(&t).unwrap();
    v.opp.mons.iter().find(|m| m.species == "clefable").expect("opp clefable").clone()
}

fn moves(m: &MonView) -> Vec<(String, u32, u32)> {
    m.moves.iter().map(|x| (x.id.clone(), x.current_pp, x.max_pp)).collect()
}

/// Every random-caller shape: only the CALLER is revealed, charged one PP on its own line.
#[test]
fn a_called_move_is_neither_revealed_nor_charged() {
    let cases: &[(&str, &str, u32)] = &[
        ("Metronome", "|move|p2a: Clefable|Thunderbolt|p1a: Suicune|[from] Metronome", 16),
        ("Metronome", "|move|p2a: Clefable|Swords Dance|p2a: Clefable|[from] Metronome", 16),
        ("Metronome", "|move|p2a: Clefable|Slack Off||[from] Metronome|[still]", 16),
        ("Metronome", "|move|p2a: Clefable|Rock Slide|p1a: Suicune|[from] Metronome|[miss]", 16),
        ("Metronome", "|move|p2a: Clefable|Super Fang|p1a: Suicune|[from] Metronome|[miss]|[miss]", 16),
        ("Assist", "|move|p2a: Clefable|Explosion|p1a: Suicune|[from] Assist", 32),
        ("Assist", "|move|p2a: Clefable|Roar||[from] Assist|[still]", 32),
        ("Nature Power", "|move|p2a: Clefable|Swift|p1a: Suicune|[from] Nature Power", 32),
        ("Nature Power", "|move|p2a: Clefable|Swift|p1a: Suicune|[from]Nature Power|[miss]", 32),
    ];
    for (caller, called, max_pp) in cases {
        let caller_line = format!("|move|p2a: Clefable|{caller}|p2a: Clefable");
        let m = clefable(&[&caller_line, called]);
        let id = caller.to_lowercase().replace(' ', "");
        assert_eq!(moves(&m), vec![(id, max_pp - 1, *max_pp)], "{called}");
    }
}

/// `gen3_called_move_tag_v2`: Showdown master names the caller in full (`[from] move: Metronome`).
/// The reading is the bare form's — only the CALLER is revealed, charged one PP on its own line —
/// with ONE difference (`gen3_called_move_pressure_v1`): master charges the caller's move a second
/// PP when the called move is aimed at a Pressure Pokemon (our Suicune here), and only master's
/// form carries master's rule. The Metronome lines are public gen3ou replays' (2026-11 and
/// 2026-12, the mons renamed to this fixture's); Mirror Move, Assist and Nature Power are master's
/// own simulator's (`harness/probe_called_move_tags.js`). Mirror Move and Assist were REFUSED
/// before the fix.
#[test]
fn a_full_name_caller_tag_reads_as_the_bare_one_but_for_pressure() {
    // (the caller, the called line, the caller's max PP, the called move is aimed at our Suicune)
    let cases: &[(&str, &str, u32, bool)] = &[
        ("Metronome", "|move|p2a: Clefable|Frustration|p1a: Suicune|[from] move: Metronome", 16, true),
        ("Metronome", "|move|p2a: Clefable|Superpower|p1a: Suicune|[from] move: Metronome|[miss]", 16, true),
        ("Metronome", "|move|p2a: Clefable|Bounce||[from] move: Metronome|[still]", 16, true),
        ("Metronome", "|move|p2a: Clefable|Withdraw|p2a: Clefable|[from] move: Metronome", 16, false),
        ("Metronome", "|move|p2a: Clefable|Slack Off||[from] move: Metronome|[still]", 16, false),
        ("Mirror Move", "|move|p2a: Clefable|Body Slam|p1a: Suicune|[from] move: Mirror Move", 32, true),
        ("Mirror Move", "|move|p2a: Clefable|Surf|p1a: Suicune|[from]move: Mirror Move|[miss]", 32, true),
        ("Assist", "|move|p2a: Clefable|Ice Beam|p1a: Suicune|[from] move: Assist", 32, true),
        ("Assist", "|move|p2a: Clefable|Swords Dance|p2a: Clefable|[from] move: Assist", 32, false),
        ("Nature Power", "|move|p2a: Clefable|Swift|p1a: Suicune|[from] move: Nature Power", 32, true),
    ];
    for (caller, called, max_pp, pressured) in cases {
        let caller_line = format!("|move|p2a: Clefable|{caller}|p2a: Clefable");
        let id = caller.to_lowercase().replace(' ', "");
        let mut full = clefable(&[&caller_line, called]);
        let bare = clefable(&[&caller_line, &called.replace("[from] move: ", "[from] ").replace("[from]move: ", "[from] ")]);
        assert_eq!(moves(&bare), vec![(id.clone(), max_pp - 1, *max_pp)], "{called}: the pinned rule");
        assert_eq!(moves(&full), vec![(id, max_pp - 1 - u32::from(*pressured), *max_pp)], "{called}: master's rule");
        full.moves[0].current_pp = max_pp - 1;
        assert_eq!(full, bare, "{called}: the two forms differ in nothing else");
    }
}

/// Metronome -> Nature Power -> Swift in master's form: the called Nature Power is not in the
/// moveset, and the move IT calls must not look it up there (a KeyError refusal before the fix).
#[test]
fn a_nested_full_name_call_reveals_only_the_outer_caller() {
    let m = clefable(&[
        "|move|p2a: Clefable|Metronome|p2a: Clefable",
        "|move|p2a: Clefable|Nature Power|p2a: Clefable|[from] move: Metronome",
        "|move|p2a: Clefable|Swift|p1a: Suicune|[from] move: Nature Power",
    ]);
    assert_eq!(moves(&m), vec![("metronome".to_string(), 15, 16)]);
}

/// Sleep Talk's called move IS the user's own: revealed in both forms, and never charged itself.
/// Aimed at our Pressure Suicune it costs SLEEP TALK a second PP in master's form (the sim's:
/// 16 -> 14 in `tests/vectors/called_move_tags/sleeptalk_p1.txt`) and nothing in the pinned form.
#[test]
fn sleep_talk_reveals_its_called_move_in_both_forms() {
    let read = |called: &str, tag: &str| {
        let line = format!("|move|p2a: Clefable|{called}|{tag}");
        clefable(&["|move|p2a: Clefable|Sleep Talk|p2a: Clefable", &line])
    };
    let (full, bare) = (read("Thunderbolt|p1a: Suicune", "[from] move: Sleep Talk"), read("Thunderbolt|p1a: Suicune", "[from] Sleep Talk"));
    assert_eq!(moves(&bare), vec![("sleeptalk".to_string(), 15, 16), ("thunderbolt".to_string(), 24, 24)]);
    assert_eq!(moves(&full), vec![("sleeptalk".to_string(), 14, 16), ("thunderbolt".to_string(), 24, 24)]);
    // a called move that is not aimed at the Pressure Pokemon: ONE reading
    let (full, bare) = (read("Rest|p2a: Clefable", "[from] move: Sleep Talk"), read("Rest|p2a: Clefable", "[from] Sleep Talk"));
    assert_eq!(moves(&full), vec![("rest".to_string(), 16, 16), ("sleeptalk".to_string(), 15, 16)]);
    assert_eq!(full, bare);
}

/// Magic Coat, Snatch and Pursuit are written bare by the pin AND by master (2026-12). Their
/// full-name spelling, which no engine prints yet, is one reading with the bare one (it was a
/// refusal): a reflected status move, a snatched move, and Pursuit's hit on a switch.
#[test]
fn a_full_name_magic_coat_snatch_or_pursuit_tag_reads_as_the_bare_one() {
    let cases: &[&[&str]] = &[
        &["|move|p2a: Clefable|Magic Coat|p2a: Clefable", "|-singleturn|p2a: Clefable|move: Magic Coat",
          "|move|p2a: Clefable|Toxic|p1a: Suicune|[from] move: Magic Coat"],
        &["|move|p2a: Clefable|Snatch|p2a: Clefable", "|-singleturn|p2a: Clefable|Snatch",
          "|-activate|p2a: Clefable|move: Snatch|[of] p1a: Suicune", "|move|p2a: Clefable|Calm Mind|p2a: Clefable|[from] move: Snatch"],
        &["|-activate|p1a: Suicune|move: Pursuit", "|move|p2a: Clefable|Pursuit|p1a: Suicune|[from] move: Pursuit"],
    ];
    for lines in cases {
        let full = clefable(lines);
        let bare_lines: Vec<String> = lines.iter().map(|l| l.replace("[from] move: ", "[from] ")).collect();
        let bare = clefable(&bare_lines.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(full, bare, "{lines:?}");
    }
    // Pursuit is the user's own move, revealed and charged (two PP: our Suicune has Pressure)
    let m = clefable(&["|move|p2a: Clefable|Pursuit|p1a: Suicune|[from] move: Pursuit"]);
    assert_eq!(moves(&m), vec![("pursuit".to_string(), 30, 32)]);
}

#[test]
fn the_full_name_caller_predicate() {
    for (tag, bare) in [
        ("[from] move: Metronome", "[from] Metronome"),
        ("[from]move: Assist", "[from] Assist"),
        ("[from] move: Nature Power", "[from] Nature Power"),
        ("[from] move: Mirror Move", "[from] Mirror Move"),
        ("[from] move: Magic Coat", "[from] Magic Coat"),
        ("[from] move: Snatch", "[from] Snatch"),
        ("[from]move: Pursuit", "[from] Pursuit"),
    ] {
        assert_eq!(board_reading::gen3_caller_bare_tag(tag).as_deref(), Some(bare), "{tag}");
    }
    for tag in ["[from] move: Sleep Talk", "[from] Metronome", "[from] move: Copycat", "[from] move: Thief",
                "[from] ability: Trace", "[from] lockedmove", "[from] Pursuit", "move: Metronome"] {
        assert_eq!(board_reading::gen3_caller_bare_tag(tag), None, "{tag}");
    }
    // the five callers in master's form, and only that form, carry master's Pressure rule
    for (tag, caller) in [("[from] move: Sleep Talk", "Sleep Talk"), ("[from]move: Mirror Move", "Mirror Move"), ("[from] move: Assist", "Assist")] {
        assert_eq!(board_reading::gen3_full_name_caller(tag), Some(caller), "{tag}");
    }
    for tag in ["[from] Sleep Talk", "[from] Metronome", "[from] move: Copycat", "[from] Pursuit", "[from] lockedmove",
                "[from] move: Magic Coat", "[from] move: Snatch", "[from] move: Pursuit"] {
        assert_eq!(board_reading::gen3_full_name_caller(tag), None, "{tag}: no Pressure rule rides this tag");
    }
}

/// Metronome -> Nature Power -> Swift: only the outer caller is the actor's own move.
#[test]
fn a_nested_call_reveals_only_the_outer_caller() {
    let m = clefable(&[
        "|move|p2a: Clefable|Metronome|p2a: Clefable",
        "|move|p2a: Clefable|Nature Power|p2a: Clefable|[from] Metronome",
        "|move|p2a: Clefable|Swift|p1a: Suicune|[from] Nature Power",
    ]);
    assert_eq!(moves(&m), vec![("metronome".to_string(), 15, 16)]);
}

#[test]
fn the_bare_caller_predicate_and_the_canonical_tail() {
    for t in ["[from] Metronome", "[from]Metronome", "[from] Assist", "[from] Nature Power", "[from]Nature Power"] {
        assert!(board_reading::is_gen3_bare_move_caller(t), "{t}");
    }
    for t in ["[from] Sleep Talk", "[from] move: Metronome", "[from] lockedmove", "[from] Mirror Move", "Metronome"] {
        assert!(!board_reading::is_gen3_bare_move_caller(t), "{t}");
    }
    let v = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let mut ev = v(&["", "move", "p2a: X", "Tackle", "p1a: Y", "[from] Metronome", "[miss]", "[miss]"]);
    board_reading::canonical_from_tail(&mut ev);
    assert_eq!(ev, v(&["", "move", "p2a: X", "Tackle", "p1a: Y", "[from] Metronome", "[miss]"]));
    let mut ev = v(&["", "move", "p2a: X", "Tackle", "", "[from] Assist", "[miss]", "[still]", "[notarget]"]);
    board_reading::canonical_from_tail(&mut ev);
    assert_eq!(ev, v(&["", "move", "p2a: X", "Tackle", "", "[from] Assist", "[notarget]", "[still]", "[miss]"]));
    for keep in [
        v(&["", "move", "p2a: X", "Tackle", "p1a: Y", "[from] Metronome", "[miss]"]),
        v(&["", "move", "p2a: X", "Tackle", "p1a: Y", "[miss]", "[still]"]),
    ] {
        let mut ev = keep.clone();
        board_reading::canonical_from_tail(&mut ev);
        assert_eq!(ev, keep, "a single flag, or no [from], is left alone");
    }
}
