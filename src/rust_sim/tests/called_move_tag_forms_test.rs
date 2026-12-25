//! The called-move TAG forms (`gen3_called_move_tag_v2`, `gen3_called_move_pressure_v1`): Showdown master's
//! gen3 names a calling move by its full name — `|move|<user>|<called>|<target>|[from] move: Mirror Move` —
//! where the pinned engine and our simulator write `[from] Mirror Move`. The live reader reads BOTH forms,
//! and reads them the SAME — every decision's frame (the encoded row, the mask, the choice tokens) byte for
//! byte, from the caller's seat and from the other seat — with ONE difference, on purpose: master charges
//! the CALLER's move one more PP when the called move is aimed at a Pressure Pokemon (upstream `9b5c760fc`,
//! 2026-10-01), the pinned engine charges nothing, and only master's form carries master's rule. So the seat
//! that holds the Pressure Pokemon reads the opponent's caller PP as the simulator has it (the caller's own
//! `|request|` states it) in master's form, and by the pinned rule (one PP per use) in the pinned form.
//!
//! The streams are master's own simulator's (54ec6f08, 2026-12-24), one scripted battle per caller, captured
//! by `harness/probe_called_move_tags.js` into `tests/vectors/called_move_tags/`; the pinned form is the same
//! stream with the tag rewritten. Before the fix the reader REFUSED the full-name form of Mirror Move and
//! Assist ("Unhandled [from] move message"), and of a move called by a called move (Metronome -> Nature
//! Power -> Swift: "moves[naturepower]: KeyError"), and read the opponent's caller PP one too high per
//! called move aimed at our Pressure Pokemon.

use std::collections::BTreeMap;

use pokesim::present::{present, OneSidedView};
use pokesim::side_reader::SideReader;
use pokesim::trackers::clock::ClockConfig;

struct Scenario {
    name: &'static str,
    /// The caller whose full-name tag the stream must hold.
    caller: &'static str,
    /// The move of p1's active whose PP the Pressure rule moves (the caller p1 itself chose).
    pp_of: &'static str,
    /// p2's Pokemon has Pressure (every scenario but Mirror Move's).
    pressure: bool,
    streams: [&'static str; 2],
    teams: [&'static str; 2],
}

macro_rules! streams {
    ($n:literal) => {
        [
            include_str!(concat!("vectors/called_move_tags/", $n, "_p1.txt")),
            include_str!(concat!("vectors/called_move_tags/", $n, "_p2.txt")),
        ]
    };
}

const SUICUNE: &str = "Suicune|||pressure|calmmind,rest|Hardy|85,85,85,85,85,85|N||||";
const CLEFABLE: &str = "Clefable|||cutecharm|metronome,softboiled|Hardy|85,85,85,85,85,85|F||||";

const SCENARIOS: &[Scenario] = &[
    Scenario {
        name: "sleeptalk",
        caller: "Sleep Talk",
        pp_of: "sleeptalk",
        pressure: true,
        streams: streams!("sleeptalk"),
        teams: [
            "Snorlax|||immunity|rest,sleeptalk,bodyslam,return|Hardy|85,85,85,85,85,|M||||",
            "Zapdos|||pressure|thunderbolt,drillpeck,agility,substitute|Hardy|85,85,85,85,85,85|M||||",
        ],
    },
    Scenario {
        name: "metronome",
        caller: "Metronome",
        pp_of: "metronome",
        pressure: true,
        streams: streams!("metronome"),
        teams: [CLEFABLE, SUICUNE],
    },
    Scenario {
        name: "naturepower",
        caller: "Nature Power",
        pp_of: "naturepower",
        pressure: true,
        streams: streams!("naturepower"),
        teams: ["Ludicolo|||swiftswim|naturepower,raindance|Hardy|85,85,85,85,85,85|M||||", SUICUNE],
    },
    Scenario {
        name: "mirrormove",
        caller: "Mirror Move",
        pp_of: "mirrormove",
        pressure: false,
        streams: streams!("mirrormove"),
        teams: [
            "Pidgeot|||keeneye|mirrormove,return|Hardy|85,85,85,85,85,85|M||||",
            "Snorlax|||immunity|bodyslam,curse|Hardy|85,85,85,85,85,|M||||",
        ],
    },
    Scenario {
        name: "assist",
        caller: "Assist",
        pp_of: "assist",
        pressure: true,
        streams: streams!("assist"),
        teams: [
            "Skitty|||cutecharm|assist,doubleedge|Hardy|85,85,85,85,85,85|F||||]Snorlax|||immunity|bodyslam,earthquake,surf,icebeam|Hardy|85,85,85,85,85,85|M||||",
            SUICUNE,
        ],
    },
    // Metronome calls Nature Power, which calls Swift: a called move that is itself a caller. Swift's
    // Pressure PP goes to Nature Power, which Clefable does not hold: Metronome pays only for itself.
    Scenario {
        name: "chain",
        caller: "Nature Power",
        pp_of: "metronome",
        pressure: true,
        streams: streams!("chain"),
        teams: [CLEFABLE, SUICUNE],
    },
];

const CALLERS: [&str; 5] = ["Sleep Talk", "Metronome", "Nature Power", "Mirror Move", "Assist"];

/// The stream as the PINNED engine writes it: every caller's `[from] move: <Caller>` made `[from] <Caller>`.
fn pinned_form(stream: &str) -> String {
    let mut s = stream.to_string();
    for c in CALLERS {
        s = s.replace(&format!("|[from] move: {c}"), &format!("|[from] {c}"));
    }
    s
}

/// One decision: its frame and the reading it was encoded from.
struct Decision {
    frame: String,
    view: OneSidedView,
}

/// Every decision of `side`'s stream, read as the live client feeds it: one write per `|request|` (the
/// lines since the previous one, the request last), the side's own choice noted before the next write.
fn decisions(stream: &str, side: usize, team: &str) -> Result<Vec<Decision>, String> {
    let mut r = SideReader::new(side, ["me", "foe"][side], Some(team), ClockConfig::default())?;
    let mut write: Vec<&str> = Vec::new();
    let mut out = Vec::new();
    for l in stream.lines() {
        if let Some(token) = l.strip_prefix(">choice ") {
            r.note_choice(token);
            continue;
        }
        write.push(l);
        if l.starts_with("|request|") {
            let mut buf = Vec::new();
            if r.advance(&write, &mut buf)?.decided {
                let reading = &r.version().expect("alive").stream(side).expect("the side's stream").board_reading;
                let view = present(reading).map_err(|e| e.message().to_string())?;
                out.push(Decision { frame: String::from_utf8(buf).expect("a frame is utf-8"), view });
            }
            write.clear();
        }
    }
    if !write.is_empty() {
        r.advance(&write, &mut Vec::new())?;
    }
    Ok(out)
}

/// The PP the SIMULATOR holds for p1's `move_id` at each turn's decision: p1's own `|request|` states it.
fn truth_pp(p1_stream: &str, move_id: &str) -> BTreeMap<u32, u32> {
    let needle = format!("\"id\":\"{move_id}\",\"pp\":");
    let mut out = BTreeMap::new();
    let mut turn = 0;
    for l in p1_stream.lines() {
        if let Some(t) = l.strip_prefix("|turn|") {
            turn = t.parse().expect("a turn number");
        } else if l.starts_with("|request|") {
            if let Some(at) = l.find(&needle) {
                let digits: String = l[at + needle.len()..].chars().take_while(char::is_ascii_digit).collect();
                out.insert(turn, digits.parse().expect("a pp"));
            }
        }
    }
    out
}

/// p1's own uses of `caller` (its unsourced `|move|` lines) before each turn's decision: the pinned rule
/// charges exactly one PP for each.
fn own_uses(p1_stream: &str, caller: &str) -> BTreeMap<u32, u32> {
    let mut out = BTreeMap::new();
    let (mut turn, mut n) = (0, 0);
    for l in p1_stream.lines() {
        if let Some(t) = l.strip_prefix("|turn|") {
            turn = t.parse().expect("a turn number");
            out.insert(turn, n);
        } else if l.starts_with("|move|p1a: ") && l.split('|').nth(3) == Some(caller) && !l.contains("[from]") {
            n += 1;
        }
    }
    let _ = turn;
    out
}

/// `move_id`'s PP in `view` on our side (`own`) or theirs (`None`: not in the moveset the view holds), and the
/// view with that PP zeroed.
fn without_pp(view: &OneSidedView, own: bool, move_id: &str) -> (Option<u32>, OneSidedView) {
    let mut v = view.clone();
    let mut pp = None;
    let side = if own { &mut v.ours } else { &mut v.opp };
    for m in side.mons.iter_mut() {
        for mv in m.moves.iter_mut().filter(|mv| mv.id == move_id) {
            pp = Some(mv.current_pp);
            mv.current_pp = 0;
        }
    }
    (pp, v)
}

fn check(sc: &Scenario) {
    let tag = format!("|[from] move: {}", sc.caller);
    let caller_name = CALLERS.iter().find(|c| c.to_lowercase().replace(' ', "") == sc.pp_of).expect("the pp caller");
    let (truth, uses) = (truth_pp(sc.streams[0], sc.pp_of), own_uses(sc.streams[0], caller_name));
    let max_pp = truth[&1];
    let mut pressure_seen = false;
    for side in 0..2 {
        let own = side == 0;
        let master = sc.streams[side];
        let pinned = pinned_form(master);
        assert!(master.contains(&tag), "{} p{}: precondition, the stream holds {tag:?}", sc.name, side + 1);
        assert!(!CALLERS.iter().any(|c| pinned.contains(&format!("[from] move: {c}"))), "{}: the rewrite", sc.name);
        assert_eq!(master.lines().count(), pinned.lines().count());
        let new = decisions(master, side, sc.teams[side])
            .unwrap_or_else(|e| panic!("{} p{}: master's form is refused: {e}", sc.name, side + 1));
        let old = decisions(&pinned, side, sc.teams[side])
            .unwrap_or_else(|e| panic!("{} p{}: the pinned form is refused: {e}", sc.name, side + 1));
        assert!(new.len() >= 2, "{} p{}: only {} decisions", sc.name, side + 1, new.len());
        assert_eq!(new.len(), old.len(), "{} p{}: decisions", sc.name, side + 1);
        for (n, (a, b)) in new.iter().zip(&old).enumerate() {
            let turn = a.view.turn;
            let at = format!("{} p{} decision {n} (turn {turn})", sc.name, side + 1);
            if !sc.pressure {
                assert!(a.frame == b.frame, "{at}: no Pressure in this battle, the two forms are ONE reading");
                continue;
            }
            // the two readings are equal but for the caller's PP ...
            let ((pp_new, rest_new), (pp_old, rest_old)) = (without_pp(&a.view, own, sc.pp_of), without_pp(&b.view, own, sc.pp_of));
            assert_eq!(rest_new, rest_old, "{at}: the forms differ in more than the caller's PP");
            let (stated, used) = (truth.get(&turn).copied(), uses[&turn]);
            if own {
                // ... which on the caller's own seat is its request's whenever the request states it; a
                // LOCKED turn's request does not (Metronome -> Bounce), and there master's form already
                // holds what the next request will state
                let want = stated.unwrap_or_else(|| *truth.range(turn..).next().expect("a later request").1);
                assert_eq!(pp_new, Some(want), "{at}: master's form, our own caller");
                // the pinned form: the last stated PP less one per use since
                let (&t0, &v0) = truth.range(..=turn).next_back().expect("an earlier request");
                assert_eq!(pp_old, Some(v0 - (used - uses[&t0])), "{at}: the pinned form");
            } else if used == 0 {
                assert_eq!((pp_new, pp_old), (None, None), "{at}: the caller is not revealed yet");
            } else if let Some(want) = stated {
                // ... and on the Pressure holder's seat is the simulator's (the caller's own request) in
                // master's form, and one PP per use in the pinned form
                assert_eq!(pp_new, Some(want), "{at}: master's form against the caller's own request");
                assert_eq!(pp_old, Some(max_pp - used), "{at}: the pinned form charges one PP per use");
                pressure_seen |= want != max_pp - used;
            }
            assert_eq!(a.frame == b.frame, pp_new == pp_old, "{at}: the frame carries the PP, and nothing else differs");
        }
    }
    assert_eq!(pressure_seen, sc.pressure, "{}: a called move was charged for Pressure", sc.name);
}

fn scenario(name: &str) -> &'static Scenario {
    SCENARIOS.iter().find(|s| s.name == name).expect("scenario")
}

#[test]
fn sleep_talk_reads_in_both_forms() {
    check(scenario("sleeptalk"));
}

#[test]
fn metronome_reads_in_both_forms() {
    check(scenario("metronome"));
}

#[test]
fn nature_power_reads_in_both_forms() {
    check(scenario("naturepower"));
}

#[test]
fn mirror_move_reads_in_both_forms() {
    check(scenario("mirrormove"));
}

#[test]
fn assist_reads_in_both_forms() {
    check(scenario("assist"));
}

#[test]
fn a_called_caller_reads_in_both_forms() {
    let sc = scenario("chain");
    assert!(sc.streams[0].contains("|Nature Power|p1a: Clefable|[from] move: Metronome"), "precondition: the chain");
    // turn 1 is the chain (Swift's Pressure PP has no slot to land on: Metronome 16 -> 15); turn 2's plain
    // Metronome -> Overheat is charged (15 -> 13)
    assert_eq!(truth_pp(sc.streams[0], "metronome").into_iter().collect::<Vec<_>>(), [(1, 16), (2, 15), (3, 13)]);
    check(sc);
}

/// The frames are not vacuous: a stream whose called move is a DIFFERENT move reads differently.
#[test]
fn the_comparison_sees_a_different_called_move() {
    let sc = scenario("mirrormove");
    let other = sc.streams[1].replace("|Body Slam|p2a: Snorlax|[from] move: Mirror Move", "|Return|p2a: Snorlax|[from] move: Mirror Move");
    assert_ne!(other, sc.streams[1]);
    let a = decisions(sc.streams[1], 1, sc.teams[1]).unwrap();
    let b = decisions(&other, 1, sc.teams[1]).unwrap();
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(&b).any(|(x, y)| x.frame != y.frame), "the frames must depend on the called move");
}
