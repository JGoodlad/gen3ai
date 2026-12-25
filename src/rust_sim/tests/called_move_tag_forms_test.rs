//! The called-move TAG forms (`gen3_called_move_tag_v2`): Showdown master's gen3 names a calling move by
//! its full name — `|move|<user>|<called>|<target>|[from] move: Mirror Move` — where the pinned engine and
//! our simulator write `[from] Mirror Move`. The live reader must read BOTH forms, and read them the SAME:
//! every decision's frame (the encoded row, the mask, the choice tokens) byte for byte, from the caller's
//! seat and from the other seat.
//!
//! The streams are master's own simulator's (54ec6f08, 2026-12-24), one scripted battle per caller, captured
//! by `harness/probe_called_move_tags.js` into `tests/vectors/called_move_tags/`; the pinned form is the same
//! stream with the tag rewritten. Before the fix the reader REFUSED the full-name form of Mirror Move and
//! Assist ("Unhandled [from] move message"), and of a move called by a called move (Metronome -> Nature
//! Power -> Swift: "moves[naturepower]: KeyError").

use pokesim::side_reader::SideReader;
use pokesim::trackers::clock::ClockConfig;

struct Scenario {
    name: &'static str,
    /// The caller whose full-name tag the stream must hold.
    caller: &'static str,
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
        streams: streams!("sleeptalk"),
        teams: [
            "Snorlax|||immunity|rest,sleeptalk,bodyslam,return|Hardy|85,85,85,85,85,|M||||",
            "Zapdos|||pressure|thunderbolt,drillpeck,agility,substitute|Hardy|85,85,85,85,85,85|M||||",
        ],
    },
    Scenario { name: "metronome", caller: "Metronome", streams: streams!("metronome"), teams: [CLEFABLE, SUICUNE] },
    Scenario {
        name: "naturepower",
        caller: "Nature Power",
        streams: streams!("naturepower"),
        teams: ["Ludicolo|||swiftswim|naturepower,raindance|Hardy|85,85,85,85,85,85|M||||", SUICUNE],
    },
    Scenario {
        name: "mirrormove",
        caller: "Mirror Move",
        streams: streams!("mirrormove"),
        teams: [
            "Pidgeot|||keeneye|mirrormove,return|Hardy|85,85,85,85,85,85|M||||",
            "Snorlax|||immunity|bodyslam,curse|Hardy|85,85,85,85,85,|M||||",
        ],
    },
    Scenario {
        name: "assist",
        caller: "Assist",
        streams: streams!("assist"),
        teams: [
            "Skitty|||cutecharm|assist,doubleedge|Hardy|85,85,85,85,85,85|F||||]Snorlax|||immunity|bodyslam,earthquake,surf,icebeam|Hardy|85,85,85,85,85,85|M||||",
            SUICUNE,
        ],
    },
    // Metronome calls Nature Power, which calls Swift: a called move that is itself a caller.
    Scenario { name: "chain", caller: "Nature Power", streams: streams!("chain"), teams: [CLEFABLE, SUICUNE] },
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

/// Every decision's frame of `side`'s stream, read as the live client feeds it: one write per `|request|`
/// (the lines since the previous one, the request last), the side's own choice noted before the next write.
fn frames(stream: &str, side: usize, team: &str) -> Result<Vec<String>, String> {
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
                out.push(String::from_utf8(buf).expect("a frame is utf-8"));
            }
            write.clear();
        }
    }
    if !write.is_empty() {
        r.advance(&write, &mut Vec::new())?;
    }
    Ok(out)
}

fn check(sc: &Scenario) {
    let tag = format!("|[from] move: {}", sc.caller);
    for side in 0..2 {
        let master = sc.streams[side];
        let pinned = pinned_form(master);
        assert!(master.contains(&tag), "{} p{}: precondition, the stream holds {tag:?}", sc.name, side + 1);
        assert!(!CALLERS.iter().any(|c| pinned.contains(&format!("[from] move: {c}"))), "{}: the rewrite", sc.name);
        assert_eq!(master.lines().count(), pinned.lines().count());
        let new = frames(master, side, sc.teams[side])
            .unwrap_or_else(|e| panic!("{} p{}: master's form is refused: {e}", sc.name, side + 1));
        let old = frames(&pinned, side, sc.teams[side])
            .unwrap_or_else(|e| panic!("{} p{}: the pinned form is refused: {e}", sc.name, side + 1));
        assert!(new.len() >= 2, "{} p{}: only {} decisions", sc.name, side + 1, new.len());
        assert_eq!(new.len(), old.len(), "{} p{}: decisions", sc.name, side + 1);
        for (n, (a, b)) in new.iter().zip(&old).enumerate() {
            assert!(a == b, "{} p{}: decision {n} reads differently in the two forms", sc.name, side + 1);
        }
    }
}

fn scenario(name: &str) -> &'static Scenario {
    SCENARIOS.iter().find(|s| s.name == name).expect("scenario")
}

#[test]
fn sleep_talks_full_name_tag_reads_as_the_pinned_form() {
    check(scenario("sleeptalk"));
}

#[test]
fn metronomes_full_name_tag_reads_as_the_pinned_form() {
    check(scenario("metronome"));
}

#[test]
fn nature_powers_full_name_tag_reads_as_the_pinned_form() {
    check(scenario("naturepower"));
}

#[test]
fn mirror_moves_full_name_tag_reads_as_the_pinned_form() {
    check(scenario("mirrormove"));
}

#[test]
fn assists_full_name_tag_reads_as_the_pinned_form() {
    check(scenario("assist"));
}

#[test]
fn a_called_caller_reads_as_the_pinned_form() {
    let sc = scenario("chain");
    assert!(sc.streams[0].contains("|Nature Power|p1a: Clefable|[from] move: Metronome"), "precondition: the chain");
    check(sc);
}

/// The frames are not vacuous: a stream whose called move is a DIFFERENT move reads differently.
#[test]
fn the_comparison_sees_a_different_called_move() {
    let sc = scenario("mirrormove");
    let other = sc.streams[1].replace("|Body Slam|p2a: Snorlax|[from] move: Mirror Move", "|Return|p2a: Snorlax|[from] move: Mirror Move");
    assert_ne!(other, sc.streams[1]);
    let a = frames(sc.streams[1], 1, sc.teams[1]).unwrap();
    let b = frames(&other, 1, sc.teams[1]).unwrap();
    assert_eq!(a.len(), b.len());
    assert!(a != b, "the frames must depend on the called move");
}
