//! One battle's `SideReader` per handle, for the add-on's in-browser backend (`src/main/assist/extension/reader.js`).
//!
//! Strings cross as UTF-8 in this module's memory: the caller writes its argument into `ar_alloc(len)`, and every call
//! leaves its answer at `ar_out_ptr()` / `ar_out_len()`. A call returns 0 (the answer is the result) or 1 (the answer is the
//! refusal's message). A panic traps: the caller treats it as a refusal and drops the whole instance.
//!
//! The same module holds the damage calculation (`calc.rs`: the simulator's own `calc_damage`), which needs no battle:
//! `ar_damage` answers one explicit question.
mod board;
mod calc;
mod rules;
mod states;
mod wire;

use pokesim::json::Json;
use pokesim::side_reader::SideReader;
use pokesim::trackers::clock::ClockConfig;

static mut READER: Option<SideReader> = None;
// our own team as it was sent: the calculation reads its IVs (Hidden Power) and happiness
static mut TEAM: Vec<pokesim::team::PokemonSet> = Vec::new();
// what the lines say and the reading does not keep (`board::Ledger`: what is left of a Substitute, whose doing a sleep
// is, which move a Disable or an Encore is on), followed only by `ar_feed_calc`
static mut LEDGER: Option<board::Ledger> = None;
static mut OUT: Vec<u8> = Vec::new();
static mut ARG: Vec<u8> = Vec::new();

// one wasm instance is one battle on one thread
#[allow(static_mut_refs)]
fn state() -> (&'static mut Option<SideReader>, &'static mut Vec<u8>, &'static mut Vec<u8>) {
    unsafe { (&mut READER, &mut OUT, &mut ARG) }
}

fn done(r: Result<Vec<u8>, String>) -> u32 {
    let out = state().1;
    match r {
        Ok(b) => {
            *out = b;
            0
        }
        Err(e) => {
            *out = e.into_bytes();
            1
        }
    }
}

fn arg(len: usize) -> Result<&'static str, String> {
    std::str::from_utf8(&state().2[..len]).map_err(|e| format!("not utf-8: {e}"))
}

#[no_mangle]
pub extern "C" fn ar_alloc(len: usize) -> *mut u8 {
    let a = state().2;
    a.clear();
    a.resize(len, 0);
    a.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn ar_out_ptr() -> *const u8 {
    state().1.as_ptr()
}

#[no_mangle]
pub extern "C" fn ar_out_len() -> usize {
    state().1.len()
}

/// `{"side":"p1"|"p2","name":…,"team":<packed>}`: a new battle.
#[no_mangle]
pub extern "C" fn ar_open(len: usize) -> u32 {
    done((|| {
        let v = Json::parse(arg(len)?).map_err(|e| format!("open: {e}"))?;
        let side = match v.str_at("side") {
            Some("p1") => 0,
            Some("p2") => 1,
            other => return Err(format!("open: side {other:?}")),
        };
        let name = v.str_at("name").ok_or("open: no name")?;
        let team = v.str_at("team").ok_or("open: no team")?;
        let dex = pokesim::trackers::dex();
        *state().0 = Some(SideReader::new(side, name, Some(team), ClockConfig::default())?);
        #[allow(static_mut_refs)]
        unsafe {
            TEAM = pokesim::team::unpack(team, dex)?;
            LEDGER = None;
        }
        Ok(Vec::new())
    })())
}

/// One write, a json array of lines. The answer is the decision's frame, or empty when none opened.
#[no_mangle]
pub extern "C" fn ar_feed(len: usize) -> u32 {
    done((|| {
        let r = state().0.as_mut().ok_or("feed before open")?;
        let v = Json::parse(arg(len)?).map_err(|e| format!("feed: {e}"))?;
        let lines = v.as_array().ok_or("feed: not an array")?;
        let lines = lines.iter().map(|x| x.as_str().ok_or("feed: a line that is no string")).collect::<Result<Vec<&str>, _>>()?;
        let mut frame = Vec::new();
        let adv = r.advance(&lines, &mut frame)?;
        Ok(if adv.decided { frame } else { Vec::new() })
    })())
}

/// The choice sent for the open decision, before the next write.
#[no_mangle]
pub extern "C" fn ar_choose(len: usize) -> u32 {
    done((|| {
        let token = arg(len)?;
        state().0.as_mut().ok_or("choose before open")?.note_choice(token);
        Ok(Vec::new())
    })())
}

/// The trackers' label of what the opponent did in the window before the latest decision, or `null`.
#[no_mangle]
pub extern "C" fn ar_label() -> u32 {
    done((|| {
        let r = state().0.as_ref().ok_or("label before open")?;
        let v = r.version().ok_or("label on a failed reader")?;
        let mut o = String::new();
        match v.trackers(r.side()).and_then(|t| t.label.as_ref()) {
            Some(l) => l.json_into(&mut o),
            None => o.push_str("null"),
        }
        Ok(o.into_bytes())
    })())
}

/// One explicit damage question (`wire::damage`): no battle needed, and none is touched.
#[no_mangle]
pub extern "C" fn ar_damage(len: usize) -> u32 {
    done((|| {
        let v = Json::parse(arg(len)?).map_err(|e| format!("damage: {e}"))?;
        wire::damage(&v, pokesim::trackers::dex()).map(String::into_bytes)
    })())
}

/// The damage and speed numbers of the position read so far (`board::position`), for the sets the caller assumes.
/// A question it cannot answer is `{"error": …}`, never a refusal: the reading is not touched.
#[no_mangle]
pub extern "C" fn ar_calc(len: usize) -> u32 {
    done((|| {
        let answer = (|| {
            let r = state().0.as_ref().ok_or("calc before open")?;
            let v = r.version().ok_or("calc on a failed reader")?;
            let br = &v.stream(r.side()).ok_or("no reading for our side")?.board_reading;
            let q = Json::parse(arg(len)?).map_err(|e| format!("calc: {e}"))?;
            #[allow(static_mut_refs)]
            let (team, ledger) = unsafe { (&TEAM, LEDGER.clone().unwrap_or_default()) };
            board::position(br, team, &q, &ledger, pokesim::trackers::dex())
        })();
        Ok(match answer {
            Ok(s) => s.into_bytes(),
            Err(e) => {
                let mut o = String::from("{\"error\":");
                wire::esc(&e, &mut o);
                o.push('}');
                o.into_bytes()
            }
        })
    })())
}

/// One write for the reader that serves the damage numbers: `{"lines":[…],"sets":{…}?}`. The same reading as `ar_feed`,
/// taken a line at a time so that what each hit did to a Substitute can be followed (`board::note_line`); `sets` are
/// the sets the caller assumes, as for `ar_calc`. The answer is empty: this reader's frames are not used.
#[no_mangle]
pub extern "C" fn ar_feed_calc(len: usize) -> u32 {
    done((|| {
        let v = Json::parse(arg(len)?).map_err(|e| format!("feed: {e}"))?;
        let lines = v.get("lines").and_then(|x| x.as_array()).ok_or("feed: no lines")?;
        let lines = lines.iter().map(|x| x.as_str().ok_or("feed: a line that is no string")).collect::<Result<Vec<&str>, _>>()?;
        let request = v.get("sets").filter(|x| !x.is_null()).map(|_| &v);
        let dex = pokesim::trackers::dex();
        #[allow(static_mut_refs)]
        let (team, ledger) = unsafe { (&TEAM, LEDGER.get_or_insert_with(board::Ledger::default)) };
        let mut pending = [board::Pending::default(); 2];
        let side = state().0.as_ref().ok_or("feed before open")?.side();
        for (i, line) in lines.iter().enumerate() {
            if let Some(br) = state().0.as_ref().and_then(|r| r.version()).and_then(|v| v.stream(side)).map(|s| &s.board_reading) {
                board::note_line(line, br, team, request, ledger, &mut pending, dex);
            }
            // a request must end its write: it goes in with the line before it
            if line.starts_with("|request|") {
                continue;
            }
            let mut write = vec![*line];
            if let Some(next) = lines.get(i + 1).filter(|l| l.starts_with("|request|")) {
                write.push(next);
            }
            let r = state().0.as_mut().ok_or("feed before open")?;
            r.advance(&write, &mut Vec::new())?;
            if let Some(br) = r.version().and_then(|v| v.stream(side)).map(|s| &s.board_reading) {
                board::settle(br, ledger);
            }
        }
        // a write that is a request alone
        if lines.len() == 1 && lines[0].starts_with("|request|") {
            state().0.as_mut().ok_or("feed before open")?.advance(&lines, &mut Vec::new())?;
        }
        Ok(Vec::new())
    })())
}
