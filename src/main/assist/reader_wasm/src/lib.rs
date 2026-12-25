//! One battle's `SideReader` per handle, for the add-on's in-browser backend (`src/main/assist/extension/reader.js`).
//!
//! Strings cross as UTF-8 in this module's memory: the caller writes its argument into `ar_alloc(len)`, and every call
//! leaves its answer at `ar_out_ptr()` / `ar_out_len()`. A call returns 0 (the answer is the result) or 1 (the answer is the
//! refusal's message). A panic traps: the caller treats it as a refusal and drops the whole instance.
use pokesim::json::Json;
use pokesim::side_reader::SideReader;
use pokesim::trackers::clock::ClockConfig;

static mut READER: Option<SideReader> = None;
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
        let _ = pokesim::trackers::dex();
        *state().0 = Some(SideReader::new(side, name, Some(team), ClockConfig::default())?);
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
