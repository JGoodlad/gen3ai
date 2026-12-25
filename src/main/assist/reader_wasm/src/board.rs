//! The position the reader has read, as the damage and speed numbers the panel shows.
//!
//! Everything about the battle comes from the reader's own `BoardReading` (HP, status, stat stages, weather, screens,
//! Spikes, volatiles, the moves and items that were shown): there is no second tracker. What the reading cannot
//! know, the opponent's nature, EVs, and an item or ability not yet shown, comes in from the caller as the sets to
//! assume; every number that leans on one is answered twice, for the first set and as the range over all of them.
use crate::calc::{self, Field, Hits, Kind, Mon, Outcome, St, Wx};
use crate::states;
use crate::wire::{esc, outcome_fields, stats_of};
use pokesim::dex::{to_id, Dex, Type};
use pokesim::json::Json;
use pokesim::present::dex::{effect, Status};
use pokesim::present::mon::{PMon, BOOST_KEYS};
use pokesim::present::BoardReading;
use pokesim::state::{hidden_power_bp, hidden_power_type};
use pokesim::team::PokemonSet;

/// What a side's Substitute has taken since it was made, as far as the lines say. The reading says WHETHER a Substitute
/// is up; it does not hold how much of one is left, because the server never shows it. That is worked out here from
/// each hit it took: the damage that hit could have done, lowest and highest.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubLeft {
    /// The damage it has taken: at least, at most.
    pub taken: (u32, u32),
    /// It took a hit whose damage could not be worked out: only "at least 1 HP left" is known from below.
    pub unknown: bool,
    pub hits: u32,
}

impl SubLeft {
    /// What is left of a Substitute made by a Pokemon with `max` HP: lowest, highest (it stands, so at least 1).
    pub fn left(&self, max: u32) -> (u32, u32) {
        let full = (max / 4).max(1);
        let hi = full.saturating_sub(self.taken.0).max(1);
        let lo = if self.unknown { 1 } else { full.saturating_sub(self.taken.1).max(1) };
        (lo.min(hi), hi)
    }
}

/// Both sides' Substitutes: index 0 ours, 1 theirs. `None`: no ledger (the lines were not followed): a Substitute the
/// reading shows is then taken as anything from 1 HP to whole.
pub type Subs = [Option<SubLeft>; 2];

/// Most assumed sets one Pokemon is answered over (spreads x items x abilities, the likeliest first).
const MAX_SETS: usize = 96;

fn status_of(m: &PMon) -> Option<St> {
    match m.status {
        Some(Status::Brn) => Some(St::Brn),
        Some(Status::Par) => Some(St::Par),
        Some(Status::Psn) => Some(St::Psn),
        Some(Status::Tox) => Some(St::Tox),
        Some(Status::Slp) => Some(St::Slp),
        Some(Status::Frz) => Some(St::Frz),
        _ => None,
    }
}

fn level_of(m: &PMon) -> u8 {
    m.last_details().split(", ").find_map(|p| p.strip_prefix('L').and_then(|n| n.parse().ok())).unwrap_or(100)
}

fn has(m: &PMon, name: &str) -> bool {
    m.effects.iter().any(|(e, _)| effect(*e).name == name)
}

/// The parts of a `Mon` the reading holds for either side: stages, status, volatiles, types.
fn common(m: &PMon, stats: [u16; 6], hp: u32, item: String, ability: String) -> Result<Mon, String> {
    let at = |k: &str| m.boosts[BOOST_KEYS.iter().position(|b| *b == k).expect("a boost key")] as i8;
    let types = m.types().iter().map(|t| Type::from_name(t).ok_or(format!("unknown type {t}"))).collect::<Result<Vec<_>, _>>()?;
    Ok(Mon {
        species: to_id(&m.species),
        level: level_of(m),
        stats,
        hp,
        types,
        item,
        ability,
        status: status_of(m),
        boosts: [at("atk"), at("def"), at("spa"), at("spd"), at("spe"), at("accuracy"), at("evasion")],
        flash_fire: has(m, "FLASH_FIRE"),
        charge: has(m, "CHARGE"),
        minimize: has(m, "MINIMIZE"),
        foresight: has(m, "FORESIGHT"),
        focus_energy: has(m, "FOCUS_ENERGY"),
        defense_curl: has(m, "DEFENSE_CURL"),
        mud_sport: has(m, "MUD_SPORT"),
        water_sport: has(m, "WATER_SPORT"),
        transformed: m.transformed(),
        stockpile: (1..=3u8).rev().find(|n| has(m, &format!("STOCKPILE{n}"))).unwrap_or(has(m, "STOCKPILE") as u8),
        happiness: 255,
        happiness_known: true,
        hp_low: None,
        substitute: None,
        hidden_power: None,
    })
}

fn item_id(m: &PMon) -> Option<String> {
    match m.item.as_deref() {
        Some("unknown_item") => None,
        Some(i) => Some(to_id(i)),
        None => Some(String::new()),
    }
}

/// One of our own Pokemon: its stats are the request's, its IVs the team's we sent.
fn ours(m: &PMon, team: &[PokemonSet]) -> Result<Mon, String> {
    let mut stats = [0u16; 6];
    stats[0] = m.max_hp() as u16;
    for (i, s) in stats.iter_mut().enumerate().skip(1) {
        *s = m.stats[i].ok_or("one of our Pokemon without its stats")? as u16;
    }
    let mut mon = common(m, stats, m.current_hp(), item_id(m).unwrap_or_default(), m.ability().map(to_id).unwrap_or_default())?;
    if let Some(set) = team.iter().find(|s| to_id(&s.species) == mon.species) {
        mon.happiness = set.happiness;
        mon.hidden_power = Type::from_name(hidden_power_type(&set.ivs)).map(|t| (t, hidden_power_bp(&set.ivs) as u16));
    }
    Ok(mon)
}

/// What the caller assumes about one opposing species.
struct Assumed {
    /// (nature, EVs, weight), the first the default.
    spreads: Vec<(String, [u16; 6], f64)>,
    ivs: [u8; 6],
    items: Vec<String>,
    abilities: Vec<String>,
    /// Where the default came from: "assumed" or "edited".
    src: [String; 3],
    happiness: u8,
}

fn assumed(v: Option<&Json>) -> Result<Assumed, String> {
    let v = v.ok_or("no set to assume for an opposing Pokemon")?;
    let nums = |x: &Json, what: &str| -> Result<[u16; 6], String> {
        let a = x.as_array().filter(|a| a.len() == 6).ok_or(format!("{what}: six numbers"))?;
        let mut o = [0u16; 6];
        for (o, x) in o.iter_mut().zip(a) {
            *o = x.as_f64().ok_or(format!("{what}: a number"))? as u16;
        }
        Ok(o)
    };
    let mut spreads = Vec::new();
    for s in v.get("spreads").and_then(|x| x.as_array()).ok_or("a set without spreads")? {
        spreads.push((s.str_at("nature").ok_or("a spread without a nature")?.to_string(), nums(s.get("evs").ok_or("a spread without EVs")?, "evs")?, s.f64_or("w", 0.0)));
    }
    if spreads.is_empty() {
        return Err("a set without spreads".into());
    }
    let ids = |k: &str| -> Vec<String> { v.get(k).and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str()).map(to_id).collect()).unwrap_or_default() };
    let mut ivs = [31u8; 6];
    if let Some(x) = v.get("ivs").filter(|x| !x.is_null()) {
        for (o, n) in ivs.iter_mut().zip(nums(x, "ivs")?) {
            *o = n.min(31) as u8;
        }
    }
    let src = v.get("src");
    let s = |k: &str| src.and_then(|x| x.str_at(k)).unwrap_or("assumed").to_string();
    Ok(Assumed { spreads, ivs, items: ids("items"), abilities: ids("abilities"), src: [s("spread"), s("item"), s("ability")], happiness: v.int_or("happiness", 255).clamp(0, 255) as u8 })
}

/// The highest HP that shows as `pct` percent of `max` (Showdown rounds up, and shows 99 for anything short of full).
fn hp_from_percent(pct: u32, max: u32) -> u32 {
    if pct >= 100 {
        return max;
    }
    (max * pct / 100).min(max.saturating_sub(1)).max((pct > 0) as u32)
}

/// One opposing Pokemon under each set to consider: the default first.
struct Theirs {
    sets: Vec<(Mon, f64)>,
    /// spread, item, ability: "known", "assumed" or "edited".
    src: [String; 3],
    nature: String,
    evs: [u16; 6],
}

fn theirs(m: &PMon, a: &Assumed, dex: &Dex) -> Result<Theirs, String> {
    let known_item = if m.item_public { item_id(m) } else { None };
    // shown by a line, or the only one its species can have (the reading fills that in by itself)
    let known_ability = m.ability().map(to_id);
    let items: Vec<String> = match &known_item {
        Some(i) => vec![i.clone()],
        None if a.items.is_empty() => vec![String::new()],
        None => a.items.clone(),
    };
    let abilities: Vec<String> = match &known_ability {
        Some(x) => vec![x.clone()],
        None if a.abilities.is_empty() => vec![String::new()],
        None => a.abilities.clone(),
    };
    let level = level_of(m);
    let pct = if m.max_hp() == 0 { 0 } else { (m.current_hp() * 100).div_ceil(m.max_hp()) };
    let mut sets = Vec::new();
    'all: for item in &items {
        for ability in &abilities {
            for (nature, evs, w) in &a.spreads {
                let stats = stats_of(&m.species, level, nature, *evs, a.ivs, dex)?;
                let mut mon = common(m, stats, hp_from_percent(pct, stats[0] as u32), item.clone(), ability.clone())?;
                mon.happiness = a.happiness;
                mon.happiness_known = false;
                // the lowest HP that still shows as this percent (the bar rounds up)
                let low = if pct >= 100 { mon.hp } else { ((stats[0] as u32 * pct.saturating_sub(1)) / 100 + 1).min(mon.hp) };
                mon.hp_low = (low < mon.hp).then_some(low);
                if a.ivs != [31; 6] {
                    mon.hidden_power = Type::from_name(hidden_power_type(&a.ivs)).map(|t| (t, hidden_power_bp(&a.ivs) as u16));
                }
                sets.push((mon, *w));
                if sets.len() >= MAX_SETS {
                    break 'all;
                }
            }
        }
    }
    let src = [a.src[0].clone(), if known_item.is_some() { "known".into() } else { a.src[1].clone() }, if known_ability.is_some() { "known".into() } else { a.src[2].clone() }];
    Ok(Theirs { sets, src, nature: a.spreads[0].0.clone(), evs: a.spreads[0].1 })
}

// ------------------------------------------------------------------------------------------------ one move, as numbers
/// (lowest, highest) damage of one use without a crit, and the same with every hit a crit.
fn span(out: &Outcome) -> Option<((u32, u32), Option<(u32, u32)>)> {
    match &out.kind {
        Kind::Damage(d) => {
            let (lo, hi) = match d.hits {
                Hits::One => (1, 1),
                Hits::Fixed(n) => (n as u32, n as u32),
                Hits::TwoToFive => (2, 5),
            };
            let of = |r: &[u16; 16]| (r[15] as u32 * lo, r[0] as u32 * hi);
            Some((of(&d.rolls), d.crit_rolls.as_ref().map(of)))
        }
        Kind::Fixed(n) => Some(((*n, *n), None)),
        Kind::FixedRange(v) => Some(((*v.iter().min()?, *v.iter().max()?), None)),
        _ => None,
    }
}

/// The chance one use (or two) takes `hp`, given that it hits and is not a crit: through the target's Substitute when
/// one is up (taken at the most that can be left of it, so the chance is a floor).
fn ko(out: &Outcome, hp: u32, uses: u32) -> Option<f64> {
    match &out.kind {
        Kind::Immune(_) | Kind::Fails(_) | Kind::Status | Kind::Blocked(_) => Some(0.0),
        Kind::NotCalculated(_) => None,
        kind => {
            let (vals, hits) = calc::per_hit(kind, hp)?;
            let spare = out.notes.iter().any(|n| n.starts_with("always leaves 1 HP"));
            Some(calc::ko_chance_of(&vals, &hits, hp, uses, out.sub.map(|s| s.1).unwrap_or(0), spare))
        }
    }
}

fn pct(n: u32, max: u32) -> f64 {
    if max == 0 {
        0.0
    } else {
        (n as f64 * 1000.0 / max as f64).round() / 10.0
    }
}

fn pair(a: f64, b: f64) -> String {
    format!("[{a},{b}]")
}

/// One move, answered: its JSON fields (no braces), the most it can do to the default pairing in percent of full HP
/// (-1: nothing), the percent range and the one-use KO range over every pairing in `all`.
struct Answer {
    fields: String,
    worst: f64,
    pct: Option<(f64, f64)>,
    ko_one: (f64, f64),
    kind: &'static str,
    eff: f64,
    line: Option<String>,
}

/// One move's line: the default pairing's outcome, and the range over every pairing in `all`.
/// `hp_exact`: the target's HP is known to the point (ours, or theirs at full HP); otherwise it is the highest HP its
/// percent bar allows, so a KO chance is "at least" the one given.
fn answer(id: &str, src: &str, dex: &Dex, all: &[(&Mon, &Mon)], hp_exact: bool, field_of: &dyn Fn(&Mon, &Mon) -> Field) -> Answer {
    let mut o = String::new();
    let (att, def) = all[0];
    let out = calc::damage(att, def, id, &field_of(att, def), dex);
    o.push_str("\"id\":");
    esc(&calc::move_key(id), &mut o);
    o.push_str(",\"name\":");
    let key = calc::move_key(id);
    let name = dex.moves(&key).map(|m| m.display_name().to_string()).unwrap_or(key.clone());
    let typed = match (&out.kind, key.starts_with("hiddenpower")) {
        (Kind::Damage(d), true) => d.move_type.map(|t| format!("{name} {}", crate::wire::type_name(t))),
        _ => None,
    };
    esc(&typed.unwrap_or(name), &mut o);
    o.push_str(",\"src\":");
    esc(src, &mut o);
    o.push_str(&format!(",\"priority\":{},", dex.moves(&key).map(|m| m.priority).unwrap_or(0)));
    outcome_fields(&out, &mut o);
    let max = def.max_hp();
    let mut worst = -1.0;
    let mut line = None;
    if let Some(((lo, hi), crit)) = span(&out) {
        worst = pct(hi, max);
        line = Some(pair(pct(lo, max), pct(hi, max)));
        o.push_str(&format!(",\"dmg\":[{lo},{hi}],\"pct\":{}", pair(pct(lo, max), pct(hi, max))));
        if let Some((cl, ch)) = crit {
            o.push_str(&format!(",\"crit_pct\":{}", pair(pct(cl, max), pct(ch, max))));
        }
    }
    if matches!(out.kind, Kind::Ohko) {
        worst = 100.0;
    }
    // a KO chance through a Substitute rests on what is left of it: a floor unless that is known to the point
    let hp_exact = hp_exact && out.sub.map(|(lo, hi)| lo == hi).unwrap_or(true);
    o.push_str(&format!(",\"hp\":{},\"max_hp\":{max},\"hp_exact\":{hp_exact}", def.hp));
    if let (Some((lo, hi)), Some((vals, hits))) = (out.sub, calc::per_hit(&out.kind, def.hp)) {
        // one use against the most and the least that can be left of it: the chance it breaks, and what stays if it holds
        let (least, left_hi) = calc::sub_after(&vals, &hits, def.hp, hi);
        let (most, left_lo) = calc::sub_after(&vals, &hits, def.hp, lo);
        let left = match (left_lo, left_hi) {
            (Some(a), Some(b)) => format!("[{},{}]", a.0.min(b.0), a.1.max(b.1)),
            (Some(a), None) | (None, Some(a)) => format!("[{},{}]", a.0, a.1),
            (None, None) => "null".to_string(),
        };
        o.push_str(&format!(",\"sub\":{{\"hp\":[{lo},{hi}],\"full\":{},\"breaks\":{},\"left\":{left}}}", (max / 4).max(1), pair(least, most)));
    }
    let mut ko_one = (0.0, 0.0);
    if let Some(one) = ko(&out, def.hp, 1) {
        ko_one = (one, one);
        o.push_str(&format!(",\"ko\":{{\"one\":{one}"));
        if let Some(two) = ko(&out, def.hp, 2) {
            o.push_str(&format!(",\"two\":{two}"));
        }
        if let Kind::Damage(d) = &out.kind {
            if let (Some(c), Hits::One) = (&d.crit_rolls, &d.hits) {
                o.push_str(&format!(",\"crit\":{}", calc::ko_chance_of(&c.map(|r| r as u32), &d.hits, def.hp, 1, out.sub.map(|s| s.1).unwrap_or(0), false)));
            }
        }
        o.push('}');
    }
    let mut range = None;
    if all.len() > 1 {
        let (mut lo, mut hi, mut klo, mut khi, mut n, mut none) = (f64::MAX, 0.0f64, 1.0f64, 0.0f64, 0, 0);
        for (a, d) in all {
            let x = calc::damage(a, d, id, &field_of(a, d), dex);
            n += 1;
            match span(&x) {
                Some(((l, h), _)) => {
                    lo = lo.min(pct(l, d.max_hp()));
                    hi = hi.max(pct(h, d.max_hp()));
                }
                None => {
                    none += 1;
                    if !matches!(x.kind, Kind::NotCalculated(_)) {
                        lo = 0.0;
                    }
                }
            }
            if let Some(k) = ko(&x, d.hp, 1) {
                klo = klo.min(k);
                khi = khi.max(k);
            }
        }
        if lo <= hi {
            o.push_str(&format!(",\"range\":{{\"pct\":{},\"ko_one\":{},\"sets\":{n},\"no_damage\":{none}}}", pair(lo, hi), pair(klo, khi)));
            range = Some((lo, hi));
            ko_one = (klo, khi);
        }
    }
    let kind = match &out.kind {
        Kind::Damage(_) => "damage",
        Kind::Immune(_) => "immune",
        Kind::Fails(_) => "fails",
        Kind::NotCalculated(_) => "not_calculated",
        Kind::Status => "status",
        Kind::Blocked(_) => "blocked",
        _ => "fixed",
    };
    let eff = match &out.kind {
        Kind::Damage(d) => d.effectiveness,
        Kind::Immune(_) => 0.0,
        _ => 1.0,
    };
    let pct = range.or(span(&out).map(|((l, h), _)| (pct(l, max), pct(h, max))));
    Answer { fields: o, worst, pct, ko_one, kind, eff, line }
}

fn move_json(id: &str, src: &str, dex: &Dex, all: &[(&Mon, &Mon)], hp_exact: bool, field_of: &dyn Fn(&Mon, &Mon) -> Field, o: &mut String) {
    o.push('{');
    o.push_str(&answer(id, src, dex, all, hp_exact, field_of).fields);
    o.push('}');
}

/// An opponent's Hidden Power. Its type is never shown, so it is answered for every type the caller gives a real chance
/// (`types`: (type name, probability)): the move's own line is the type that does the MOST to this target, and
/// `types` lists each one, the worst first, with `types_range` over all of them and every set.
fn hidden_power_json(types: &[(String, f64)], src: &str, dex: &Dex, all: &[(&Mon, &Mon)], hp_exact: bool, field_of: &dyn Fn(&Mon, &Mon) -> Field, o: &mut String) {
    let mut answers: Vec<(String, f64, Answer)> = Vec::new();
    for (t, p) in types {
        let Some(ty) = Type::from_name(t) else { continue };
        let name = crate::wire::type_name(ty);
        let a = answer(&format!("hiddenpower{}", name.to_ascii_lowercase()), src, dex, all, hp_exact, field_of);
        answers.push((name, *p, a));
    }
    if answers.is_empty() {
        move_json("hiddenpower", src, dex, all, hp_exact, field_of, o);
        return;
    }
    // the worst for this target first; between equals, the likelier
    answers.sort_by(|x, y| y.2.worst.partial_cmp(&x.2.worst).unwrap_or(std::cmp::Ordering::Equal).then(y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal)));
    let (mut lo, mut hi, mut klo, mut khi) = (f64::MAX, 0.0f64, 1.0f64, 0.0f64);
    for (_, _, a) in &answers {
        match a.pct {
            Some((l, h)) => {
                lo = lo.min(l);
                hi = hi.max(h);
            }
            None => lo = 0.0,
        }
        klo = klo.min(a.ko_one.0);
        khi = khi.max(a.ko_one.1);
    }
    o.push('{');
    o.push_str(&answers[0].2.fields);
    o.push_str(",\"types\":[");
    for (i, (name, p, a)) in answers.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str("{\"type\":");
        esc(name, o);
        o.push_str(&format!(",\"p\":{p},\"kind\":\"{}\",\"eff\":{},\"pct\":{},\"ko_one\":{}}}", a.kind, a.eff, a.line.clone().unwrap_or("null".into()), pair(a.ko_one.0, a.ko_one.1)));
    }
    o.push_str(&format!("],\"types_range\":{{\"pct\":{},\"ko_one\":{}}}}}", pair(if lo <= hi { lo } else { 0.0 }, hi), pair(klo, khi)));
}

// ------------------------------------------------------------------------------------------------ the whole position
fn boosts_json(m: &Mon, o: &mut String) {
    o.push('{');
    let mut first = true;
    for (k, v) in crate::wire::BOOSTS.iter().zip(m.boosts) {
        if v != 0 {
            if !first {
                o.push(',');
            }
            first = false;
            o.push_str(&format!("\"{k}\":{v}"));
        }
    }
    o.push('}');
}

/// `,"sub":[lo,hi,full]` for a Substitute that is up, and `,"said":[…]`: the temporary states the panel states in words.
fn said_json(p: &PMon, m: &Mon, o: &mut String) {
    if let Some((lo, hi)) = m.substitute {
        o.push_str(&format!(",\"sub\":[{lo},{hi},{}]", (m.max_hp() / 4).max(1)));
    }
    o.push_str(",\"said\":[");
    let lines = if p.active && !p.fainted() { states::said(p) } else { Vec::new() };
    for (i, t) in lines.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        esc(t, o);
    }
    o.push(']');
}

fn named(dex_name: Option<&str>, id: &str, src: &str, o: &mut String) {
    o.push_str("{\"id\":");
    esc(id, o);
    o.push_str(",\"name\":");
    esc(dex_name.unwrap_or(if id.is_empty() { "none" } else { id }), o);
    o.push_str(",\"src\":");
    esc(src, o);
    o.push('}');
}

/// Spikes on a side, as the damage a grounded Pokemon of `max` HP takes coming in (`3, 4, 6 / 24`).
fn spikes(layers: u32, m: &Mon) -> u32 {
    if layers == 0 || m.types.contains(&Type::Flying) || m.ability == "levitate" {
        return 0;
    }
    [0, 3, 4, 6][layers.min(3) as usize] * m.max_hp() / 24
}

fn side(br: &BoardReading, i: usize, name: &str) -> u32 {
    br.side_conditions[i].iter().find(|(n, _)| *n == name).map(|(_, v)| *v).unwrap_or(0)
}

/// `request`: `{"sets":{species id: {spreads:[{nature,evs,w}],items:[ids],abilities:[ids],ivs?,src?}},"moves":{species id:[ids]},
/// "hp_types":{species id:[[type, probability]]}}`.
pub fn position(br: &BoardReading, team: &[PokemonSet], request: &Json, subs: &Subs, dex: &Dex) -> Result<String, String> {
    let weather = br.weather.id.as_deref().and_then(Wx::of);
    // the screens of the side being hit: index 0 is ours
    let field_for = |defender_is_ours: bool| -> Field {
        let i = if defender_is_ours { 0 } else { 1 };
        Field { weather, reflect: side(br, i, "REFLECT") > 0, light_screen: side(br, i, "LIGHT_SCREEN") > 0 }
    };
    // a Substitute the reading shows on a Pokemon that is out: what is left of it, from the ledger (none: 1 HP to whole)
    let behind = |m: &PMon, i: usize, max: u32| -> Option<(u32, u32)> { (m.active && has(m, "SUBSTITUTE")).then(|| subs[i].unwrap_or(SubLeft { unknown: true, ..SubLeft::default() }).left(max)) };
    let mut us: Vec<(String, &PMon, Mon)> = Vec::new();
    for (key, m) in &br.team {
        let mut mon = ours(m, team)?;
        mon.substitute = behind(m, 0, mon.max_hp());
        us.push((key.clone(), m, mon));
    }
    let mut them: Vec<(&PMon, Theirs)> = Vec::new();
    for (_, m) in &br.opp {
        let a = assumed(request.get("sets").and_then(|s| s.get(&to_id(&m.species))))?;
        let mut t = theirs(m, &a, dex)?;
        for (mon, _) in t.sets.iter_mut() {
            mon.substitute = behind(m, 1, mon.max_hp());
        }
        them.push((m, t));
    }
    let our_active = us.iter().find(|(_, p, _)| p.active && !p.fainted());
    let their_active = them.iter().find(|(p, _)| p.active && !p.fainted());

    let mut o = format!("{{\"turn\":{},\"weather\":", br.turn);
    match weather {
        Some(w) => esc(w.id(), &mut o),
        None => o.push_str("null"),
    }
    let layers = [side(br, 0, "SPIKES"), side(br, 1, "SPIKES")];
    o.push_str(&format!(",\"spikes\":[{},{}]", layers[0], layers[1]));
    o.push_str(&format!(",\"screens\":{{\"ours\":[{},{}],\"theirs\":[{},{}]}}", side(br, 0, "REFLECT") > 0, side(br, 0, "LIGHT_SCREEN") > 0, side(br, 1, "REFLECT") > 0, side(br, 1, "LIGHT_SCREEN") > 0));

    o.push_str(",\"us\":[");
    for (i, (key, p, m)) in us.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str("{\"key\":");
        esc(key, &mut o);
        o.push_str(",\"id\":");
        esc(&m.species, &mut o);
        o.push_str(",\"species\":");
        esc(dex.species(&m.species).map(|s| s.name.as_str()).unwrap_or(&m.species), &mut o);
        o.push_str(&format!(",\"active\":{},\"fainted\":{},\"hp\":[{},{}],\"status\":", p.active, p.fainted(), m.hp, m.max_hp()));
        match m.status {
            Some(s) => esc(s.id(), &mut o),
            None => o.push_str("null"),
        }
        o.push_str(&format!(",\"spikes\":{},\"boosts\":", if p.active { 0 } else { spikes(layers[0], m) }));
        boosts_json(m, &mut o);
        said_json(p, m, &mut o);
        o.push('}');
    }
    o.push_str("],\"them\":[");
    for (i, (p, t)) in them.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let m = &t.sets[0].0;
        o.push_str("{\"id\":");
        esc(&m.species, &mut o);
        o.push_str(",\"species\":");
        esc(dex.species(&m.species).map(|s| s.name.as_str()).unwrap_or(&m.species), &mut o);
        let shown = if p.max_hp() == 0 { 0 } else { (p.current_hp() * 100).div_ceil(p.max_hp()) };
        o.push_str(&format!(",\"active\":{},\"fainted\":{},\"hp_pct\":{shown},\"hp\":[{},{}],\"level\":{},\"status\":", p.active, p.fainted(), m.hp, m.max_hp(), m.level));
        match m.status {
            Some(s) => esc(s.id(), &mut o),
            None => o.push_str("null"),
        }
        o.push_str(",\"boosts\":");
        boosts_json(m, &mut o);
        o.push_str(",\"item\":");
        named(dex.item(&m.item).map(|x| x.name.as_str()), &m.item, &t.src[1], &mut o);
        o.push_str(",\"ability\":");
        named(dex.ability(&m.ability).map(|x| x.name.as_str()), &m.ability, &t.src[2], &mut o);
        o.push_str(",\"spread\":{\"nature\":");
        esc(&t.nature, &mut o);
        o.push_str(&format!(",\"evs\":[{}],\"src\":", t.evs.map(|e| e.to_string()).join(",")));
        esc(&t.src[0], &mut o);
        o.push_str(&format!("}},\"stats\":[{}],\"sets\":{}", m.stats.map(|s| s.to_string()).join(","), t.sets.len()));
        said_json(p, m, &mut o);
        o.push('}');
    }
    o.push_str("],\"out\":[");
    // ---- our active's moves into each of theirs that is seen and standing
    if let Some((_, p, me)) = our_active {
        let mut first = true;
        let mut order: Vec<&(&PMon, Theirs)> = them.iter().filter(|(q, _)| !q.fainted()).collect();
        order.sort_by_key(|(q, _)| !q.active);
        for (q, t) in order {
            if !first {
                o.push(',');
            }
            first = false;
            o.push_str("{\"to\":");
            esc(&t.sets[0].0.species, &mut o);
            o.push_str(&format!(",\"active\":{},\"moves\":[", q.active));
            // one of theirs that is not out has no stages and no volatiles once it comes in
            let all: Vec<(&Mon, &Mon)> = t.sets.iter().map(|(d, _)| (me, d)).collect();
            for (i, (_, mv)) in p.moves.base_moves().iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                // their HP is a percent bar: exact only at full HP
                move_json(&mv.id, "ours", dex, &all, q.current_hp() >= q.max_hp(), &|_, _| field_for(false), &mut o);
            }
            o.push_str("]}");
        }
    }
    o.push_str("],\"in\":[");
    // ---- their active's moves, shown and likely, into our active and into each of ours that could come in
    if let Some((q, t)) = their_active {
        let mut ids: Vec<(String, &str)> = q.moves.base_moves().iter().filter(|(_, m)| m.seen).map(|(_, m)| (calc::move_key(&m.id), "seen")).collect();
        if let Some(likely) = request.get("moves").and_then(|m| m.get(&t.sets[0].0.species)).and_then(|x| x.as_array()) {
            for x in likely.iter().filter_map(|x| x.as_str()) {
                let k = calc::move_key(x);
                let bare = |s: &str| if s.starts_with("hiddenpower") { "hiddenpower".to_string() } else { s.to_string() };
                match ids.iter().position(|(have, _)| bare(have) == bare(&k)) {
                    // a Hidden Power that was shown, with the type the caller believes
                    Some(at) if ids[at].0 == "hiddenpower" && k != "hiddenpower" => ids[at].0 = k,
                    Some(_) => {}
                    None => ids.push((k, "likely")),
                }
            }
        }
        // their Hidden Power's possible types, when the caller gave them: then a believed type is not taken as known
        let hp_types: Vec<(String, f64)> = request
            .get("hp_types")
            .and_then(|m| m.get(&t.sets[0].0.species))
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|e| e.as_array()).filter_map(|e| Some((e.first()?.as_str()?.to_string(), e.get(1)?.as_f64()?))).collect())
            .unwrap_or_default();
        if !hp_types.is_empty() && t.sets[0].0.hidden_power.is_none() {
            for (k, _) in ids.iter_mut() {
                if k.starts_with("hiddenpower") {
                    *k = "hiddenpower".to_string();
                }
            }
            ids.dedup_by(|a, b| a.0 == "hiddenpower" && b.0 == "hiddenpower");
        }
        let mut first = true;
        let mut order: Vec<&(String, &PMon, Mon)> = us.iter().filter(|(_, p, _)| !p.fainted()).collect();
        order.sort_by_key(|(_, p, _)| !p.active);
        for (key, p, m) in order {
            if !first {
                o.push(',');
            }
            first = false;
            let mut target = m.clone();
            let hurt = if p.active { 0 } else { spikes(layers[0], m) };
            target.hp = target.hp.saturating_sub(hurt);
            o.push_str("{\"to\":");
            esc(key, &mut o);
            o.push_str(&format!(",\"active\":{},\"spikes\":{hurt},\"moves\":[", p.active));
            let all: Vec<(&Mon, &Mon)> = t.sets.iter().map(|(a, _)| (a, &target)).collect();
            for (i, (id, src)) in ids.iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                if id.starts_with("hiddenpower") && !hp_types.is_empty() {
                    hidden_power_json(&hp_types, src, dex, &all, true, &|_, _| field_for(true), &mut o);
                } else {
                    move_json(id, src, dex, &all, true, &|_, _| field_for(true), &mut o);
                }
            }
            o.push_str("]}");
        }
    }
    o.push_str("],\"speed\":");
    match (our_active, their_active) {
        (Some((_, _, me)), Some((_, t))) => {
            let f = field_for(false);
            let mine = calc::speed(me, &t.sets[0].0, &f, dex);
            let dflt = calc::speed(&t.sets[0].0, me, &f, dex);
            let (mut lo, mut hi, mut faster, mut tie, mut total) = (u32::MAX, 0u32, 0.0, 0.0, 0.0);
            for (m, w) in &t.sets {
                let s = calc::speed(m, me, &f, dex);
                lo = lo.min(s);
                hi = hi.max(s);
                total += w;
                if s > mine {
                    faster += w;
                } else if s == mine {
                    tie += w;
                }
            }
            // the slowest and the fastest this species can be at all: no EVs with a hindering nature, 252 with a helping one
            let bound = |nature: &str, ev: u16| -> Result<u32, String> {
                let mut m = t.sets[0].0.clone();
                m.stats = stats_of(&m.species, m.level, nature, [0, 0, 0, 0, 0, ev], [31; 6], dex)?;
                Ok(calc::speed(&m, me, &f, dex))
            };
            let st = |m: &Mon| m.status == Some(St::Par);
            o.push_str(&format!(
                "{{\"ours\":{mine},\"theirs\":{dflt},\"likely\":[{lo},{hi}],\"possible\":[{},{}],\"p_faster\":{},\"p_tie\":{},\"weighted\":{},\"our_stage\":{},\"their_stage\":{},\"our_par\":{},\"their_par\":{},\"quick_claw\":[{},{}]}}",
                bound("brave", 0)?,
                bound("timid", 252)?,
                if total > 0.0 { faster / total } else { (dflt > mine) as u8 as f64 },
                if total > 0.0 { tie / total } else { (dflt == mine) as u8 as f64 },
                total > 0.0,
                me.boosts[4],
                t.sets[0].0.boosts[4],
                st(me),
                st(&t.sets[0].0),
                me.item == "quickclaw",
                t.sets.iter().any(|(m, _)| m.item == "quickclaw"),
            ));
        }
        _ => o.push_str("null"),
    }
    o.push('}');
    Ok(o)
}

// ------------------------------------------------------------------------------------------------ the Substitute's ledger
/// What is waiting on a side's Substitute: the move that is in the air at it, as the damage one of its hits can do.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pending {
    /// (least, most) without a crit, and with one; `None`: the damage could not be worked out.
    rolls: Option<((u32, u32), (u32, u32))>,
    crit: bool,
    live: bool,
}

fn side_of(br: &BoardReading, ident: &str) -> Option<usize> {
    let ours = if br.role == 0 { "p1" } else { "p2" };
    match ident.get(..2) {
        Some(p) if p == ours => Some(0),
        Some("p1") | Some("p2") => Some(1),
        _ => None,
    }
}

/// The damage one hit of `name`, used by side `from`'s active Pokemon, can do to the other side's: (least, most) without
/// a crit and with one. The Substitute itself is left out: this is what lands ON it.
fn one_hit(br: &BoardReading, team: &[PokemonSet], request: Option<&Json>, from: usize, name: &str, dex: &Dex) -> Option<((u32, u32), (u32, u32))> {
    let request = request?;
    let mine = br.team.iter().map(|(_, m)| m).find(|m| m.active && !m.fainted())?;
    let foe = br.opp.iter().map(|(_, m)| m).find(|m| m.active && !m.fainted())?;
    let me = ours(mine, team).ok()?;
    let a = assumed(request.get("sets").and_then(|s| s.get(&to_id(&foe.species)))).ok()?;
    let them = theirs(foe, &a, dex).ok()?.sets.into_iter().next()?.0;
    let weather = br.weather.id.as_deref().and_then(Wx::of);
    let (att, def, def_side) = if from == 0 { (&me, &them, 1) } else { (&them, &me, 0) };
    let field = Field { weather, reflect: side(br, def_side, "REFLECT") > 0, light_screen: side(br, def_side, "LIGHT_SCREEN") > 0 };
    // a Hidden Power of theirs whose type is not known cannot be put a number on
    let out = calc::damage(att, def, name, &field, dex);
    let (vals, _) = calc::per_hit(&out.kind, def.hp)?;
    let plain = (*vals.iter().min()?, *vals.iter().max()?);
    let crit = match &out.kind {
        Kind::Damage(d) => d.crit_rolls.map(|c| (c[15] as u32, c[0] as u32)).unwrap_or(plain),
        _ => plain,
    };
    Some((plain, crit))
}

/// One battle line, seen BEFORE the reader takes it: what it means for the Substitutes' ledger. `request`: the sets the
/// caller assumes (as for `position`), without which a hit's damage is unknown.
pub fn note_line(line: &str, br: &BoardReading, team: &[PokemonSet], request: Option<&Json>, subs: &mut Subs, pending: &mut [Pending; 2], dex: &Dex) {
    let p: Vec<&str> = line.split('|').collect();
    let (Some(kw), Some(who)) = (p.get(1), p.get(2)) else { return };
    match *kw {
        "move" => {
            *pending = [Pending::default(); 2];
            let (Some(from), Some(to)) = (side_of(br, who), p.get(4).and_then(|t| side_of(br, t))) else { return };
            if from != to && subs[to].is_some() {
                pending[to] = Pending { rolls: one_hit(br, team, request, from, p.get(3).unwrap_or(&""), dex), crit: false, live: true };
            }
        }
        "-crit" => {
            if let Some(i) = side_of(br, who) {
                pending[i].crit = true;
            }
        }
        "-start" if p.get(3).map(|x| x.trim_start_matches("move: ")) == Some("Substitute") => {
            if let Some(i) = side_of(br, who) {
                subs[i] = Some(SubLeft::default());
            }
        }
        "-end" if p.get(3).map(|x| x.trim_start_matches("move: ")) == Some("Substitute") => {
            if let Some(i) = side_of(br, who) {
                subs[i] = None;
                pending[i].crit = false;
            }
        }
        "-activate" if p.get(3).map(|x| x.trim_start_matches("move: ")) == Some("Substitute") && p.get(4) == Some(&"[damage]") => {
            // it took a hit and stands: by that hit's least and most
            let Some(i) = side_of(br, who) else { return };
            let Some(sub) = subs[i].as_mut() else { return };
            sub.hits += 1;
            match (pending[i].live, pending[i].rolls) {
                (true, Some((plain, crit))) => {
                    let (lo, hi) = if pending[i].crit { crit } else { plain };
                    sub.taken = (sub.taken.0 + lo, sub.taken.1 + hi);
                }
                _ => sub.unknown = true,
            }
            pending[i].crit = false;
        }
        _ => {}
    }
}

/// After the reader took a line: the reading is the authority on WHETHER a Substitute is up (a switch drops it, a
/// Baton Pass carries it).
pub fn settle_subs(br: &BoardReading, subs: &mut Subs) {
    for (i, mons) in [&br.team, &br.opp].iter().enumerate() {
        let up = mons.iter().any(|(_, m)| m.active && !m.fainted() && has(m, "SUBSTITUTE"));
        match (up, subs[i]) {
            (false, Some(_)) => subs[i] = None,
            // one the ledger did not see being made (the lines began after it): anything from 1 HP to whole
            (true, None) => subs[i] = Some(SubLeft { unknown: true, ..SubLeft::default() }),
            _ => {}
        }
    }
}
