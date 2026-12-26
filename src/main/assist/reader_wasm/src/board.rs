//! The position the reader has read, as the damage and speed numbers the panel shows.
//!
//! Everything about the battle comes from the reader's own `BoardReading` (HP, status, stat stages, weather, screens,
//! Spikes, volatiles, the moves and items that were shown): there is no second tracker. What the reading cannot
//! know, the opponent's nature, EVs, and an item or ability not yet shown, comes in from the caller as the sets to
//! assume; every number that leans on one is answered twice, for the first set and as the range over all of them.
use crate::calc::{self, Field, Hits, Kind, Mon, Outcome, St, Wx};
use crate::rules;
use crate::states;
use crate::wire::{esc, outcome_fields, stats_of};
use pokesim::dex::{to_id, Dex, Type};
use pokesim::json::Json;
use pokesim::present::dex::{effect, Status};
use pokesim::present::legal::legal_actions;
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

/// What the lines say and the reading does not keep, followed as they pass (`note_line`). Index 0 is our side.
#[derive(Clone, Debug, Default)]
pub struct Ledger {
    pub subs: Subs,
    /// The Pokemon whose sleep is their own Rest's (by the name in their identity): Sleep Clause does not count them.
    pub rest: [Vec<String>; 2],
    /// The move a Disable is on (the reading holds that one is up, not which move).
    pub disabled: [Option<String>; 2],
    /// The move an Encore holds its target to: the one it had used last when the Encore began.
    pub encored: [Option<String>; 2],
    /// Their Pokemon that is PROVEN to hold ours in by its ability (its name): our request said "maybe trapped", a switch
    /// was refused, and the request came again as "trapped". The server forgets this at the next turn (its request says
    /// "maybe" again); the Pokemon's ability does not change, so it stands until that Pokemon leaves the field.
    pub holder: Option<String>,
    /// The active Pokemon of each side (its name) and the different moves it has used BY ITS OWN CHOICE since it came
    /// in (a move another move called, and Struggle, are not its choice). Two different ones rule a Choice Band out:
    /// a holder is held to its first. This is only the panel's view of the position; the network's row is not made
    /// from it.
    pub stay: [(String, Vec<String>); 2],
}

/// The reading's names for the temporary states `rules.rs` asks about, and their Showdown ids (`wire::VOLS`).
const VOL_NAMES: [(&str, &str); 11] = [("CONFUSION", "confusion"), ("LEECH_SEED", "leechseed"), ("TAUNT", "taunt"), ("ATTRACT", "attract"), ("TORMENT", "torment"), ("YAWN", "yawn"),
    ("ENCORE", "encore"), ("DISABLE", "disable"), ("INGRAIN", "ingrain"), ("UPROAR", "uproar"), ("IMPRISON", "imprison")];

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
        vols: VOL_NAMES.iter().filter(|(name, _)| has(m, name)).map(|(_, id)| id.to_string()).collect(),
        gender: m.last_details().split(", ").find_map(|p| match p {
            "M" => Some('M'),
            "F" => Some('F'),
            _ => None,
        }),
        protect_n: m.protect_counter,
    })
}

/// The move a Pokemon used last since it came in, as the reading marks it.
fn last_used(m: &PMon) -> Option<String> {
    m.moves.base_moves().iter().find(|(_, mv)| mv.last_used).map(|(_, mv)| calc::move_key(&mv.id))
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
    /// Smogon's share of each of `abilities` (empty: not given), and of a Choice Band among its items.
    ability_p: Vec<f64>,
    choice_band: f64,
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
    let ability_p = v.get("ability_p").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
    Ok(Assumed {
        spreads,
        ivs,
        items: ids("items"),
        abilities: ids("abilities"),
        ability_p,
        choice_band: v.f64_or("choice_band", 0.0).clamp(0.0, 1.0),
        src: [s("spread"), s("item"), s("ability")],
        happiness: v.int_or("happiness", 255).clamp(0, 255) as u8,
    })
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
    /// The abilities it may have with Smogon's share of each (one, at 1, when it is known), and whether it is known.
    abilities: Vec<(String, f64)>,
    ability_known: bool,
    /// `None`: its item is known. Otherwise Smogon's share of a Choice Band on it.
    choice_p: Option<f64>,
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
    // (an ability the player set by hand is taken as the ability, like one the battle showed)
    let set_by_hand = a.src[2] == "edited" && a.abilities.len() == 1;
    let shares: Vec<(String, f64)> = match &known_ability {
        Some(x) => vec![(x.clone(), 1.0)],
        None if set_by_hand => vec![(a.abilities[0].clone(), 1.0)],
        None if a.ability_p.len() == a.abilities.len() => a.abilities.iter().cloned().zip(a.ability_p.iter().copied()).collect(),
        None => Vec::new(),
    };
    // (the same for an item set by hand: then it is known whether a Choice Band locks it)
    let choice_p = if known_item.is_some() || a.src[1] == "edited" { None } else { Some(a.choice_band) };
    Ok(Theirs { sets, src, nature: a.spreads[0].0.clone(), evs: a.spreads[0].1, abilities: shares, ability_known: known_ability.is_some() || set_by_hand, choice_p })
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
fn answer(id: &str, src: &str, dex: &Dex, all: &[(&Mon, &Mon)], hp_exact: bool, field_of: &dyn Fn(&Mon, &Mon) -> Field, extra: &str) -> Answer {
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
    o.push_str(extra);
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
        let (mut lo, mut hi, mut klo, mut khi, mut n, mut none, mut fails) = (f64::MAX, 0.0f64, 1.0f64, 0.0f64, 0, 0, 0);
        for (a, d) in all {
            let x = calc::damage(a, d, id, &field_of(a, d), dex);
            n += 1;
            // (it does nothing at all to this set: no effect, it fails, something stops it, or what it is for cannot happen)
            fails += (matches!(x.kind, Kind::Immune(_) | Kind::Fails(_) | Kind::Blocked(_)) || x.effect.as_ref().map_or(false, |e| e.fails.is_some())) as u32;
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
            o.push_str(&format!(",\"range\":{{\"pct\":{},\"ko_one\":{},\"sets\":{n},\"no_damage\":{none},\"fails\":{fails}}}", pair(lo, hi), pair(klo, khi)));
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

/// `extra`: more fields of the move itself (`,"cannot":{…}`), the same whichever Pokemon it is aimed at.
fn move_json(id: &str, src: &str, dex: &Dex, all: &[(&Mon, &Mon)], hp_exact: bool, field_of: &dyn Fn(&Mon, &Mon) -> Field, extra: &str, o: &mut String) {
    o.push('{');
    o.push_str(&answer(id, src, dex, all, hp_exact, field_of, extra).fields);
    o.push('}');
}

/// What stands between a Pokemon and one of its moves this turn (`rules::cannot_use`).
struct Locks {
    last: Option<String>,
    disabled: Option<String>,
    imprisoned: Vec<String>,
}

/// `,"cannot":{"why":…,"p":…}` when the move cannot be used this turn, else nothing. `p` is 1 unless the reason rests
/// on an item that is only assumed: then it is Smogon's share of that item (`choice_p`; `None`: the item is known).
fn cannot_json(m: &Mon, id: &str, l: &Locks, choice_p: Option<f64>, dex: &Dex) -> String {
    let ask = |m: &Mon| rules::cannot_use(m, id, l.last.as_deref(), l.disabled.as_deref(), &l.imprisoned, dex);
    let found = match choice_p {
        None => ask(m).map(|w| (w, 1.0)),
        Some(p) => {
            let bare = Mon { item: String::new(), ..m.clone() };
            let banded = Mon { item: "choiceband".into(), ..m.clone() };
            ask(&bare).map(|w| (w, 1.0)).or_else(|| ask(&banded).filter(|_| p > 0.0).map(|w| (w, p)))
        }
    };
    found.map(|(w, p)| format!(",\"cannot\":{{\"why\":\"{w}\",\"p\":{p}}}")).unwrap_or_default()
}

/// An opponent's Hidden Power. Its type is never shown, so it is answered for every type the caller gives a real chance
/// (`types`: (type name, probability)): the move's own line is the type that does the MOST to this target, and
/// `types` lists each one, the worst first, with `types_range` over all of them and every set.
fn hidden_power_json(types: &[(String, f64)], src: &str, dex: &Dex, all: &[(&Mon, &Mon)], hp_exact: bool, field_of: &dyn Fn(&Mon, &Mon) -> Field, extra: &str, o: &mut String) {
    let mut answers: Vec<(String, f64, Answer)> = Vec::new();
    for (t, p) in types {
        let Some(ty) = Type::from_name(t) else { continue };
        let name = crate::wire::type_name(ty);
        let a = answer(&format!("hiddenpower{}", name.to_ascii_lowercase()), src, dex, all, hp_exact, field_of, extra);
        answers.push((name, *p, a));
    }
    if answers.is_empty() {
        move_json("hiddenpower", src, dex, all, hp_exact, field_of, extra, o);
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
fn said_json(p: &PMon, m: &Mon, more: &[String], o: &mut String) {
    if let Some((lo, hi)) = m.substitute {
        o.push_str(&format!(",\"sub\":[{lo},{hi},{}]", (m.max_hp() / 4).max(1)));
    }
    o.push_str(",\"said\":[");
    let mut lines: Vec<String> = if p.active && !p.fainted() { states::said(p).iter().map(|t| t.to_string()).collect() } else { Vec::new() };
    lines.extend(more.iter().cloned());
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

/// Whether a side condition is up at all (a Safeguard's value is the turn it began, which may be 0).
fn side_has(br: &BoardReading, i: usize, name: &str) -> bool {
    br.side_conditions[i].iter().any(|(n, _)| *n == name)
}

/// The name in an identity (`p1: Skarmory`, `p2a: Skarmory`).
fn name_of(ident: &str) -> &str {
    ident.split_once(": ").map(|(_, n)| n).unwrap_or(ident)
}

/// The field as a move aimed at one side's Pokemon meets it (`defender`: 0 ours, 1 theirs).
/// `cured`: the name of that side's Pokemon whose status is gone by the time the move lands, because the move is aimed
/// at the one that comes in for it and its Natural Cure heals it on the way out (the clauses then do not count it).
fn field_of_side(br: &BoardReading, ledger: &Ledger, defender: usize, cured: Option<&str>) -> Field {
    let mons = if defender == 0 { &br.team } else { &br.opp };
    let standing = mons.iter().filter(|(_, m)| !m.fainted()).count();
    let counts = |k: &str, m: &PMon| !m.fainted() && cured != Some(name_of(k));
    Field {
        weather: br.weather.id.as_deref().and_then(Wx::of),
        reflect: side(br, defender, "REFLECT") > 0,
        light_screen: side(br, defender, "LIGHT_SCREEN") > 0,
        safeguard: side_has(br, defender, "SAFEGUARD"),
        mist: side_has(br, defender, "MIST"),
        // (`status.rs`: a Pokemon asleep by its own Rest does not count)
        sleep_clause: mons.iter().any(|(k, m)| counts(k, m) && m.status == Some(Status::Slp) && !ledger.rest[defender].iter().any(|r| r == name_of(k))),
        freeze_clause: mons.iter().any(|(k, m)| counts(k, m) && m.status == Some(Status::Frz)),
        // (theirs: only once all six have been seen is it known that no one is left)
        def_alone: standing <= 1 && (defender == 0 || br.opp.len() >= 6),
    }
}

/// What holds one side's active Pokemon in by a move: the reading's own states (each of them is a firm trap in the
/// simulator: `turn/switch.rs` `is_trapped`).
fn held_by_move(p: &PMon) -> Option<&'static str> {
    if has(p, "TRAPPED") {
        Some("Mean Look, Block or Spider Web")
    } else if has(p, "INGRAIN") {
        Some("its own Ingrain")
    } else if ["PARTIALLY_TRAPPED", "BIND", "WRAP", "CLAMP", "FIRE_SPIN", "WHIRLPOOL", "SAND_TOMB"].iter().any(|n| has(p, n)) {
        Some("a binding move")
    } else {
        None
    }
}

/// Smogon's share of the pairings in which the foe's ability holds this Pokemon in (`rules::ability_traps`), and the
/// first such ability's name. `holders`, `victims`: the abilities each may have, with Smogon's share of each. The shares
/// are taken as they are, never scaled up to 1: an ability too rare to be listed (a Magneton's Sturdy) is the rest.
fn held_by_ability(holders: &[(String, f64)], types: &[Type], victims: &[(String, f64)]) -> (f64, Option<&'static str>) {
    let (mut share, mut by) = (0.0, None);
    for (h, hp) in holders {
        for (v, vp) in victims {
            if let Some(name) = rules::ability_traps(h, types, v) {
                share += hp * vp;
                by = by.or(Some(name));
            }
        }
    }
    (share.min(1.0), by)
}

/// `{"verdict":…,"p":…,"by":…,"request":…}` or `null`: whether a side's active Pokemon can switch out at all.
/// verdict  "certain" (it cannot), "likely" (half or more of the foe's usual abilities hold it), "possible"
/// p        the share behind a likely or possible verdict (`null`: no usage data to put a number on it)
/// request  what our own request says about it: "trapped", "maybe", or `null` for the other side, which has none
fn trap_json(verdict: Option<(&str, Option<f64>, &str)>, request: Option<&str>, o: &mut String) {
    let Some((verdict, p, by)) = verdict else {
        o.push_str("null");
        return;
    };
    o.push_str(&format!("{{\"verdict\":\"{verdict}\",\"p\":{},\"by\":", p.map(|x| x.to_string()).unwrap_or("null".into())));
    esc(by, o);
    o.push_str(",\"request\":");
    match request {
        Some(r) => esc(r, o),
        None => o.push_str("null"),
    }
    o.push('}');
}

/// The lines said about what limits a Pokemon's choice of move this turn (the moves themselves are marked: `cannot`).
fn lock_lines(m: &Mon, l: &Locks, choice_p: Option<f64>, species: &str, dex: &Dex) -> Vec<String> {
    let has = |v: &str| m.vols.iter().any(|x| x == v);
    let name = |id: &str| dex.moves(id).map(|x| x.display_name().to_string()).unwrap_or(id.to_string());
    let mut out = Vec::new();
    if has("taunt") {
        // (`TAUNT_DURATION` is 2 and it is counted down at the end of each turn: whenever a request finds it up, this is its last turn)
        out.push("taunted: no status moves this turn (the Taunt ends after it)".to_string());
    }
    if has("encore") {
        out.push(match &l.last {
            Some(id) => format!("encored: only {} can be chosen", name(id)),
            None => "encored: only its last move can be chosen".to_string(),
        });
    }
    if has("disable") {
        out.push(match &l.disabled {
            Some(id) => format!("{} is disabled", name(id)),
            None => "one of its moves is disabled".to_string(),
        });
    }
    if has("torment") {
        out.push("tormented: no move twice in a row".to_string());
    }
    if has("imprison") {
        out.push("its Imprison is up: the other side cannot use a move the two share".to_string());
    }
    if let Some(last) = &l.last {
        match choice_p {
            None if m.item == "choiceband" => out.push(format!("locked into {} by its Choice Band", name(last))),
            Some(p) if p >= 0.005 => out.push(format!("locked into {} if it holds a Choice Band ({}% of {species} do, by Smogon's usage)", name(last), (p * 100.0).round())),
            _ => {}
        }
    }
    out
}

/// `request`: `{"sets":{species id: {spreads:[{nature,evs,w}],items:[ids],abilities:[ids],ivs?,src?}},"moves":{species id:[ids]},
/// "hp_types":{species id:[[type, probability]]}}`.
pub fn position(br: &BoardReading, team: &[PokemonSet], request: &Json, ledger: &Ledger, dex: &Dex) -> Result<String, String> {
    let subs = &ledger.subs;
    let weather = br.weather.id.as_deref().and_then(Wx::of);
    // the field as the side being hit has it: its screens, Safeguard and Mist, and the clauses
    let field_for = |defender_is_ours: bool| -> Field { field_of_side(br, ledger, if defender_is_ours { 0 } else { 1 }, None) };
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
    // ---- what limits each active Pokemon's choice of move (`rules::cannot_use`): its last move, a Disable's move, and
    // the moves the other side's Imprison forbids (the ones its caster is known to have)
    let known_moves = |p: &PMon, seen_only: bool| -> Vec<String> { p.moves.base_moves().iter().filter(|(_, m)| !seen_only || m.seen).map(|(_, m)| calc::move_key(&m.id)).collect() };
    let locks_of = |p: &PMon, i: usize, foe: Option<&PMon>, foe_seen_only: bool| Locks {
        last: if has(p, "ENCORE") { ledger.encored[i].clone().or(last_used(p)) } else { last_used(p) },
        disabled: ledger.disabled[i].clone(),
        imprisoned: foe.filter(|f| has(f, "IMPRISON")).map(|f| known_moves(f, foe_seen_only)).unwrap_or_default(),
    };
    // A Choice Band they have not shown is only assumed (Smogon's share of it). It is RULED OUT once their active
    // Pokemon has chosen two different moves in this stay: then no move of it is "locked out if it holds a Choice Band".
    let band_out = br.opp.iter().find(|(_, m)| m.active && !m.fainted()).map_or(false, |(k, _)| ledger.stay[1].0 == name_of(k) && ledger.stay[1].1.len() >= 2);
    let their_choice = |p: Option<f64>| if band_out { p.map(|_| 0.0) } else { p };
    let our_locks = our_active.map(|(_, p, _)| locks_of(p, 0, their_active.map(|(q, _)| *q), true));
    let their_locks = their_active.map(|(q, _)| locks_of(q, 1, our_active.map(|(_, p, _)| *p), false));
    let legal = legal_actions(br);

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
        let more = match (&our_locks, p.active && !p.fainted()) {
            (Some(l), true) => lock_lines(m, l, None, &m.species, dex),
            _ => Vec::new(),
        };
        said_json(p, m, &more, &mut o);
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
        // an ability of its own that lifts a status (`rules::CURES`: Natural Cure, as it leaves): certain when the ability
        // is known (shown, the only one its species can have, or set by hand), else Smogon's share of it, as it is
        if let Some((_, share)) = t.abilities.iter().find(|(a, _)| rules::CURES.contains(&a.as_str())) {
            if *share > 0.0 {
                o.push_str(&format!(",\"natural_cure\":{{\"sure\":{},\"p\":{}}}", t.ability_known, if t.ability_known { 1.0 } else { *share }));
            }
        }
        o.push_str(",\"spread\":{\"nature\":");
        esc(&t.nature, &mut o);
        o.push_str(&format!(",\"evs\":[{}],\"src\":", t.evs.map(|e| e.to_string()).join(",")));
        esc(&t.src[0], &mut o);
        o.push_str(&format!("}},\"stats\":[{}],\"sets\":{}", m.stats.map(|s| s.to_string()).join(","), t.sets.len()));
        let more = match (&their_locks, p.active && !p.fainted()) {
            (Some(l), true) => lock_lines(m, l, their_choice(t.choice_p), dex.species(&m.species).map(|s| s.name.as_str()).unwrap_or(&m.species), dex),
            _ => Vec::new(),
        };
        said_json(p, m, &more, &mut o);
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
            // (a move aimed at one that comes in: the one that goes out with Natural Cure has no status any more)
            let leaves = their_active.filter(|(_, a)| !q.active && a.sets[0].0.ability == "naturalcure").and_then(|(a, _)| br.opp.iter().find(|(_, m)| std::ptr::eq(m, *a)).map(|(k, _)| name_of(k)));
            let field = field_of_side(br, ledger, 1, leaves);
            for (i, (_, mv)) in p.moves.base_moves().iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                // A move of ours the request says is disabled, with the reason the reading gives for it; and one their
                // Imprison forbids, which the request does not show (the server keeps that hidden).
                let key = calc::move_key(&mv.id);
                let slot = legal.as_ref().and_then(|l| l.move_slots.iter().find(|s| calc::move_key(&s.id) == key));
                let why = our_locks.as_ref().and_then(|l| rules::cannot_use(me, &key, l.last.as_deref(), l.disabled.as_deref(), &l.imprisoned, dex));
                let extra = match (slot.map_or(false, |s| s.disabled), why) {
                    (true, w) => format!(",\"cannot\":{{\"why\":\"{}\",\"p\":1}}", w.unwrap_or(if slot.map_or(false, |s| s.current_pp == 0) { "no PP left" } else { "disabled" })),
                    (false, Some("Imprison")) => ",\"cannot\":{\"why\":\"Imprison\",\"p\":1}".to_string(),
                    _ => String::new(),
                };
                // their HP is a percent bar: exact only at full HP
                move_json(&mv.id, "ours", dex, &all, q.current_hp() >= q.max_hp(), &|_, _| field.clone(), &extra, &mut o);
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
            let leaves = our_active.filter(|(_, _, a)| !p.active && a.ability == "naturalcure").map(|(k, _, _)| name_of(k));
            let field = field_of_side(br, ledger, 0, leaves);
            for (i, (id, src)) in ids.iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                let extra = their_locks.as_ref().map(|l| cannot_json(&t.sets[0].0, id, l, their_choice(t.choice_p), dex)).unwrap_or_default();
                if id.starts_with("hiddenpower") && !hp_types.is_empty() {
                    hidden_power_json(&hp_types, src, dex, &all, true, &|_, _| field.clone(), &extra, &mut o);
                } else {
                    move_json(id, src, dex, &all, true, &|_, _| field.clone(), &extra, &mut o);
                }
            }
            o.push_str("]}");
        }
    }
    // ---- whether either active Pokemon can switch out at all, and the odds of a Protect-class move this turn
    o.push_str("],\"trap\":{\"ours\":");
    match (our_active, their_active) {
        (Some((_, p, me)), Some((q, t))) => {
            // ours: the request is the server's word that a trap is possible (`maybe`) or is there (`trapped`); who holds
            // us, and how likely, is the simulator's rule over the abilities their Pokemon may have
            let own = [(me.ability.clone(), 1.0)];
            let (share, by) = held_by_ability(&t.abilities, &me.types, &own);
            let proven = them.iter().find(|(x, _)| x.active && !x.fainted()).is_some() && br.opp.iter().any(|(k, m)| m.active && !m.fainted() && ledger.holder.as_deref() == Some(name_of(k)));
            let could = pokesim::present::dex::species(&to_id(&q.species)).ok().and_then(|row| {
                row.abilities.iter().find_map(|a| rules::ability_traps(&to_id(a), &me.types, &me.ability))
            });
            let mine = if br.force_switch {
                None
            } else if br.trapped {
                Some(("certain", None, held_by_move(p).or(by).or(could).unwrap_or("the server says so")))
            } else if !br.maybe_trapped {
                None
            } else if t.ability_known || proven {
                // (proven: a switch out of this very Pokemon was refused; its ability is the one that holds us)
                by.or(could).map(|b| ("certain", None, b))
            } else if share > 0.0 {
                Some((if share >= 0.5 { "likely" } else { "possible" }, Some(share), by.unwrap_or("its ability")))
            } else {
                // no usage data for its ability, or the trapping one is rarer than the data lists: the server still says "maybe"
                could.or(if t.abilities.is_empty() { Some("an ability it may have") } else { None }).map(|b| ("possible", None, b))
            };
            trap_json(mine, Some(if br.trapped { "trapped" } else if br.maybe_trapped { "maybe" } else { "no" }), &mut o);
            // theirs: no request to go by. Our own ability is known; theirs (Levitate) may be assumed.
            o.push_str(",\"theirs\":");
            // Certain when no ability their species can have lets it out (only Levitate does, and only out of Arena Trap);
            // otherwise by Smogon's share of the abilities that do not.
            let mine_holds = [(me.ability.clone(), 1.0)];
            let types = &t.sets[0].0.types;
            let can_have: Vec<String> = if t.ability_known {
                t.abilities.iter().map(|(a, _)| a.clone()).collect()
            } else {
                pokesim::present::dex::species(&to_id(&q.species)).ok().map(|row| row.abilities.iter().map(|a| to_id(a)).collect()).unwrap_or_default()
            };
            let can_have = if can_have.is_empty() { vec![String::new()] } else { can_have };
            let gets_out = can_have.iter().any(|a| rules::ability_traps(&me.ability, types, a).is_none());
            let held_in = can_have.iter().find_map(|a| rules::ability_traps(&me.ability, types, a));
            let (share, _) = held_by_ability(&mine_holds, types, &t.abilities);
            let theirs = match (held_by_move(q), held_in) {
                (Some(m), _) => Some(("certain", None, m)),
                (None, Some(b)) if !gets_out => Some(("certain", None, b)),
                (None, Some(b)) if t.abilities.is_empty() => Some(("possible", None, b)),
                (None, Some(b)) if share > 0.0 => Some((if share >= 0.5 { "likely" } else { "possible" }, Some(share), b)),
                _ => None,
            };
            trap_json(theirs, None, &mut o);
        }
        _ => o.push_str("null,\"theirs\":null"),
    }
    let protect = |m: Option<u32>| match m {
        Some(n) => format!("{{\"n\":{n},\"chance\":{}}}", rules::protect_chance(n)),
        None => "null".to_string(),
    };
    o.push_str(&format!("}},\"protect\":{{\"ours\":{},\"theirs\":{}}}", protect(our_active.map(|(_, p, _)| p.protect_counter)), protect(their_active.map(|(q, _)| q.protect_counter))));
    o.push_str(",\"speed\":");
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
    let field = Field { weather, reflect: side(br, def_side, "REFLECT") > 0, light_screen: side(br, def_side, "LIGHT_SCREEN") > 0, ..Field::default() };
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
pub fn note_line(line: &str, br: &BoardReading, team: &[PokemonSet], request: Option<&Json>, ledger: &mut Ledger, pending: &mut [Pending; 2], dex: &Dex) {
    let p: Vec<&str> = line.split('|').collect();
    let (Some(kw), Some(who)) = (p.get(1), p.get(2)) else { return };
    // (the reading still holds the request before this one: "maybe" there and "trapped" here is a refused switch)
    if *kw == "request" && br.maybe_trapped && !br.trapped && line.contains("\"trapped\":true") {
        ledger.holder = br.opp.iter().find(|(_, m)| m.active && !m.fainted()).map(|(k, _)| name_of(k).to_string());
    }
    // ---- the moves the active Pokemon has chosen during this stay (`Ledger::stay`)
    if let Some(i) = side_of(br, who) {
        match *kw {
            "move" => {
                let called = p.iter().skip(4).any(|x| x.trim_start().starts_with("[from]"));
                let key = calc::move_key(p.get(3).unwrap_or(&""));
                if !called && !key.is_empty() && key != "struggle" {
                    let name = name_of(who);
                    if ledger.stay[i].0 != name {
                        ledger.stay[i] = (name.to_string(), Vec::new());
                    }
                    if !ledger.stay[i].1.contains(&key) {
                        ledger.stay[i].1.push(key);
                    }
                }
            }
            "switch" | "drag" | "replace" => ledger.stay[i] = Default::default(),
            _ => {}
        }
    }
    // ---- what the reading does not keep about a sleep, a Disable and an Encore
    if let Some(i) = side_of(br, who) {
        let named = p.get(3).map(|x| x.trim_start_matches("move: "));
        let active = |i: usize| (if i == 0 { &br.team } else { &br.opp }).iter().map(|(_, m)| m).find(|m| m.active && !m.fainted());
        match (*kw, named) {
            // whose doing a sleep is: its own Rest's, or the other side's (Sleep Clause counts only the second)
            ("-status", Some("slp")) => {
                let name = name_of(who).to_string();
                ledger.rest[i].retain(|n| *n != name);
                if p.iter().skip(4).any(|x| x.trim() == "[from] move: Rest") {
                    ledger.rest[i].push(name);
                }
            }
            ("-curestatus", Some("slp")) | ("faint", _) => ledger.rest[i].retain(|n| n != name_of(who)),
            ("-start", Some("Disable")) => ledger.disabled[i] = p.get(4).map(|m| calc::move_key(m)).filter(|m| !m.is_empty()),
            ("-end", Some("Disable")) => ledger.disabled[i] = None,
            // (the line comes before the reader takes it: the reading still holds the move it had used last)
            ("-start", Some("Encore")) => ledger.encored[i] = active(i).and_then(last_used),
            ("-end", Some("Encore")) => ledger.encored[i] = None,
            _ => {}
        }
    }
    let subs = &mut ledger.subs;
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
pub fn settle(br: &BoardReading, ledger: &mut Ledger) {
    for (i, mons) in [&br.team, &br.opp].iter().enumerate() {
        // a Disable and an Encore leave with their Pokemon; a sleep that is over is nobody's
        let on = |name: &str| mons.iter().any(|(_, m)| m.active && !m.fainted() && has(m, name));
        if !on("DISABLE") {
            ledger.disabled[i] = None;
        }
        if !on("ENCORE") {
            ledger.encored[i] = None;
        }
        ledger.rest[i].retain(|n| mons.iter().any(|(k, m)| name_of(k) == n && m.status == Some(Status::Slp)));
        if i == 1 && ledger.holder.as_ref().map_or(false, |h| !mons.iter().any(|(k, m)| m.active && !m.fainted() && name_of(k) == h)) {
            ledger.holder = None;
        }
        let subs = &mut ledger.subs;
        let up = mons.iter().any(|(_, m)| m.active && !m.fainted() && has(m, "SUBSTITUTE"));
        match (up, subs[i]) {
            (false, Some(_)) => subs[i] = None,
            // one the ledger did not see being made (the lines began after it): anything from 1 HP to whole
            (true, None) => subs[i] = Some(SubLeft { unknown: true, ..SubLeft::default() }),
            _ => {}
        }
    }
}
