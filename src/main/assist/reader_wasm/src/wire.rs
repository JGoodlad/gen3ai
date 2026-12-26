//! JSON in and out for the calculation (`calc.rs`): the shapes `extension/calc.js` and `e2e/calc_fuzz.mjs` use.
use crate::calc::{self, Dmg, Field, Kind, Mon, Outcome, St, Wx};
use pokesim::dex::{to_id, Dex, MoveCategory, Type};
use pokesim::json::Json;
use pokesim::state::{hidden_power_bp, hidden_power_type};
use pokesim::team::PokemonSet;

pub const BOOSTS: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
/// The temporary states `rules.rs` asks about, as Showdown ids (`Mon::vols`).
pub const VOLS: [&str; 11] = ["confusion", "leechseed", "taunt", "attract", "torment", "yawn", "encore", "disable", "ingrain", "uproar", "imprison"];

pub fn esc(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
}

pub fn type_name(t: Type) -> String {
    let n = t.name();
    n[..1].to_string() + &n[1..].to_ascii_lowercase()
}

fn six<T: Copy + TryFrom<i64>>(v: Option<&Json>, default: T, what: &str) -> Result<[T; 6], String> {
    let Some(v) = v.filter(|v| !v.is_null()) else { return Ok([default; 6]) };
    let a = v.as_array().filter(|a| a.len() == 6).ok_or(format!("{what}: six numbers"))?;
    let mut out = [default; 6];
    for (o, x) in out.iter_mut().zip(a) {
        let n = x.as_f64().ok_or(format!("{what}: a number"))? as i64;
        *o = T::try_from(n).map_err(|_| format!("{what}: {n} is out of range"))?;
    }
    Ok(out)
}

/// A set (species, level, nature, EVs, IVs) as the stats it gives.
pub fn stats_of(species: &str, level: u8, nature: &str, evs: [u16; 6], ivs: [u8; 6], dex: &Dex) -> Result<[u16; 6], String> {
    let set = PokemonSet { species: to_id(species), nature: nature.to_string(), evs, ivs, level, ..PokemonSet::default() };
    pokesim::stats::compute_stats(&set, dex)
}

/// One Pokemon from its JSON description. `stats` wins over `nature` / `evs` / `ivs`; `hp` defaults to full.
pub fn mon(v: &Json, dex: &Dex) -> Result<Mon, String> {
    let species = to_id(v.str_at("species").ok_or("a Pokemon without a species")?);
    let sp = dex.species(&species).ok_or(format!("unknown species {species}"))?;
    let level = v.int_or("level", 100).clamp(1, 100) as u8;
    let ivs_given = v.get("ivs").filter(|x| !x.is_null()).is_some();
    let ivs: [u8; 6] = six(v.get("ivs"), 31u8, "ivs")?;
    let stats: [u16; 6] = match v.get("stats").filter(|x| !x.is_null()) {
        Some(s) => six(Some(s), 0u16, "stats")?,
        None => stats_of(&species, level, v.str_at("nature").unwrap_or(""), six(v.get("evs"), 0u16, "evs")?, ivs, dex)?,
    };
    let mut boosts = [0i8; 7];
    match v.get("boosts") {
        Some(Json::Arr(a)) => {
            for (b, x) in boosts.iter_mut().zip(a) {
                *b = x.as_f64().unwrap_or(0.0) as i8;
            }
        }
        Some(o @ Json::Obj(_)) => {
            for (b, k) in boosts.iter_mut().zip(BOOSTS) {
                *b = o.int_or(k, 0) as i8;
            }
        }
        _ => {}
    }
    let vol: Vec<String> = v.get("volatiles").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str()).map(to_id).collect()).unwrap_or_default();
    let has = |k: &str| vol.iter().any(|x| x == k);
    let hidden_power = match v.str_at("hp_type") {
        Some(t) => Some((Type::from_name(t).ok_or(format!("unknown type {t}"))?, v.int_or("hp_power", 70) as u16)),
        None if ivs_given => Type::from_name(hidden_power_type(&ivs)).map(|t| (t, hidden_power_bp(&ivs) as u16)),
        None => None,
    };
    let types = match v.get("types").and_then(|x| x.as_array()) {
        Some(a) => a.iter().map(|x| x.as_str().and_then(Type::from_name).ok_or("types: unknown type".to_string())).collect::<Result<Vec<_>, _>>()?,
        None => sp.types.clone(),
    };
    let status = match v.str_at("status").filter(|s| !s.is_empty()) {
        Some(s) => Some(St::of(s).ok_or(format!("unknown status {s}"))?),
        None => None,
    };
    Ok(Mon {
        species,
        level,
        stats,
        hp: v.get("hp").and_then(|x| x.as_f64()).map(|x| x as u32).unwrap_or(stats[0] as u32).min(stats[0] as u32),
        types,
        item: to_id(v.str_at("item").unwrap_or("")),
        ability: to_id(v.str_at("ability").unwrap_or("")),
        status,
        boosts,
        flash_fire: has("flashfire"),
        charge: has("charge"),
        minimize: has("minimize"),
        foresight: has("foresight"),
        focus_energy: has("focusenergy"),
        defense_curl: has("defensecurl"),
        mud_sport: has("mudsport"),
        water_sport: has("watersport"),
        transformed: has("transform"),
        stockpile: v.int_or("stockpile", 0).clamp(0, 3) as u8,
        happiness: v.int_or("happiness", 255).clamp(0, 255) as u8,
        happiness_known: true,
        hp_low: None,
        substitute: v.get("substitute").and_then(|x| x.as_f64()).filter(|x| *x >= 1.0).map(|x| (x as u32, x as u32)),
        hidden_power,
        vols: vol.iter().filter(|x| VOLS.contains(&x.as_str())).cloned().collect(),
        gender: v.str_at("gender").and_then(|g| g.chars().next()).filter(|g| matches!(g, 'M' | 'F')),
        protect_n: v.int_or("protect_n", 0).clamp(0, 99) as u32,
    })
}

pub fn field(v: Option<&Json>) -> Result<Field, String> {
    let Some(v) = v else { return Ok(Field::default()) };
    let weather = match v.str_at("weather").filter(|s| !s.is_empty()) {
        Some(w) => Some(Wx::of(w).ok_or(format!("unknown weather {w}"))?),
        None => None,
    };
    Ok(Field {
        weather,
        reflect: v.bool_or("reflect", false),
        light_screen: v.bool_or("light_screen", false),
        safeguard: v.bool_or("safeguard", false),
        mist: v.bool_or("mist", false),
        sleep_clause: v.bool_or("sleep_clause", false),
        freeze_clause: v.bool_or("freeze_clause", false),
        def_alone: v.bool_or("alone", false),
    })
}

fn rolls(r: &[u16; 16], o: &mut String) {
    o.push('[');
    for (i, x) in r.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str(&x.to_string());
    }
    o.push(']');
}

/// `"hits":[lo,hi]` for a move that strikes more than once.
fn hits(d: &Dmg, o: &mut String) {
    let odds = d.hits.odds();
    if odds.len() > 1 || odds[0].0 > 1 {
        o.push_str(&format!(",\"hits\":[{},{}]", odds[0].0, odds[odds.len() - 1].0));
    }
}

/// The outcome's own fields, without the braces (the caller adds what it knows beside them).
pub fn outcome_fields(out: &Outcome, o: &mut String) {
    match &out.kind {
        Kind::Status => o.push_str("\"kind\":\"status\""),
        Kind::Immune(why) => {
            o.push_str("\"kind\":\"immune\",\"why\":");
            esc(why, o);
        }
        Kind::Fails(why) => {
            o.push_str("\"kind\":\"fails\",\"why\":");
            esc(why, o);
        }
        Kind::NotCalculated(why) => {
            o.push_str("\"kind\":\"not_calculated\",\"why\":");
            esc(why, o);
        }
        Kind::Fixed(n) => o.push_str(&format!("\"kind\":\"fixed\",\"damage\":{n}")),
        Kind::FixedRange(v) => {
            o.push_str("\"kind\":\"fixed_range\",\"amounts\":[");
            o.push_str(&v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
            o.push(']');
        }
        Kind::Ohko => o.push_str("\"kind\":\"ohko\""),
        Kind::Blocked(why) => {
            o.push_str("\"kind\":\"blocked\",\"why\":");
            esc(why, o);
        }
        Kind::Damage(d) => {
            o.push_str("\"kind\":\"damage\",\"rolls\":");
            rolls(&d.rolls, o);
            o.push_str(",\"crit_rolls\":");
            match &d.crit_rolls {
                Some(c) => rolls(c, o),
                None => o.push_str("null"),
            }
            o.push_str(&format!(",\"crit_in\":{},\"bp\":{},\"eff\":{}", d.crit_in, d.bp, d.effectiveness));
            o.push_str(",\"type\":");
            match d.move_type {
                Some(t) => esc(&type_name(t), o),
                None => o.push_str("null"),
            }
            o.push_str(match d.category {
                MoveCategory::Physical => ",\"cat\":\"Physical\"",
                MoveCategory::Special => ",\"cat\":\"Special\"",
                MoveCategory::Status => ",\"cat\":\"Status\"",
            });
            hits(d, o);
        }
    }
    o.push_str(",\"acc\":");
    match out.accuracy {
        Some(a) => o.push_str(&format!("{a}")),
        None => o.push_str("null"),
    }
    o.push_str(",\"notes\":[");
    for (i, n) in out.notes.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        esc(n, o);
    }
    o.push(']');
    // a move that does no damage by itself: what it does to its target, and why it would not (`rules::effect`)
    if let Some(e) = &out.effect {
        o.push_str(",\"effect\":{\"does\":");
        esc(&e.does, o);
        o.push_str(",\"fails\":");
        match &e.fails {
            Some(why) => esc(why, o),
            None => o.push_str("null"),
        }
        o.push('}');
    }
    // a move that gives a major status: what of the target's own would lift it again (`rules::cured_by`)
    if !out.cures.is_empty() {
        o.push_str(&format!(",\"cures\":[{}]", out.cures.iter().map(|c| format!("\"{c}\"")).collect::<Vec<_>>().join(",")));
    }
    // a hit that damages the target itself: the move of the target's own that would turn it back (`rules::returned_by`)
    if let Some(by) = out.back {
        o.push_str(&format!(",\"back\":\"{by}\""));
    }
    if let Some(c) = out.chance {
        o.push_str(&format!(",\"chance\":{c}"));
    }
}

/// `{"attacker":MON,"defender":MON,"move":id,"field":{weather,reflect,light_screen}}` -> the outcome, and both
/// Pokemon's speed as the turn order reads it.
pub fn damage(req: &Json, dex: &Dex) -> Result<String, String> {
    let att = mon(req.get("attacker").ok_or("no attacker")?, dex)?;
    let def = mon(req.get("defender").ok_or("no defender")?, dex)?;
    let f = field(req.get("field"))?;
    let id = req.str_at("move").ok_or("no move")?;
    let out = calc::damage(&att, &def, id, &f, dex);
    let mut o = String::from("{");
    outcome_fields(&out, &mut o);
    o.push_str(&format!(",\"through_sub\":{}", out.sub.is_some()));
    // `force`: one use with every die named -> where it leaves the target (`e2e/hit_fuzz.mjs` plays the same in the simulator)
    if let Some(force) = req.get("force") {
        let sub = def.substitute.map(|s| s.1).unwrap_or(0);
        match calc::strike(&out, def.hp, sub, force.int_or("roll", 0).max(0) as usize, force.bool_or("crit", false), force.int_or("hits", 2).clamp(1, 5) as u8, calc::move_key(id) == "falseswipe") {
            Some((hp, s)) => o.push_str(&format!(",\"result\":{{\"hp\":{hp},\"sub\":{s}}}")),
            None => o.push_str(&format!(",\"result\":{{\"hp\":{},\"sub\":{sub}}}", def.hp)),
        }
    }
    o.push_str(&format!(",\"speed\":[{},{}]}}", calc::speed(&att, &def, &f, dex), calc::speed(&def, &att, &f, dex)));
    Ok(o)
}
