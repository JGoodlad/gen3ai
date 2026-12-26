//! What one move does to one Pokemon: the panel's damage numbers.
//!
//! The arithmetic is `pokesim::damage::calc_damage`, the simulator's own port of Showdown's `getDamage` and gen 3
//! `modifyDamage`. This module only decides what goes INTO it (which item, ability, weather, screen and base power
//! apply to this move), following `pokesim`'s `turn/moves.rs` (`run_move`, `build_damage_context`) and
//! `turn/helpers.rs` (the `resolve_*` functions) rule for rule; those are private to the simulator, which this add-on
//! must not change. `e2e/calc_fuzz.mjs` holds the result equal to Showdown's own `getDamage`, roll by roll.
//!
//! A case the simulator's rules do not let us state exactly is `Outcome::NotCalculated` with the reason: never a guess.
use pokesim::damage::{calc_damage, final_base_power, type_effectiveness, AtkStatMod, BpMod, Combatant, DamageContext, MoveInput, Weather};
use pokesim::dex::accmod::{AccMod, AccOp, AccSide};
use pokesim::dex::moves::{derive_category, MultiHit};
use pokesim::dex::{to_id, Dex, DmgFold, MoveCategory, StatMods, Type, TypeBoostFold};

/// `turn.rs` `CRIT_MULT`: a crit is 1 in this, by crit stage.
const CRIT_MULT: [u32; 6] = [0, 16, 8, 4, 3, 2];
/// The variable multi-hit count `[2,2,2,3,3,3,4,5]` (`run_multihit`): P(2), P(3), P(4), P(5).
const HITS_2_TO_5: [(u8, f64); 4] = [(2, 0.375), (3, 0.375), (4, 0.125), (5, 0.125)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum St {
    Brn,
    Par,
    Psn,
    Tox,
    Slp,
    Frz,
}

impl St {
    pub fn of(s: &str) -> Option<St> {
        Some(match s {
            "brn" => St::Brn,
            "par" => St::Par,
            "psn" => St::Psn,
            "tox" => St::Tox,
            "slp" => St::Slp,
            "frz" => St::Frz,
            _ => return None,
        })
    }
    pub fn id(self) -> &'static str {
        match self {
            St::Brn => "brn",
            St::Par => "par",
            St::Psn => "psn",
            St::Tox => "tox",
            St::Slp => "slp",
            St::Frz => "frz",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wx {
    Rain,
    Sun,
    Sand,
    Hail,
}

impl Wx {
    pub fn of(s: &str) -> Option<Wx> {
        Some(match to_id(s).as_str() {
            "raindance" | "rain" => Wx::Rain,
            "sunnyday" | "sun" => Wx::Sun,
            "sandstorm" | "sand" => Wx::Sand,
            "hail" => Wx::Hail,
            _ => return None,
        })
    }
    pub fn id(self) -> &'static str {
        match self {
            Wx::Rain => "rain",
            Wx::Sun => "sun",
            Wx::Sand => "sand",
            Wx::Hail => "hail",
        }
    }
}

/// One Pokemon as the calculation needs it. Ids are Showdown ids (`to_id`); `""` is no item / no ability.
#[derive(Clone, Debug)]
pub struct Mon {
    pub species: String,
    pub level: u8,
    /// hp (the maximum), atk, def, spa, spd, spe: the stats before stages, items and abilities.
    pub stats: [u16; 6],
    pub hp: u32,
    pub types: Vec<Type>,
    pub item: String,
    pub ability: String,
    pub status: Option<St>,
    /// atk, def, spa, spd, spe, accuracy, evasion.
    pub boosts: [i8; 7],
    pub flash_fire: bool,
    pub charge: bool,
    pub minimize: bool,
    pub foresight: bool,
    pub focus_energy: bool,
    pub defense_curl: bool,
    pub mud_sport: bool,
    pub water_sport: bool,
    pub transformed: bool,
    pub stockpile: u8,
    pub happiness: u8,
    /// What is left of its Substitute, lowest and highest (the same when it is known to the point); `None`: no Substitute.
    pub substitute: Option<(u32, u32)>,
    /// False for an opponent, whose happiness is never shown: Return and Frustration are then answered at full power.
    pub happiness_known: bool,
    /// The lowest HP an opponent's percent bar allows, when that is less than `hp` (the highest). What gets stronger as
    /// its user's HP falls (Flail, Reversal, a Torrent / Blaze / Overgrow / Swarm boost) is answered for this HP.
    pub hp_low: Option<u32>,
    /// Hidden Power's type and power for this Pokemon, when its IVs are known.
    pub hidden_power: Option<(Type, u16)>,
    /// The temporary states a move that does no damage asks about, as Showdown ids: confusion, leechseed, taunt,
    /// attract, torment, yawn, encore, disable, ingrain, uproar, imprison.
    pub vols: Vec<String>,
    /// 'M' or 'F'; `None`: genderless, or not known.
    pub gender: Option<char>,
    /// How many Protect-class moves in a row have worked up to the last turn (`PMon::protect_counter`).
    pub protect_n: u32,
}

impl Mon {
    pub fn max_hp(&self) -> u32 {
        self.stats[0] as u32
    }
}

/// The field as one hit sees it: the weather, and the DEFENDER's side's screens.
#[derive(Clone, Copy, Debug, Default)]
pub struct Field {
    pub weather: Option<Wx>,
    pub reflect: bool,
    pub light_screen: bool,
    /// The DEFENDER's side has a Safeguard, a Mist up.
    pub safeguard: bool,
    pub mist: bool,
    /// Another Pokemon of the defender's side is asleep by the other side's doing (not by its own Rest): Sleep Clause
    /// stops a second one. The same for a frozen one and Freeze Clause.
    pub sleep_clause: bool,
    pub freeze_clause: bool,
    /// The defender has no one to bring in.
    pub def_alone: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Hits {
    One,
    Fixed(u8),
    /// 2 to 5, with the simulator's odds.
    TwoToFive,
}

impl Hits {
    /// (count, probability).
    pub fn odds(&self) -> Vec<(u8, f64)> {
        match self {
            Hits::One => vec![(1, 1.0)],
            Hits::Fixed(n) => vec![(*n, 1.0)],
            Hits::TwoToFive => HITS_2_TO_5.to_vec(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dmg {
    /// One hit without a crit: the sixteen rolls, highest first (the simulator's order).
    pub rolls: [u16; 16],
    /// One hit with a crit; `None` when this move cannot crit here.
    pub crit_rolls: Option<[u16; 16]>,
    /// A crit is 1 in this (0: never).
    pub crit_in: u32,
    pub hits: Hits,
    pub bp: u16,
    pub move_type: Option<Type>,
    pub category: MoveCategory,
    pub effectiveness: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// A move that deals no damage by itself.
    Status,
    Immune(String),
    Fails(String),
    NotCalculated(String),
    /// A set amount, whatever the stats.
    Fixed(u32),
    /// Psywave: every whole amount from lo to hi is equally likely over its 101 draws.
    FixedRange(Vec<u32>),
    /// A one-hit knockout when it lands.
    Ohko,
    Damage(Dmg),
    /// Something standing in front of the target stops the move outright (a status move into a Substitute).
    Blocked(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub kind: Kind,
    /// The chance to hit in percent (`None`: it cannot miss), stated apart from the damage.
    pub accuracy: Option<f64>,
    /// What the number assumes, in words.
    pub notes: Vec<String>,
    /// The target's Substitute takes this move (what is left of it, lowest and highest): the damage is done to IT, a hit
    /// that breaks it carries nothing over, and the Pokemon behind it is not touched by that hit.
    pub sub: Option<(u32, u32)>,
    /// For a move that does no damage by itself and is aimed at the target: what it does, and why it would not
    /// (`rules::effect`). `None`: a move this add-on makes no claim about.
    pub effect: Option<crate::rules::Effect>,
    /// Protect, Detect, Endure: the chance it works this turn (`rules::protect_chance`).
    pub chance: Option<f64>,
    /// For a move that gives a major status: what of the target's own would lift that status again
    /// (`rules::cured_by`: "refresh", "rest", "naturalcure"). Whether the target HAS any of them is not said here.
    pub cures: Vec<&'static str>,
    /// For a move that damages the target itself this turn: the move of the target's own that would turn the hit back
    /// on its user (`rules::returned_by`: "counter", "mirrorcoat"). Whether the target HAS that move is not said here.
    pub back: Option<&'static str>,
}

impl Outcome {
    fn of(kind: Kind) -> Outcome {
        Outcome { kind, accuracy: None, notes: Vec::new(), sub: None, effect: None, chance: None, cures: Vec::new(), back: None }
    }
    fn not(why: &str) -> Outcome {
        Outcome::of(Kind::NotCalculated(why.to_string()))
    }
}

/// `request` ids carry the power (`hiddenpowerice70`, `return102`): the move's own id.
pub fn move_key(id: &str) -> String {
    let k = to_id(id);
    if k.starts_with("hiddenpower") || k.starts_with("return") || k.starts_with("frustration") {
        k.trim_end_matches(|c: char| c.is_ascii_digit()).to_string()
    } else {
        k
    }
}

fn ability<'a>(dex: &'a Dex, id: &str) -> Option<&'a pokesim::dex::AbilityData> {
    if id.is_empty() {
        None
    } else {
        dex.ability(id)
    }
}

/// `field.effectiveWeather()`: none while a Cloud Nine / Air Lock Pokemon is on the field.
pub fn effective_weather(a: &Mon, b: &Mon, field: &Field, dex: &Dex) -> Option<Wx> {
    let negates = |m: &Mon| m.hp > 0 && ability(dex, &m.ability).map(|x| x.weather_negate).unwrap_or(false);
    if negates(a) || negates(b) {
        None
    } else {
        field.weather
    }
}

/// `helpers.rs` `species_gate_passes`.
fn species_gate(mods: &StatMods, species: &str, transformed: bool) -> bool {
    if mods.untransformed_only && transformed {
        return false;
    }
    mods.only_species.is_empty() || mods.only_species.iter().any(|s| *s == to_id(species))
}

fn combatant(m: &Mon, attacker: bool) -> Combatant {
    Combatant {
        level: m.level,
        atk_stat: m.stats[1],
        def_stat: m.stats[2],
        spa_stat: m.stats[3],
        spd_stat: m.stats[4],
        types: m.types.clone(),
        boosts: [m.boosts[0], m.boosts[1], m.boosts[2], m.boosts[3], m.boosts[4]],
        burned: attacker && m.status == Some(St::Brn),
        has_guts: attacker && m.ability == "guts",
        identified: !attacker && m.foresight,
    }
}

/// `build_damage_context`, for `att` using a move of this power, type and category on `def`.
fn context(att: &Mon, def: &Mon, field: &Field, bp: u16, move_type: Option<Type>, category: MoveCategory, halves_def: bool, dex: &Dex) -> DamageContext {
    let statused = |m: &Mon| m.status.is_some();
    // resolve_atk_stat_mods
    let mut atk_stat_mods = Vec::new();
    if let Some(it) = dex.item(&att.item) {
        if let Some(sm) = &it.stat_mods {
            if species_gate(sm, &att.species, att.transformed) {
                let r = match category {
                    MoveCategory::Physical => sm.atk,
                    MoveCategory::Special => sm.spa,
                    MoveCategory::Status => None,
                };
                if let Some((num, den)) = r {
                    atk_stat_mods.push(AtkStatMod::Item { num, den });
                }
            }
        }
        if let Some(tb) = &it.type_boost {
            if tb.fold == TypeBoostFold::Stat && move_type == Some(tb.type_) {
                atk_stat_mods.push(AtkStatMod::Item { num: tb.num, den: tb.den });
            }
        }
    }
    let a_abil = ability(dex, &att.ability);
    let a_mod = a_abil.and_then(|a| a.dmg_mod.as_ref());
    if category == MoveCategory::Physical {
        if let Some(m) = a_mod {
            if m.fold == DmgFold::Atk && !m.direct && (!m.when_statused || statused(att)) {
                atk_stat_mods.push(AtkStatMod::Item { num: m.num, den: m.den });
            }
        }
    }
    // Plus / Minus: any Pokemon on the field with the paired ability, the foe included
    if category == MoveCategory::Special {
        let paired = match att.ability.as_str() {
            "plus" => Some("minus"),
            "minus" => Some("plus"),
            _ => None,
        };
        if let Some(p) = paired {
            if def.hp > 0 && def.ability == p {
                atk_stat_mods.push(AtkStatMod::Item { num: 3, den: 2 });
            }
        }
    }
    let atk_direct_modify = if category == MoveCategory::Physical {
        a_mod.filter(|m| m.direct && m.fold == DmgFold::Atk).map(|m| (m.num, m.den))
    } else {
        None
    };
    // resolve_def_stat_mods
    let mut def_stat_mods = Vec::new();
    if let Some(it) = dex.item(&def.item) {
        if let Some(sm) = &it.stat_mods {
            if species_gate(sm, &def.species, def.transformed) {
                let r = match category {
                    MoveCategory::Physical => sm.def,
                    MoveCategory::Special => sm.spd,
                    MoveCategory::Status => None,
                };
                if let Some((num, den)) = r {
                    def_stat_mods.push(AtkStatMod::Item { num, den });
                }
            }
        }
    }
    if category == MoveCategory::Physical {
        if let Some(m) = ability(dex, &def.ability).and_then(|a| a.dmg_mod.as_ref()) {
            if m.fold == DmgFold::Def && !m.direct && (!m.when_statused || statused(def)) {
                def_stat_mods.push(AtkStatMod::Item { num: m.num, den: m.den });
            }
        }
    }
    // resolve_bp_mods
    let mut bp_mods = Vec::new();
    if let Some(tb) = dex.item(&att.item).and_then(|i| i.type_boost.as_ref()) {
        if move_type == Some(tb.type_) {
            match tb.fold {
                TypeBoostFold::Stat => {}
                TypeBoostFold::BasePower => bp_mods.push(BpMod::Chain(tb.num, tb.den)),
                TypeBoostFold::BasePowerDirect => bp_mods.push(BpMod::Direct(tb.num, tb.den)),
            }
        }
    }
    let in_pinch = 3 * att.hp_low.unwrap_or(att.hp) <= att.max_hp();
    if let (Some(mt), Some(m)) = (move_type, a_mod) {
        if m.fold == DmgFold::BasePower && m.pinch && in_pinch && m.types.contains(&mt) {
            bp_mods.push(BpMod::Chain(m.num, m.den));
        }
    }
    // resolve_defender_ability
    let immune = match def.ability.as_str() {
        "levitate" => move_type == Some(Type::Ground),
        "flashfire" => move_type == Some(Type::Fire) && def.status != Some(St::Frz),
        "waterabsorb" => move_type == Some(Type::Water),
        "voltabsorb" => move_type == Some(Type::Electric),
        _ => false,
    };
    let thick_fat = def.ability == "thickfat" && matches!(move_type, Some(Type::Ice) | Some(Type::Fire));
    let weather = match effective_weather(att, def, field, dex) {
        Some(Wx::Rain) => Some(Weather::Rain),
        Some(Wx::Sun) => Some(Weather::Sun),
        _ => None,
    };
    DamageContext {
        attacker: combatant(att, true),
        defender: combatant(def, false),
        mv: MoveInput { minimize_doubles: false, base_power: bp, move_type, category, halves_defense: halves_def },
        crit: false,
        weather,
        reflect: field.reflect,
        light_screen: field.light_screen,
        atk_stat_mods,
        atk_direct_modify,
        def_stat_mods,
        bp_mods,
        defender_thick_fat: thick_fat,
        defender_minimized: def.minimize,
        semi_invulnerable_doubles: false,
        immune,
        flash_fire: att.flash_fire && move_type == Some(Type::Fire),
    }
}

/// `turn/speed.rs` `effective_accuracy`: the number the one `random(100)` is compared with.
fn effective_accuracy(att: &Mon, def: &Mon, field: &Field, base: u16, move_type: Option<Type>, dex: &Dex) -> f64 {
    const T: [f64; 7] = [1.0, 4.0 / 3.0, 5.0 / 3.0, 2.0, 7.0 / 3.0, 8.0 / 3.0, 3.0];
    let mut acc = base as f64;
    let a = att.boosts[5].clamp(-6, 6);
    if a > 0 {
        acc *= T[a as usize];
    } else {
        acc /= T[(-a) as usize];
    }
    let mut e = def.boosts[6].clamp(-6, 6);
    if def.foresight && e > 0 {
        e = 0;
    }
    if e > 0 {
        acc /= T[e as usize];
    } else if e < 0 {
        acc *= T[(-e) as usize];
    }
    let sand = effective_weather(att, def, field, dex) == Some(Wx::Sand);
    let physical_type = |t: Type| {
        matches!(t, Type::Normal | Type::Fighting | Type::Flying | Type::Poison | Type::Ground | Type::Rock | Type::Bug | Type::Ghost | Type::Steel)
    };
    let mut chain: Vec<(u64, u64)> = Vec::new();
    let mut apply = |am: Option<&AccMod>, side: AccSide| {
        let Some(am) = am.filter(|a| a.side == side) else { return };
        if (am.weather_sand && !sand) || (am.physical_types_only && !move_type.map_or(false, physical_type)) {
            return;
        }
        match am.op {
            AccOp::Multiply(f) => acc *= f,
            AccOp::Chain(n, d) => chain.push((n, d)),
        }
    };
    apply(dex.item(&att.item).and_then(|i| i.acc_mod.as_ref()), AccSide::Attacker);
    apply(ability(dex, &att.ability).and_then(|a| a.acc_mod.as_ref()), AccSide::Attacker);
    apply(dex.item(&def.item).and_then(|i| i.acc_mod.as_ref()), AccSide::Defender);
    apply(ability(dex, &def.ability).and_then(|a| a.acc_mod.as_ref()), AccSide::Defender);
    if !chain.is_empty() && acc >= 0.0 && acc.fract() == 0.0 {
        // helpers.rs accuracy_chain_modify
        let mut m: u64 = 4096;
        for (n, d) in chain {
            m = (m * (n * 4096 / d) + 2048) >> 12;
        }
        acc = ((acc as u64 * m + 2048 - 1) / 4096) as f64;
    }
    acc
}

/// P(`random(100) < acc`) in percent.
fn hit_percent(acc: f64) -> f64 {
    acc.ceil().clamp(0.0, 100.0)
}

/// The crit stage folded as `effective_crit_ratio` does, as "1 in N" (0: the target cannot be crit).
fn crit_in(att: &Mon, def: &Mon, base: u8, dex: &Dex) -> u32 {
    if ability(dex, &def.ability).map(|a| a.crit_immune).unwrap_or(false) {
        return 0;
    }
    let mut r = base as u32;
    if att.focus_energy {
        r += 2;
    }
    if let Some(cb) = dex.item(&att.item).and_then(|i| i.crit_boost.as_ref()) {
        if cb.only_species.is_empty() || cb.only_species.iter().any(|s| *s == to_id(&att.species)) {
            r += cb.boost as u32;
        }
    }
    CRIT_MULT[r.min(5) as usize]
}

/// The moves a gen 3 Substitute does not stop (`flags.bypasssub` in Showdown's gen 3 data; `e2e/hit_fuzz.mjs` holds the
/// list equal to the simulator's behaviour).
const BYPASS_SUB: [&str; 23] = [
    "attract", "conversion2", "destinybond", "disable", "encore", "foresight", "grudge", "haze", "helpinghand", "imprison", "mimic", "odorsleuth",
    "psychup", "roar", "roleplay", "sketch", "skillswap", "snatch", "spite", "taunt", "tickle", "torment", "transform",
];

/// Whether a move is aimed at the opposing Pokemon itself (not at its user, a side or the whole field).
fn aimed_at_foe(target: &str) -> bool {
    matches!(target, "normal" | "any" | "allAdjacentFoes" | "allAdjacent" | "randomNormal" | "scripted")
}

/// What `att`'s move does to `def`. Both are taken to be on the field (a Pokemon that is about to switch in is
/// described as it will be once in).
///
/// A Substitute in front of `def` (gen 3's `onTryPrimaryHit`): every move aimed at the Pokemon that is not on the
/// bypass list goes to the Substitute. A damaging one does its damage to it (`Outcome::sub`); one that does no damage
/// by itself fails.
pub fn damage(att: &Mon, def: &Mon, move_id: &str, field: &Field, dex: &Dex) -> Outcome {
    let mut out = damage_bare(att, def, move_id, field, dex);
    let id = move_key(move_id);
    // (Curse is aimed at the foe only when a Ghost uses it: anyone else's is aimed at its user)
    let aimed = dex.moves(&id).map(|m| aimed_at_foe(&m.target)).unwrap_or(false) && (id != "curse" || att.types.contains(&Type::Ghost));
    match &out.kind {
        // a move that does no damage by itself: what it is for, whether it can do that to this target, and the chance to hit
        Kind::Status if aimed => {
            out.effect = crate::rules::effect(att, def, &id, field, dex);
            out.cures = crate::rules::cured_by(&id, &def.ability, dex);
            if let (Some(_), Some(md)) = (&out.effect, dex.moves(&id)) {
                if !md.never_miss {
                    out.accuracy = Some(hit_percent(effective_accuracy(att, def, field, md.accuracy, md.move_type, dex)));
                }
            }
        }
        Kind::Status if crate::rules::is_protect(&id) => out.chance = Some(crate::rules::protect_chance(att.protect_n)),
        Kind::Damage(_) => out.notes.extend(crate::rules::freeze_note(&id, field).map(String::from)),
        _ => {}
    }
    // a hit that damages the target itself: what of the target's own would turn it back (`rules::returned_by`). Never
    // one that does no damage (those are not `Damage` or a fixed amount here) and never one its Substitute takes.
    // (a fixed amount carries no category in `Kind`: it is the one gen 3 gives the move from its type, as the
    // simulator's recorder is given it)
    let category = match &out.kind {
        Kind::Damage(d) => Some(d.category),
        Kind::Fixed(_) | Kind::FixedRange(_) => dex.moves(&id).map(|m| derive_category(3, 1, m.move_type)),
        _ => None,
    };
    if let (Some(category), true, None) = (category, aimed, def.substitute) {
        out.back = crate::rules::returned_by(&id, category, &att.types, att.foresight, dex);
    }
    let Some(sub) = def.substitute else { return out };
    if !aimed || BYPASS_SUB.contains(&id.as_str()) || id == "whirlwind" {
        return out;
    }
    match out.kind {
        Kind::Status => {
            out.kind = Kind::Blocked("its Substitute".into());
            if let Some(e) = out.effect.as_mut() {
                e.fails.get_or_insert_with(|| "its Substitute".into());
            }
        }
        // (it drains nothing from a Substitute: the simulator fails it there)
        Kind::Damage(_) if id == "dreameater" => out.kind = Kind::Fails("the target is behind a Substitute".into()),
        Kind::Damage(_) | Kind::Fixed(_) | Kind::FixedRange(_) | Kind::Ohko if !matches!(id.as_str(), "futuresight" | "doomdesire") => out.sub = Some(sub),
        _ => {}
    }
    out
}

fn damage_bare(att: &Mon, def: &Mon, move_id: &str, field: &Field, dex: &Dex) -> Outcome {
    let id = move_key(move_id);
    let typed_hp = id.starts_with("hiddenpower") && id.len() > "hiddenpower".len();
    let Some(md) = dex.moves(&id) else { return Outcome::not("a move the simulator does not know") };
    if att.transformed || def.transformed {
        return Outcome::not("a transformed Pokemon's stats are not tracked");
    }
    // moves whose damage depends on something the panel cannot know, or that the calculation does not cover
    match id.as_str() {
        "counter" | "mirrorcoat" | "bide" => return Outcome::not("it returns the damage it was dealt"),
        "magnitude" | "present" => return Outcome::not("its power is drawn at random"),
        "triplekick" => return Outcome::not("each kick has its own power and accuracy"),
        "beatup" => return Outcome::not("it strikes once for each team member"),
        _ => {}
    }
    let mut notes: Vec<String> = Vec::new();
    let mut move_type = md.move_type;
    let mut bp = md.base_power;
    let mut category = md.category;
    if id == "struggle" {
        // its `onModifyMove` makes it typeless: no STAB, and it hits everything
        move_type = None;
        category = MoveCategory::Physical;
    }
    let weather = effective_weather(att, def, field, dex);

    // ---- the fixed-damage family (`run_fixed_damage_move`): no stats, no crit, no roll
    let ohko = matches!(id.as_str(), "fissure" | "horndrill" | "guillotine" | "sheercold");
    let fixed = ohko || matches!(id.as_str(), "seismictoss" | "nightshade" | "sonicboom" | "dragonrage" | "superfang" | "endeavor" | "psywave");
    if fixed {
        let mut out = Outcome::of(Kind::Status);
        if !md.never_miss {
            out.accuracy = Some(hit_percent(effective_accuracy(att, def, field, md.accuracy, move_type, dex)));
        }
        if id == "endeavor" && att.hp >= def.hp {
            out.kind = Kind::Fails("the target has no more HP than the user".into());
            return out;
        }
        if ohko {
            if att.level < def.level {
                out.kind = Kind::Fails("the target's level is higher".into());
                return out;
            }
            out.accuracy = Some((30 + (att.level - def.level) as u32).min(100) as f64);
        }
        if let Some(t) = move_type {
            let eff = type_effectiveness(dex, t, &def.types, def.foresight);
            if ability(dex, &def.ability).map(|a| a.wonder_guard).unwrap_or(false) && eff <= 1.0 {
                out.kind = Kind::Immune("Wonder Guard".into());
                return out;
            }
            if ohko && def.ability == "sturdy" {
                out.kind = Kind::Immune("Sturdy".into());
                return out;
            }
            let ctx = context(att, def, field, 1, move_type, MoveCategory::Physical, false, dex);
            if ctx.immune {
                out.kind = Kind::Immune(ability(dex, &def.ability).map(|a| a.name.clone()).unwrap_or_default());
                return out;
            }
            if eff == 0.0 {
                out.kind = Kind::Immune("its type".into());
                return out;
            }
        }
        out.kind = match id.as_str() {
            "seismictoss" | "nightshade" => Kind::Fixed(att.level as u32),
            "sonicboom" => Kind::Fixed(20),
            "dragonrage" => Kind::Fixed(40),
            "superfang" => Kind::Fixed((def.hp / 2).max(1)),
            "endeavor" => Kind::Fixed(def.hp - att.hp),
            // `random(50, 151) * level / 100`, floored, at least 1
            "psywave" => Kind::FixedRange((50..151u32).map(|r| (r * att.level as u32 / 100).max(1)).collect()),
            _ => Kind::Ohko,
        };
        return out;
    }

    // ---- base power (`run_move`, in its order)
    match id.as_str() {
        "rollout" | "iceball" => {
            if att.defense_curl {
                bp = bp.saturating_mul(2);
            }
            notes.push("its first turn; the power doubles each turn it keeps hitting".into());
        }
        "revenge" => notes.push("doubles if the user was hit first this turn".into()),
        "smellingsalts" => {
            if def.status == Some(St::Par) {
                bp = bp.saturating_mul(2);
            }
        }
        "furycutter" => notes.push("its first use; the power doubles with each hit in a row".into()),
        "waterspout" | "eruption" => bp = ((150 * att.hp) / att.max_hp().max(1)).max(1) as u16,
        "pursuit" => notes.push("doubles if the target is switching out".into()),
        _ => {}
    }
    if id.starts_with("hiddenpower") {
        match att.hidden_power {
            Some((t, power)) => {
                bp = power;
                if !typed_hp {
                    move_type = Some(t);
                    category = derive_category(3, bp, move_type);
                }
            }
            None if typed_hp => {
                bp = 70;
                notes.push("assumes the usual power of 70".into());
            }
            None => return Outcome::not("its type is not known yet"),
        }
    }
    if id == "weatherball" {
        let wt = match weather {
            Some(Wx::Rain) => Some(Type::Water),
            Some(Wx::Sun) => Some(Type::Fire),
            Some(Wx::Sand) => Some(Type::Rock),
            Some(Wx::Hail) => Some(Type::Ice),
            None => None,
        };
        if let Some(t) = wt {
            move_type = Some(t);
            bp = 100;
            category = derive_category(3, 100, move_type);
        }
    }
    // helpers.rs variable_bp
    if matches!(id.as_str(), "return" | "frustration") && !att.happiness_known {
        notes.push("assumes full power: its happiness is not shown".into());
    }
    if matches!(id.as_str(), "flail" | "reversal") && att.hp_low.is_some() {
        notes.push("for the lowest HP its bar allows".into());
    }
    let happiness = match (att.happiness_known, id.as_str()) {
        (false, "return") => 255,
        (false, "frustration") => 0,
        _ => att.happiness as u32,
    };
    let var = match id.as_str() {
        "return" => Some(((happiness * 10 / 25).max(1)) as u16),
        "frustration" => Some((((255 - happiness) * 10 / 25).max(1)) as u16),
        "flail" | "reversal" => Some(match ((48 * att.hp_low.unwrap_or(att.hp)) / att.max_hp().max(1)).max(1) {
            0..=1 => 200,
            2..=4 => 150,
            5..=9 => 100,
            10..=16 => 80,
            17..=32 => 40,
            _ => 20,
        }),
        "lowkick" => match dex.species(&def.species).map(|s| s.weighthg) {
            Some(hg) if hg >= 1 => Some(match hg {
                0..=99 => 20,
                100..=249 => 40,
                250..=499 => 60,
                500..=999 => 80,
                1000..=1999 => 100,
                _ => 120,
            }),
            _ => return Outcome::not("the target's weight is not known"),
        },
        "spitup" => {
            if att.stockpile == 0 {
                return Outcome::of(Kind::Fails("nothing is stockpiled".into()));
            }
            Some(100 * att.stockpile as u16)
        }
        _ => None,
    };
    if let Some(v) = var {
        bp = v;
        category = derive_category(3, bp, move_type);
    }
    if category == MoveCategory::Status || bp == 0 {
        return Outcome::of(Kind::Status);
    }

    let mut out = Outcome { kind: Kind::Status, accuracy: None, notes, sub: None, effect: None, chance: None, cures: Vec::new(), back: None };
    // Thunder: never misses in rain, 50 in sun
    let (never_miss, accuracy) = match (id.as_str(), weather) {
        ("thunder", Some(Wx::Rain)) => (true, md.accuracy),
        ("thunder", Some(Wx::Sun)) => (false, 50),
        _ => (md.never_miss, md.accuracy),
    };
    if !never_miss {
        out.accuracy = Some(hit_percent(effective_accuracy(att, def, field, accuracy, move_type, dex)));
    }
    let future = matches!(id.as_str(), "futuresight" | "doomdesire");
    if future {
        // the cast takes its damage now, as a move with no type, and lands two turns later
        move_type = None;
        out.accuracy = None;
        out.notes.push("lands two turns later, on whoever is there, for the damage fixed now".into());
    }
    let halves_def = matches!(id.as_str(), "explosion" | "selfdestruct");
    if halves_def && [att, def].iter().any(|m| m.hp > 0 && ability(dex, &m.ability).map(|a| a.blocks_explosion).unwrap_or(false)) {
        out.kind = Kind::Fails("Damp".into());
        return out;
    }
    if md.is_sound && ability(dex, &def.ability).map(|a| a.blocks_sound).unwrap_or(false) {
        out.kind = Kind::Immune("Soundproof".into());
        return out;
    }
    let mut ctx = context(att, def, field, bp, move_type, category, halves_def, dex);
    ctx.mv.minimize_doubles = md.minimize_doubles;
    if let Some(t) = move_type {
        if ability(dex, &def.ability).map(|a| a.wonder_guard).unwrap_or(false) && type_effectiveness(dex, t, &def.types, def.foresight) <= 1.0 {
            out.kind = Kind::Immune("Wonder Guard".into());
            return out;
        }
    }
    // Facade, Charge, Solar Beam, the sports: `runEvent('BasePower')` members
    if id == "facade" && matches!(att.status, Some(s) if s != St::Slp) {
        ctx.bp_mods.push(BpMod::Chain(2, 1));
    }
    let charge_applies = att.charge && move_type == Some(Type::Electric);
    if charge_applies {
        ctx.bp_mods.push(BpMod::Chain(2, 1));
    }
    if id == "solarbeam" && matches!(weather, Some(Wx::Rain | Wx::Sand | Wx::Hail)) {
        ctx.bp_mods.push(BpMod::Chain(1, 2));
    }
    let halvings = [att, def]
        .iter()
        .filter(|m| m.hp > 0)
        .map(|m| (m.mud_sport && move_type == Some(Type::Electric)) as usize + (m.water_sport && move_type == Some(Type::Fire)) as usize)
        .sum::<usize>();
    if halvings > 0 {
        let mut front: Vec<BpMod> = Vec::new();
        if charge_applies {
            if let Some(i) = ctx.bp_mods.iter().position(|m| *m == BpMod::Chain(2, 1)) {
                ctx.bp_mods.remove(i);
            }
            front.push(BpMod::Chain(2, 1));
        }
        front.extend(std::iter::repeat(BpMod::Chain(1, 2)).take(halvings));
        ctx.bp_mods.splice(0..0, front);
    }
    if id == "snore" && att.status != Some(St::Slp) {
        out.kind = Kind::Fails("the user is not asleep".into());
        return out;
    }
    match id.as_str() {
        "fakeout" => out.notes.push("works only on the user's first turn out".into()),
        "focuspunch" => out.notes.push("fails if the user is hit first".into()),
        _ => {}
    }
    if id == "dreameater" && def.status != Some(St::Slp) {
        out.kind = Kind::Fails("the target is not asleep".into());
        return out;
    }
    let eff = match move_type {
        Some(t) => type_effectiveness(dex, t, &def.types, def.foresight),
        None => 1.0,
    };
    if ctx.immune {
        // (Water Absorb and Volt Absorb do more than stop it: they heal a quarter of their holder's HP)
        let name = ability(dex, &def.ability).map(|a| a.name.clone()).unwrap_or_default();
        out.kind = Kind::Immune(if matches!(def.ability.as_str(), "waterabsorb" | "voltabsorb") { format!("{name}, which heals it") } else { name });
        return out;
    }
    if eff == 0.0 {
        out.kind = Kind::Immune("its type".into());
        return out;
    }
    if id == "brickbreak" {
        // its `onTryHit` removes the target's screens before the damage
        ctx.reflect = false;
        ctx.light_screen = false;
    }
    let power = final_base_power(&ctx);
    let rolls = calc_damage(&ctx, dex).rolls;
    let chance = if future { 0 } else { crit_in(att, def, md.crit_ratio, dex) };
    let crit_rolls = (chance > 0).then(|| {
        ctx.crit = true;
        calc_damage(&ctx, dex).rolls
    });
    // Color Change turns its holder into the move's type after the first hit, so the later hits of a multi-hit move
    // meet another type (found by the whole-hit check: Icicle Spear into Kecleon)
    if md.multihit.is_some() && def.ability == "colorchange" && move_type.map_or(false, |t| def.types != [t]) {
        return Outcome::not("Color Change turns it into the move's type after the first hit");
    }
    let hits = match md.multihit {
        None => Hits::One,
        Some(MultiHit::Fixed(n)) => Hits::Fixed(n),
        Some(MultiHit::Range(2, 5)) => Hits::TwoToFive,
        Some(MultiHit::Range(..)) => return Outcome::not("a hit count the calculation does not cover"),
    };
    if id == "falseswipe" {
        out.notes.push("always leaves 1 HP".into());
    }
    out.kind = Kind::Damage(Dmg { rolls, crit_rolls, crit_in: chance, hits, bp: power.min(u16::MAX as u64) as u16, move_type, category, effectiveness: eff });
    out
}

// ------------------------------------------------------------------------------------------------ knock-outs
/// One hit's possible amounts, each equally likely, and how many hits one use makes. `None`: no damage to speak of.
/// A one-hit KO is "all the HP the target has" (`hp`).
pub fn per_hit(kind: &Kind, hp: u32) -> Option<(Vec<u32>, Hits)> {
    match kind {
        Kind::Damage(d) => Some((d.rolls.iter().map(|r| *r as u32).collect(), d.hits.clone())),
        Kind::Fixed(n) => Some((vec![*n], Hits::One)),
        Kind::FixedRange(v) => Some((v.clone(), Hits::One)),
        Kind::Ohko => Some((vec![hp], Hits::One)),
        _ => None,
    }
}

/// One hit of `v` on (what is left of the Substitute, the damage done to the Pokemon so far): gen 3's rule. A hit on a
/// Substitute stops there, whatever its size; `spare` (False Swipe) never takes the last HP.
fn land(sub: u32, dealt: u32, v: u32, hp: u32, spare: bool) -> (u32, u32) {
    if dealt >= hp {
        (sub, dealt)
    } else if sub > 0 {
        (sub.saturating_sub(v), dealt)
    } else if spare {
        (0, (dealt + v).min(hp - 1))
    } else {
        (0, (dealt + v).min(hp))
    }
}

/// Where `uses` uses in a row leave (the Substitute, the damage done), each use hitting, none a crit: state -> chance.
fn after(vals: &[u32], hits: &Hits, hp: u32, sub: u32, uses: u32, spare: bool) -> std::collections::BTreeMap<(u32, u32), f64> {
    use std::collections::BTreeMap;
    let mut d: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    d.insert((sub, 0), 1.0);
    let each = 1.0 / vals.len() as f64;
    for _ in 0..uses {
        let mut total: BTreeMap<(u32, u32), f64> = BTreeMap::new();
        for (n, p) in hits.odds() {
            let mut cur = d.clone();
            for _ in 0..n {
                let mut next: BTreeMap<(u32, u32), f64> = BTreeMap::new();
                for ((s, done), q) in &cur {
                    for v in vals {
                        *next.entry(land(*s, *done, *v, hp, spare)).or_insert(0.0) += q * each;
                    }
                }
                cur = next;
            }
            for (k, q) in cur {
                *total.entry(k).or_insert(0.0) += p * q;
            }
        }
        d = total;
    }
    d
}

/// The chance that `uses` uses in a row (every one hitting, none a crit, nothing healed in between) take `hp`, through
/// a Substitute with `sub` HP left (0: none).
pub fn ko_chance_of(vals: &[u32], hits: &Hits, hp: u32, uses: u32, sub: u32, spare: bool) -> f64 {
    if hp == 0 {
        return 1.0;
    }
    // (`+ 0.0`: an empty sum is -0.0, which would print as "-0")
    after(vals, hits, hp, sub, uses, spare).iter().filter(|((_, done), _)| *done >= hp).map(|(_, p)| p).sum::<f64>() + 0.0
}

/// The same for sixteen rolls and no Substitute.
#[cfg(test)]
pub fn ko_chance(rolls: &[u16; 16], hits: &Hits, hp: u32, uses: u32) -> f64 {
    ko_chance_of(&rolls.map(|r| r as u32), hits, hp, uses, 0, false)
}

/// One use against a Substitute with `sub` HP left: the chance it breaks, and the least and most left of it when it holds.
pub fn sub_after(vals: &[u32], hits: &Hits, hp: u32, sub: u32) -> (f64, Option<(u32, u32)>) {
    let d = after(vals, hits, hp, sub, 1, false);
    let broke: f64 = d.iter().filter(|((s, _), _)| *s == 0).map(|(_, p)| p).sum::<f64>() + 0.0;
    let left: Vec<u32> = d.keys().map(|(s, _)| *s).filter(|s| *s > 0).collect();
    (broke, left.iter().min().zip(left.iter().max()).map(|(a, b)| (*a, *b)))
}

/// One use with every die named, for the check against the simulator: the roll (its index among a hit's amounts), whether
/// every hit is a crit, and how many hits a 2-to-5 move makes. -> (the Pokemon's HP after, its Substitute's HP after).
pub fn strike(out: &Outcome, hp: u32, sub: u32, roll: usize, crit: bool, hits: u8, spare: bool) -> Option<(u32, u32)> {
    let (mut vals, count) = per_hit(&out.kind, hp)?;
    // (a target that cannot be crit takes the plain rolls whatever the dice say)
    if let (Kind::Damage(Dmg { crit_rolls: Some(c), .. }), true) = (&out.kind, crit) {
        vals = c.iter().map(|r| *r as u32).collect();
    }
    let n = match count {
        Hits::One => 1,
        Hits::Fixed(n) => n,
        Hits::TwoToFive => hits,
    };
    let v = vals[roll.min(vals.len() - 1)];
    let (mut s, mut done) = (if out.sub.is_some() { sub } else { 0 }, 0);
    for _ in 0..n {
        // (a one-hit KO takes "the HP it has": after the Substitute is gone there is no second hit to take it)
        (s, done) = land(s, done, v, hp, spare);
    }
    Some((hp - done, s))
}

// ------------------------------------------------------------------------------------------------ speed
/// `turn/speed.rs` `effective_speed` without Quick Claw: the number the turn order compares.
pub fn speed(m: &Mon, other: &Mon, field: &Field, dex: &Dex) -> u32 {
    const T: [(u32, u32); 7] = [(1, 1), (3, 2), (2, 1), (5, 2), (3, 1), (7, 2), (4, 1)];
    let b = m.boosts[4].clamp(-6, 6);
    let (n, d) = T[b.unsigned_abs() as usize];
    let boosted = if b >= 0 { m.stats[5] as u32 * n / d } else { m.stats[5] as u32 * d / n };
    let mut mods: Vec<(u64, u64)> = Vec::new();
    if let Some(w) = ability(dex, &m.ability).and_then(|a| a.weather_speed) {
        let now = match effective_weather(m, other, field, dex) {
            Some(Wx::Rain) => Some(pokesim::state::Weather::Rain),
            Some(Wx::Sun) => Some(pokesim::state::Weather::Sun),
            Some(Wx::Sand) => Some(pokesim::state::Weather::Sand),
            Some(Wx::Hail) => Some(pokesim::state::Weather::Hail),
            None => None,
        };
        if m.hp > 0 && now == Some(w) {
            mods.push((2, 1));
        }
    }
    if m.status == Some(St::Par) {
        mods.push((1, 4));
    }
    if m.hp > 0 && m.item == "machobrace" {
        mods.push((1, 2));
    }
    if mods.is_empty() {
        return boosted.min(10000);
    }
    let mut acc: u64 = 4096;
    for (n, d) in mods {
        acc = (acc * (n * 4096 / d) + 2048) >> 12;
    }
    (((boosted as u64 * acc + 2048 - 1) / 4096) as u32).min(10000)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every combination of rolls, counted: what `ko_chance` must equal.
    fn brute(rolls: &[u16; 16], hits: &Hits, hp: u32, uses: u32) -> f64 {
        fn go(rolls: &[u16; 16], left: u32, sum: u32, hp: u32) -> f64 {
            if left == 0 {
                return (sum >= hp) as u8 as f64;
            }
            rolls.iter().map(|r| go(rolls, left - 1, sum + *r as u32, hp)).sum::<f64>() / 16.0
        }
        // the hit counts of each use are independent
        let odds = hits.odds();
        let mut total = 0.0;
        let mut pick = vec![0usize; uses as usize];
        loop {
            let p: f64 = pick.iter().map(|i| odds[*i].1).product();
            let n: u32 = pick.iter().map(|i| odds[*i].0 as u32).sum();
            total += p * go(rolls, n, 0, hp);
            let mut k = 0;
            while k < pick.len() {
                pick[k] += 1;
                if pick[k] < odds.len() {
                    break;
                }
                pick[k] = 0;
                k += 1;
            }
            if k == pick.len() {
                return total;
            }
        }
    }

    #[test]
    fn ko_chance_is_the_count_over_every_roll() {
        let rolls: [u16; 16] = [100, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88, 87, 86, 85, 85];
        for hp in [1, 85, 86, 93, 100, 101, 170, 181, 188, 200, 201] {
            for uses in [1, 2] {
                let (got, want) = (ko_chance(&rolls, &Hits::One, hp, uses), brute(&rolls, &Hits::One, hp, uses));
                assert!((got - want).abs() < 1e-12, "hp {hp} uses {uses}: {got} vs {want}");
            }
        }
        assert_eq!(ko_chance(&rolls, &Hits::One, 93, 1), 7.0 / 16.0);
        assert_eq!(ko_chance(&rolls, &Hits::One, 101, 1), 0.0);
        assert_eq!(ko_chance(&rolls, &Hits::One, 170, 2), 1.0);
        let small: [u16; 16] = [12, 12, 12, 12, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10];
        for hits in [Hits::Fixed(2), Hits::TwoToFive] {
            for hp in [20, 23, 24, 33, 47, 60, 61] {
                let (got, want) = (ko_chance(&small, &hits, hp, 1), brute(&small, &hits, hp, 1));
                assert!((got - want).abs() < 1e-12, "{hits:?} hp {hp}: {got} vs {want}");
            }
        }
        // two to five hits: 3/8, 3/8, 1/8, 1/8, as the simulator draws them
        assert!((ko_chance(&[10; 16], &Hits::TwoToFive, 31, 1) - 0.25).abs() < 1e-12);
        assert!((ko_chance(&[10; 16], &Hits::TwoToFive, 50, 1) - 0.125).abs() < 1e-12);
        assert_eq!(ko_chance(&small, &Hits::One, 0, 1), 1.0);
    }

    #[test]
    fn request_ids_lose_their_power_and_nothing_else() {
        assert_eq!(move_key("hiddenpowerice70"), "hiddenpowerice");
        assert_eq!(move_key("Return 102"), "return");
        assert_eq!(move_key("frustration1"), "frustration");
        assert_eq!(move_key("Hidden Power"), "hiddenpower");
        assert_eq!(move_key("Earthquake"), "earthquake");
    }
}
