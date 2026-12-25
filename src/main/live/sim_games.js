// The drift scan's GENERATED-GAME driver (`main.live.sim_scan` runs it; `designs/rust_sim/live_reader.md`).
//
// Replays show what a day's games happened to do, and the source scans read text. This plays gen3ou games on
// a BUILT Showdown checkout's own simulator — the pin's, or a master checkout's — with random legal teams that
// between them carry every move, item and ability the format allows, and writes, per game, exactly what each
// PLAYER's client is sent (one entry per server message: the battle chunk as that side sees it, then its
// `|request|` alone) with the simulator's own TRUTH at every request. The Python side feeds each seat's
// stream to the live reader and compares the reading with that truth.
//
//   node sim_games.js teams --showdown DIR --n 120 --seed 1 [--focus knockoff,trick,…]  > teams.json
//   node sim_games.js play  --showdown DIR --teams teams.json --games 200 --seed 1 [--first 0] [--max-turns 300]
//
// `teams` prints a JSON list of packed teams, each valid under DIR's own `gen3ou` validator. `play` prints one
// JSON object per game on stdout (JSON lines). Nothing here touches a network or a server: the simulator is
// called in process. The choices are a seeded random policy over each request (its own generator, so two
// checkouts given the same teams and seed draw alike until their simulators part ways).
'use strict';
const path = require('path');
const fs = require('fs');

function arg(name, dflt) {
  const i = process.argv.indexOf('--' + name);
  return i < 0 ? dflt : process.argv[i + 1];
}
const mode = process.argv[2];
const root = arg('showdown');
if (!['teams', 'play'].includes(mode) || !root) {
  console.error('usage: sim_games.js teams|play --showdown <built Showdown checkout> …  (see the header)');
  process.exit(2);
}
const sim = require(path.join(path.resolve(root), 'dist/sim'));
const { Battle, Dex, Teams, TeamValidator } = sim;
const battleMod = require(path.join(path.resolve(root), 'dist/sim/battle'));
const FORMAT = 'gen3ou';

// mulberry32: the policy's and the team builder's generator (never the simulator's)
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pick = (r, xs) => xs[Math.floor(r() * xs.length)];
function shuffle(r, xs) {
  const a = xs.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// ------------------------------------------------------------------------------------------------ teams
function buildTeams(n, seed, focus) {
  const dex = Dex.mod('gen3');
  const r = rng(seed);
  const validator = new TeamValidator(FORMAT);
  const species = dex.species.all().filter(s => s.num >= 1 && s.num <= 386 && !s.isNonstandard &&
    !['Uber', 'Illegal', 'Unreleased'].includes(s.tier) && !s.battleOnly);
  const learn = new Map(); // species id -> gen-3 learnable move ids
  const learners = new Map(); // move id -> species ids
  for (const s of species) {
    const ids = new Set();
    for (const ls of dex.species.getFullLearnset(s.id)) {
      for (const [m, srcs] of Object.entries(ls.learnset || {})) {
        if (srcs.some(x => x[0] === '3')) ids.add(m);
      }
    }
    learn.set(s.id, [...ids].sort());
    for (const m of ids) {
      if (!learners.has(m)) learners.set(m, []);
      learners.get(m).push(s.id);
    }
  }
  const items = dex.items.all().filter(i => i.gen <= 3 && !i.isNonstandard).map(i => i.id).sort();
  const natures = dex.natures.all().map(x => x.name).sort();
  let queue = [];
  // `--focus a,b,c`: every other set is built around one of these moves (the rest still cycle through every
  // move), so a rare interplay (Knock Off then Trick, Pursuit into Destiny Bond) is reached in fewer games
  const focusMoves = focus.filter(m => learners.has(m));
  const nextMove = () => {
    if (focusMoves.length && r() < 0.5) return pick(r, focusMoves);
    if (!queue.length) queue = shuffle(r, [...learners.keys()].sort());
    return queue.pop();
  };
  const oneMon = (taken) => {
    for (let tries = 0; tries < 200; tries++) {
      const must = nextMove();
      const cands = learners.get(must).filter(id => !taken.has(dex.species.get(id).baseSpecies));
      if (!cands.length) continue;
      const s = dex.species.get(pick(r, cands));
      const pool = learn.get(s.id).filter(m => m !== must);
      const second = shuffle(r, pool.filter(m => focusMoves.includes(m))).slice(0, 1);
      const moves = [must, ...second, ...shuffle(r, pool.filter(m => !second.includes(m))).slice(0, 3 - second.length)];
      const set = {
        name: s.baseSpecies, species: s.name, item: r() < 0.75 ? pick(r, items) : '',
        ability: pick(r, Object.values(s.abilities).filter(Boolean)), moves, nature: pick(r, natures),
        evs: { hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84 },
        ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 100,
        gender: s.gender || (s.genderRatio && s.genderRatio.F === 0 ? 'M' : s.genderRatio && s.genderRatio.M === 0 ? 'F' : pick(r, ['M', 'F'])),
      };
      if (!validator.validateTeam([set])) return set;
    }
    throw new Error('no valid set in 200 tries');
  };
  const out = [];
  for (let guard = 0; out.length < n && guard < n * 20; guard++) {
    const taken = new Set();
    const team = [];
    while (team.length < 6) {
      const set = oneMon(taken);
      taken.add(set.name);
      team.push(set);
    }
    if (!validator.validateTeam(team)) out.push(Teams.pack(team));
  }
  if (out.length < n) throw new Error(`only ${out.length} of ${n} teams validated`);
  return out;
}

// ------------------------------------------------------------------------------------------------- play
function truth(b) {
  return {
    turn: b.turn,
    weather: b.field.weather || null,
    sides: b.sides.map(s => ({
      conditions: Object.fromEntries(Object.entries(s.sideConditions).map(
        ([k, v]) => [k, { layers: v.layers || 1, duration: v.duration === undefined ? null : v.duration }])),
      mons: s.pokemon.map(p => {
        const h = p.getHealth();
        return {
          species: p.species.id, base: p.set.species ? sim.toID(Dex.mod('gen3').species.get(p.set.species).baseSpecies) : p.baseSpecies.id, name: p.name, active: p.isActive,
          hp: p.hp, maxhp: p.maxhp, shared: h.shared, secret: h.secret, status: p.status || null,
          // a Pokemon at 0 HP whose faint the simulator has not resolved yet is fainted to every reader
          fainted: p.fainted || p.hp <= 0,
          item: p.item || null, knocked: !!p.itemKnockedOff, ability: p.ability, transformed: !!p.transformed,
          own_abilities: Object.values(p.baseSpecies.abilities).map(sim.toID), set_moves: p.set.moves.map(sim.toID),
          boosts: Object.fromEntries(Object.entries(p.boosts).filter(([, v]) => v)),
          // each volatile with the counters the simulator keeps for it (null: it keeps none)
          volatiles: Object.fromEntries(Object.entries(p.volatiles).sort().map(([k, v]) => [k, {
            duration: v.duration === undefined ? null : v.duration, hp: v.hp === undefined ? null : v.hp,
            layers: v.layers === undefined ? null : v.layers, move: typeof v.move === 'string' ? v.move : null,
            time: v.time === undefined ? null : v.time, counter: v.counter === undefined ? null : v.counter,
          }])),
          status_state: { time: p.statusState.time === undefined ? null : p.statusState.time,
            stage: p.statusState.stage === undefined ? null : p.statusState.stage },
          moves: p.moveSlots.map(m => ({ id: m.id, pp: m.pp, maxpp: m.maxpp })),
          base_moves: p.baseMoveSlots.map(m => ({ id: m.id, pp: m.pp, maxpp: m.maxpp })),
        };
      }),
    })),
  };
}

// the legal choices a request offers, as the tokens a client sends
function legal(req) {
  const switches = [];
  req.side.pokemon.forEach((p, i) => {
    if (!p.active && !p.condition.endsWith(' fnt')) switches.push(`switch ${i + 1}`);
  });
  if (req.forceSwitch) return { moves: [], switches };
  const act = req.active[0];
  const moves = [];
  act.moves.forEach((m, i) => { if (!m.disabled) moves.push(`move ${i + 1}`); });
  if (!moves.length) moves.push('move 1');
  // `maybeTrapped` / `maybeDisabled`: the simulator may refuse the choice with an `|error|[Unavailable choice]`
  // and a corrected request, exactly as a player meets Arena Trap or Imprison; the policy tries it and re-chooses
  return { moves, switches: act.trapped ? [] : switches };
}

function playGame(g, seed, teams, maxTurns) {
  const r = rng(seed * 100003 + g);
  const t = [pick(r, teams), pick(r, teams)];
  const ev = { p1: [], p2: [] };
  const truths = [];
  const omni = [];
  let simError = null;
  const send = (type, data) => {
    if (type === 'update') {
      const text = data.join('\n');
      omni.push(...battleMod.extractChannelMessages(text, [-1])[-1]);
      const ch = battleMod.extractChannelMessages(text, [1, 2]);
      ev.p1.push({ w: ch[1] });
      ev.p2.push({ w: ch[2] });
    } else if (type === 'sideupdate') {
      const [side, ...lines] = data.split('\n');
      ev[side].push({ w: lines });
    }
  };
  const battle = new Battle({ formatid: FORMAT, seed: [g + 1, seed, 3, 4], send });
  battle.setPlayer('p1', { name: 'Seat One', team: t[0] });
  battle.setPlayer('p2', { name: 'Seat Two', team: t[1] });
  battle.sendUpdates(); // as `BattleStream` does after every command: the chunk, then each side's request
  let rounds = 0;
  let refused = 0;
  let stop = null;
  try {
    while (!battle.ended) {
      if (battle.turn > maxTurns) { stop = 'max-turns'; break; }
      if (++rounds > maxTurns * 6) { stop = 'max-rounds'; break; }
      const pending = battle.sides.filter(s => s.activeRequest && !s.activeRequest.wait && !s.isChoiceDone());
      if (!pending.length) { stop = 'no-request'; break; }
      truths.push(truth(battle));
      for (const s of pending) {
        // the request this side was last sent is its newest `|request|` write: mark it with the truth
        for (let i = ev[s.id].length - 1; i >= 0; i--) {
          const w = ev[s.id][i].w;
          if (w && w.length === 1 && w[0].startsWith('|request|')) { ev[s.id][i].truth = truths.length - 1; break; }
        }
      }
      for (const s of pending) {
        const l = legal(s.activeRequest);
        const all = l.moves.concat(l.switches);
        let choice;
        if (!l.moves.length) choice = pick(r, l.switches);
        else if (l.switches.length && r() < 0.22) choice = pick(r, l.switches);
        else choice = pick(r, l.moves);
        ev[s.id].push({ c: choice, legal: all });
        // a refusal sends this side its `|error|` and a corrected request at once; the next round re-chooses
        if (!battle.choose(s.id, choice) && ++refused > maxTurns) { stop = `choice refused too often: ${s.id} ${choice}`; break; }
      }
      battle.sendUpdates();
      if (stop) break;
    }
  } catch (e) {
    simError = String(e && e.stack || e).slice(0, 2000);
  }
  return { game: g, seed: [g + 1, seed, 3, 4], teams: t, names: ['Seat One', 'Seat Two'], p1: ev.p1, p2: ev.p2,
    truths, omni, turns: battle.turn, ended: battle.ended, winner: battle.winner || null, stop, sim_error: simError };
}

if (mode === 'teams') {
  const focus = arg('focus', '').split(',').map(x => x.trim()).filter(Boolean);
  process.stdout.write(JSON.stringify(buildTeams(parseInt(arg('n', '120')), parseInt(arg('seed', '1')), focus)) + '\n');
} else {
  const all = JSON.parse(fs.readFileSync(arg('teams'), 'utf8'));
  const validator = new TeamValidator(FORMAT);
  const teams = all.filter(t => !validator.validateTeam(Teams.unpack(t)));
  process.stderr.write(`[sim_games] ${teams.length}/${all.length} teams valid under this checkout\n`);
  if (teams.length < 2) process.exit(3);
  const n = parseInt(arg('games', '50'));
  const seed = parseInt(arg('seed', '1'));
  const maxTurns = parseInt(arg('max-turns', '300'));
  const first = parseInt(arg('first', '0')); // the first game's number (a game depends only on its number)
  (async () => {
    for (let g = first; g < first + n; g++) {
      // one game at a time, waiting for the reader of our stdout (a game is ~0.5 MB of JSON)
      if (!process.stdout.write(JSON.stringify(playGame(g, seed, teams, maxTurns)) + '\n')) {
        await new Promise(resolve => process.stdout.once('drain', resolve));
      }
    }
  })();
}
