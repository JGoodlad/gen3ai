// PROBE: the called-move TAG forms (`gen3_called_move_tag_v2`) — scripted gen3customgame battles on a
// Showdown checkout NEWER than the pin, where gen3's `useMoveInner` names a calling move by its full name
// (`|move|…|[from] move: Metronome`; the pinned engine and our simulator write `[from] Metronome`). Each
// PLAYER stream (what the live reader is fed: the battle lines plus that side's `|request|`, `|t:|`
// dropped) is written one protocol line per text line, with the side's own choice as a `>choice <token>`
// line where it was sent, to `tests/vectors/called_move_tags/<scenario>_<p1|p2>.txt`.
// `tests/called_move_tag_forms_test.rs` reads them in both forms.
//
//   node src/rust_sim/harness/probe_called_move_tags.js --showdown <built master checkout> [--write]
//
// The committed vectors are master 54ec6f0868122a11932f820f89494ad6acb0f733 (2026-12-24). The pinned
// `deps/pokemon-showdown` cannot regenerate them: it prints the bare form.
//
// Scenario     what the stream holds
//   sleeptalk    Snorlax's Sleep Talk calls an attack into a Pressure Zapdos, and Rest (the seed is searched for)
//   metronome    Clefable's Metronome into a Pressure Suicune, six turns
//   naturepower  Ludicolo's Nature Power calls Swift
//   mirrormove   Pidgeot's Mirror Move copies Snorlax's Body Slam
//   assist       Skitty's Assist calls a team-mate's move
//   chain        Clefable's Metronome calls Nature Power, which calls Swift (the seed is searched for)
const path = require('path');
const fs = require('fs');
const argv = process.argv.slice(2);
const at = argv.indexOf('--showdown');
if (at < 0 || !argv[at + 1]) {
  console.error('usage: probe_called_move_tags.js --showdown <built Showdown checkout newer than the pin> [--write]');
  process.exit(2);
}
const PS = path.resolve(argv[at + 1]);
const { BattleStream, getPlayerStreams } = require(path.join(PS, 'dist/sim/battle-stream.js'));
const { Teams } = require(path.join(PS, 'dist/sim/teams.js'));
const tick = () => new Promise((r) => setImmediate(r));
function mon(sp, mv, o = {}) {
  return { species: sp, name: sp, item: o.item || '', ability: o.ability || '', moves: mv, nature: 'Hardy',
    evs: { hp: 85, atk: 85, def: 85, spa: 85, spd: 85, spe: o.spe === undefined ? 85 : o.spe }, gender: o.gender || 'M',
    ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 100 };
}
const rep = (pair, n) => Array.from({ length: n }, () => pair);
const SC = {
  sleeptalk: { p1: [mon('Snorlax', ['rest', 'sleeptalk', 'bodyslam', 'return'], { ability: 'immunity', spe: 0 })],
               p2: [mon('Zapdos', ['thunderbolt', 'drillpeck', 'agility', 'substitute'], { ability: 'pressure' })],
               script: [['move 3', 'move 1'], ['move 1', 'move 3'], ['move 2', 'move 3'], ['move 2', 'move 3'], ['move 2', 'move 3']],
               want: /\|(Body Slam|Return)\|.*\[from\] move: Sleep Talk\n(.*\n)*.*\|Rest\|.*\[from\] move: Sleep Talk/ },
  metronome: { p1: [mon('Clefable', ['metronome', 'softboiled'], { ability: 'cutecharm', gender: 'F' })],
               p2: [mon('Suicune', ['calmmind', 'rest'], { ability: 'pressure', gender: 'N' })],
               script: rep(['move 1', 'move 1'], 6), want: /\[from\] move: Metronome/ },
  naturepower: { p1: [mon('Ludicolo', ['naturepower', 'raindance'], { ability: 'swiftswim' })],
                 p2: [mon('Suicune', ['calmmind', 'rest'], { ability: 'pressure', gender: 'N' })],
                 script: rep(['move 1', 'move 1'], 3), want: /\|Swift\|.*\[from\] move: Nature Power/ },
  mirrormove: { p1: [mon('Pidgeot', ['mirrormove', 'return'], { ability: 'keeneye' })],
                p2: [mon('Snorlax', ['bodyslam', 'curse'], { ability: 'immunity', spe: 0 })],
                script: [['move 2', 'move 1'], ['move 1', 'move 1'], ['move 1', 'move 1']], want: /\[from\] move: Mirror Move/ },
  assist: { p1: [mon('Skitty', ['assist', 'doubleedge'], { ability: 'cutecharm', gender: 'F' }), mon('Snorlax', ['bodyslam', 'earthquake', 'surf', 'icebeam'], { ability: 'immunity' })],
            p2: [mon('Suicune', ['calmmind', 'rest'], { ability: 'pressure', gender: 'N' })],
            script: rep(['move 1', 'move 1'], 3), want: /\[from\] move: Assist/ },
  chain: { p1: [mon('Clefable', ['metronome', 'softboiled'], { ability: 'cutecharm', gender: 'F' })],
           p2: [mon('Suicune', ['calmmind', 'rest'], { ability: 'pressure', gender: 'N' })],
           script: rep(['move 1', 'move 1'], 2), want: /\|Nature Power\|.*\[from\] move: Metronome\n(.*\n)*.*\[from\] move: Nature Power/ },
};
async function run(name, seed) {
  const sc = SC[name];
  const stream = new BattleStream();
  const streams = getPlayerStreams(stream);
  const out = { p1: [], p2: [] };
  for (const s of ['p1', 'p2']) {
    (async () => { for await (const ch of streams[s]) out[s].push(...ch.split('\n').filter((l) => !l.startsWith('|t:|'))); })();
  }
  streams.omniscient.write(`>start {"formatid":"gen3customgame","seed":${JSON.stringify(seed)}}`);
  streams.omniscient.write(`>player p1 ${JSON.stringify({ name: 'me', team: Teams.pack(sc.p1) })}`);
  streams.omniscient.write(`>player p2 ${JSON.stringify({ name: 'foe', team: Teams.pack(sc.p2) })}`);
  for (let i = 0; i < 20; i++) await tick();
  for (const pair of sc.script) {
    const b = stream.battle;
    if (b.ended) break;
    for (const [i, s] of [[0, 'p1'], [1, 'p2']]) {
      if (b.sides[i].activeRequest && !b.sides[i].activeRequest.wait) {
        out[s].push(`>choice ${pair[i]}`);
        streams.omniscient.write(`>${s} ${pair[i]}`);
      }
      for (let k = 0; k < 10; k++) await tick();
    }
    for (let k = 0; k < 20; k++) await tick();
  }
  return { p1: Teams.pack(sc.p1), p2: Teams.pack(sc.p2), out };
}
async function find(name) {
  // the first seed [n,2,3,4] whose p1 stream shows the scenario's line (the random callers need a search)
  for (let n = 1; n <= 4000; n++) {
    const r = await run(name, [n, 2, 3, 4]);
    if (SC[name].want.test(r.out.p1.join('\n'))) return { seed: [n, 2, 3, 4], r };
  }
  throw new Error(`${name}: no seed in 1..4000 shows ${SC[name].want}`);
}
(async () => {
  const write = argv.includes('--write');
  const dir = path.resolve(__dirname, '../tests/vectors/called_move_tags');
  if (write) fs.mkdirSync(dir, { recursive: true });
  for (const name of Object.keys(SC)) {
    const { seed, r } = await find(name);
    console.log(`${name} seed ${JSON.stringify(seed)}\n  p1 team ${r.p1}\n  p2 team ${r.p2}`);
    for (const s of ['p1', 'p2']) {
      const text = r.out[s].join('\n') + '\n';
      const f = path.join(dir, `${name}_${s}.txt`);
      if (write) fs.writeFileSync(f, text);
      else if (!fs.existsSync(f) || fs.readFileSync(f, 'utf8') !== text) console.log(`  ${s}: DIFFERS from ${f}`);
      else console.log(`  ${s}: matches ${f}`);
    }
  }
  process.exit(0);
})();
