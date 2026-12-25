// PROBE: the e-Reader berries (`gen3_ereader_berries_v1`) — one scripted gen3customgame battle on a Showdown checkout
// NEWER than the pin (they are legal gen 3 items on master since upstream 7a11af514, 2026-12-22; the pinned copy
// rejects them: `"drashberry" is an invalid item`). Each PLAYER stream is written one protocol line per text line,
// with the side's own choice as a `>choice <token>` line, to `tests/vectors/ereader_berries/drash_<p1|p2>.txt`.
// `tests/ereader_berries_test.rs` reads them.
//
//   node src/rust_sim/harness/probe_ereader_berries.js --showdown <built master checkout> [--write]
//
// The committed vectors are master 54ec6f0868122a11932f820f89494ad6acb0f733 (2026-12-24).
//
// The battle: Porygon2 holds a Drash Berry (cures poison). Blissey's Toxic lands, the berry is eaten
// (`-enditem|…|Drash Berry|[eat]`); Porygon2's Recycle brings it back (`-item|…|Drash Berry|[from] move: Recycle`);
// the next Toxic is cured again. Seat p1 HOLDS the berry (its `|request|` says so); seat p2 is SHOWN it.
const path = require('path');
const fs = require('fs');
const argv = process.argv.slice(2);
const at = argv.indexOf('--showdown');
if (at < 0 || !argv[at + 1]) {
  console.error('usage: probe_ereader_berries.js --showdown <built Showdown checkout newer than the pin> [--write]');
  process.exit(2);
}
const PS = path.resolve(argv[at + 1]);
const { BattleStream, getPlayerStreams } = require(path.join(PS, 'dist/sim/battle-stream.js'));
const { Teams } = require(path.join(PS, 'dist/sim/teams.js'));
const tick = () => new Promise((r) => setImmediate(r));
function mon(sp, mv, o = {}) {
  return { species: sp, name: sp, item: o.item || '', ability: o.ability || '', moves: mv, nature: 'Hardy',
    evs: { hp: 85, atk: 85, def: 85, spa: 85, spd: 85, spe: o.spe === undefined ? 85 : o.spe }, gender: o.gender || 'N',
    ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 100 };
}
const P1 = [mon('Porygon2', ['recycle', 'recover', 'thunderwave'], { ability: 'trace', item: 'drashberry' })];
const P2 = [mon('Blissey', ['toxic', 'softboiled'], { ability: 'naturalcure', gender: 'F', spe: 0 })];
const SCRIPT = [['move 2', 'move 1'], ['move 1', 'move 2'], ['move 2', 'move 1'], ['move 2', 'move 2']];
async function run(seed) {
  const stream = new BattleStream();
  const streams = getPlayerStreams(stream);
  const out = { p1: [], p2: [] };
  for (const s of ['p1', 'p2']) {
    (async () => { for await (const ch of streams[s]) out[s].push(...ch.split('\n').filter((l) => !l.startsWith('|t:|'))); })();
  }
  streams.omniscient.write(`>start {"formatid":"gen3customgame","seed":${JSON.stringify(seed)}}`);
  streams.omniscient.write(`>player p1 ${JSON.stringify({ name: 'me', team: Teams.pack(P1) })}`);
  streams.omniscient.write(`>player p2 ${JSON.stringify({ name: 'foe', team: Teams.pack(P2) })}`);
  for (let i = 0; i < 20; i++) await tick();
  for (const pair of SCRIPT) {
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
  return out;
}
(async () => {
  const want = /\|-enditem\|p1a: Porygon2\|Drash Berry\|\[eat\]\n(.*\n)*\|-item\|p1a: Porygon2\|Drash Berry\|\[from\] move: Recycle\n(.*\n)*\|-enditem\|p1a: Porygon2\|Drash Berry\|\[eat\]/;
  let found = null;
  for (let n = 1; n <= 400 && !found; n++) {
    const out = await run([n, 2, 3, 4]);
    if (want.test(out.p2.join('\n'))) found = { seed: [n, 2, 3, 4], out };
  }
  if (!found) throw new Error('no seed in 1..400 plays eat, Recycle, eat (Toxic missed every time?)');
  console.log(`drash seed ${JSON.stringify(found.seed)}\n  p1 team ${Teams.pack(P1)}\n  p2 team ${Teams.pack(P2)}`);
  const dir = path.resolve(__dirname, '../tests/vectors/ereader_berries');
  const write = argv.includes('--write');
  if (write) fs.mkdirSync(dir, { recursive: true });
  for (const s of ['p1', 'p2']) {
    const text = found.out[s].join('\n') + '\n';
    const f = path.join(dir, `drash_${s}.txt`);
    if (write) fs.writeFileSync(f, text);
    else if (!fs.existsSync(f) || fs.readFileSync(f, 'utf8') !== text) console.log(`  ${s}: DIFFERS from ${f}`);
    else console.log(`  ${s}: matches ${f}`);
  }
  process.exit(0);
})();
