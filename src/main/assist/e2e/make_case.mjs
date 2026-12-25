// Record a short scripted battle in Showdown's own simulator as one side reads it: a permanent test case.
//   node make_case.mjs CASE.json > testdata/cases/NAME.json
// CASE.json: {"note": why the case exists, "seed": [4 numbers], "ours": packed team, "theirs": packed team,
//             "turns": [[our choice, their choice], …]}   (choices as the simulator takes them: "move 1", "switch 2")
// The output is a record like `record.py`'s (room, name, team, messages) for player 1, with the other side's team beside
// it ("foe"), so that a test can enter the true set. No server, no network, no names of people: the players are
// "Player" and "Opponent". The clock lines are fixed, so that the same script records the same file.
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const ps = path.resolve(process.env.SHOWDOWN || path.join(here, '../../../../deps/pokemon-showdown'));
const { BattleStream, getPlayerStreams } = require(path.join(ps, 'dist/sim/battle-stream'));
const spec = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));

const streams = getPlayerStreams(new BattleStream());
const messages = [];
(async () => {
	// (the simulator sends a turn's lines and then our request by itself, as a server does)
	for await (const chunk of streams.p1) messages.push(messages.length ? chunk.split('\n') : ['|init|battle', '|title|Player vs. Opponent', ...chunk.split('\n')]);
})();
const tick = () => new Promise((r) => setTimeout(r, 0));
streams.omniscient.write(`>start ${JSON.stringify({ formatid: 'gen3ou', seed: spec.seed })}`);
streams.omniscient.write(`>player p1 ${JSON.stringify({ name: 'Player', team: spec.ours })}`);
streams.omniscient.write(`>player p2 ${JSON.stringify({ name: 'Opponent', team: spec.theirs })}`);
for (let i = 0; i < 4; i++) await tick();
for (const [mine, theirs] of spec.turns) {
	if (mine) streams.omniscient.write(`>p1 ${mine}`);
	if (theirs) streams.omniscient.write(`>p2 ${theirs}`);
	for (let i = 0; i < 4; i++) await tick();
}
for (const m of messages) for (let i = 0; i < m.length; i++) if (m[i].startsWith('|t:|')) m[i] = '|t:|1798000000';
console.log(JSON.stringify({ note: spec.note, made_by: 'e2e/make_case.mjs', room: `battle-gen3ou-${spec.room || 1}`, name: 'Player', team: spec.ours, foe: spec.theirs, turns: spec.turns, messages }));
process.exit(0);
