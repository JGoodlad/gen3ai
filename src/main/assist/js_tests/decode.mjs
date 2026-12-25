// Decode one decision's arrays (stdin: {row, outputs}) with the extension's own decoder; print it. For the oracle test.
import fs from 'node:fs';
import { decodeArrays, Decoder } from '../extension/decode.js';

const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const d = new Decoder(tables);
const out = JSON.parse(fs.readFileSync(0, 'utf8')).map(({ row, outputs }) => {
	const a = decodeArrays({ ...outputs, row });
	const slots = d.oppSlots(a.row);
	return { slots, intent: d.intent(a), team: d.expectedTeam(a, slots), mons: d.mons(a, slots), belief: [0, 1, 2, 3, 4, 5].map((j) => d.moveBelief(a, j).slice(0, 8)) };
});
console.log(JSON.stringify(out));
