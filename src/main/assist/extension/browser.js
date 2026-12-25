// This browser as a backend: the WebAssembly reader and the exported network, both inside the add-on. Same interface
// as `box.js`. Its code is in the add-on's own `vendor/` folder (an add-on may not download code); only models are fetched.
import * as models from './models.js';
import { loadNetwork } from './network.js';
import { loadReader } from './reader.js';

const url = (p) => new URL(`./vendor/${p}`, import.meta.url).href;
let parts = null;
let net = null;          // {sha256, run}

/** What this add-on can do by itself: {reader_build}, or null for an add-on packed without the browser backend. */
export const about = fetch(url('manifest.json')).then((r) => (r.ok ? r.json() : null), () => null);

async function load(tables) {
	const bytes = async (p) => new Uint8Array(await (await fetch(url(p))).arrayBuffer());
	const data = Object.fromEntries(await Promise.all(tables.reader_data.map(async (n) => [n, await bytes(`data/${n}`)])));
	const ort = await import(url('ort/ort.wasm.min.mjs'));
	ort.env.wasm.numThreads = 1;
	ort.env.wasm.wasmPaths = url('ort/');
	return { ort, openReader: await loadReader(await bytes('reader.wasm'), data) };
}

/** Smogon's sets for the damage numbers (`tables.py` `build_sets`), or null in an add-on packed without them. */
export const sets = () => fetch(url('sets.json')).then((r) => (r.ok ? r.json() : null), () => null);

export async function openReader(tables, q, ops) {
	parts ??= load(tables);
	return (await parts).openReader(q, ops);
}

/** One network is held at a time; loading one takes a few seconds, then a decision is tens of milliseconds. */
export async function network(tables, sha256) {
	if (net?.sha256 !== sha256) {
		parts ??= load(tables);
		const { ort } = await parts;
		const bytes = await models.load(sha256);
		if (!bytes) return null;
		net = { sha256, run: loadNetwork(ort, bytes) };
		net.run.catch(() => {
			net = null;
		});
	}
	return net.run;
}
