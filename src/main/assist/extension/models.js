// The models kept in this browser: downloaded from the box, checked against the catalogue's hash, stored, listed.
import * as store from './store.js';

const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');

/** checkpoint sha256 -> {name, size, at} of every model stored here. */
export async function stored() {
	const out = {};
	for (const k of await store.keys('models')) {
		const { name, size, at } = await store.get('models', k);
		out[k] = { name, size, at };
	}
	return out;
}

/** Download a catalogue model's browser file. Nothing is stored unless its bytes are the ones the box announced. */
export async function download(box, model, onProgress) {
	const file = model.browser?.files?.[0];
	if (!file) throw new Error(`the box has no browser version of ${model.name}`);
	const blob = await box.file(model.id, file.name, onProgress);
	const bytes = await blob.arrayBuffer();
	const got = hex(await crypto.subtle.digest('SHA-256', bytes));
	if (got !== file.sha256 || bytes.byteLength !== file.size) throw new Error(`${model.name}: the download is damaged (its hash is not the one the box announced)`);
	await store.put('models', model.sha256, { name: model.name, size: file.size, at: Date.now(), sha256: file.sha256, bytes });
}

export const remove = (sha256) => store.del('models', sha256);

/** The stored bytes, checked again. */
export async function load(sha256) {
	const m = await store.get('models', sha256);
	if (!m) return null;
	if (hex(await crypto.subtle.digest('SHA-256', m.bytes)) !== m.sha256) throw new Error('the stored model is damaged: delete it and download it again');
	return new Uint8Array(m.bytes);
}
