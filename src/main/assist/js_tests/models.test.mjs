// What this browser keeps of a model, on an in-memory IndexedDB: only bytes with the announced hash, checked again on use.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';

const mem = {};
const later = (r, result) => queueMicrotask(() => {
	r.result = result;
	r.onsuccess?.();
});
globalThis.indexedDB = { open: () => {
	const r = {};
	const db = { objectStoreNames: { contains: (n) => n in mem }, createObjectStore: (n) => { mem[n] = new Map(); }, transaction: (n) => {
		const tx = { objectStore: () => ({
			get: (k) => ({ result: mem[n].get(k) }), put: (v, k) => (mem[n].set(k, v), {}), delete: (k) => (mem[n].delete(k), {}), getAllKeys: () => ({ result: [...mem[n].keys()] }),
		}) };
		queueMicrotask(() => tx.oncomplete());
		return tx;
	} };
	queueMicrotask(() => {
		r.result = db;
		r.onupgradeneeded();
		later(r, db);
	});
	return r;
} };
const models = await import('../extension/models.js');
const sha = (b) => createHash('sha256').update(b).digest('hex');
const bytes = new TextEncoder().encode('a network');
const model = (over = {}) => ({ id: 'm', name: 'M', sha256: 'cc', browser: { files: [{ name: 'network.onnx', sha256: sha(bytes), size: bytes.length, ...over }] } });
const box = (b) => ({ file: async (id, name) => {
	assert.deepEqual([id, name], ['m', 'network.onnx']);
	return new Blob([b]);
} });

test('a damaged or swapped download is not kept', async () => {
	for (const [b, m] of [[new TextEncoder().encode('a netwOrk'), model()], [bytes, model({ size: 3 })]]) {
		await assert.rejects(models.download(box(b), m, () => {}), /damaged/);
		assert.deepEqual(await models.stored(), {});
	}
	await assert.rejects(models.download(box(bytes), { ...model(), browser: null }), /no browser version/);
});

test('a good one is kept under its checkpoint\'s hash, and checked again on use', async () => {
	await models.download(box(bytes), model(), () => {});
	assert.equal((await models.stored()).cc.name, 'M');
	assert.deepEqual(await models.load('cc'), bytes);
	new Uint8Array(mem.models.get('cc').bytes)[0] ^= 1;
	await assert.rejects(models.load('cc'), /damaged/);
	await models.remove('cc');
	assert.equal(await models.load('cc'), null);
});
