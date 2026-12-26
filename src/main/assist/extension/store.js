// The add-on's own storage (IndexedDB, in the extension's origin: no web page can read it).
const STORES = ['kv', 'battles', 'models', 'guesses', 'saves'];       // `saves`: the owner's games on their way to the box (`save.js`)
let db = null;

function open() {
	db ??= new Promise((ok, bad) => {
		const r = indexedDB.open('gen3ai', 2);
		r.onupgradeneeded = () => {
			for (const s of STORES) if (!r.result.objectStoreNames.contains(s)) r.result.createObjectStore(s, s === 'guesses' ? { autoIncrement: true } : undefined);
		};
		r.onsuccess = () => ok(r.result);
		r.onerror = () => bad(r.error);
	});
	return db;
}

async function run(store, mode, fn) {
	const d = await open();
	return new Promise((ok, bad) => {
		const tx = d.transaction(store, mode);
		const req = fn(tx.objectStore(store));
		tx.oncomplete = () => ok(req?.result);
		tx.onerror = () => bad(tx.error);
		tx.onabort = () => bad(tx.error);
	});
}

export const get = (store, key) => run(store, 'readonly', (s) => s.get(key));
export const put = (store, key, value) => run(store, 'readwrite', (s) => s.put(value, key));
export const add = (store, value) => run(store, 'readwrite', (s) => s.add(value));
export const del = (store, key) => run(store, 'readwrite', (s) => s.delete(key));
export const clear = (store) => run(store, 'readwrite', (s) => s.clear());
export const all = (store) => run(store, 'readonly', (s) => s.getAll());
export const keys = (store) => run(store, 'readonly', (s) => s.getAllKeys());

// (`rulesAccepted`: the number of the notice's text that was accepted, `rules.js`; 1.2.2 stored `rulesSeen: true` instead, which it still reads.
// `saveOthers`: "save other games too", games that are not on Showdown, as test games apart from the owner's: off unless set)
export const DEFAULTS = { url: '', token: '', backend: 'box', model: 'best', guessFirst: false, rulesAccepted: null, rulesAcceptedAt: null, simple: false, autoDelay: 1, saveGames: true, saveOthers: false, onButtons: true, marks: true, split: true };
export const settings = async () => ({ ...DEFAULTS, ...(await get('kv', 'settings')) });
export const saveSettings = async (patch) => put('kv', 'settings', { ...(await settings()), ...patch });
