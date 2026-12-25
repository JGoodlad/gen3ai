// The reader in this browser: the same Rust reader the box runs, compiled to WebAssembly (`reader_wasm/`). It reads its
// name and type tables from files, so it gets a tiny read-only file system holding exactly those, and nothing else:
// no network, no clock, no environment beyond the one variable that names the directory.
import { ReaderRefused } from './session.js';

const DIR = '/data';
const ENV = `POKESIM_DATA_DIR=${DIR}\0`;
const OK = 0;
const BADF = 8;
const NOENT = 44;
const NOTSUP = 58;
const utf8 = new TextEncoder();
const text = new TextDecoder('utf-8', { fatal: true });

/** The WASI calls the reader makes, over `files` (name -> bytes). */
function wasi(files, memory, say) {
	const fds = new Map();
	let next = 4;
	const v = () => new DataView(memory().buffer);
	const u8 = () => new Uint8Array(memory().buffer);
	const stat = (at, size, dir) => {
		u8().fill(0, at, at + 64);
		v().setUint8(at + 16, dir ? 3 : 4);
		v().setBigUint64(at + 32, BigInt(size), true);
	};
	const find = (ptr, len) => files.get(text.decode(u8().slice(ptr, ptr + len)).replace(/^\.?\/*/, '').replace(/^data\//, ''));
	return {
		random_get(ptr, len) {
			u8().fill(0, ptr, ptr + len);       // hash-map seeds only: a fixed one keeps a replay a replay
			return OK;
		},
		environ_sizes_get(count, size) {
			v().setUint32(count, 1, true);
			v().setUint32(size, ENV.length, true);
			return OK;
		},
		environ_get(list, buf) {
			v().setUint32(list, buf, true);
			u8().set(utf8.encode(ENV), buf);
			return OK;
		},
		fd_prestat_get(fd, at) {
			if (fd !== 3) return BADF;
			v().setUint32(at, 0, true);
			v().setUint32(at + 4, DIR.length, true);
			return OK;
		},
		fd_prestat_dir_name(fd, ptr, len) {
			if (fd !== 3) return BADF;
			u8().set(utf8.encode(DIR).slice(0, len), ptr);
			return OK;
		},
		path_open(_dir, _flags, path, len, _of, _rights, _inh, _fdflags, out) {
			const data = find(path, len);
			if (!data) return NOENT;
			fds.set(next, { data, pos: 0 });
			v().setUint32(out, next++, true);
			return OK;
		},
		path_filestat_get(_dir, _flags, path, len, out) {
			const data = find(path, len);
			if (!data) return NOENT;
			stat(out, data.length, false);
			return OK;
		},
		fd_filestat_get(fd, out) {
			const f = fds.get(fd);
			if (!f) return BADF;
			stat(out, f.data.length, false);
			return OK;
		},
		fd_fdstat_get(fd, out) {
			u8().fill(0, out, out + 24);
			v().setUint8(out, fd === 3 ? 3 : 4);
			v().setBigUint64(out + 8, ~0n & 0xffffffffffffffffn, true);
			v().setBigUint64(out + 16, ~0n & 0xffffffffffffffffn, true);
			return OK;
		},
		fd_read(fd, iovs, n, out) {
			const f = fds.get(fd);
			if (!f) return BADF;
			let got = 0;
			for (let i = 0; i < n; i++) {
				const ptr = v().getUint32(iovs + 8 * i, true);
				const chunk = f.data.subarray(f.pos, f.pos + v().getUint32(iovs + 8 * i + 4, true));
				u8().set(chunk, ptr);
				f.pos += chunk.length;
				got += chunk.length;
			}
			v().setUint32(out, got, true);
			return OK;
		},
		fd_write(_fd, iovs, n, out) {        // a panic's message on stderr
			let sent = 0;
			for (let i = 0; i < n; i++) {
				const ptr = v().getUint32(iovs + 8 * i, true);
				const len = v().getUint32(iovs + 8 * i + 4, true);
				say(new TextDecoder().decode(u8().slice(ptr, ptr + len)));
				sent += len;
			}
			v().setUint32(out, sent, true);
			return OK;
		},
		fd_close(fd) {
			return fds.delete(fd) ? OK : BADF;
		},
		fd_seek: () => NOTSUP,
		proc_exit(code) {
			throw new Error(`the reader exited (${code})`);
		},
	};
}

/** One instance of the module: `call(fn, arg?)` -> its answer, or `ReaderRefused`. A failure is sticky, as the box's reader is. */
async function instance(module, files, what) {
	let ex = null;
	let said = '';
	const imports = wasi(files, () => ex.memory, (s) => {
		said += s;
	});
	ex = (await WebAssembly.instantiate(module, { wasi_snapshot_preview1: imports })).exports;
	ex._initialize?.();
	return {
		call(fn, arg) {
			if (!ex) throw new ReaderRefused(`${what} has already failed`);
			let rc;
			try {
				if (arg === undefined) rc = ex[fn]();
				else {
					const b = utf8.encode(arg);
					const at = ex.ar_alloc(b.length);
					new Uint8Array(ex.memory.buffer).set(b, at);
					rc = ex[fn](b.length);
				}
				const answer = text.decode(new Uint8Array(ex.memory.buffer).slice(ex.ar_out_ptr(), ex.ar_out_ptr() + ex.ar_out_len()));
				if (rc === 0) return answer;
				throw new ReaderRefused(answer);
			} catch (e) {
				ex = null;
				throw e instanceof ReaderRefused ? e : new ReaderRefused(`the reader failed: ${said.trim() || e.message}`);
			}
		},
		close() {
			ex = null;
		},
	};
}

/** `load(wasm bytes, {file name: bytes})` -> `openReader(q, ops)`, the box backend's interface. `openReader.damage(question)`
 *  is the damage calculation by itself (`reader_wasm/src/wire.rs`), on an instance that holds no battle. */
export async function loadReader(wasmBytes, dataFiles) {
	const module = await WebAssembly.compile(wasmBytes);
	const files = new Map(Object.entries(dataFiles));
	let lone = null;

	async function openReader({ side, name, team }, ops) {
		const { call, close } = await instance(module, files, 'this battle\'s reader');
		call('ar_open', JSON.stringify({ side, name, team }));
		const reader = {
			feed: async (lines) => ({ frame: call('ar_feed', JSON.stringify(lines)) || null }),
			choose: async (token) => {
				call('ar_choose', token);
			},
			label: async () => ({ label: JSON.parse(call('ar_label')) }),
			/** The damage and speed numbers of the position read so far (`reader_wasm/src/board.rs`). */
			calc: async (sets) => JSON.parse(call('ar_calc', JSON.stringify(sets))),
			/** One write for a reader that serves those numbers only: the same reading, a line at a time, so that what each hit
			 *  did to a Substitute is followed. `sets`: the question last asked of `calc` (null before the first). */
			feedCalc: async (lines, sets = null) => {
				call('ar_feed_calc', JSON.stringify({ ...(sets || {}), lines }));
			},
			close: async () => close(),
			replayed: { frame: null, at: null, label: null },
		};
		for (const [i, op] of ops.entries()) {
			if (op.c !== undefined) await reader.choose(op.c);
			else {
				const { frame } = await reader.feed(op.w);
				if (frame) Object.assign(reader.replayed, { frame, at: i });
			}
		}
		if (reader.replayed.frame) reader.replayed.label = (await reader.label()).label;
		return reader;
	}
	openReader.damage = async (question) => {
		lone ??= await instance(module, files, 'the calculation');
		try {
			return JSON.parse(lone.call('ar_damage', JSON.stringify(question)));
		} catch (e) {
			lone = null;         // a bad question refuses; the next one gets a fresh instance
			throw e;
		}
	};
	return openReader;
}
