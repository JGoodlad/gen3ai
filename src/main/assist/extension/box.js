// The box as a backend: its reader and its network, over HTTP. Every request is a POST with the token in a header.
import { decodeArrays } from './decode.js';
import { ReaderRefused, Unreachable } from './session.js';

export class BoxError extends Error {
	constructor(code, message, status) {
		super(message);
		this.code = code;
		this.status = status;
	}
}

export class Box {
	constructor({ url, token, fetch: f = (...a) => fetch(...a), timeoutMs = 20000, retries = 2, pauseMs = 700 }) {
		Object.assign(this, { url: url.replace(/\/+$/, ''), token, f, timeoutMs, retries, pauseMs });
	}

	async raw(path, body, timeoutMs = this.timeoutMs) {
		const ctl = new AbortController();
		const timer = setTimeout(() => ctl.abort(), timeoutMs);
		try {
			return await this.f(this.url + path, {
				method: 'POST', cache: 'no-store', credentials: 'omit', redirect: 'error', signal: ctl.signal,
				headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${this.token}` }, body: JSON.stringify(body),
			});
		} catch (e) {
			throw new BoxError('network', `the box at ${this.url} did not answer (${e.name === 'AbortError' ? 'timeout' : e.message})`, 0);
		} finally {
			clearTimeout(timer);
		}
	}

	async call(path, body = {}, timeoutMs = this.timeoutMs) {
		const res = await this.raw(path, body, timeoutMs);
		let obj;
		try {
			obj = await res.json();
		} catch {
			throw new BoxError('network', `the box answered ${res.status} with something that is not its own reply`, res.status);
		}
		if (!res.ok) throw new BoxError(obj.error?.code || 'error', obj.error?.message || `status ${res.status}`, res.status);
		return obj;
	}

	/** A numbered call may be repeated: the box answers a repeat from memory. */
	async callAgain(path, body) {
		for (let i = 0; ; i++) {
			try {
				return await this.call(path, body);
			} catch (e) {
				if (e.code !== 'network' || i >= this.retries) throw e;
				await new Promise((r) => setTimeout(r, this.pauseMs));
			}
		}
	}

	hello(timeoutMs = this.timeoutMs) { return this.call('/v1/hello', {}, timeoutMs); }

	async openReader({ room, side, name, team }, ops) {
		const run = async (path, body) => {
			try {
				return await this.callAgain(path, body);
			} catch (e) {
				if (e.code === 'refused' || e.code === 'halted') throw new ReaderRefused(e.message, true);
				throw new Unreachable(e.message);
			}
		};
		const { sid, frame, at, label } = await run('/v1/reader/open', { room, side, name, team, ops });
		let n = 0;
		return {
			replayed: { frame, at, label },
			feed: (lines) => run('/v1/reader/feed', { sid, n: ++n, lines }),
			choose: (token) => run('/v1/reader/choose', { sid, n: ++n, token }),
			label: () => run('/v1/reader/label', { sid }),
			close: () => this.call('/v1/reader/close', { sid }),
		};
	}

	/** The network over one row. `model` = a catalogue id. */
	async infer(model, frame) {
		const r = await this.callAgain('/v1/infer', { model, row: frame.b64, mask: frame.mask });
		return { out: decodeArrays(r.outputs), ms: r.ms, sha256: r.sha256 };
	}

	halt(refusal) { return this.call('/v1/halt', refusal); }

	async file(model, name, onProgress = () => {}) {
		const res = await this.raw('/v1/model/file', { model, file: name }, 600000);
		if (!res.ok) throw new BoxError('file', `the box refused the file (status ${res.status})`, res.status);
		const total = Number(res.headers.get('Content-Length')) || 0;
		const parts = [];
		let got = 0;
		const rd = res.body.getReader();
		for (;;) {
			const { done, value } = await rd.read();
			if (done) break;
			parts.push(value);
			got += value.length;
			onProgress(got, total);
		}
		return new Blob(parts);
	}
}
