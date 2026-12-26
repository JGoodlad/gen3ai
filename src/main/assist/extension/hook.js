// Runs in the page's own world, before the Showdown client: sees every websocket message the client sees, in order,
// and nothing else about the page. Both Showdown clients are covered: the current one (SockJS or a plain WebSocket on
// the page) and the newer one, which holds its socket in a worker.
(() => {
	const TAG = 'gen3ai-hook';
	const DEMO_PORT = '9722';                                 // `main.assist.demo` PAGE_PORT
	// what a sent choice looks like is known in one place (`choice.js`, loaded just before this file); the page keeps no handle on it
	const { splitSent, autoplayable } = globalThis.Gen3Choice;
	delete globalThis.Gen3Choice;
	let port = null;
	let nextConn = 0;
	const early = [];
	const senders = new Map();       // connection id -> send(text)
	let autoText = null;             // the text autoplay is sending right now

	const emit = (ev) => (port ? port.postMessage(ev) : early.push(ev));
	/** The demo's own page, in its Watch scene. The page says so on its root element; a page from before it did keeps
	 *  the scene of the game it started in its session storage (`demo_page/demo.js` `save`). */
	const watching = () => {
		if (location.port !== DEMO_PORT) return false;
		if ((document.documentElement.dataset.gen3aiMode || '').split(' ').includes('watch')) return true;
		try {
			return JSON.parse(sessionStorage.getItem('gd') || 'null')?.scene === 'watch';
		} catch {
			return false;
		}
	};

	addEventListener('message', (e) => {
		if (e.source !== window || e.data !== TAG || port || !e.ports[0]) return;
		e.stopImmediatePropagation();
		port = e.ports[0];
		port.onmessage = ({ data }) => {
			// THE ONE PLACE this add-on writes to a socket. It does so only on the demo's own page (its port) while that page
			// says it is in its Watch scene, and only a choice in a battle room. On any other page nothing is ever sent:
			// in a battle of your own the add-on informs, and you play every move.
			const send = watching() && data.t === 'send' && autoplayable(data.text) && senders.get(data.c);
			if (!send) return;
			autoText = data.text;
			try {
				send(data.text);
			} finally {
				autoText = null;
			}
		};
		for (const ev of early.splice(0)) port.postMessage(ev);
	});

	// The number of the request each battle room has open, written on the page's root element THE MOMENT the message is
	// here, before the client itself has seen it (this listener was added first). The marks under the client's buttons
	// (`press.js`) read it at the click: a mark drawn for one request never presses a button of the next one, however
	// close the click and the new turn are. (The add-on's own pages hear of the request a moment later, by message.)
	const open = new Map();
	const noteRequest = (text) => {
		const at = text.indexOf('\n|request|');
		if (at < 0) return;
		const room = text.slice(1, text.indexOf('\n'));
		let rqid = 'x';                 // a request this add-on cannot read: no mark may press for it
		try {
			const n = JSON.parse(text.slice(at + '\n|request|'.length).split('\n')[0] || 'null')?.rqid;
			if (Number.isInteger(n)) rqid = n;
		} catch { /* 'x' */ }
		open.delete(room);
		open.set(room, rqid);
		while (open.size > 6) open.delete(open.keys().next().value);
		try {
			document.documentElement.setAttribute('data-gen3ai-rq', [...open].map(([r, q]) => `${r}=${q}`).join(' '));
		} catch { /* no page yet */ }
	};

	// Only what the add-on needs leaves the page: battle rooms, our own name, the team and choices we send.
	const inbound = (c, text) => {
		if (typeof text !== 'string') return;
		if (text.startsWith('>battle-')) {
			noteRequest(text);
			emit({ t: 'in', c, text, at: Date.now() });
		} else if (text.includes('|updateuser|')) {
			for (const ln of text.split('\n')) if (ln.startsWith('|updateuser|')) emit({ t: 'in', c, text: ln.split('|').slice(0, 4).join('|') });
		}
	};
	const outbound = (c, text) => {
		if (typeof text !== 'string') return;
		if (/^\|?\/utm /.test(text) || splitSent(text)) {
			emit({ t: 'out', c, text, auto: text === autoText, at: Date.now() });
		}
	};

	// SockJS wraps messages: a["m1","m2"] in, ["m"] out. A plain WebSocket carries them as they are.
	const unwrapIn = (sockjs, data) => {
		if (!sockjs) return [data];
		if (data[0] !== 'a') return [];
		try {
			return JSON.parse(data.slice(1));
		} catch {
			return [];
		}
	};
	const unwrapOut = (sockjs, data) => {
		if (!sockjs) return [data];
		try {
			return JSON.parse(data);
		} catch {
			return [];
		}
	};

	const NativeWS = window.WebSocket;
	window.WebSocket = new Proxy(NativeWS, {
		construct(target, args, newTarget) {
			const ws = Reflect.construct(target, args, newTarget === window.WebSocket ? target : newTarget);
			const url = String(args[0]);
			if (!/\/websocket(\?|$)/.test(url)) return ws;
			const c = ++nextConn;
			const sockjs = /\/\d{3}\/[^/]+\/websocket(\?|$)/.test(url);
			const send = ws.send.bind(ws);
			const at = new URL(url, location.href);
			emit({ t: 'conn', c, host: at.hostname, port: at.port });
			ws.addEventListener('message', (e) => {
				if (typeof e.data === 'string') for (const m of unwrapIn(sockjs, e.data)) inbound(c, m);
			});
			ws.addEventListener('close', () => {
				senders.delete(c);
				emit({ t: 'close', c });
			});
			ws.send = (data) => {
				if (typeof data === 'string') for (const m of unwrapOut(sockjs, data)) outbound(c, m);
				return send(data);
			};
			senders.set(c, (text) => ws.send(sockjs ? JSON.stringify([text]) : text));
			return ws;
		},
	});

	const NativeWorker = window.Worker;
	if (NativeWorker) {
		window.Worker = new Proxy(NativeWorker, {
			construct(target, args, newTarget) {
				const w = Reflect.construct(target, args, newTarget === window.Worker ? target : newTarget);
				if (!/client-connection-worker/.test(String(args[0]))) return w;
				const post = w.postMessage.bind(w);
				let c = 0;
				w.addEventListener('message', ({ data: d }) => {
					if (d?.type === 'message') inbound(c, d.data);
					else if (d?.type === 'disconnected') emit({ t: 'close', c });
				});
				w.postMessage = (m, ...rest) => {
					if (m?.type === 'connect') {
						c = ++nextConn;
						emit({ t: 'conn', c, host: String(m.server?.host || ''), port: String(m.server?.port || '') });
						senders.set(c, (text) => w.postMessage({ type: 'send', data: text }));
					} else if (m?.type === 'send') outbound(c, m.data);
					return post(m, ...rest);
				};
				return w;
			},
		});
	}
})();
