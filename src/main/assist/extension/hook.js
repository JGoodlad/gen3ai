// Runs in the page's own world, before the Showdown client: sees every websocket message the client sees, in order,
// and nothing else about the page. Both Showdown clients are covered: the current one (SockJS or a plain WebSocket on
// the page) and the newer one, which holds its socket in a worker.
(() => {
	const TAG = 'gen3ai-hook';
	let port = null;
	let nextConn = 0;
	const early = [];
	const senders = new Map();       // connection id -> send(text)
	let autoText = null;             // the text autoplay is sending right now

	const emit = (ev) => (port ? port.postMessage(ev) : early.push(ev));

	addEventListener('message', (e) => {
		if (e.source !== window || e.data !== TAG || port || !e.ports[0]) return;
		e.stopImmediatePropagation();
		port = e.ports[0];
		port.onmessage = ({ data }) => {
			const send = data.t === 'send' && senders.get(data.c);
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

	// Only what the add-on needs leaves the page: battle rooms, our own name, the team and choices we send.
	const inbound = (c, text) => {
		if (typeof text !== 'string') return;
		if (text.startsWith('>battle-')) emit({ t: 'in', c, text });
		else if (text.includes('|updateuser|')) {
			for (const ln of text.split('\n')) if (ln.startsWith('|updateuser|')) emit({ t: 'in', c, text: ln.split('|').slice(0, 4).join('|') });
		}
	};
	const outbound = (c, text) => {
		if (typeof text !== 'string') return;
		if (/^\|?\/utm /.test(text) || /^battle-[^|]*\|\/(choose|move|switch|undo)\b/.test(text)) {
			emit({ t: 'out', c, text, auto: text === autoText });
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
