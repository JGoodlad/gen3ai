// Between the page and the add-on's core: carries the hook's events out in order, and draws what comes back.
(() => {
	const channel = new MessageChannel();
	const hook = channel.port1;
	postMessage('gen3ai-hook', location.origin, [channel.port2]);

	let core = null;
	let seq = 0;
	const page = crypto.randomUUID();
	const log = [];                 // every event of this page load: a restarted core hears them all again
	const panel = new globalThis.Gen3Panel({
		guess: (room, id, key) => say({ t: 'guess', room, id, key }),
		guessFirst: (on) => say({ t: 'guessFirst', on }),
		rulesSeen: () => say({ t: 'rulesSeen' }),
		auto: (on) => {
			auto = on;                    // the switch in the page is the last word: off here means nothing is sent
			say({ t: 'auto', on });
		},
	});
	let auto = false;

	const say = (m) => {
		try {
			core?.postMessage(m);
		} catch { /* reconnecting */ }
	};

	hook.onmessage = ({ data }) => {
		const m = { t: 'ev', page, seq: ++seq, ev: data };
		log.push(m);
		say(m);
	};

	async function connect() {
		if (!chrome.runtime?.id) {
			// the add-on was reloaded or removed under this page: it can only come back with the page
			panel.fatal('The add-on was updated. Reload this page to use it.');
			return;
		}
		const late = new Promise((r) => setTimeout(r, 5000));
		const r = await Promise.race([chrome.runtime.sendMessage('ensure-core').catch(() => null), late]);
		if (!r?.ok) {
			setTimeout(connect, 1000);
			return;
		}
		const port = chrome.runtime.connect({ name: 'page' });
		let again = false;
		const retry = () => {
			if (again) return;
			again = true;
			if (core === port) core = null;
			if (auto) panel.auto(false, 'Autoplay stopped: the add-on restarted.');
			auto = false;
			setTimeout(connect, 500);
		};
		port.onDisconnect.addListener(retry);
		port.onMessage.addListener((m) => {
			if (m.t === 'up') {
				core = port;
				for (const e of log) core.postMessage(e);
			} else if (m.t === 'view') panel.view(m.view);
			else if (m.t === 'auto') {
				auto = m.on && auto;
				panel.auto(auto, m.why);
			} else if (m.t === 'send' && auto) hook.postMessage({ t: 'send', c: m.c, text: m.text });
		});
		setTimeout(() => {
			if (core === port || again) return;
			port.disconnect();
			retry();
		}, 3000);
	}
	connect();
})();
