// Between the page and the add-on's core: carries the hook's events out in order, and draws what comes back.
(() => {
	const channel = new MessageChannel();
	const hook = channel.port1;
	postMessage('gen3ai-hook', location.origin, [channel.port2]);

	let core = null;
	let seq = 0;
	// (not randomUUID: Chrome keeps that from a plain-http page, which the demo's is)
	const page = Array.from(crypto.getRandomValues(new Uint32Array(4)), (x) => x.toString(16)).join('-');
	const log = [];                 // every event of this page load: a restarted core hears them all again
	const panel = new globalThis.Gen3Panel({
		guess: (room, id, key) => say({ t: 'guess', room, id, key }),
		set: (key, on) => say({ t: 'set', key, on }),
		rulesSeen: () => say({ t: 'rulesSeen' }),
		gameMark: (room, set) => say({ t: 'gamemark', room, set }),
		auto: (on) => {
			auto = on && watching();      // the switch in the page is the last word: off here means nothing is sent
			say({ t: 'auto', on: auto });
		},
	}, chrome.runtime.getManifest().version);       // the title bar shows which add-on this is
	let auto = false;

	// "Forfeit, mark inconclusive" in Showdown's own forfeit popup (`press.js`, the one file that presses a control of the
	// client): the core stores the mark and says whether it did; nothing is pressed unless it did, within about a second.
	const leaving = new Map();          // nonce -> what to call with the core's answer
	const forfeit = new globalThis.Gen3Press.ForfeitOption({
		rooms: () => [...panel.views.values()].filter((v) => v.mine).map((v) => v.room),
		store: (room) => new Promise((done) => {
			const nonce = Array.from(crypto.getRandomValues(new Uint32Array(2)), (x) => x.toString(16)).join('');
			leaving.set(nonce, done);
			setTimeout(() => leaving.delete(nonce) && done(false), 1500);
			say({ t: 'leave', room, nonce });
		}),
	});
	const startForfeit = () => (document.documentElement ? forfeit.start() : setTimeout(startForfeit, 20));
	startForfeit();

	const say = (m) => {
		try {
			core?.postMessage(m);
		} catch { /* reconnecting */ }
	};

	// whether our pick can be seen right now, said when it changes (the saved game keeps how long it was on screen before a choice)
	let lastSeen = '';
	const tellSeen = () => {
		const v = panel.current?.();
		if (!v || v.status !== 'ready' || !v.id) return;
		const shown = !panel.min && panel.host?.style.display !== 'none' && document.visibilityState === 'visible';
		// (`tab`: whether this tab is in front, so that a pick that could not be seen says why)
		const m = { t: 'seen', room: v.room, id: v.id, pick: shown && !v.hidden && !!v.pick?.length, panel: panel.min ? 'minimised' : v.simple ? 'simple' : 'full',
			tab: document.visibilityState, guess: v.guessFirst ? (v.hidden ? 'hidden' : 'revealed') : 'off' };
		const key = JSON.stringify(m);
		if (key === lastSeen) return;
		lastSeen = key;
		say({ ...m, at: Date.now() });
	};
	setInterval(tellSeen, 500);
	document.addEventListener('visibilitychange', tellSeen);

	hook.onmessage = ({ data }) => {
		const m = { t: 'ev', page, seq: ++seq, ev: data };
		log.push(m);
		say(m);
	};

	/** The client plays each turn as an animation that takes longer than the network: let the picture catch up (it then
	 *  shows the choice buttons), and only then start the pause. A battle that is not on screen is not waited for. */
	async function caughtUp(room, ms) {
		const buttons = 'button[name=chooseMove], button[name=chooseSwitch], button[data-cmd^="/choose"], button[data-cmd^="/move"], button[data-cmd^="/switch"]';
		const end = Date.now() + 20000;
		while (auto && Date.now() < end) {
			const el = document.getElementById(`room-${room}`);
			if (!el || !el.offsetParent || [...el.querySelectorAll(buttons)].some((b) => b.offsetParent)) break;
			await new Promise((r) => setTimeout(r, 150));
		}
		await new Promise((r) => setTimeout(r, demo && ms <= 1000 ? 400 : ms));
	}

	/** Why Chrome's last call failed, or null. READING it is what tells Chrome the failure was handled: one left unread is
	 *  reported on the add-on's Errors button ("Unchecked runtime.lastError: Could not establish connection. Receiving end
	 *  does not exist."), which is all that happens when this page connects before the add-on's core page listens. */
	const failure = () => chrome.runtime?.lastError?.message || null;

	async function connect() {
		if (!chrome.runtime?.id) {
			// the add-on was reloaded or removed under this page: it can only come back with the page
			panel.fatal('The add-on was updated. Reload this page to use it.');
			return;
		}
		const late = new Promise((r) => setTimeout(r, 5000));
		const r = await Promise.race([chrome.runtime.sendMessage('ensure-core').catch(() => (failure(), null)), late]);
		if (!r?.ok) {
			setTimeout(connect, 1000);
			return;
		}
		const port = chrome.runtime.connect({ name: 'page' });
		let again = false;
		const retry = () => {
			failure();                 // the core is not up yet, or went away: expected, and tried again below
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
				if (demo) mode();
				for (const e of log) core.postMessage(e);
			} else if (m.t === 'left') {
				const done = leaving.get(m.nonce);
				leaving.delete(m.nonce);
				done?.(m.ok === true);
			} else if (m.t === 'view') {
				panel.view(m.view);
				tellSeen();
			}
			else if (m.t === 'auto') {
				auto = m.on && auto;
				panel.auto(auto, m.why);
			} else if (m.t === 'status') {
				if (demo) document.documentElement.dataset.gen3aiStatus = m.error || 'ok';
			} else if (m.t === 'wait') {
				caughtUp(m.room, m.ms).then(() => auto && say({ t: 'waited', room: m.room, id: m.id }));
			} else if (m.t === 'send' && auto && watching()) hook.postMessage({ t: 'send', c: m.c, text: m.text });
		});
		setTimeout(() => {
			if (core === port || again) return;
			port.disconnect();
			retry();
		}, 3000);
	}
	// The demo's page (`main.assist.demo`) is ours: it is told the add-on is here, and says how the panel starts.
	const demo = location.port === '9722';
	const root = document.documentElement;
	const words = () => (root.dataset.gen3aiMode || '').split(' ');
	/** The demo page's Watch scene: the only place the add-on may play by itself (`hook.js` checks it again at the socket).
	 *  The page says so on its root element; a page from before it did keeps its game's scene in its session storage. */
	const watching = () => {
		if (!demo) return false;
		if (words().includes('watch')) return true;
		try {
			return JSON.parse(sessionStorage.getItem('gd') || 'null')?.scene === 'watch';
		} catch {
			return false;
		}
	};
	let told = null;
	const mode = () => {
		const m = words();
		told = watching();
		if (root.dataset.gen3aiMode) say({ t: 'mode', simple: m.includes('simple'), guess: m.includes('guess'), watch: told });
		if (!told && auto) {
			auto = false;
			panel.auto(false, null);
			say({ t: 'auto', on: false });
		}
	};
	if (demo) {
		root.dataset.gen3aiAddon = chrome.runtime.getManifest().version;
		new MutationObserver(mode).observe(root, { attributes: true, attributeFilter: ['data-gen3ai-mode'] });
		setInterval(() => told !== watching() && mode(), 400);       // the scene starts and ends without the attribute changing
	}
	connect();
})();
