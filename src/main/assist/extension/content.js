// Between the page and the add-on's core: carries the hook's events out in order, and draws what comes back.
(() => {
	const channel = new MessageChannel();
	const hook = channel.port1;
	postMessage('gen3ai-hook', location.origin, [channel.port2]);
	// SHOWDOWN'S OWN PICTURE of a finished battle (`picture.js`, in the page's own world, the one file that moves it): its
	// own channel, taken by its own tag. This script holds the other end, and all it ever says there is one of four
	// things about a room: where is the picture, go to the start of a turn, watch it, stop watching.
	const pictureChannel = new MessageChannel();
	const picture = pictureChannel.port1;
	postMessage('gen3ai-picture', location.origin, [pictureChannel.port2]);

	let core = null;
	let seq = 0;
	// (not randomUUID: Chrome keeps that from a plain-http page, which the demo's is)
	const page = Array.from(crypto.getRandomValues(new Uint32Array(4)), (x) => x.toString(16)).join('-');
	const log = [];                 // every event of this page load: a restarted core hears them all again
	// The demo's page (`main.assist.demo`) is ours. It has a start screen of its own, over which the panel is hidden; with
	// that away and no battle on screen it gets the home panel as every page does (a finished game no longer stays up).
	const demo = location.port === '9722';
	const panel = new globalThis.Gen3Panel({
		guess: (room, id, key) => say({ t: 'guess', room, id, key }),
		set: (key, on) => say({ t: 'set', key, on }),
		rulesSeen: () => say({ t: 'rulesSeen' }),
		gameMark: (room, set) => say({ t: 'gamemark', room, set }),
		// the home panel: it has just been drawn in place of a battle's (ask the core now), and its last game's mark
		home: () => askHealth(),
		lastMark: (game, set) => say({ t: 'lastmark', game, set }),
		// THE LOOK-BACK after a game: the game's compact copy is asked of the core (`n`: which opening it answers), a typed
		// note is saved with the game, and Showdown's own picture of that finished battle is asked to follow
		look: ({ n, game, room }) => say({ t: 'look', n, game, room }),
		note: ({ n, game, rqid, turn, text, why, asked }) => say({ t: 'note', n, game, rqid, turn, text, why, asked }),
		picture: ({ t, n, room, turn }) => ['where', 'goto', 'watch', 'unwatch'].includes(t) && picture.postMessage({ t, n, room, turn }),
		auto: (on) => {
			auto = on && watching();      // the switch in the page is the last word: off here means nothing is sent
			say({ t: 'auto', on: auto });
		},
	}, chrome.runtime.getManifest().version, { home: true });       // the title bar shows which add-on this is
	let auto = false;
	// our pick on Showdown's own buttons (`buttons.js`): drawn from the very views the panel holds
	let kept = null;
	try {
		kept = localStorage;
	} catch { /* no storage on this page: the setting is asked for anew at each load */ }
	// your own ratio between the battle and its log (`split.js`): its stylesheet is in place from the page's load; the panel
	// and the marks on the buttons follow when it changes (the panel measures the battle where it is drawn)
	const split = new globalThis.Gen3Split({ store: kept, more: () => buttons.tall, onChange: () => {
		if (panel.views.size) panel.draw();
		buttons.lay();
	} });
	// the marks under the buttons: `buttons.js` draws them, `press.js` (the one file that presses a control of the client)
	// decides and presses, and only what it pressed is told to the core, which saves the mark
	const marks = new globalThis.Gen3Press.ChoiceMarks({
		current: (...a) => buttons.current(...a),
		save: (m) => say({ t: 'mark', ...m, at: Date.now() }),
		say: (room, words) => buttons.say(room, words),
	});
	const buttons = new globalThis.Gen3Buttons({ store: kept, scale: () => split.scale, onMark: (ev, m) => marks.click(ev, m) });
	split.start();
	buttons.start();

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
			tab: document.visibilityState, guess: v.guessFirst ? (v.hidden ? 'hidden' : 'revealed') : 'off',
			outline: document.visibilityState === 'visible' ? buttons.shown(v.room) : false };
		const key = JSON.stringify(m);
		if (key === lastSeen) return;
		lastSeen = key;
		say({ ...m, at: Date.now() });
	};
	setInterval(tellSeen, 500);
	document.addEventListener('visibilitychange', tellSeen);

	// THE HOME PANEL'S CHECKS (`checks.js`, made in the core): asked when the panel becomes the home panel, when this tab
	// comes back to the front, and about once a minute while it is in front and the home panel is what is drawn. Never
	// while the tab is hidden, and never beside a battle. Nothing about the page is said: the question is one word.
	const HEALTH_EVERY_MS = 60 * 1000;
	let asked = 0;
	let asks = 0;
	function askHealth() {
		if (!panel.isHome || document.visibilityState !== 'visible') return;
		asked = Date.now();
		panel.asking(asked);
		say({ t: 'health', n: ++asks });
	}
	setInterval(() => Date.now() - asked >= HEALTH_EVERY_MS && askHealth(), 1000);
	document.addEventListener('visibilitychange', askHealth);
	const startHome = () => (document.documentElement ? panel.start() : setTimeout(startHome, 20));
	startHome();

	// (what the picture answers is only ever where it is: the panel says so in words, and follows it)
	picture.onmessage = ({ data }) => {
		if (data?.t === 'at') panel.pictureAt(data);
		else if (data?.t === 'moved') panel.pictureMoved(data);
	};

	hook.onmessage = ({ data }) => {
		// (`watch`: on the demo's page, whether it is in its Watch scene at THIS moment: said with the event itself, so that a
		// battle's first message already carries it, whatever a separate message about the scene does)
		const m = { t: 'ev', page, seq: ++seq, ev: data, watch: watching() };
		log.push(m);
		say(m);
		if (data?.t === 'in') buttons.sawIn(data.text);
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
				askHealth();               // (a question asked before the core was up went nowhere)
			} else if (m.t === 'health') panel.health(m.health);
			else if (m.t === 'split') split.setOn(m.on);
			else if (m.t === 'last') panel.lastGame(m.last, m.note);
			else if (m.t === 'recheck') askHealth();
			else if (m.t === 'look') panel.look(m);
			else if (m.t === 'noted') panel.noted(m);
			else if (m.t === 'left') {
				const done = leaving.get(m.nonce);
				leaving.delete(m.nonce);
				done?.(m.ok === true);
			} else if (m.t === 'view') {
				panel.view(m.view);
				buttons.setRing(m.view.onButtons);
				buttons.setMarks(m.view.marks);
				buttons.show(panel.views.values());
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
	// The demo's page is told the add-on is here, and says how the panel starts.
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
