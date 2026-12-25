// The three buttons over the Showdown client. Each asks the box for a fresh opponent and a team, then does what a
// person would do in the client: takes a name, hands in the team, sends the challenge.
(() => {
	const SCENES = [
		['watch', 'Watch', 'Our network plays a whole game against a simple computer player. Sit back and see what it is thinking.'],
		['play', 'Play it', 'You against our network. Your team is ready. Click a move each turn; the panel shows hints.'],
		['guess', 'Guess', 'Before each turn, guess what the computer will do. Then see who guesses better: you or our network.'],
	];
	const HOW = {
		watch: 'Press Autoplay in the panel on the right, then just watch.',
		play: 'Pick a move under the picture. Both sides choose in secret, then both moves happen.',
		guess: 'First press your guess in the panel on the right, then pick your own move under the picture.',
	};
	// how the panel starts in each scene; `watch` is the one word that lets the add-on play by itself, and only here
	const MODE = { watch: 'simple watch', play: 'simple', guess: 'simple guess' };
	const el = (tag, props, ...kids) => {
		const e = Object.assign(document.createElement(tag), props);
		e.append(...kids);
		return e;
	};
	const status = el('div', { className: 'st' });
	const cards = SCENES.map(([id, name, text]) => el('button', { className: 'card', onclick: () => start(id) }, el('b', {}, name), el('span', {}, text)));
	const home = el('div', { id: 'gd' }, el('div', { className: 'in' }, el('h1', {}, 'Teaching a computer to play Pokémon'),
		el('p', {}, 'Two players, six Pokémon each. Every turn both sides secretly pick a move or swap Pokémon. Last one standing wins. The computer taught itself by playing millions of games.'),
		el('div', { className: 'cards' }, ...cards), status));
	const how = el('span', {});
	const end = el('button', { onclick: leave }, 'End this game');
	const bar = el('div', { id: 'gdbar', hidden: true }, how, end);
	document.body.append(home, bar);
	const root = document.documentElement;
	const NEED = window.GEN3AI_DEMO.addon;
	const num = (v) => v.split('.').reduce((n, x) => n * 1000 + Number(x), 0);
	const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
	const until = async (f, ms, what) => {
		const end = Date.now() + ms;
		for (;;) {
			const v = f();
			if (v) return v;
			if (Date.now() > end) throw new Error(what);
			await sleep(100);
		}
	};
	const app = () => window.app;
	const connected = () => app()?.socket?.readyState === 1 && app().user?.get('userid');
	const battles = () => Object.keys(app()?.rooms || {}).filter((r) => r.startsWith('battle-'));
	let busy = false;
	const save = (g) => {
		try {
			sessionStorage.setItem('gd', JSON.stringify(g));
		} catch { /* no storage: a reload starts over */ }
	};
	const saved = () => {
		try {
			return JSON.parse(sessionStorage.getItem('gd'));
		} catch {
			return null;
		}
	};

	function look() {
		const game = !bar.hidden && app()?.rooms[battles()[0]]?.battle;
		if (game) {
			end.textContent = game.ended ? 'Back to the start' : 'End this game';
			if (game.ended && game.atQueueEnd !== false) how.textContent = 'The game is over.';
		}
		const addon = root.dataset.gen3aiAddon;
		const st = root.dataset.gen3aiStatus;
		const old = !addon || num(addon) < num(NEED);        // 1.0.0 is not loaded on this page, so it cannot say so itself
		// playing works without the panel; watching and guessing are the panel
		if (!busy) cards.forEach((c, i) => (c.disabled = !connected() || (i !== 1 && (old || (st && st !== 'ok')))));
		const bad = !connected() ? 'Connecting to the game server…'
			: old ? `This page needs the new add-on zip (version ${NEED} or later). Copy its folder over the old one, press the round arrow on the gen3ai card in chrome://extensions, then reload this page.`
				: st && st !== 'ok' ? `The add-on is here but not connected: ${st}` : null;
		status.className = `st${bad ? ' bad' : ''}`;
		if (!busy) status.textContent = bad || 'Everything is ready.';
	}
	setInterval(look, 500);

	/** A game to watch moves a little faster than one to play: about five seconds a turn. */
	async function pace(scene, room) {
		if (scene !== 'watch') return;
		const b = await until(() => app().rooms[room]?.battle, 10000, 'the picture').catch(() => null);
		if (b) b.messageFadeTime = 30;
	}

	function closeOld() {
		for (const r of battles()) {
			const room = app().rooms[r];
			if (room.battle && !room.battle.ended && room.side !== undefined) app().send('/forfeit', r);
			app().removeRoom(r);             // (leaveRoom would ask "forfeit?" in a window of its own)
		}
	}

	async function start(scene) {
		if (busy) return;
		busy = true;
		cards.forEach((c) => (c.disabled = true));
		status.className = 'st';
		status.textContent = 'Setting up the game…';
		try {
			await until(connected, 15000, 'the game server is not answering');
			closeOld();
			for (const r of ['lobby', 'rooms']) if (app().rooms[r]) app().leaveRoom(r);        // nothing but the game on screen
			const g = await (await fetch(`/demo/new/${scene}`, { method: 'POST' })).json();
			if (g.error) throw new Error(g.error);
			// how the panel starts here; its own switches still work
			root.dataset.gen3aiMode = MODE[scene];
			app().send(`/trn ${g.me},0,`);
			await until(() => app().user.get('name') === g.me, 10000, 'the game server did not take the name');
			app().send(`/utm ${g.team}`);
			app().send(`/challenge ${g.opponent}, gen3ou`);
			const room = await until(() => battles()[0], 20000, 'the opponent did not answer');
			app().focusRoom(room);
			save({ me: g.me, room, scene });
			pace(scene, room);
			how.textContent = HOW[scene];
			home.hidden = true;
			bar.hidden = false;
		} catch (e) {
			status.className = 'st bad';
			status.textContent = `That did not work: ${e.message}. Press the button again.`;
			await sleep(3000);
		} finally {
			busy = false;
		}
	}

	function leave() {
		root.dataset.gen3aiMode = 'simple';
		save(null);
		closeOld();
		bar.hidden = true;
		home.hidden = false;
	}
	// a reload in the middle of a game goes straight back to it
	async function resume() {
		const g = saved();
		if (!g) return;
		busy = true;
		status.textContent = 'Going back to your game…';
		try {
			await until(connected, 15000, 'no connection');
			root.dataset.gen3aiMode = MODE[g.scene];
			app().send(`/trn ${g.me},0,`);
			await until(() => app().user.get('name') === g.me, 10000, 'the name was not taken');
			await until(() => battles().includes(g.room) || void app().joinRoom(g.room), 10000, 'the game is gone');
			app().focusRoom(g.room);
			pace(g.scene, g.room);
			how.textContent = HOW[g.scene];
			home.hidden = true;
			bar.hidden = false;
		} catch {
			save(null);
		} finally {
			busy = false;
		}
	}
	resume();
})();
