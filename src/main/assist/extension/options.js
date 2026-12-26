const $ = (id) => document.getElementById(id);
const el = (tag, props, ...kids) => {
	const e = Object.assign(document.createElement(tag), props);
	e.append(...kids.filter((k) => k !== null && k !== undefined));
	return e;
};
let filled = false;
// The notice about Showdown's rules, to read again: the same text the panel showed (`rules.js`), with nothing to press.
const RULES = globalThis.Gen3Rules;
const part = (x) => (typeof x === 'string' ? x : x.q ? `\u201c${x.q}\u201d` : el('a', { href: x.href, target: '_blank', rel: 'noopener noreferrer' }, x.a));
$('rules').replaceChildren(el('p', {}, el('strong', {}, RULES.text.title)), ...RULES.text.paragraphs.map((p) => el('p', {}, ...p.map(part))));
// the buttons work from the first moment: what they say waits for the core to be up
const core = {
	waiting: [],
	up: false,
	postMessage(m) {
		if (this.up) this.port.postMessage(m);
		else this.waiting.push(m);
	},
};
/** Why Chrome's last call failed, or null. READING it is what tells Chrome the failure was handled: one left unread is
 *  reported on the add-on's Errors button ("Unchecked runtime.lastError: Could not establish connection. Receiving end
 *  does not exist."), which is all that happens when this page connects before the add-on's core page listens. */
const failure = () => chrome.runtime.lastError?.message || null;
async function connect() {
	const late = new Promise((r) => setTimeout(() => r({ error: 'no answer' }), 5000));
	const r = await Promise.race([chrome.runtime.sendMessage('ensure-core').catch((e) => ({ error: failure() || String(e) })), late]);
	if (!r?.ok) {
		$('status').textContent = `The add-on is starting (${r?.error}).`;
		setTimeout(connect, 1000);
		return;
	}
	const port = chrome.runtime.connect({ name: 'options' });
	let again = false;
	const retry = () => {
		failure();                   // the core is not up yet, or went away: expected, and tried again below
		if (again) return;
		again = true;
		core.up = false;
		setTimeout(connect, 500);
	};
	port.onMessage.addListener(hear);
	port.onDisconnect.addListener(retry);
	core.port = port;
	setTimeout(() => {
		if (core.port !== port || core.up || again) return;
		port.disconnect();
		retry();
	}, 3000);
}

function hear(m) {
	if (m.t === 'up') {
		core.up = true;
		for (const w of core.waiting.splice(0)) core.port.postMessage(w);
		return;
	}
	if (m.t === 'error') $('status').replaceChildren(el('span', { className: 'bad' }, m.message));
	else if (m.t === 'export') {
		const a = el('a', { href: URL.createObjectURL(new Blob([JSON.stringify(m.records, null, 1)], { type: 'application/json' })), download: 'gen3ai-you-versus-the-model.json' });
		a.click();
		setTimeout(() => URL.revokeObjectURL(a.href), 1000);
	} else if (m.t === 'state') draw(m);
}

const mb = (n) => `${(n / 1e6).toFixed(1)} MB`;

function draw({ cfg, box, catalogue, tally, backend, browser, kept, fetching, halt, saving }) {
	$('saveGames').checked = cfg.saveGames !== false;
	$('saveOthers').checked = cfg.saveOthers === true;
	const o = saving?.other;
	$('others').textContent = !o || cfg.saveOthers !== true ? '' : !o.on ? 'Not active while your games are not saved.'
		: o.failed ? `Recording a test game failed: ${o.failed}`
		: o.pending >= o.cap ? `Test games fill their room in this browser (${mb(o.pending)}): no more are saved until the box takes them.`
		: o.pieces ? `${o.pieces} test turn${o.pieces === 1 ? '' : 's'} (${mb(o.pending)}) wait in this browser${o.box ? `: ${o.box}` : ''}.` : 'No test game waits in this browser.';
	$('onButtons').checked = cfg.onButtons !== false;
	$('split').checked = cfg.split !== false;
	$('marks').checked = cfg.marks !== false;
	$('saving').textContent = !saving ? '' : cfg.saveGames === false ? 'Off: nothing is recorded.' : !cfg.url ? 'Not active: no box address is set, so nothing is recorded.'
		: saving.failed ? `This browser's store failed: ${saving.failed}`
		: saving.pending >= saving.cap ? `Paused: ${mb(saving.pending)} are waiting for the box, which is the most this browser holds. Nothing more is recorded until the box takes them.`
		: saving.pieces ? `${saving.pieces} turn${saving.pieces === 1 ? '' : 's'} (${mb(saving.pending)}) wait in this browser for the box${saving.box ? `: ${saving.box}` : ''}.`
			+ (saving.stuck ? ` The box will not take ${saving.stuck} game${saving.stuck === 1 ? '' : 's'} (it holds a different copy); they stay here until you delete them.` : '')
		: 'Everything played so far is on the box.';
	const read = RULES.state(cfg);
	$('rulesWhen').textContent = read.accepted
		? (read.at ? `You pressed "${RULES.button}" on ${new Date(read.at).toLocaleDateString(undefined, { dateStyle: 'long' })}.`
			: `You pressed "${RULES.button}" in an earlier version of the add-on, which did not keep the date.`)
		: read.earlier ? 'This text has changed since you read it: the panel shows it once more, the next time it opens on the public site.'
			: 'Not read yet: the panel shows it the first time it opens on the public site.';
	if (!filled) {
		// never over what is being typed: the saved values can arrive a moment after the page
		$('url').value ||= cfg.url;
		$('token').value ||= cfg.token;
		$('delay').value = cfg.autoDelay;
		filled = true;
	}
	const h = box.hello;
	$('where').hidden = !browser;
	for (const k of ['browser', 'box']) $(`b-${k}`).checked = backend === k;
	$('status').replaceChildren(halt ? el('span', { className: 'bad' }, `${h ? 'Connected, but' : ''} advice is halted: ${halt.reason}`)
		: h ? el('span', { className: 'ok' }, 'Connected.')
		: el('span', { className: cfg.url ? 'bad' : 'dim' }, box.error || 'Not connected.'));
	$('checked').textContent = h?.catalogue_error ? `The box's catalogue was edited and cannot be used: ${h.catalogue_error}` : box.at ? `Last checked ${new Date(box.at).toLocaleTimeString()}; it also checks by itself every 10 minutes.` : '';
	const cat = h || catalogue;
	if (!cat) $('models').replaceChildren(el('p', { className: 'dim' }, 'Connect to the box to see its models.'));
	else {
		const best = cat.models.find((x) => x.id === cat.best);
		// what this browser holds of a model, and what can be done about it
		const local = (x) => {
			if (!browser) return null;
			if (kept[x.sha256]) {
				const rm = el('button', { type: 'button' }, 'Delete');
				rm.addEventListener('click', () => core.postMessage({ t: 'remove', sha256: x.sha256 }));
				return el('div', { className: 'dim' }, el('span', { className: 'ok' }, `In this browser (${mb(kept[x.sha256].size)}, checked). `), rm);
			}
			if (fetching?.name === x.name && !fetching.error) return el('div', { className: 'dim' }, `Downloading: ${mb(fetching.got)} of ${mb(fetching.total)}`);
			if (!x.browser) return el('div', { className: 'dim' }, 'Not available for the browser; it runs on the box.');
			const get = el('button', { type: 'button', disabled: !h }, `Download (${mb(x.browser.files[0].size)})`);
			get.addEventListener('click', () => core.postMessage({ t: 'download', id: x.id }));
			return el('div', { className: 'dim' }, get, fetching?.name === x.name ? el('span', { className: 'bad' }, ` ${fetching.error}`) : '');
		};
		const entry = (id, name, lines, extra = null) => {
			const r = el('input', { type: 'radio', name: 'model', id: `m-${id}`, checked: cfg.model === id });
			r.addEventListener('change', () => core.postMessage({ t: 'save', patch: { model: id } }));
			return el('div', { className: 'model' }, r, el('label', { className: 'name', htmlFor: `m-${id}` }, name), ...lines.map((l) => el('div', { className: 'dim' }, l)), extra);
		};
		$('models').replaceChildren(entry('best', 'Best available', [`Follows the box: now ${best?.name}.`]),
			...cat.models.map((x) => entry(x.id, x.name, [x.description, `${x.date}, checkpoint sha256 ${x.sha256.slice(0, 16)}…`], local(x))));
	}
	$('tally').textContent = tally.turns
		? `${tally.turns} turns scored. The model's first choice was right ${Math.round(100 * tally.model / tally.turns)}% of the time.`
			+ (tally.guessed ? ` On the ${tally.guessed} turns you guessed, you were right ${tally.you} times and the model ${tally.modelOnGuessed}.` : '')
		: 'Nothing recorded yet. Tick "Guess first" in the panel to make your guess before the model shows its own.';
}

$('box').addEventListener('submit', async (e) => {
	e.preventDefault();
	const url = $('url').value.trim().replace(/\/+$/, '');
	$('status').textContent = 'Connecting…';
	core.postMessage({ t: 'save', patch: { url, token: $('token').value.trim() } });
});
for (const k of ['browser', 'box']) $(`b-${k}`).addEventListener('change', () => core.postMessage({ t: 'save', patch: { backend: k } }));
$('delay').addEventListener('change', (e) => {
	const v = Math.min(15, Math.max(0, Math.round(Number(e.target.value) || 0)));
	e.target.value = v;
	core.postMessage({ t: 'save', patch: { autoDelay: v } });
});
$('check').addEventListener('click', () => core.postMessage({ t: 'check' }));
$('saveGames').addEventListener('change', (e) => core.postMessage({ t: 'save', patch: { saveGames: e.target.checked } }));
$('saveOthers').addEventListener('change', (e) => core.postMessage({ t: 'save', patch: { saveOthers: e.target.checked } }));
$('onButtons').addEventListener('change', (e) => core.postMessage({ t: 'save', patch: { onButtons: e.target.checked } }));
$('split').addEventListener('change', (e) => core.postMessage({ t: 'save', patch: { split: e.target.checked } }));
$('marks').addEventListener('change', (e) => core.postMessage({ t: 'save', patch: { marks: e.target.checked } }));
$('forget').addEventListener('click', () => {
	if (confirm('Delete the saved turns that this browser still holds? What the box already has stays on the box.')) core.postMessage({ t: 'forget' });
});
$('export').addEventListener('click', () => core.postMessage({ t: 'export' }));
$('clear').addEventListener('click', () => {
	if (confirm('Delete every recorded guess? This cannot be undone.')) core.postMessage({ t: 'clear' });
});
connect();
