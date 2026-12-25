const $ = (id) => document.getElementById(id);
const el = (tag, props, ...kids) => {
	const e = Object.assign(document.createElement(tag), props);
	e.append(...kids.filter((k) => k !== null && k !== undefined));
	return e;
};
let filled = false;
// the buttons work from the first moment: what they say waits for the core to be up
const core = {
	waiting: [],
	up: false,
	postMessage(m) {
		if (this.up) this.port.postMessage(m);
		else this.waiting.push(m);
	},
};
async function connect() {
	const late = new Promise((r) => setTimeout(() => r({ error: 'no answer' }), 5000));
	const r = await Promise.race([chrome.runtime.sendMessage('ensure-core').catch((e) => ({ error: String(e) })), late]);
	if (!r?.ok) {
		$('status').textContent = `The add-on is starting (${r?.error}).`;
		setTimeout(connect, 1000);
		return;
	}
	const port = chrome.runtime.connect({ name: 'options' });
	let again = false;
	const retry = () => {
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

function draw({ cfg, box, catalogue, tally }) {
	if (!filled) {
		$('url').value = cfg.url;
		$('token').value = cfg.token;
		filled = true;
	}
	const h = box.hello;
	$('status').replaceChildren(h ? el('span', { className: h.halt ? 'bad' : 'ok' }, h.halt ? `Connected, but advice is halted: ${h.halt.reason}` : 'Connected.')
		: el('span', { className: cfg.url ? 'bad' : 'dim' }, box.error || 'Not connected.'));
	$('checked').textContent = h?.catalogue_error ? `The box's catalogue was edited and cannot be used: ${h.catalogue_error}` : box.at ? `Last checked ${new Date(box.at).toLocaleTimeString()}; it also checks by itself every 10 minutes.` : '';
	const cat = h || catalogue;
	if (!cat) $('models').replaceChildren(el('p', { className: 'dim' }, 'Connect to the box to see its models.'));
	else {
		const best = cat.models.find((x) => x.id === cat.best);
		const entry = (id, name, lines) => {
			const r = el('input', { type: 'radio', name: 'model', id: `m-${id}`, checked: cfg.model === id });
			r.addEventListener('change', () => core.postMessage({ t: 'save', patch: { model: id } }));
			return el('div', { className: 'model' }, r, el('label', { className: 'name', htmlFor: `m-${id}` }, name), ...lines.map((l) => el('div', { className: 'dim' }, l)));
		};
		$('models').replaceChildren(entry('best', 'Best available', [`Follows the box: now ${best?.name}.`]),
			...cat.models.map((x) => entry(x.id, x.name, [x.description, `${x.date}, ${mb(x.size)}, sha256 ${x.sha256.slice(0, 16)}…`])));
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
$('check').addEventListener('click', () => core.postMessage({ t: 'check' }));
$('export').addEventListener('click', () => core.postMessage({ t: 'export' }));
$('clear').addEventListener('click', () => {
	if (confirm('Delete every recorded guess? This cannot be undone.')) core.postMessage({ t: 'clear' });
});
connect();
