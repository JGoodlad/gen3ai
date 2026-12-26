// A tab may connect while the add-on's page is still starting: hold it, and what it says, until the page can answer.
/** Listen now; `ready(accept)` later hands over every waiting tab, then each new one: `accept(port, said)`. */
export function holdPorts(onConnect) {
	const early = [];
	let accept = null;
	onConnect.addListener((port) => {
		port.postMessage({ t: 'up' });       // a port opened before this page listens is dead: a tab speaks only after this
		if (accept) {
			accept(port, []);
			return;
		}
		const e = { port, said: [], gone: false };
		e.hold = (m) => e.said.push(m);
		port.onMessage.addListener(e.hold);
		port.onDisconnect.addListener(() => {
			void globalThis.chrome?.runtime?.lastError;       // read, so that Chrome does not report it as unchecked
			e.gone = true;
		});
		early.push(e);
	});
	return (fn) => {
		accept = fn;
		for (const { port, said, hold, gone } of early.splice(0)) {
			if (gone) continue;            // Chrome throws when a closed port is touched, and one dead tab must not cost the others
			try {
				port.onMessage.removeListener(hold);
				accept(port, said);
			} catch (e) {
				console.warn('a tab went away while the add-on was starting', e);
			}
		}
	};
}
