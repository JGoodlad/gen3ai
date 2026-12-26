// Tabs that connect while the add-on is starting: heard in order, and one that has gone costs the others nothing.
import assert from 'node:assert/strict';
import test from 'node:test';
import { holdPorts } from '../extension/ports.js';

const event = (port) => {
	const fs = [];
	return { fs, addListener: (f) => {
		if (port.closed) throw new Error('Attempting to use a disconnected port object');       // as Chrome does
		fs.push(f);
	}, removeListener: (f) => fs.splice(fs.indexOf(f), 1) };
};
function makePort(name) {
	const port = { name, got: [], closed: false, postMessage: (m) => port.got.push(m) };
	port.onMessage = event(port);
	port.onDisconnect = event(port);
	port.say = (m) => port.onMessage.fs.slice().forEach((f) => f(m));
	port.close = () => {
		port.closed = true;
		port.onDisconnect.fs.forEach((f) => f());
	};
	return port;
}

test('a dead tab among the waiting ones, a silent death, and a late comer', () => {
	let connect;
	const ready = holdPorts({ addListener: (f) => {
		connect = f;
	} });
	const [reloaded, silent, tab, late] = ['reloaded', 'silent', 'tab', 'late'].map(makePort);
	// (Chrome sets `runtime.lastError` when a port closes with an error, and reports one that nobody read)
	let read = 0;
	globalThis.chrome = { runtime: { get lastError() { return void read++; } } };
	for (const p of [reloaded, silent, tab]) connect(p);
	assert.deepEqual(tab.got, [{ t: 'up' }]);
	tab.say('save');
	tab.say('check');
	reloaded.close();
	assert.equal(read, 1, 'the error of a port that closed while waiting was read');
	silent.closed = true;                        // its disconnect has not been told yet
	const heard = [];
	ready((port, said) => {
		port.onMessage.addListener((m) => heard.push([port.name, m]));
		said.forEach((m) => heard.push([port.name, m]));
	});
	assert.deepEqual(heard, [['tab', 'save'], ['tab', 'check']]);
	tab.say('more');
	connect(late);
	late.say('hello');
	assert.deepEqual(heard.slice(2), [['tab', 'more'], ['late', 'hello']], 'each message once');
});
