// The outgoing-connection guard of a LOCAL Showdown server (`utils.showdown_server` preloads it: NODE_OPTIONS
// --require, so the server and every Node child it forks carry it).
//
// A local Showdown server calls the public site by itself (the ladder-season fetch, the login server's statistics
// report, the Tor exit list, a DNS blocklist query and a reverse lookup per client address). Our own servers must
// not: every outgoing connection whose target is not LOOPBACK is refused HERE, in the process, before a packet or a
// DNS query leaves it. A refusal is one JSON line in $GEN3AI_NETGUARD_LOG (time, pid, program, api, host, port,
// stack) and an ordinary connection error to the caller, so the server keeps running.
//
//   net / tls / http / https / http2 / fetch / WebSocket   net.Socket.prototype.connect (every one of them ends there)
//   dns.lookup (getaddrinfo)                               `localhost` and IP literals pass (no query is made for
//                                                          either; listen() looks its bind address up); a name is refused
//   dns.resolve* / dns.reverse / Resolver (c-ares)         always refused: each is a query to the configured resolver
//   dns.lookupService (getnameinfo)                        loopback addresses only
//   dgram send / connect                                   loopback only
//
// LISTENING is untouched (a demo binds a LAN address on purpose), and so are unix sockets and pipes. NOT covered: a
// program the server starts that is not Node (`git fetch` behind /updateserver); nothing starts one by itself.
'use strict';

const net = require('net');
const dns = require('dns');
const dgram = require('dgram');
const fs = require('fs');
const util = require('util');

const LOG = process.env.GEN3AI_NETGUARD_LOG;
if (!LOG) {
	throw new Error('showdown_netguard: GEN3AI_NETGUARD_LOG is not set, so a refusal could not be recorded; ' +
		'start the server through utils.showdown_server');
}

const loopbackNets = new net.BlockList();
loopbackNets.addSubnet('127.0.0.0', 8, 'ipv4');
loopbackNets.addAddress('::1', 'ipv6');

const bare = host => String(host).toLowerCase().replace(/^\[(.*)\]$/, '$1');

/** Node's own default target is localhost, so an absent host is loopback. */
function isLoopback(host) {
	if (host === undefined || host === null || host === '') return true;
	const h = bare(host);
	if (h === 'localhost' || h === 'localhost.') return true;
	const family = net.isIP(h);
	return family !== 0 && loopbackNets.check(h, family === 4 ? 'ipv4' : 'ipv6');
}

function record(api, host, port) {
	const limit = Error.stackTraceLimit;
	Error.stackTraceLimit = 40;
	const frames = String(new Error().stack).split('\n').slice(1).map(s => s.trim());
	Error.stackTraceLimit = limit;
	const line = JSON.stringify({
		time: new Date().toISOString(), pid: process.pid, program: process.argv[1] || '', api,
		host: host === undefined || host === null ? null : String(host),
		port: port === undefined || port === null ? null : Number(port),
		stack: frames.filter(s => !s.includes(__filename)).slice(0, 16),
	}) + '\n';
	try {
		fs.appendFileSync(LOG, line);
	} catch (e) {
		try {
			process.stderr.write(`[showdown_netguard] cannot write ${LOG} (${e.message}): ${line}`);
		} catch {}
	}
}

function refusal(api, host, port, code) {
	record(api, host, port);
	const where = port === undefined || port === null ? `${host}` : `${host}:${port}`;
	return Object.assign(
		new Error(`${api} ${where} refused: a local Showdown server of gen3ai reaches loopback only`),
		{ code, syscall: api, hostname: host === undefined ? undefined : String(host), address: host, port }
	);
}

// -- net (and tls, http, https, http2, fetch, WebSocket: all of them connect a net.Socket) ---------------------------
const connect = net.Socket.prototype.connect;
net.Socket.prototype.connect = function (...args) {
	let first = args[0];
	if (Array.isArray(first)) first = first[0];                 // net.connect()'s normalized [options, callback]
	let host, port, path;
	if (first !== null && typeof first === 'object') {
		({ host, port, path } = first);
	} else if (typeof first === 'string' && !/^\d+$/.test(first)) {
		path = first;                                             // a unix socket
	} else {
		port = first;
		host = typeof args[1] === 'string' ? args[1] : undefined;
	}
	if (path || isLoopback(host)) return connect.apply(this, args);
	const err = refusal('net.connect', host, port, 'ECONNREFUSED');
	process.nextTick(() => this.destroy(err));
	return this;
};

// -- dgram ----------------------------------------------------------------------------------------------------------
const udpSend = dgram.Socket.prototype.send;
dgram.Socket.prototype.send = function (...args) {
	// send(msg, [offset, length,] [port] [, address] [, callback]): the address is the string after the port
	const callback = typeof args[args.length - 1] === 'function' ? args[args.length - 1] : undefined;
	const rest = (callback ? args.slice(1, -1) : args.slice(1)).filter(a => a !== undefined && a !== null);
	const address = rest.length && typeof rest[rest.length - 1] === 'string' ? rest[rest.length - 1] : undefined;
	const port = rest.length ? rest[address === undefined ? rest.length - 1 : rest.length - 2] : undefined;
	if (isLoopback(address)) return udpSend.apply(this, args);
	const err = refusal('dgram.send', address, port, 'ECONNREFUSED');
	process.nextTick(() => (callback ? callback(err) : this.emit('error', err)));
};
const udpConnect = dgram.Socket.prototype.connect;
dgram.Socket.prototype.connect = function (port, address, callback) {
	if (typeof address === 'function') [address, callback] = [undefined, address];
	if (isLoopback(address)) return udpConnect.apply(this, arguments);
	const err = refusal('dgram.connect', address, port, 'ECONNREFUSED');
	process.nextTick(() => (callback ? callback(err) : this.emit('error', err)));
};

// -- dns ------------------------------------------------------------------------------------------------------------
const noQuery = name => isLoopback(name) || net.isIP(bare(name)) !== 0;

const lookup = dns.lookup;
dns.lookup = function (hostname, options, callback) {
	if (noQuery(hostname)) return lookup.apply(this, arguments);
	const done = typeof options === 'function' ? options : callback;
	const err = refusal('dns.lookup', hostname, null, 'ENOTFOUND');
	process.nextTick(done, err);
	return {};
};
const lookupPromise = dns.promises.lookup;
dns.promises.lookup = function (hostname) {
	if (noQuery(hostname)) return lookupPromise.apply(this, arguments);
	return Promise.reject(refusal('dns.lookup', hostname, null, 'ENOTFOUND'));
};
dns.lookup[util.promisify.custom] = dns.promises.lookup;

const lookupService = dns.lookupService;
dns.lookupService = function (address, port, callback) {
	if (isLoopback(address)) return lookupService.apply(this, arguments);
	process.nextTick(callback, refusal('dns.lookupService', address, port, 'ENOTFOUND'));
	return {};
};
const lookupServicePromise = dns.promises.lookupService;
dns.promises.lookupService = function (address, port) {
	if (isLoopback(address)) return lookupServicePromise.apply(this, arguments);
	return Promise.reject(refusal('dns.lookupService', address, port, 'ENOTFOUND'));
};
dns.lookupService[util.promisify.custom] = dns.promises.lookupService;

const QUERIES = [
	'resolve', 'resolve4', 'resolve6', 'resolveAny', 'resolveCaa', 'resolveCname', 'resolveMx', 'resolveNaptr',
	'resolveNs', 'resolvePtr', 'resolveSoa', 'resolveSrv', 'resolveTlsa', 'resolveTxt', 'reverse',
];
for (const name of QUERIES) {
	const byCallback = function (hostname, ...rest) {
		const err = refusal(`dns.${name}`, hostname, null, 'ECONNREFUSED');
		if (typeof rest[rest.length - 1] !== 'function') throw err;
		process.nextTick(rest[rest.length - 1], err);
		return {};
	};
	const byPromise = hostname => Promise.reject(refusal(`dns.${name}`, hostname, null, 'ECONNREFUSED'));
	byCallback[util.promisify.custom] = byPromise;
	for (const [holder, fn] of [
		[dns, byCallback], [dns.Resolver.prototype, byCallback],
		[dns.promises, byPromise], [dns.promises.Resolver.prototype, byPromise],
	]) {
		if (typeof holder[name] === 'function') holder[name] = fn;
	}
}
