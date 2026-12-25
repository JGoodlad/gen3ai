// Transpile a Showdown checkout's simulator (sim/, data/, lib/, config/) into <root>/dist, as its own `node build`
// does, WITHOUT installing its packages: `esbuild` is the pinned copy's (`deps/pokemon-showdown/node_modules`,
// reached through NODE_PATH, which `main.live.sim_scan` sets). So the drift scan can execute the code the public
// server runs from a plain sparse clone: nothing is downloaded but the clone, and no package script runs.
//
//   NODE_PATH=deps/pokemon-showdown/node_modules node sim_build.js <showdown root>
'use strict';
const fs = require('fs');
const path = require('path');
const esbuild = require('esbuild');
const root = path.resolve(process.argv[2]);
const files = [];
function walk(dir) {
  for (const f of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, f.name);
    if (f.isDirectory()) walk(p);
    else if (/\.tsx?$/.test(f.name) && !f.name.endsWith('.d.ts') && !f.name.includes('global')) files.push(p);
  }
}
for (const d of ['sim', 'data', 'lib', 'config']) walk(path.join(root, d));
esbuild.buildSync({ entryPoints: files, outdir: path.join(root, 'dist'), outbase: root, format: 'cjs', logLevel: 'error' });
console.log(`${files.length} files`);
