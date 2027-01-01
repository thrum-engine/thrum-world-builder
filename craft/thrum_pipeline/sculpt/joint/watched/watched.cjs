// The same for Node, see sitecustomize.py: NODE_OPTIONS=--require=<this file>, THRUM_WATCH, THRUM_WATCH_TOP.
if (process.env.THRUM_WATCH) {
  const fs = require('node:fs'), path = require('node:path'), url = require('node:url')
  const top = fs.realpathSync(process.env.THRUM_WATCH_TOP) + '/', seen = new Set(), append = fs.appendFileSync, first = /^(workspace|web|thrum_pipeline|scripts)\//
  const note = (kind, p) => {
    try {
      if (p instanceof URL || (typeof p === 'string' && p.startsWith('file:'))) p = url.fileURLToPath(p)
      if (typeof p !== 'string') return
      p = path.resolve(p)
      if (!p.startsWith(top)) return
      p = p.slice(top.length)
      if (!first.test(p) || /\.(m?js|cjs)$/.test(p) || seen.has(kind + p)) return
      seen.add(kind + p); append(process.env.THRUM_WATCH, `${kind} ${p}\n`)
    } catch {}
  }
  const wrap = (o, name, kind) => { const real = o[name]; if (real) o[name] = function (p, ...a) { note(typeof kind === 'function' ? kind(p) : kind, p); return real.call(this, p, ...a) } }
  const there = p => { try { fs.accessSync(p); return 'r' } catch { return '?' } }
  for (const o of [fs, fs.promises]) { wrap(o, 'readFile', there); wrap(o, 'writeFile', 'w') }
  for (const n of ['readFileSync', 'createReadStream', 'openSync']) wrap(fs, n, there)
  for (const n of ['writeFileSync', 'createWriteStream', 'appendFileSync']) wrap(fs, n, 'w')
  const exists = fs.existsSync; fs.existsSync = p => { const is = exists(p); if (!is) note('?', p); return is }
  require('node:module').syncBuiltinESMExports()
}
