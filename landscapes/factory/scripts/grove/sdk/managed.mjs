// Publish the union of all scenes. Only files recorded in the previous receipt can
// be replaced or retired. Stage on the game volume, and restore on failed moves.
import assert from 'node:assert/strict'
import {existsSync, lstatSync, mkdirSync, mkdtempSync, renameSync, rmSync, writeFileSync} from 'node:fs'
import {dirname, join} from 'node:path'
import {fileHash, json, sha} from '../files.mjs'
import {local} from '../project.mjs'

const receipt = 'assets/world/.grove.json'
const safe = name => name === 'src/rules/world.rs' || /^assets\/world\/(?:[a-z0-9_-]+\/)*[a-z0-9_-]+(?:\.[a-z0-9]+)+$/.test(name)
const serial = value => JSON.stringify(value, null, 2)+'\n'

export function previous(root) {
  const path = local(root, receipt)
  if (!existsSync(path)) return {files:{}}
  const {digest, content} = json(path)
  assert.equal(sha(serial(content)), digest, 'The SDK delivery receipt has changed. Inspect '+receipt)
  assert.equal(content.schema, 1)
  for (const [name, hash] of Object.entries(content.files)) {
    assert(safe(name) && /^[a-f0-9]{64}$/.test(hash), 'Invalid SDK receipt entry '+name)
    const path = local(root, name)
    if (!existsSync(path)) continue
    assert(lstatSync(path).isFile() && fileHash(path) === hash, 'Keeping a local edit to '+name+'. Move it out of the managed area first.')
  }
  return content
}

export function publishGame(root, outputs, report, {dryRun = false} = {}) {
  const old = previous(root)
  const files = {}
  for (const [name, bytes] of [...outputs].sort(([a],[b]) => a < b ? -1 : a > b ? 1 : 0)) {
    assert(safe(name), 'Unexpected SDK destination '+name)
    const path = local(root, name)
    assert(!existsSync(path) || old.files[name], 'Refusing to overwrite an unmanaged file '+name)
    files[name] = sha(bytes)
  }
  const created = Object.keys(files).filter(name => !existsSync(local(root,name)))
  const changed = Object.keys(files).filter(name => !created.includes(name) && files[name] !== old.files[name])
  const removed = Object.keys(old.files).filter(name => !files[name] && existsSync(local(root,name)))
  const content = {schema:1, files, report}
  const data = serial({digest:sha(serial(content)), content})
  const delta = {created, changed, removed, unchanged:Object.keys(files).length-created.length-changed.length}
  if (dryRun || (!created.length && !changed.length && !removed.length && sha(serial(old)) === sha(serial(content)))) return delta
  const base = local(root,'build/grove')
  mkdirSync(base, {recursive:true})
  const temp = mkdtempSync(join(base,'.sdk-'))
  const backup = [], installed = []
  let safeToClear = false
  try {
    for (const name of [...created, ...changed, receipt]) {
      const file = join(temp,'new',name)
      mkdirSync(dirname(file), {recursive:true})
      writeFileSync(file, name === receipt ? data : outputs.get(name), {flag:'wx'})
    }
    // A recheck also protects a human who edited while the files were staging.
    assert.deepEqual(previous(root), old, 'A second game build finished. Re-run the SDK command.')
    for (const name of [...removed, ...changed, ...created, receipt]) {
      const file = local(root,name), copy = join(temp,'old',name)
      if (existsSync(file)) {
        assert(!created.includes(name), 'A file appeared at '+name)
        mkdirSync(dirname(copy), {recursive:true})
        renameSync(file, copy)
        backup.push([copy,file])
      }
      if (!removed.includes(name)) {
        mkdirSync(dirname(file), {recursive:true})
        renameSync(join(temp,'new',name), file)
        installed.push([file,join(temp,'new',name)])
      }
    }
    safeToClear = true
  } catch (error) {
    for (const [file, staged] of installed.reverse()) renameSync(file, staged)
    for (const [copy, file] of backup.reverse()) renameSync(copy, file)
    safeToClear = true
    throw error
  } finally {
    if (safeToClear) rmSync(temp,{recursive:true,force:true})
  }
  return delta
}
