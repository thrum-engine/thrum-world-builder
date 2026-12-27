import assert from 'node:assert/strict'
import {join,posix} from 'node:path'
import {readFileSync,statSync} from 'node:fs'

// Check both the packaged tree and a real installation. A guide fragment
// names a heading in a Markdown file, not part of the filename.
export function skillLinks(root,manifest){
  const read=file=>readFileSync(join(root,file),'utf8')
  const headings=new Set([...read('.grove/guide.md').matchAll(/^#+ (.+)$/gm)]
    .map(([,s])=>s.toLowerCase().replace(/[^a-z0-9 -]/g,'').replaceAll(' ','-')))
  const files=Object.keys(manifest).filter(p=>p.startsWith('.agents/skills/')&&p.endsWith('.md'))
  assert.equal(files.length,6)
  for(const file of files)for(const [,link] of read(file).matchAll(/\]\(([^)]+)\)/g)){
    if(/^https?:/.test(link))continue
    const [path,anchor]=link.split('#')
    const dest=path?posix.join(posix.dirname(file),path):file
    assert(Object.hasOwn(manifest,dest)&&statSync(join(root,dest)).isFile(),file+' -> '+dest)
    if(dest==='.grove/guide.md'&&anchor)assert(headings.has(anchor),file+' -> '+anchor)
  }
}
