// The streamed sheaves are absent from the mesh ray queries. Use the
// actual packed clumps to screen out cameras looking through grass close
// to the lens. This is a risk estimate for choosing a view. An individual
// moving blade does not constitute a verified hit on a game object.
import assert from 'node:assert/strict'
import {existsSync,readFileSync} from 'node:fs'
import {join} from 'node:path'
import {sha,json} from './files.mjs'
import {clamp} from './math.mjs'

export function grassRisk({eye,at},points){
  const [x,y,z]=eye,dx=at[0]-x,dy=at[1]-y,dz=at[2]-z
  const to=Math.min(.59,.225/Math.max(.001,Math.hypot(dx,dy,dz)))
  const span=dx*dx+dz*dz
  let risk=0
  for(const [a,b,c,r,h,w] of points){
    const t=span?clamp(((a-x)*dx+(c-z)*dz)/span,to*.34,to):to*.34
    const u=x+t*dx-a,v=z+t*dz-c
    const height=r*(.79+.34*h)
    const low=y+t*dy-b
    if(low>height||low<-.07)continue
    // Half-width around the central blades, plus a small allowance
    // for the lens. Short clumps have a smaller effect on framing.
    const radius=.024+r*(.29+.17*w)
    const q=(u*u+v*v)/(radius*radius)
    if(q<1)risk+=(1-q)*clamp((height-low)/(.51*r))*clamp(r/.096)
  }
  return +risk.toFixed(5)
}
export function streamedCover(base,exhibit){
  const version=json(join(exhibit,'projection.json')).stats?.scatter?.version
  if(!version)return
  assert(/^[a-f0-9]{20}$/.test(version))
  const dir=join(base,'scatter',version)
  if(!existsSync(join(dir,'product.json')))return
  const {layer:{pages,side}}=json(join(dir,'product.json'))
  const map=new Map(pages.filter(q=>q.counts[1]).map(q=>[q.i+'/'+q.j,q]))
  const cache=new Map()
  function read(page){
    if(cache.has(page.hash))return cache.get(page.hash)
    assert(/^[a-f0-9]{64}$/.test(page.hash))
    const b=readFileSync(join(dir,page.hash+'.bin'))
    assert(sha(b)===page.hash&&b.length===28*page.counts.reduce((x,y)=>x+y,0),'Corrupt ground detail')
    const [gravel,count]=page.counts,points=[]
    for(let k=gravel*28;k<(gravel+count)*28;k+=28){
      const f=i=>b.readFloatLE(k+4*i)
      assert(b[k+26]>=12&&b[k+26]<24)
      points.push([f(0),f(1),f(2),f(3),b[k+24]/255,b[k+25]/255])
    }
    cache.set(page.hash,points)
    return points
  }
  return s=>{
    const [x,y,z]=s.eye
    let risk=0
    // Radius ≤ .46 m, sight length ≤ .225 m. Check both sides
    // of a page boundary. Page heights include its maximum rise.
    for(let i=Math.floor((x-.51)/side);i<=Math.floor((x+.51)/side);i++)
      for(let j=Math.floor((z-.51)/side);j<=Math.floor((z+.51)/side);j++){
        const page=map.get(i+'/'+j)
        if(page&&y<page.high+.25&&y>page.low-.25)risk+=grassRisk(s,read(page))
      }
    return +risk.toFixed(5)
  }
}

