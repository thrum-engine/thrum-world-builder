// Tileable linear RGBA material masks for procedural geometry. No runtime dependency.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync, writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'

const sat=x=>Math.min(1,Math.max(0,x))
const mix=(a,b,t)=>a+(b-a)*t
const smooth=x=>x*x*(3-2*x)
const frac=x=>x-Math.floor(x)
const ridge=x=>Math.abs(frac(x)-.5)*2
const sin=x=>Math.sin(2*Math.PI*x)

export function field(seed){
  const hash=(x,y)=>{
    let n=Math.imul(x,73856093)^Math.imul(y,19349663)^seed
    n=Math.imul(n^(n>>>16),0x7feb352d)
    n=Math.imul(n^(n>>>15),0x846ca68b)
    return ((n^(n>>>16))>>>0)/4294967296
  }
  return (u,v,w,h=w)=>{
    const x=frac(u)*w,y=frac(v)*h
    const a=Math.floor(x),b=Math.floor(y),c=(a+1)%w,d=(b+1)%h
    const t=smooth(x-a)
    return mix(mix(hash(a,b),hash(c,b),t),mix(hash(a,d),hash(c,d),t),smooth(y-b))
  }
}

const recipes={
  alloy(u,v,n){
    const edge=Math.max(ridge(2*u),ridge(v))
    const corner=ridge(u*2)>.8 && ridge(v)>.88
    const bevel=edge>.979?.15:edge>.955?.91:edge>.923?.44:.62
    const bolt=corner && Math.hypot((ridge(2*u)-.865)*.5,ridge(v)-.93)<.019
    const vents=u>.31&&u<.44&&v>.66&&v<.79&&ridge(v*42)<.5
    return bolt||vents?.1:bevel+.11*(n(u,v,170,11)-.5)+.1*n(u,v,64)+.1*(n(u,v,11)-.5)
  },
  rock(u,v,n){
    const y=v+.11*n(u,v,4)+.04*n(u,v,8)+.02*n(u,v,16)
    const seams=ridge(6*y+.2*n(u,v,6,9))
    return .24+.34*n(u,y,7,12)+.18*n(u,y,28,44)+.12*n(u,v,128)+.09*n(u,v,256)-.32*seams**13
  },
  ripples(u,v,n){
    const a=v+.043*n(u,v,8,7)+.02*n(u,v,21,17)
    const r=sin(a*23+1.5*n(u,v,5,8))*.5+.5
    const b=n(u,a,18,98)
    return .12+.21*n(u,v,5,13)+.17*r+.26*b+.75*(b*r)**4+.13*n(u,v,60,220)
  },
  cascade(u,v,n){
    const a=u+.014*n(u,v,9)+.005*n(u,v,33)
    const b=n(a,v,44,4)
    return .17+.4*b+.24*n(a,v,92,9)+.15*n(a,v,200,44)+.38*b**4
  },
  foliage(u,v,n){
    const w=v+.085*n(u,v,8,6)+.02*n(u,v,32,28)
    const leaves=n(u,w,56,24)
    return .04+.4*n(u,w,12,10)+.24*n(u,w,130,96)+.25*leaves+.31*leaves**3-.12*ridge(4*w)
  },
  glass(u,v,n){
    const x=frac(u*12),y=frac(v*16)
    const a=n(Math.floor(u*12)/12,Math.floor(v*16)/16,12,16)
    if(x<.06||y<.12)return [.073,.091,.13]
    if(y>.81)return [.21,.24,.31]
    if(a>.8)return [1,.75+.2*a,.37+.2*x]
    if(a<.14)return [.35,.63,.94]
    const b=.16+.18*a+.14*n(u,v,3,2)+.18*y
    return [b*.62,b*.83,b]
  },
  bark(u,v,n){
    const a=u+.03*n(u,v,8,4)+.008*n(u,v,33)
    return .11+.54*n(a,v,24,4)+.17*n(a,v,94,15)+.15*n(u,v,160)
  },
  cloud(u,v,n){
    const value=.47*n(u,v,4)+.24*n(u,v,8)+.16*n(u,v,16)+.09*n(u,v,32)+.04*n(u,v,64)
    // Soft silhouette for a single camera-facing particle, including filtered edges.
    const fade=sat((.235-(u-.5)**2-(v-.5)**2)*5)
    return [1,1,1,sat((value-.24)*2.35)*smooth(fade)]
  }
}
export function generate({side,seed=1,tiles}){
  assert(Number.isInteger(side)&&side>=1&&side<=2048&&(side&(side-1))===0,'Expected a power-of-two side from 1 to 2048')
  assert(Number.isSafeInteger(seed),'Expected an integer seed')
  assert(Array.isArray(tiles)&&tiles.length&&tiles.length<=64&&side*side*tiles.length*4<=32*1024*1024,'Expected 1–64 tiles up to 32 MiB')
  const rgba=Buffer.alloc(side*side*tiles.length*4)
  const n=field(seed)
  let offset=0
  for(const name of tiles){
    assert(typeof name==='string'&&Object.hasOwn(recipes,name),'Unknown material '+name)
    for(let y=0;y<side;y++)for(let x=0;x<side;x++){
      const c=recipes[name]((x+.5)/side,(y+.5)/side,n)
      const pixel=Array.isArray(c)?c:[c,c,c]
      for(let j=0;j<4;j++)rgba[offset++]=Math.round(255*sat(pixel[j]??1))
    }
  }
  const receipt={side,seed,tiles,bytes:rgba.length,format:'linear-rgba8',sha256:createHash('sha256').update(rgba).digest('hex')}
  return {rgba,receipt}
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  try{
    const [input,output]=process.argv.slice(2)
    if(input==='describe')console.log(JSON.stringify({recipes:Object.keys(recipes),example:{side:256,seed:1,tiles:['rock','ripples']}}))
    else{
      assert(input&&output,'Usage: node surface-tiles.mjs recipe.json output.rgba')
      const {rgba,receipt}=generate(JSON.parse(readFileSync(input,'utf8')))
      writeFileSync(output,rgba)
      console.log(JSON.stringify(receipt))
    }
  }catch(e){console.error(JSON.stringify({error:e.message}));process.exitCode=1}
}
