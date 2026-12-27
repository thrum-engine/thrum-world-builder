// The navigator's own connectivity mask, with contours derived from its
// fitted triangle floor. Keep the estimator independent of placement rules.
import {join} from 'node:path'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {json,fileHash} from './files.mjs'
import {clamp} from './math.mjs'
const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
export function floorAt(spec,floor,x,z){
  const [w,h]=spec.size,[l,t]=spec.origin
  const p=clamp((x-l)/spec.step,0,w-1),q=clamp((z-t)/spec.step,0,h-1)
  const i=Math.min(w-2,Math.floor(p)),j=Math.min(h-2,Math.floor(q))
  const u=p-i,v=q-j,k=j*w+i
  return floor[k]*(1-Math.max(u,v))+floor[k+w+1]*Math.min(u,v)+floor[k+(u>v?1:w)]*Math.abs(u-v)
}
export async function reachMap(root,out,title){
  const g=json(join(root,'walk.json')),file=join(root,'floor.f32')
  assert.equal(fileHash(file),g.sha256)
  const src=readFileSync(file)
  const floor=new Float32Array(src.buffer,src.byteOffset,src.byteLength/4)
  const mask=readFileSync(join(out,'reach.u8')),data=json(join(out,'reach.json'))
  const {size:[w,h],bounds:[l,t,r,b],cell:[sx,sz],origin,replay}=data
  assert(mask.length===w*h&&floor.length===g.size[0]*g.size[1])
  assert.deepEqual(data.bounds,g.bounds.map(Math.fround))
  const heights=new Float32Array(mask.length)
  const raw=Buffer.alloc(3*mask.length)
  let visited=0,stood=0
  for(let k=0;k<mask.length;k++){
    const x=l+(k%w+.5)*sx,z=t+(Math.floor(k/w)+.5)*sz
    const y=heights[k]=floorAt(g,floor,x,z)
    const depth=g.water?g.water[0]-z*g.water[1]-y:-1
    const a=k%w?heights[k-1]:y,c=k>=w?heights[k-w]:y
    const stroke=Math.floor(y)!==Math.floor(a)||Math.floor(y)!==Math.floor(c)
    const strength=clamp(.96+.15*(y-c)/sz+.17*(y-a)/sx,.57,1.2)*(stroke?.79:1)
    const color=mask[k]===3?[251,211,117]:
      mask[k]===2?(depth>.01?[130,207,208]:[76,186,149]):
      mask[k]===1?[158,139,112]:
      depth>g.player.wadingDepth?[29,66,95]:[29,42,45]
    for(let i=0;i<3;i++)raw[k*3+i]=Math.round(clamp(color[i]*strength,0,255))
    if(mask[k]>=2)visited++
    if(mask[k]>=1)stood++
  }
  assert.equal(visited,data.reachable);assert.equal(stood,data.standable)
  const path=json(join(out,'walked.json'))
  assert.equal(path.length,replay.cells+1)
  assert.deepEqual(path[0].map(Math.fround),origin)
  assert.equal(replay.blocked,0)
  const ratio=Math.min(622/(r-l),692/(b-t))
  const width=Math.max(1,Math.round((r-l)*ratio)),height=Math.max(1,Math.round((b-t)*ratio))
  const W=698,H=height+309,pad=38,left=Math.round((W-width)/2),top=138
  const layer=await sharp(raw,{raw:{width:w,height:h,channels:3}})
    .resize(width,height,{fit:'fill',kernel:'nearest'}).png().toBuffer()
  const at=([x,z])=>[left+(x-l)*width/(r-l),top+(z-t)*height/(b-t)]
  let svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" font-family="Helvetica, sans-serif">'
  const text=(x,y,s,size=16,color='#c4cec8',bold=400,end=false)=>{
    svg+='<text x="'+x+'" y="'+y+'" fill="'+color+'" font-size="'+size+'" font-weight="'+bold+'" text-anchor="'+(end?'end':'start')+'">'+escape(s)+'</text>'
  }
  text(pad,40,'GROVE    /    PLAYER MOVEMENT    ·    THRUM',14,'#87cfc0',700)
  text(pad,86,title,35,'#f8f2e5',700)
  text(W-pad,84,Math.round(data.reachableM2).toLocaleString('en-US')+' m²',31,'#91dfbd',700,true)
  text(pad,115,'From spawn    ·    '+(r-l).toFixed(0)+' × '+(b-t).toFixed(0)+' m    ·    −Z up',17)
  text(W-pad,115,'reachable estimate',16,'#c4cec8',400,true)
  svg+='<polyline stroke="#fdd172" stroke-width="2.8" fill="none" points="'+path.map(p=>at(p).map(v=>v.toFixed(2)).join(',')).join(' ')+'"/>'
  for(const [j,p] of [origin,path.at(-1)].entries()){
    const [x,y]=at(p)
    svg+='<circle cx="'+x+'" cy="'+y+'" r="7" stroke="#14272c" stroke-width="3" fill="'+(j?'#ffd679':'white')+'"/>'
  }
  const base=height+top+34
  for(const [i,[name,color]] of [
    ['Connected','#4cba95'],['Detached','#9e8b70'],['Deep water','#4177a1'],['Replay','#fdd172']
  ].entries()){
    const x=pad+160*i
    svg+='<circle cx="'+(x+6)+'" cy="'+(base-6)+'" r="6" fill="'+color+'"/>'
    text(x+21,base,name,16)
  }
  text(pad,base+39,replay.travelM.toFixed(1)+' m replay    ·    '+replay.blocked+' blocked inputs    ·    '+replay.ticks+' ticks',21,'#f8f2e5',600)
  text(pad,base+73,'White dot marks spawn. Dark ground is excluded by the controller.',16)
  text(pad,base+99,'Four neighbours per '+Math.round(sx*100)+' cm sample. Narrow gaps can be missed.',16)
  const target=join(out,'reach.png')
  await sharp({create:{width:W,height:H,channels:3,background:'#112125'}}).composite([
    {input:layer,left,top},{input:Buffer.from(svg+'</svg>'),left:0,top:0}
  ]).png().toFile(target)
  return {map:'reach.png',maskHash:fileHash(join(out,'reach.u8')),replayHash:fileHash(join(out,'walked.json'))}
}
