// A proof of one completed visit, sampled at the simulation clock. The
// backdrop is the delivered floor. Only the player's measured footsteps
// draw the route, including any shortcut through a turn or return to spawn.
import {join} from 'node:path'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {fileHash,json} from './files.mjs'
import {floorAt} from './reach.mjs'
import {checkArrivals} from './visit.mjs'
import {clamp,mix} from './math.mjs'

export function thrumFloor(dir){
  const grid=json(join(dir,'walk.json')),file=join(dir,'floor.f32')
  assert.equal(fileHash(file),grid.sha256,'Visit floor changed')
  const src=readFileSync(file)
  assert.equal(src.length,4*grid.size[0]*grid.size[1])
  const data=new Float32Array(src.buffer,src.byteOffset,src.byteLength/4)
  return {bounds:grid.bounds,water:grid.water,height:(x,z)=>floorAt(grid,data,x,z)}
}

export async function godotFloor(products,id){
  const {terrainAccess}=await import('./read.mjs')
  const {site,area}=json(join(products,id+'.json'))
  const scene=json(join(products,site,'scene.json'))
  const {height:ground}=terrainAccess(join(products,area),scene.world,scene.layout)
  const {grid:{origin:[x,z],width,length},river}=scene.world
  return {height:ground,bounds:[x,z,x+width,z+length],title:scene.name??id,
    water:river.enabled===false?null:[river.datum??0,river.fall]}
}

const xz=([x,,z])=>[x,z]
export function visitTrack(steps,report){
  const {checkpoints,ticks,foot}=report
  assert(Number.isSafeInteger(ticks)&&ticks>0&&Array.isArray(steps)&&steps.length===ticks+1,
    'Missing fixed movement steps')
  assert(steps.every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)),'Invalid movement step')
  assert(checkpoints?.length,'A directed walk needs at least one stop')
  assert.equal(report.leg,report.knots-1,'Incomplete walk')
  assert(foot?.length===3&&foot.every((v,i)=>Math.abs(v-steps.at(-1)[i])<.0001),'Final foot does not match')
  checkArrivals(checkpoints,report,{physics:steps.map(foot=>({foot})),partial:false})
  // A tick can span several substeps. The horizontal chord cannot be
  // longer than either controller's odometer (Godot includes elevation).
  let chord=0
  for(let i=1;i<steps.length;i++){
    const [x,,z]=steps[i],[a,,b]=steps[i-1]
    chord+=Math.hypot(x-a,z-b)
  }
  assert(Number.isFinite(report.travelM)&&chord<=report.travelM*1.001+.001,
    'Walk length does not match the fixed steps')
  return {steps,trace:steps.map(xz)}
}

function viewport(trace,rows,ground){
  const anchors=trace.concat(rows.map(s=>s.target))
  const range=i=>[Math.min(...anchors.map(p=>p[i])),Math.max(...anchors.map(p=>p[i]))]
  const [l,r]=range(0),[t,b]=range(1)
  const [x,z,u,v]=ground.bounds
  assert(u>x&&v>z&&l>=x-.001&&t>=z-.001&&r<=u+.001&&b<=v+.001,'Route outside the terrain')
  const side=Math.min(Math.max(u-x,v-z),Math.max(8,r-l,b-t)*1.23)
  const start=(a,b,t)=>b-a<=side?(a+b-side)*.5:clamp(t-side*.5,a,b-side)
  const left=start(x,u,(l+r)*.5),top=start(z,v,(t+b)*.5)
  return {left,top,side}
}

// Shade the fitted relief at print resolution. Half-metre contours in
// small clearings give way to wider intervals on a long descent.
function relief({bounds:[l,t,r,b],height,water},{side,left,top},pixels){
  const data=Buffer.alloc(3*pixels*pixels)
  const at=new Float32Array(pixels*pixels).fill(NaN),scale=side/pixels
  let low=Infinity,high=-Infinity
  for(let j=0;j<pixels;j++)for(let i=0;i<pixels;i++){
    const x=left+(i+.5)*scale,z=top+(j+.5)*scale
    if(x<l||x>=r||z<t||z>=b)continue
    const y=height(x,z)
    at[i+j*pixels]=y
    low=Math.min(low,y);high=Math.max(high,y)
  }
  assert(Number.isFinite(low+high),'Route outside the terrain')
  const interval=[.5,1,2,5,10,20,50,100].find(d=>(high-low)/d<38)??200
  const span=Math.max(.2,high-low)
  const base=[240,232,212],hill=[149,162,128],waterline=[124,180,185],deep=[62,124,145]
  for(let j=0;j<pixels;j++)for(let i=0;i<pixels;i++){
    const k=j*pixels+i,y=at[k]
    if(!Number.isFinite(y)){
      data.fill((i+j)%12<2?222:235,k*3,k*3+3)
      continue
    }
    const before=i&&Number.isFinite(at[k-1])?at[k-1]:y
    const above=j&&Number.isFinite(at[k-pixels])?at[k-pixels]:y
    const slope=clamp(.17*(2*y-before-above)/scale,-.43,.2)
    const z=top+(j+.5)*scale,depth=water?water[0]-z*water[1]-y:-1
    const mark=Math.floor(y/interval)
    const line=mark!==Math.floor(before/interval)||mark!==Math.floor(above/interval)
    const factor=(1+slope)*(line?(mark%5===0?.73:.84):1)
    for(let n=0;n<3;n++)data[k*3+n]=Math.round(clamp(depth>0?
      mix(waterline[n],deep[n],clamp(depth/1.7))*(1+.28*slope):
      mix(base[n],hill[n],(y-low)/span)*factor,0,255))
  }
  return {data,interval}
}

const ink='#19393b',paper='#faf8f1',rust='#c84a1a',muted='#506961',teal='#176460'
const width=1392,height=1080,left=48,top=136,pixels=852,right=944,edge=1344
const point=([x,y])=>x.toFixed(2)+','+y.toFixed(2)
const circle=([x,y],r,fill,stroke='none',w=1)=>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${w}"/>`
const line=(a,b,color=ink,w=1)=>
  `<path d="M${point(a)} L${point(b)}" stroke="${color}" stroke-width="${w}"/>`
const label=(x,y,s,size=18,color=ink,weight=400,anchor='start')=>{
  const escaped=String(s).replace(/[\x00-\x1f]/g,' ').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
  return `<text x="${x}" y="${y}" text-anchor="${anchor}" font-size="${size}" font-weight="${weight}" fill="${color}">${escaped}</text>`
}

// Offset leaders to opposite sides of repeated stops on an out-and-back
// route. Prefer open space and keep labels away from the print edge.
function waypoints(rows,offset,toMap,scale,track){
  const marks=rows.map(({target,tolerance,arrival})=>({
    center:toMap(target),radius:Math.min(tolerance*scale,2*pixels),hit:toMap(arrival.at)}))
  const used=[],samples=track.filter((_,i)=>!(i%4))
  const rings=[],leaders=[],dots=[],keys=[]
  for(const [i,{center,radius,hit}] of marks.entries()){
    rings.push(circle(center,radius,'#ffffff3b',teal,1.8))
    dots.push(circle(hit,5.5,ink,paper,2))
    let best,cost=Infinity
    for(const d of [38,62,86,110,146,182])for(let n=0;n<16;n++){
      const a=n*Math.PI/8,x=hit[0]+Math.cos(a)*d,y=hit[1]+Math.sin(a)*d
      if(x<left+21||y<top+21||x>left+pixels-21||y>top+pixels-21)continue
      const near=([u,v],r)=>(x-u)**2+(y-v)**2<r*r
      const value=d+(used.some(p=>near(p,42))?1e5:0)+
        (marks.some(m=>near(m.hit,28))?1e4:0)+(samples.some(p=>near(p,23))?500:0)
      if(value<cost){best=[x,y];cost=value}
    }
    const [x,y]=best
    used.push(best)
    leaders.push(line(hit,best,paper,4),line(hit,best,ink,1.6))
    const n=offset+i+1
    keys.push(circle(best,18,ink,paper,2.4),label(x,y+6,n,n<100?17:14,paper,700,'middle'))
  }
  return {rings:rings.join(''),marks:[...leaders,...dots,...keys].join('')}
}

// The profile shares the simulation clock with the arrival table. The
// height of a foot includes decks and steps even when terrain lies below.
function profile(steps,rows){
  const high=Math.max(...steps.map(p=>p[1])),low=Math.min(...steps.map(p=>p[1]))
  const y=h=>946-100*(h-low)/Math.max(.1,high-low),x=i=>right+(edge-right)*i/(steps.length-1)
  const points=steps.map((p,i)=>point([x(i),y(p[1])])).join(' ')
  return label(right,812,'Foot height',21,ink,700)+
    label(edge,812,low.toFixed(2)+' to '+high.toFixed(2)+' m',17,muted,400,'end')+
    `<polygon points="${right},950 ${points} ${edge},950" fill="#dce4d9"/>
    <polyline points="${points}" stroke="${teal}" stroke-width="2.5" fill="none"/>`+
    rows.map(({arrival:{tick}})=>circle([x(tick),y(steps[tick][1])],4,rust,paper,1.3)).join('')+
    line([right,951],[edge,951],muted)+label(right,980,'Tick 0',16,muted)+
    label(edge,980,steps.length-1,16,muted,400,'end')
}

function sheet(track,view,report,options,interval,page,total){
  const scale=pixels/view.side,toMap=([x,z])=>[left+(x-view.left)*scale,top+(z-view.top)*scale]
  const {steps,trace}=track,travel=trace.map(toMap)
  const offset=page*12,rows=report.checkpoints.slice(offset,offset+12)
  const {rings,marks}=waypoints(rows,offset,toMap,scale,travel)
  const points=travel.map(point).join(' ')
  const route=(color,w)=>`<polyline points="${points}" fill="none" stroke="${color}" stroke-width="${w}"/>`
  const wide=10**Math.floor(Math.log10(view.side*.23))
  const bar=wide*[5,2,1].find(n=>n*wide<=view.side*.23),end=left+scale*bar
  const head=String(options.title),name=head.length>32?head.slice(0,31)+'…':head
  const row=(i,vals)=>vals.map((s,k)=>label([right,1088,1214,edge][k],224+i*43,s,19,ink,k?400:700,k?'end':'start')).join('')
  const pageName=total===1?'':`    /    Sheet ${page+1} of ${total}`
  const meter=m=>(m<1000?m.toFixed(2):m.toExponential(1))+' m'
  return `<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" stroke-linejoin="round" stroke-linecap="round">
    <defs><clipPath id="frame"><rect x="${left}" y="${top}" width="${pixels}" height="${pixels}"/></clipPath></defs>
    ${label(left,54,options.engine+'    /    '+(options.walk?'Walk':'Sprint')+pageName,19,teal,700)}
    ${label(left,107,name,Math.min(42,Math.floor(800/name.length)),ink,700)}
    ${label(right,66,report.travelM.toFixed(1)+' m',34,ink,700)}
    ${label(edge,65,report.checkpoints.length+' stops',25,ink,700,'end')}
    ${label(right,105,report.ticks+' fixed steps',20,muted)}
    ${label(edge,105,'+X right   /   +Z down',17,muted,400,'end')}
    <g clip-path="url(#frame)">
      ${rings}${route(paper,8)}${route(rust,4)}
      ${circle(travel[0],8,paper,ink,3)}
      ${marks}
    </g>
    ${line([right,top],[edge,top],teal,2)}
    ${row(-1,['Stop','Tick','Offset','Radius'])}
    ${rows.map(({arrival,tolerance},i)=>line([right,196+i*43],[edge,196+i*43],'#cdd3c6')+
      row(i,[i+1+offset,arrival.tick,meter(arrival.offset),meter(tolerance)])).join('')}
    ${line([right,717],[edge,717],teal,2)}
    ${circle([right+8,749],7,paper,ink,2)}${label(right+25,755,'Start',17)}
    ${circle([1065,749],5,ink)}${label(1082,755,'Arrival',17)}
    ${circle([1200,749],9,'none',teal,2)}${label(1219,755,'Stop area',17)}
    ${profile(steps,rows)}
    ${line([left,1032],[end,1032],ink,3)}${line([left,1026],[left,1038],ink,2)}${line([end,1026],[end,1038],ink,2)}
    ${label(end+12,1038,bar+' m',17)}
    ${label(left+pixels,1038,interval+' m contours',17,muted,400,'end')}
    ${line([right,1032],[right+36,1032],rust,4)}${label(right+49,1038,'Measured path',17)}
  </svg>`
}

export async function mapVisit(out,report,ground,options){
  const steps='steps.json',path=join(out,steps),track=visitTrack(json(path),report)
  const view=viewport(track.trace,report.checkpoints,ground)
  const {data,interval}=relief(ground,view,pixels)
  const sheets=[],total=Math.ceil(report.checkpoints.length/12)
  for(let page=0;page<total;page++){
    const file=page?'visit-'+(page+1)+'.png':'visit.png'
    const svg=sheet(track,view,report,options,interval,page,total)
    await sharp({create:{width,height,channels:3,background:paper}})
      .composite([{input:data,raw:{width:pixels,height:pixels,channels:3},left,top},{input:Buffer.from(svg)}])
      .png().toFile(join(out,file))
    sheets.push({file,hash:fileHash(join(out,file))})
  }
  return {map:sheets[0].file,sheets,steps,stepsHash:fileHash(path)}
}
