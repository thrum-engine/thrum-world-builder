import {fracture} from './stone.mjs'
import {at,quad,beam,drum,steel,concrete,bone,obsidian,orange} from './civil-mesh.mjs'
import {random,noise,scale,blend,mix,clamp,ramp,point,TAU} from './math.mjs'

const lit=[1,1,1]
const tunnel=r=>r.run==='tunnel'||r.run==='cave'
const transit=r=>r.run==='city'||r.run==='viaduct'||r.phase==='ramp'||r.phase==='approach'
const wet=r=>['lake','marsh'].includes(r.run)||['flight','catch','outlet'].includes(r.phase)

// Sweep one cross section between samples. Share the endpoint position
// and longitudinal UV even when neighbouring blocks are culled separately.
function strip(layer,id,a,b,x0,y0,x1,y1,rgb){
  quad(layer.part(id),at(a,x0,y0),at(a,x1,y1),at(b,x1,y1),at(b,x0,y0),rgb,
    [x0,a.s,Math.hypot(x1-x0,y1-y0),b.s-a.s])
}
function curb(layer,a,b,radius,sign,tall){
  const u=sign*radius,h=tall?1.09:.35,dx=.32*sign
  const rim=[[u,0],[u+.18*sign,.28],[u,h-.1],[u+dx,h],[u+dx*2,h-.1],[u+dx*2,-.32],[u,-.28]]
  if(sign<0)rim.reverse()
  for(let i=1;i<rim.length;i++)strip(layer,'shell',a,b,...rim[i-1],...rim[i],i===3||i===4?bone:steel)
  strip(layer,'ice',a,b,u-sign*.012,sign>0?h*.67:h*.85,u-sign*.012,sign>0?h*.85:h*.67,lit)
}
function pillar(layer,p,half,ground){
  const y=ground(p.x,p.z)-p.y
  if(y>-.58)return
  const base=y-2.8
  beam(layer,p,0,base,0,2.4,-base-.46,3.54,concrete,'shell')
  beam(layer,p,0,-1.32,0,half*1.72,.88,2.84,steel)
  for(const s of [-1,1]){
    beam(layer,p,s*1.46,base,0,.7,-base-.82,1.48,obsidian)
    beam(layer,p,s*half*.72,-1.07,0,.36,.8,4.6,orange)
  }
}
function buoy(m,p,s,half,base,tall){
  const u=at(p,s*(half+1.6)),h=tall?3.7:1.55
  const post={...p,x:u.x,z:u.z,y:0}
  const signal=s<0?'saffron':'ice'
  drum(m,post,.28,.28,base,.1,obsidian,'shell',1,.29)
  drum(m,post,1.56,1.56,-.11,.29,steel,'shell',1,.28)
  drum(m,post,1.58,1.58,.27,.68,orange,'alloy',.67,.29)
  drum(m,post,.61,.61,.6,h-.27,bone,'shell',.65,.27)
  drum(m,post,.58,.58,h-.36,h+.29,lit,signal,.95,.25)
  drum(m,post,.64,.64,h+.27,h+.37,steel,'alloy',.84,.31)
  if(tall){
    beam(m,post,s*.33,.75,0,.23,h-.91,.52,orange)
    beam(m,post,-s*.31,1.2,0,.12,1.71,.12,lit,signal)
  }
}
function outcrop(m,p,sign,half,f){
  const x=sign*(half+f(2.1,4.4)),span=f(.52,1.47),h=f(.91,4.73)
  const base=at(p,x,0)
  const a=f(0,TAU),mineral=scale([.12,.154,.156],f(.57,1.92))
  for(let i=0;i<3;i++){
    const offset=i*f(.4,.95)
    const row={...p,x:base.x+offset*p.tx,y:p.y,z:base.z+offset*p.tz,tx:Math.cos(a),tz:Math.sin(a)}
    const w=span*f(.7,1.41)
    drum(m,row,w,w*f(.64,1.21),-1.6,h*f(.37,1),mineral,'basalt',f(.31,.78),f(.08,.26),f(-.37,.37))
  }
}
// Shape the same jointed rock used on the riverbank into large bedding
// planes. Transform normals by inverse scale. The joints follow the local
// valley strike and fragments have their own indents and mineral colour.
const rocks=new Map()
function bedBlock(m,p,offset,sizes,form,yaw,tint){
  if(!rocks.has(form))rocks.set(form,fracture(form,2).parts()[0])
  const src=rocks.get(form),dst=m.part('basalt')
  const base=dst.count,c=Math.cos(yaw),s=Math.sin(yaw)
  const [u,v,w]=sizes
  const centre=at(p,...offset)
  for(let i=0;i<src.count;i++){
    const [x,y,z]=src.p.slice(3*i,3*i+3)
    const a=src.n[3*i]/u,b=src.n[3*i+1]/v,d=src.n[3*i+2]/w
    const n=point(c*a+s*d,b,c*d-s*a).normalize()
    const q=point(centre.x+c*x*u+s*z*w,centre.y+y*v,centre.z+c*z*w-s*x*u)
    const moss=ramp(.22,.91,n.y)*ramp(.38,.7,noise(q.x*.64,q.z*.67,119))
    dst.vertex(q,n,q.x,q.y,blend(scale(tint,.52+.0061*src.c[4*i]),[.056,.081,.017],moss))
  }
  for(const i of src.i)dst.i.push(base+i)
}
function rubble(m,p,half,seed,rock){
  const f=random(seed,p.id,'beds')
  const axis=Math.atan2(p.tx,-p.tz)+.26
  for(let i=0;i<32;i++){
    const s=i%2?1:-1
    const x=s*(half+6.46+f(-1,4.87)),y=1.1+f(-2,8.48),z=f(-6.87,4)
    const scaleY=(y+3)*1.54
    bedBlock(m,p,[x,y,z],[f(2.6,5.32),scaleY,f(2.67,6.51)],7,axis+f(-.22,.28),scale(rock,f(.61,1.71)))
  }
  for(let i=0;i<24;i++){
    const t=i/23,x=(2*t-1)*(half+9),y=9+4*Math.sin(t*Math.PI)+f(-.83,6.29)
    const z=f(-5.46,4)
    bedBlock(m,p,[x,y,z],[f(3.43,7.36),f(3.22,7),f(3.57,6.4)],f()<.5?6:8,axis+f(-.48,.31),scale(rock,f(.42,1.35)))
  }
  for(let i=0;i<46;i++){
    const x=(i%2?1:-1)*(half+f(2.9,8.37)),z=f(-17.45,-4.42)
    const radius=f(.34,2.4)
    bedBlock(m,p,[x,f(-.36,.74),z],[radius,radius*f(1.1,2.22),radius*f(.78,1.23)],Math.floor(f(6,10)),axis+f(-1,1),scale(rock,f(.5,1.4)))
  }
}
function rings(a,b,m,half,seed,entry,exit){
  const sides=16
  function section(r,j,outer=false){
    const t=j/sides,angle=t*Math.PI
    const irregular=r.run==='cave'
    const n=irregular?3.12*noise(r.s/7,angle*1.72,seed)+1.08*noise(r.s*.49,angle*4.6,seed+7)
      +.395*Math.sin(1.7*r.s+angle*11):0
    const wall=half+2.7+n+(outer?3.5:0)
    return at(r,-Math.cos(angle)*wall,Math.sin(angle)*(wall+1.72)-.95)
  }
  const basalt=a.run==='cave',rock=[.068,.064,.053]
  const s=m.part(basalt?'basalt':'shell')
  for(let j=0;j<sides;j++){
    const u=section(a,j),v=section(a,j+1),w=section(b,j+1),x=section(b,j)
    const U=section(a,j,true),V=section(a,j+1,true),W=section(b,j+1,true),X=section(b,j,true)
    const linear=[j*1.75,a.s,1.75,b.s-a.s]
    const pigment=basalt?scale(rock,.55+.88*noise(j/3,a.s/11,seed+13)):j%4===0?steel:concrete
    quad(s,v,u,x,w,pigment,linear)
    quad(s,U,V,W,X,basalt?rock:steel,linear)
    if(entry&&!basalt)quad(s,u,v,V,U,bone)
    if(exit)quad(s,w,x,X,W,basalt?rock:bone)
  }
  if(basalt&&entry){
    rubble(m,a,half,seed,rock)
    // Branching rock ribs and a broken cornice wrap the roof back into
    // the surrounding bank. No planar cut across the entrance.
    const arcs=[]
    for(let i=0;i<=sides;i++){
      const n=random(seed,a.id,'portal',i),opening=section(a,i)
      const angle=Math.PI*i/sides
      const dir=-Math.cos(angle),rise=Math.sin(angle)
      const span=half+4.4
      const shoulder=Math.sin(i*1.535+a.s*.233)
      const bench=7.15+1.79*shoulder+n(0,2.4)
      arcs.push([opening,
        at(a,dir*(span+1.62+n(.3,1.67)),rise*(span+3.99+n(.5,2.53))-.35,n(-3,-.67)),
        at(a,dir*(span+bench*.63+n(-1.3,1.4)),rise*(span+6.6+n(.5,4.24))-.57,n(-6.52,-3.18)),
        at(a,dir*(span+bench*1.12+n(-2.2,2.1)),rise*(span+bench+2.34+n(.54,6.92))-.44,n(-5.3,-1.18)),
        at(a,dir*(span+10+n(-1.46,2.7)),rise*(span+10+n(-.47,6.28))-.67,n(2.2,7.3)),
        at(a,dir*(span+4.29),rise*(span+3.21)-1.,n(12,21)),
        section(a,i,true)])
    }
    for(let i=1;i<=sides;i++)for(let j=1;j<arcs[i].length;j++){
      const u=arcs[i-1],v=arcs[i]
      const tint=scale(rock,(j<3?.69:1.04)+.24*Math.cos(i*.8))
      quad(s,u[j-1],v[j-1],v[j],u[j],tint)
    }
    const f=random(seed,a.id,'spurs')
    for(let j=0;j<14;j++){
      const sign=j%2?1:-1
      const w=f(2.28,5.75),h=f(3.64,12.79)
      const q=at(a,sign*(half+4.86+f(0,8)),-3.21,f(-8.1,-.28))
      const face={...a,x:q.x,y:q.y,z:q.z}
      drum(m,face,w,w*f(.67,1.76),0,h+1.77,scale(rock,f(.52,1.7)),'basalt',f(.42,.93),f(.08,.27),f(-.66,.66))
    }
  }
  for(const side of [-1,1]){
    strip(m,basalt?'saffron':'ice',a,b,side*(half+.18),.63,side*(half+.18),.814,lit)
    if(!basalt)strip(m,'ice',a,b,side*(half*.77),6.49,side*(half*.77-.3),6.61,lit)
  }
  if(basalt){
    const f=random(seed,'karst',a.id,a.offset)
    if(f()<.52)outcrop(m,a,f()<.5?1:-1,half,f)
    if(f()<.61){
      const x=f(-5,5),u=f(.47,1.39),y=f(5.46,9.52)
      const mineral=m.part('basalt')
      const tip=at(a,x,y)
      for(let j=0;j<7;j++){
        const pointAt=t=>at(a,x+Math.cos(t*TAU/7)*u,13.61,Math.sin(t*TAU/7)*u)
        const v=pointAt(j),w=pointAt(j+1)
        const n=point().subVectors(w,v).cross(point().subVectors(tip,v)).normalize()
        const i=mineral.vertex(v,n,0,0,rock)
        mineral.vertex(w,n,1,0,rock)
        mineral.vertex(tip,n,.5,6,rock)
        mineral.i.push(i,i+1,i+2)
      }
    }
  }else if(entry||exit||Math.floor(a.s/9)!==Math.floor(b.s/9)){
    const c=exit?b:a
    for(let i=0;i<sides;i++){
      const v=section(c,i),w=section(c,i+1)
      const axis=point(c.tx,0,c.tz)
      const n=v.clone().lerp(at(c),.043),o=w.clone().lerp(at(c),.043)
      const d=n.clone().addScaledVector(axis,.42),e=o.clone().addScaledVector(axis,.42)
      quad(m.part('alloy'),v,w,o,n,orange)
      quad(m.part('alloy'),o,n,d,e,steel)
    }
  }
}

// The spillway turns back along both banks. A pilot who clears the
// central lip can see the outflow, depth and landing area while airborne.
// Each spill is defined in its own local frame (right, high, downstream).
function curtain(m,lip,half,base,f,throwM){
  const n=Math.max(16,Math.ceil(half*2.7)),steps=18
  const depth=lip.y-base
  const width=half*2/n
  let before
  const tint=[.056,.244,.248]
  for(let i=0;i<=n;i++){
    const u=i/n,x=mix(-half,half,u)
    const jet=f(.07,.55)+.23*Math.sin(x*1.56)
    const row=[]
    for(let k=0;k<=steps;k++){
      const t=k/steps
      const y=-.38-(depth+1.6)*t*t
      const shift=(.47+jet)*Math.sin(t*2.86)*1.44+jet*t
      const z=throwM*t-1.6+shift
      row.push({p:at(lip,x+.096*Math.sin(13*t+x)*t,y,z),v:k===0?0:Math.hypot(y+.38,throwM*t)})
      if(i&&k)quad(m.part('chute'),before[k-1].p,row[k-1].p,row[k].p,before[k].p,
        blend(tint,[.61,.71,.72],.13+.73*jet),
        [x-width,before[k-1].v,width,row[k].v-before[k-1].v])
    }
    before=row
  }
  // Wrap the upper pool to meet the lip with continuous metric UVs.
  quad(m.part('chute'),at(lip,-half,-.38,-9.6),at(lip,half,-.38,-9.6),
    at(lip,half,-.38,-1.6),at(lip,-half,-.38,-1.6),tint,[-half,-8,2*half,8])
  // A scalloped front survives renderers with opaque-only materials.
  // Sink the edges into the lake so there is no rectangular foam card.
  const mist=m.part('foam')
  const rows=13
  const foamPoint=(u,v)=>{
    const tongue=.67+.154*Math.cos(21.3*u)+.185*Math.sin(8.7*u-.94)
    const spread=u*(half+4.62-v*v*4)
    const ahead=v*(v>0?5.4+5.3*tongue:4.7)
    const y=base-lip.y+.12+.11*Math.cos(v*3.1)
      -.31*Math.pow(Math.abs(u),7)-.38*Math.pow(Math.abs(v),3)
    return at(lip,spread,y,throwM-1.7+ahead)
  }
  for(let i=0;i<36;i++)for(let j=0;j<rows;j++){
    const u=i/18-1,v=j*2/rows-1,du=1/18,dv=2/rows
    quad(mist,foamPoint(u,v),foamPoint(u+du,v),foamPoint(u+du,v+dv),foamPoint(u,v+dv),
      [.33,.68,.69],[u,v,du,dv])
  }
}

const run=27
function wing(lip,half,sign){
  const q=at(lip,sign*(half+12.55),0,run*.5+3)
  return {x:q.x,y:lip.y+5.8,z:q.z,tx:sign*lip.tz,tz:-sign*lip.tx}
}
// Optional presentation data. A host can place its own spray, whitewater
// or spatial audio against the same lip and impact locations.
export function cascades(track){
  const half=track.width/2
  return track.drops.flatMap(d=>{
    const lip={...d,y:d.top}
    const outlet=(p,span,reach)=>{
      const q=at(p,0,d.base-p.y,reach-1.6)
      return {lip:[p.x,p.y,p.z],axis:[p.tx,p.tz],impact:[q.x,q.y,q.z],span}
    }
    return [outlet(lip,half*2+20,7.21),...[-1,1].map(k=>outlet(wing(lip,half,k),run,7.83))]
  })
}
function sideGate(m,lip,half,base,sign,f){
  const wall=half+12.55
  const y=base-lip.y
  const p=wing(lip,half,sign),peak=p.y
  const low=base-peak-4
  // The concrete toe and feeder are load-bearing. The free surface is
  // separate so the host can use moving water without collision.
  beam(m,p,0,low,-6.54,run+1.04,-low-1.23,9.52,concrete,'shell')
  beam(m,p,0,-1.28,-2.16,run+1.81,.59,1.44,steel,'shell')
  beam(m,p,0,low,-11.43,run+2.86,-low+.57,2.38,steel,'shell')
  beam(m,p,0,.1,-11.43,run+3,.92,2.51,bone)
  curtain(m,p,run/2,base,f,7.83)
  for(const a of [-1,1]){
    const x=(run/2+.92)*a
    beam(m,p,x,low,-5.7,2.2,-low+.24,11.86,steel,'shell')
    beam(m,p,x,-.29,-5.72,2.5,1.4,12.36,concrete,'shell')
    beam(m,p,x+.43*a,-.23,-5.72,.24,1.54,12.55,orange)
    beam(m,p,x,low,.1,1.2,-low+2.12,2.92,obsidian,'shell')
    beam(m,p,x,-4.58,1.68,.37,6.42,.24,lit,'ice')
    for(let j=0;j<6;j++){
      const v=-.41-4.9*j
      if(v<low)break
      beam(m,p,x,v,.15,1.97,.41,3.54,steel)
    }
  }
  for(let i=-1;i<=1;i++){
    const x=i*7.9
    beam(m,p,x,-1.38,-6.77,.68,2.77,9.17,concrete,'shell')
    beam(m,p,x,.28,-1.83,.77,1.21,.98,orange)
    beam(m,p,x,1.46,-1.8,.89,.16,1.12,lit,'saffron')
  }
  // A tapering apron carries the elevated stream back into the hill.
  const l=sign*(wall+6.46)
  beam(m,lip,l,y-4,-10.51,9.4,-y+9.34,26.8,steel,'shell')
  for(let i=0;i<4;i++){
    const z=-2.8-i*6.66
    beam(m,lip,l-.29*sign,y-4,z,10.42,-y+9.74,2.21,concrete,'shell')
    beam(m,lip,l-5.8*sign,.88,z,1.31,4.7,.67,orange)
    beam(m,lip,l-6.64*sign,1.04,z,.39,3.17,.37,lit,'ice')
  }
}
function spill(m,d,half,seed){
  const lip={...d,y:d.top}
  const out=half+10
  const f=random(seed,d.from,'spill')
  curtain(m,lip,out,d.base,f,7.21)
  for(const sign of [-1,1])sideGate(m,lip,half,d.base,sign,f)
  for(const k of [-1,1]){
    const postPoint=at(lip,k*(out+.86),0,-2.36),post={...lip,x:postPoint.x,z:postPoint.z}
    drum(m,post,5.17,8.48,d.base-d.top-3,3.8,steel,'shell',.69,.13)
    for(let i=0;i<5;i++){
      const v=-.7-i*4.44
      drum(m,post,4.63+.16*i,7.83+.18*i,v-1,v,bone,'alloy',1,.17)
      if(i===0||i===4)drum(m,post,4.66+.16*i,7.86+.18*i,v-.84,v-.7,lit,'ice',1,.17)
    }
    beam(m,lip,k*(out+.65),d.base-d.top-3,-2.36,2.32,d.top-d.base+4.4,6.52,concrete,'shell')
    beam(m,lip,k*(out+.65),.74,-2.36,2.54,.56,7.23,orange)
    beam(m,lip,k*(half+1.7),d.base-d.top-2,.2,1.46,d.v0-d.base+7,2.21,obsidian,'shell')
    beam(m,lip,k*(half+1.7),d.v0-d.top+.14,.2,1.72,4.9,2.43,orange)
    beam(m,lip,k*(half+1.7),d.v0-d.top+.47,-1.08,.44,4.25,.25,lit,'saffron')
    beam(m,lip,k*(out+1.11),-1.94,-8,2.6,2.48,16,steel,'shell')
  }
  for(const sign of [-1,1]){
    const x=sign*(half+1.7)
    for(let j=1;j<=4;j++)beam(m,lip,x,-5.24*j,2.1,2.19,.46,4.91,bone)
    beam(m,lip,x,d.base-d.top-1,2.76,.86,d.top-d.base+1.56,2.83,steel,'shell')
    beam(m,lip,x,-12.1,4.31,.31,12.41,.2,lit,'saffron')
  }
  beam(m,lip,0,d.base-d.top-4,-3.75,2*out,d.top-d.base+3.41,3.74,concrete,'shell')
  beam(m,lip,0,-1.71,-8.34,2*out,.82,14.4,steel,'shell')
}
export function bridge(tiles,track,ground,seed){
  const half=track.width/2
  // A low wet sill prevents the still-water plane sharing the tunnel deck.
  const pts=track.rows.map(r=>({...r,y:r.y+.14*ramp(1.05,0,r.y)}))
  for(let i=1;i<pts.length;i++){
    const a=pts[i-1],b=pts[i]
    const m=tiles.layer(a),hi=tiles.layer(a,true)
    const next=i===pts.length-1?pts[0]:b,before=pts[(i+pts.length-3)%(pts.length-1)]
    if(wet(a)){
      if(a.phase!=='flight'&&a.phase!=='catch'&&Math.floor(a.s/16)!==Math.floor(b.s/16)){
        const high=Math.floor(b.s/16)%3===0
        for(const s of [-1,1]){
          const xz=at(a,s*(half+1.6))
          buoy(m,a,s,half,Math.min(-.5,ground(xz.x,xz.z)-a.y-1),high)
        }
      }
      continue
    }
    const ramping=a.phase==='ramp'
    const apron=transit(a)
    strip(m,'deck',a,b,-half,0,half,0,apron?[.144,.156,.159]:[.125,.129,.13])
    strip(m,'shell',a,b,half+.15,-.68,-half-.15,-.68,obsidian)
    for(const dir of [-1,1]){
      const x=half*dir
      strip(m,'shell',a,b,x,dir===1?0:-.68,x,dir===1?-.68:0,steel)
      curb(m,a,b,half,dir,apron)
      const off=x-dir*.72
      strip(m,ramping?'saffron':'pearl',a,b,off-.106,.026,off+.106,.026,ramping?lit:bone)
      if(b.s-a.s>.68&&(ramping||Math.floor(a.s/3.98)%3===1)){
        const dz=.41
        const stripe=hi.part(ramping?'saffron':'pearl')
        quad(stripe,at(a,off-dir*1.78-dz/2,.033,.3),at(a,off-dir*1.78+dz/2,.033,.3),
          at(b,off-dir*.53+dz/2,.033,-.12),at(b,off-dir*.53-dz/2,.033,-.12),ramping?lit:orange)
      }
    }
    if(tunnel(a))rings(a,b,m,half,seed,!tunnel(before),!tunnel(next))
    if(apron&&Math.floor(a.s/15.5)!==Math.floor(b.s/15.5))pillar(m,a,half,ground)
    if(apron&&!ramping&&Math.floor(a.s/27)!==Math.floor(b.s/27)){
      for(const dir of [-1,1]){
        const v=dir*(half+.49)
        beam(m,a,v,.18,0,.36,5.17,.54,steel)
        beam(hi,a,v,.71,-.25,.16,2.51,.21,orange)
        beam(m,a,v-dir*.69,5.26,0,1.83,.21,.76,bone)
        beam(m,a,v-dir*.95,5.17,0,.98,.12,.57,lit,'ice')
      }
    }
  }
  for(const d of track.drops)spill(tiles.layer(d),d,half,seed)
}
