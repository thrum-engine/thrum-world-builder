// Place a gravel sill between deeper pools. A request bounds the *whole*
// crest in the downstream direction. Its position, skew and banks follow
// the surveyed channel. The player supplies an admissible wading depth.
// This is a terrain edit, not a velocity field or a hydraulic simulation.
import assert from 'node:assert/strict'
import {ramp,noise,seed,rounded,random,clamp} from './math.mjs'
import {sha} from './files.mjs'
const key=h=>sha(Buffer.from(h.buffer,h.byteOffset,h.byteLength))
const capacity=d=>d>0?d**1.52:0

// Clip a search against each end of the actual wet section. Travel is in
// local cross-stream coordinates. A bend is free to drift under the sill.
function channel(grid,src,rows,nx,j){
  const {origin:[x0,z0]}=grid,z=z0+j,{stage,center}=rows[j]
  let left=Infinity,right=-Infinity,total=0
  for(let i=0;i<nx;i++){
    const d=stage-src[i+nx*j]
    if(d<=0)continue
    total+=capacity(d)
    if(d>.15){left=Math.min(left,x0+i);right=Math.max(right,x0+i)}
  }
  if(!(right>left&&total>0&&left>x0&&right<x0+nx-1))return
  return {z,stage,left,right,center,total}
}
function sketch(data,at,skew,request,limits){
  const {src,channel,nx,nz,x0,z0,k,depth,edits,occupied,half}=data
  const {center,left,right}=channel[at]
  const [a,b]=request.between
  const middle=.5*(left+right),phase=(middle-center)/half
  const u0=middle-center,span=right-left
  const normalizer=1/Math.hypot(1,skew)
  const narrow=ramp(15,9.5,half)
  const shape=(d,x,z)=>{
    const u=d/half
    const lobe=1.27*Math.sin(3.55*u+phase)+.61*Math.sin(7.7*u+.31)+.17*noise(x,z,k)
    const offset=(z-(z0+at)-skew*d-lobe)*normalizer
    const s=noise(d*.32,z*.21,k+29)
    const crest=.48+.68*noise(d*.24,z*.12,k+45)
    // Taper into the gravel bar, leaving a wet saddle at each scour pool.
    const head=Math.exp(-(((u+.41)/.36)**2)),tail=Math.exp(-(((u-.44)/.28)**2))
    const lift=.75*head+.96*tail
    const arm=ramp(.31,.9,Math.abs(u))
    const rough=.083*(s-.5)+.07*(noise(x*1.41,z*1.03,k+6)-.5)
    const y=-depth+rough+(.23*lift+.052*arm)*(.48+s)
    const elbow=(offset>0?1.27:.92)*(.94+.31*lift+.77*arm)*(1-.57*narrow)
    const width=limits+(.69*crest+.77*lift)*(1-.55*narrow)
    const wing=(Math.abs(offset)-width)/elbow
    if(wing>9)return -Infinity
    return y-.43*Math.max(0,wing)**1.17-.028*Math.abs(offset)
  }
  const changes=[],cross=[]
  let worst=1,sum=0,volume=0,dry=0,low=Infinity,high=-Infinity
  let l=Infinity,r=-Infinity,t=Infinity,bottom=-Infinity
  // Bound work by the size of the reach, independently of total world area.
  const extent=Math.ceil(2*half*Math.abs(skew)+31)
  for(let j=Math.max(0,at-extent);j<=Math.min(nz-1,at+extent);j++){
    const section=channel[j]
    if(!section)continue
    const {z,stage,center,total}=section
    let loss=0
    const lo=Math.floor(section.left-x0)-2,hi=Math.ceil(section.right-x0)+2
    for(let i=Math.max(1,lo);i<=Math.min(nx-2,hi);i++){
      const index=i+nx*j,x=x0+i,old=src[index],d=stage-old
      if(d<-.165)continue
      const u=x-center-u0
      const top=shape(u,x,z)
      if(top<=-d+.001)continue
      if(j<2||j>=nz-2||i<2||i>=nx-2||occupied.has(index)||edits.some(p=>(x-p.x)**2+(z-p.z)**2<=p.radius**2))return
      const next=Math.fround(stage+top)
      loss+=capacity(d)-capacity(-top)
      volume+=next-old
      if(top>0)dry++
      if(top>=-depth-.085&&d>depth+.085){
        low=Math.min(low,z);high=Math.max(high,z)
        if(z<a||z>b)return
      }
      if(d>.3&&top>-.2)cross.push([x,z])
      changes.push([index,next])
      l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,z);bottom=Math.max(bottom,z)
    }
    const ratio=1-loss/total
    if(ratio<.36)return
    sum+=loss/total
    worst=Math.min(worst,ratio)
  }
  if(!changes.length||!cross.length||high-low<3||low<=t||high>=bottom||dry<1)return
  const score=.055*span+volume/(half*half)*.34+.064*sum-4.1*worst+.035*Math.abs(at+z0-(a+b)/2)-.08*Math.min(dry,11)
  const report={id:request.id,between:[a,b],center:[rounded(middle),z0+at],skew,bounds:[l,t,r,bottom],
    crest:[low,high],changedSamples:changes.length,exposedSamples:dry,
    fillM3:rounded(volume,2),minRetainedCapacity:rounded(worst,4),targetDepth:rounded(depth)}
  return {changes,score,report}
}

export function shoals(world,terrain,requests,player){
  const {h:src,nx,nz,rows}=terrain
  const {grid,river,edits=[]}=world
  const {origin:[x0,z0]}=grid
  assert(grid.step===1&&src.length===nx*nz&&rows.length===nz&&river.enabled!==false&&river.width>=6,'Shoals require a generated channel')
  assert(Array.isArray(requests)&&requests.length>0&&requests.length<=64)
  const {wadingDepth=.36,radius=.24}=player??{}
  assert(Number.isFinite(wadingDepth)&&wadingDepth>=.22&&Number.isFinite(radius)&&radius>0,'Choose a wading player or use a dry crossing')
  const h=new Float32Array(src),channelRows=Array(nz)
  for(let j=0;j<nz;j++)channelRows[j]=channel(grid,src,rows,nx,j)
  const limits=.44+Math.min(.67,radius)
  const occupied=new Set(),reports=[],ids=new Set()
  for(const request of [...requests].sort((a,b)=>a.id===b.id?0:a.id<b.id?-1:1)){
    const {id,between}=request
    assert(typeof id==='string'&&/^[a-z][a-z0-9-]*$/.test(id)&&!ids.has(id),'Use stable, distinct shoal names')
    ids.add(id)
    assert(Array.isArray(between)&&between.length===2&&between.every(Number.isFinite)&&
      between[0]>=z0&&between[1]<z0+nz&&between[1]-between[0]>=8,'Supply a downstream search range of at least eight metres')
    const data={src,rows,channel:channelRows,nx,nz,x0,z0,edits,occupied,half:river.width*.5,
      k:seed(world.seed,id),depth:Math.min(.208,wadingDepth*.56)}
    let best
    for(let j=Math.ceil(between[0]-z0);j<=between[1]-z0;j++){
      if(!channelRows[j])continue
      for(const skew of [-1.46,1.46,-1.12,1.12,-.83,.83,-.63,.63,...(data.half<15?[1.83,-1.83,2.14,-2.14]:[])]){
        const v=sketch(data,j,skew,request,limits)
        if(v&&(!best||v.score<best.score))best=v
      }
    }
    assert(best,'No credible shoal site for '+id+'. Try a wider reach away from edits and neighbouring shoals.')
    for(const [index,value] of best.changes){h[index]=value;occupied.add(index)}
    reports.push({...best.report,samples:sha(JSON.stringify(best.changes))})
  }
  return {h,substrate:{h:src,nx,nz},relief:{source:key(src),result:key(h),edits:reports}}
}

// A buried ledge cannot grow back on top of a new deposit. Retain the
// size distribution at the feathered edges, then grade down to the local
// cobbles. Isolated large stones carried by the river come from armour().
export function exposedSize(size,fill){
  if(fill<=0||size<=.12)return size
  const cobble=.12+.063*ramp(.12,1.3,size)
  const cover=ramp(.015,.09+size*.81,fill)
  return size+(Math.min(size,cobble)-size)*cover
}

// Larger clasts lodge at the breaks in slope on either side of a gravel
// lens. Fragments trail the largest in the direction of local drainage.
// These sites participate in the ordinary seating, exclusion, shadow,
// collision and river-wake passes. The camera has no influence on them.
export function armour(world,edits,settings,sites){
  const {bank,allowed,occupied,rock}=sites
  const {coarse,scale=1}=settings
  assert(Number.isFinite(coarse)&&coarse>=0&&coarse<=3&&Number.isFinite(scale)&&scale>=.6&&scale<=1.4)
  if(!coarse)return
  const placed=[]
  for(const {id,bounds:[l,t,r,b]} of edits){
    const sample=seed(world.seed,id,'clasts'),heads=[]
    const bearing=(x,z)=>noise((x+.4*z)/8,z/6,sample)*1.5-.75
    const clear=(x,z,d)=>!placed.some(p=>(p.x-x)**2+(p.z-z)**2<(.97*(p.size+d))**2)
    for(let i=l;i<=r;i++)for(let j=t;j<=b;j++){
      const label='scree/'+id+'/'+i+'/'+j
      const rnd=random(world.seed,label)
      const x=i+rnd(-.41,.41),z=j+rnd(-.41,.41)
      const h=bank(x,z)
      if(h.dy<-.48||h.dy>.033||h.slope>.61)continue
      const across=bank(x-1.6,z).dy-bank(x+1.6,z).dy
      const along=bank(x,z-1.6).dy-bank(x,z+1.6).dy
      const slope=Math.hypot(across,along)
      const burst=ramp(.21,.76,noise(x*.326,z*.28,sample+3))
      const face=ramp(.12,.79,slope)
      const mark=allowed(x,z)
      if(!mark||rnd()>coarse*mark*(.016+.237*face)*(.29+.92*burst))continue
      const size=rnd(.647,1.161)*scale*(.86+.25*burst)
      if(!clear(x,z,size)||h.dy+.46*size<.022||occupied(x,z,1.36*size))continue
      const q=2.2*face+.69*burst+.65*rnd()
      heads.push({x,z,size,label,q,theta:bearing(x,z)})
    }
    heads.sort((a,b)=>b.q-a.q)
    for(const {x,z,size,label,theta} of heads){
      if(!clear(x,z,2.38*size)||occupied(x,z,1.26*size))continue
      const parent=random(world.seed,label,'shelter')
      const drift=parent(-.68,.68)
      const count=parent(6,14)
      for(let j=0;j<count;j++){
        const rand=random(world.seed,label,j)
        const s=j===0?size:size*rand(.12,.63)*(1-.4*j/count)
        const f=j===0?0:rand(1.33,2.71)*size,phase=drift+rand(-1.35,1.35)
        const u=x+f*Math.sin(phase),v=z+f*Math.cos(phase)
        const bed=bank(u,v)
        if(bed.slope>.72||bed.dy+.61*s<-.077||bed.dy>.18||!allowed(u,v)||!clear(u,v,s)||occupied(u,v,s*1.14))continue
        const options={tone:rand(.46,.79),range:clamp(.19+Math.sqrt(s),.52,1.4),sy:s*rand(.77,1.13),sz:s*rand(.862,1.18),
          y:bed.y-s*rand(.025,.121),tilt:[-.37*bed.dz+rand(-.12,.11),.37*bed.dx+rand(-.1,.1)]}
        if(rock(label+'/'+j,u,v,s,theta+rand(-.68,.68),options,rand))placed.push({x:u,z:v,size:s})
        else if(j===0)break
      }
    }
  }
  return placed
}
