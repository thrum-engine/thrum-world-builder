// A branching load path from high sockets to a bearing surface. Geometry and
// materials are supplied separately. Distinct random streams keep primary feet
// fixed when the number of subsidiary forks or the mesh resolution changes.
import assert from 'node:assert/strict'
import {line,mix,polar,random,TAU} from './math.mjs'

function arch(start, heading, reach, floor, bury, curve, offset, rise,grain) {
  const end = start.clone().add(polar(heading,reach))
  end.y = floor(end.x,end.z)-bury
  assert(end.y<start.y && Number.isFinite(end.y), 'A support needs a lower bearing')
  const side = polar(heading+Math.PI/2,offset)
  // A prop root turns out of its socket then straightens towards the
  // ground. Vary the position of that turn independently of the toe.
  const across=polar(heading+Math.PI/2,grain(-.09,.09)*reach)
  const turn=polar(heading,grain(-.085,.06)*reach)
  const phase=grain(-.83,1.12)
  const shoulder=grain(-.062,.087)*(start.y-end.y)
  return t => {
    if(t===1)return end.clone()
    const p = line(start,end,1-(1-t)**curve)
    const bow=Math.sin(t*Math.PI)
    p.y = mix(start.y,end.y,t*(.25+.75*t))+rise*bow*(1-t)+shoulder*bow*Math.sin(t*TAU+phase)
    return p.addScaledVector(side,bow*(.95-.23*Math.sin(t*TAU)+.21*Math.sin(t*TAU*1.72)))
      .addScaledVector(across,bow*Math.sin(1.34*TAU*t+phase))
      .addScaledVector(turn,bow*Math.sin(t*TAU))
  }
}

// Short side roots had the same bends as a long load-bearing arch, but
// fewer rings to describe them. Ease those bends towards the quadratic
// through the socket, the possible daughter at .55 and the buried toe.
function sideRoot(path){
  const start=path(0),end=path(1)
  const bow=path(.55).sub(line(start,end,.55)).multiplyScalar(1/(.55*.45))
  return t=>{
    const p=path(t)
    if(t===0||t===.55||t===1)return p
    return p.lerp(line(start,end,t).addScaledVector(bow,t*(1-t)),.6)
  }
}

// Reserve sections either side of a wetting line independently of the
// number of sampled segments. A stain on a tall supporting limb would
// otherwise blur into dry wood over the full length of a long segment.
function atLevel(time,curve,level){
  if(!Number.isFinite(level))return time
  const knots=[...time]
  for(const height of [level-.112,level+.026,level+.135]){
    if(curve(0).y<=height||curve(1).y>=height)continue
    let a=0,b=1
    for(let i=0;i<17;i++){
      const m=(a+b)/2
      if(curve(m).y<height)b=m
      else a=m
    }
    const t=(a+b)/2
    if(knots.every(k=>Math.abs(k-t)>.014))knots.push(t)
  }
  return knots.sort((a,b)=>a-b)
}

export function supportArches({seed,sockets,reach,radius,count,bury=.3,floor=()=>0,forks=1,detail=0,fan,level}) {
  assert(sockets?.length && radius>0 && reach>0 && count>0 && bury>0)
  const ribs = []
  const initial = random(seed,'rotation')(0,TAU)
  const emit = (curve,rootRadius,parent,depth,...key) => {
    const path = depth && !detail ? sideRoot(curve) : curve
    const coarse = depth===2 ? [0,1] : depth===1 ? [0,.55,1] : [0,.4,.55,1]
    const normal = [0,.2,.4,.55,.79,1]
    const smooth = depth===2 ? [0,.18,.4,.7,1] : depth===1 ? [0,.125,.25,.375,.55,.75,1]
      : [0,.076,.157,.24,.32,.4,.48,.55,.63,.706,.802,.90,1]
    // Every terminal bearing survives. Include .4/.55 where daughters
    // attach so the coarsest parent still passes through each socket.
    const times = detail===2 ? coarse : detail===1 ? (depth ? coarse : normal)
      : atLevel(smooth,path,level)
    const shape=random(seed,'taper',...key)
    const taper=shape(.55,.74),crest=shape(.33,.56),phase=shape(-1.5,1.5)
    const radii = times.map(t=>rootRadius*(1-taper*t**.59+.13*t**7+
      .11*Math.exp(-((t-crest)**2)*68)+.059*Math.sin(16*t+phase)*Math.sin(t*Math.PI)))
    const index = ribs.length
    ribs.push({path:times.map(path),knee:path(.4),radii,parent,depth})
    return index
  }
  for (let i=0;i<count;i++) {
    const pick = random(seed,'rib',i)
    // A fan follows a leaning axis or an overhanging bough. Distinct
    // sockets give old woody knees and younger plunging roots staggered
    // attachment heights, even on a single short limb.
    const origin = fan?sockets[i%sockets.length]:sockets[Math.floor(pick()*sockets.length)]
    const az = initial+(i+pick(-.31,.31))*TAU/count
    const base = fan?.heading??initial
    const angle = fan?.arc!=null?base+fan.arc*((i+pick(.11,.89))/count-.5):az
    const bias = fan?(fan.bias??0)*Math.cos(angle-base):0
    const span = reach*pick(fan ? .42 : .55,1.1)*(1+bias)
    const thick = radius*pick(.63,1.15)
    const lift = fan?Math.min(span,origin.y)*pick(-.23,.37):0
    const rib = arch(origin,angle,span,floor,bury,pick(1.13,2.0),span*pick(-.2,.2),lift,random(seed,'turn',i))
    const parent = emit(rib,thick,null,0,i)
    for (let j=0;j<forks;j++) {
      const r = random(seed,'fork',i,j)
      if (j>0 && r()<.46) continue
      const heading = angle+(j%2===0 ? -1 : 1)*r(.49,1.73)
      const socket=rib(j%2===0?.4:.55)
      const length=span*r(.27,.64)
      const room=(at,az,run)=>{
        const target=at.clone().add(polar(az,run))
        return at.y>floor(target.x,target.z)+thick*.65
      }
      if(!room(socket,heading,length))continue
      const foot = arch(socket,heading,length,floor,bury,r(1.05,1.76),span*r(-.1,.1),0,random(seed,'turn',i,j))
      const child = emit(foot,thick*r(.32,.54),parent,1,i,j)
      if (r()<.38) {
        const direction=heading+r(-1.6,1.6),run=span*r(.14,.28)
        if(!room(foot(.55),direction,run))continue
        const claw = arch(foot(.55),direction,run,floor,bury,1.32,span*.04,0,random(seed,'turn',i,j,'claw'))
        emit(claw,thick*.19,child,2,i,j,'claw')
      }
    }
  }
  if(detail===2){
    // A knee needs a ring where a daughter starts. Keep both potential
    // sockets when either is in use, or a single bend on an unbranched
    // toe. Never lose a bearing, even a small one, at the last tier.
    const sockets=new Set(ribs.map(r=>r.parent))
    for(const [i,rib] of ribs.entries()){
      if(sockets.has(i)||rib.depth===2)continue
      rib.path.splice(1,1)
      rib.radii.splice(1,1)
    }
  }
  return ribs
}
