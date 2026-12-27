// Rest a rigid, tapered piece of wood on a rough floor. For a fixed
// attitude the lowest feasible centre height is the greatest lift needed
// by any bark point. Search two tilt angles for a low stable position while
// preserving the strand direction, knots, material coordinates and length.
import assert from 'node:assert/strict'
import {gaps} from './foot.mjs'

export const branchAsset=name=>/^litter-[134]$/.test(name)
export const washedPiece=p=>p.id?.startsWith('strand/')&&branchAsset(p.asset)

export function twigFoot(positions){
  assert(positions?.length>=9&&positions.length%3===0)
  const all=[],seen=new Set(),cells=new Map()
  for(let i=0;i<positions.length;i+=3){
    const p=[positions[i],positions[i+1],positions[i+2]].map(Math.fround)
    if(seen.has(p.join('/')))continue
    seen.add(p.join('/'))
    all.push(p)
    const cell=Math.floor(p[0]/.015)+'/'+Math.floor(p[2]/.015)
    if(!cells.has(cell)||cells.get(cell)[1]>p[1])cells.set(cell,p)
  }
  const ends=all.map(p=>p[0])
  const a=Math.min(...ends),b=Math.max(...ends)
  assert(b>a)
  // The thicker butt contains more of the mass than the tips.
  return {all,probes:[...cells.values()],centre:[.65*a+.35*b,.009,0],ends:[a,b]}
}

function elevation(p,probe,ground){
  const ds=gaps(p,probe,ground)
  let deepest=Infinity
  for(const d of ds)if(d<deepest)deepest=d
  return deepest
}
export function balance(p,foot,ground){
  const {probes,all,centre}=foot
  const pose={...p,y:0,tilt:p.tilt.slice()}
  let tilt=pose.tilt,lowest=Infinity
  function trial(a,b){
    if(Math.max(Math.abs(a),Math.abs(b))>.73)return
    pose.tilt=[a,b]
    const y=gaps(pose,[centre],()=>0)[0]-elevation(pose,probes,ground)
    if(y<lowest){lowest=y;tilt=pose.tilt}
  }
  trial(0,0)
  trial(...p.tilt)
  for(const s of [.18,.092,.046,.023,.011,.0055]){
    const [a,b]=tilt
    for(const i of [-1,0,1])for(const j of [-1,0,1])if(i||j)trial(a+s*i,b+s*j)
  }
  // Check all the finest bark vertices before a final shallow embed.
  // Some engines quantize angles in the placement stream.
  pose.tilt=tilt
  pose.y=-elevation(pose,all,ground)-Math.min(.004,.0024*p.scale[1])
  return pose
}

export function grounding(p,foot,ground){
  const distances=gaps(p,foot.all,ground)
  const split=(foot.ends[0]+foot.ends[1])*.5
  let left=Infinity,right=Infinity
  distances.forEach((v,i)=>{
    if(foot.all[i][0]<split)left=Math.min(v,left)
    else right=Math.min(v,right)
  })
  return {deepest:Math.min(left,right),higherHalf:Math.max(left,right)}
}


// Preserve one position across all distance levels. Losing a low knot
// to decimation must not leave the entire limb hovering in a coarse mesh.
export function restBranch(p,foot,ground){
  const turn=/^(catch|litter|sweep)\//.test(p.id)
  const sink=Math.min(.004,.0024*p.scale[1])
  let best,score=Infinity
  function trial(pose,penalty=0){
    const near=grounding(pose,foot,ground)
    const far=foot.far?grounding(pose,foot.far,ground):near
    const low=Math.min(near.deepest,far.deepest),high=Math.max(near.higherHalf,far.higherHalf)
    const shift=Math.max(near.deepest+sink,far.deepest+.00045,
      Math.min(low+.008,high-.0165))
    const loss=Math.max(0,high-shift-.016)+2*Math.max(0,shift-low-.012)+penalty
    if(loss<score){
      best={...pose,y:pose.y-shift}
      score=loss
    }
  }
  if(!washedPiece(p))trial(p)
  if(score>.00001)trial(balance(p,foot,ground))
  if(turn&&score>.0005){
    const d=.166*p.scale[0]
    const x=ground(p.x+d,p.z)-ground(p.x-d,p.z)
    const z=ground(p.x,p.z+d)-ground(p.x,p.z-d)
    const contour=Math.atan(Math.tan(Math.atan2(x,z)-p.yaw))
    for(const angle of [contour,contour+.4,contour-.4,contour+Math.PI,contour+1.23,contour-1.23]){
      const test={...p,yaw:p.yaw+angle}
      const penalty=Math.abs(angle)*.00014
      trial(test,penalty)
      if(score<=.0005)break
      trial(balance(test,foot,ground),penalty)
      if(score<=.0005)break
    }
  }
  return best
}
