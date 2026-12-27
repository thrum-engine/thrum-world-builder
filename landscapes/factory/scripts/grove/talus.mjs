// Shape a generated, one metre survey in place. Rock breaks unevenly along
// tilted beds. Runoff carries material into lower basins, then gravity moves
// debris until slopes can bear it. All exchanges are between eligible cells.
// The model describes a relief treatment, not elapsed years or a water level.
import assert from 'node:assert/strict'
import {noise,ramp} from './math.mjs'
import {drainage} from './ecology.mjs'

// Balance a storm in two passes over the drainage tree. From head to mouth
// limit entrainment by local supply. From mouth to head throttle tributaries
// where a closed outlet cannot accept their loads. This avoids throwing
// material away at a protected bank or piling an entire valley into one pit.
function wash(h,nx,nz,bed,mask,floor,amount){
  if(!amount)return 0
  const {flow,order,outlet}=drainage(h,nx,nz,true)
  const incoming=new Float64Array(h.length),sending=new Float64Array(h.length)
  for(const k of order){
    const j=outlet[k]
    if(j<0||!mask[j]||!mask[k])continue
    const drop=h[k]-h[j],diagonal=Math.abs(j-k)>1&&Math.abs(j-k)!==nx
    const grade=drop*(diagonal?Math.SQRT1_2:1)
    const catchment=Math.sqrt(Math.min(512,flow[k]))-.78
    const cap=amount*.77*catchment*ramp(.12,1.42,grade)*Math.min(mask[j],mask[k])
    const supply=Math.min(.52*drop,h[k]-floor[k],amount*(.24+.19*catchment)*mask[k]/bed[k])
    sending[k]=Math.min(cap,incoming[k]+Math.max(0,supply))
    incoming[j]+=sending[k]
  }
  for(let i=order.length-1;i>=0;i--){
    const k=order[i]
    if(!sending[k])continue
    const j=outlet[k],room=sending[j]+mask[j]*.48
    if(incoming[j]>room)sending[k]*=room/incoming[j]
  }
  let moved=0
  for(let k=0;k<h.length;k++)if(sending[k]){
    moved+=sending[k]
    h[k]-=sending[k]
    h[outlet[k]]+=sending[k]
  }
  return moved
}

export function settle(world,base,field,profile){
  const {seed,grid:{origin:[x0,z0]},edits=[],trail}=world
  const {rows,nx,nz,h:src}=base
  const {above=24,spacing=8.4,strike=18,dip=19,talus}=profile
  assert(talus&&typeof talus==='object'&&!Array.isArray(talus),'Use a talus profile')
  const {passes=18,resistance=.74,runoff=.84}=talus
  assert(Number.isInteger(passes)&&passes>=0&&passes<=96,'Choose 0–96 talus passes')
  assert([resistance,runoff].every(q=>Number.isFinite(q)&&q>=0&&q<=2),'Choose resistance and runoff in 0–2')
  const cs=Math.cos(strike*Math.PI/180),sn=Math.sin(strike*Math.PI/180),tilt=Math.tan(dip*Math.PI/180)
  const mask=new Float32Array(src.length),bed=new Float32Array(src.length),floor=new Float64Array(src.length)
  for(let j=1;j<nz-1;j++){
    const {stage,path}=rows[j],z=z0+j
    for(let i=1;i<nx-1;i++){
      const k=j*nx+i,x=x0+i
      const dy=Math.min(src[k],field[k])-stage
      if(dy<=above)continue
      let w=ramp(above,above+15,dy)*ramp(0,7,Math.min(i,j,nx-1-i,nz-1-j))
      if(trail&&trail.enabled!==false)w*=ramp(2,10,Math.abs(x-path)-trail.width/2)
      for(const e of edits)w*=ramp(e.radius,e.radius+7,Math.hypot(x-e.x,z-e.z))
      if(!w)continue
      mask[k]=w
      floor[k]=stage+above
      const a=cs*x+sn*z,b=cs*z-sn*x
      const joint=noise((a+.18*b)/14,b/33,seed+310)
      const warp=noise(a/48,b/27,seed+965)
      const phase=(field[k]+b*tilt)/spacing+warp
      const seam=ramp(.12,.38,Math.abs(phase-Math.round(phase)))
      const strength=ramp(.24,.89,.53*joint+.24*seam+.23*noise(a/5,b/13,seed+397))
      bed[k]=.704+resistance*2.85*strength*strength
    }
  }
  const h=new Float64Array(field),delta=new Float64Array(h.length),stable=new Float32Array(h.length)
  const washed=wash(h,nx,nz,bed,mask,floor,runoff)
  // Visit each pair once. Weight the diagonals by inverse squared distance.
  // A thin layer of newly deposited debris slips more easily than bedrock.
  let slipped=0
  const offsets=[1,nx,nx-1,nx+1]
  for(let n=0;n<passes;n++){
    delta.fill(0)
    for(let k=0;k<h.length;k++)if(mask[k]){
      stable[k]=bed[k]+(.69-bed[k])*ramp(.06,.68,h[k]-field[k])
    }
    for(let k=nx+1;k<h.length-nx-1;k++){
      if(!mask[k])continue
      for(let d=0;d<4;d++){
        const j=k+offsets[d]
        if(!mask[j])continue
        const a=h[k]>h[j]?k:j,b=a===k?j:k
        const over=h[a]-h[b]-stable[a]*(d<2?1:Math.SQRT2)
        if(over<=0)continue
        const move=(d<2?.112:.056)*Math.min(over,h[a]-floor[a])*Math.min(mask[k],mask[j])
        delta[a]-=move;delta[b]+=move
        slipped+=move
      }
    }
    for(let i=0;i<h.length;i++)h[i]+=delta[i]
  }
  let loss=0,gain=0,rounding=0
  for(let k=0;k<h.length;k++)if(mask[k]){
    const prev=field[k]
    field[k]=h[k]
    rounding+=field[k]-h[k]
    assert(Number.isFinite(field[k])&&field[k]>=Math.fround(floor[k]))
    const change=field[k]-prev
    if(change>0)gain+=change
    else loss-=change
  }
  assert(Math.abs(gain-loss-rounding)<1e-8*Math.max(loss,1),'Unbalanced sediment exchange')
  return {mask,report:{washed,slipped,loss,gain,rounding}}
}
