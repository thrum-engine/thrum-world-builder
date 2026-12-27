// Steady, authored current for a river running along +Z. Conserve the
// requested discharge where the surveyed cross section allows it. The
// contours of cumulative discharge supply streamlines between sections.
// This is an art tool for a single reach, not a shallow water solver.
import assert from 'node:assert/strict'
import {clamp,ramp} from './math.mjs'
const limit=2.5
// Each wet slice has a finite carrying capacity. A hard multiplier on the
// *mean* speed used to lose half the flow at constrictions. Solve the gain
// against each cell's speed limit instead. With no available space, report
// the deficit. Never create current outside a channel to satisfy the target.
function redistribute(first,end,target,weight,amount,cap){
  let base=0,capacity=0
  for(let i=first;i<end;i++){
    base+=amount[i]*weight[i]
    capacity+=amount[i]*cap[i]
  }
  if(!base||!target)return 0
  if(capacity<=target)return Infinity
  let gain=target/base
  for(let n=0;n<32;n++){
    let fixed=0,elastic=0
    for(let i=first;i<end;i++){
      if(weight[i]*gain>=cap[i])fixed+=cap[i]*amount[i]
      else elastic+=weight[i]*amount[i]
    }
    if(!elastic)break
    const next=(target-fixed)/elastic
    if(next<=gain*(1+1e-10))return gain
    gain=next
  }
  return gain
}
const bounded=(v,gain,max)=>v>0?Math.min(max,v*gain):0

// Trace whole wet intervals in both directions. The reach runs along +Z.
// Each interval may spread laterally, but it can only inherit a connection
// on a shared wet edge or the survey's 00–11 diagonal. A landlocked pond
// stays visible without taking discharge or a wake from the main channel.
export function throughFlow(chart,nx,nz){
  assert(chart.length===nx*nz*4)
  const mask=new Uint8Array(nx*nz)
  const wet=i=>chart[4*i]<chart[4*i+1]
  for(const direction of [1,-1]){
    const bit=direction>0?1:2
    for(let j=0;j<nz;j++){
      const start=(direction>0?j:nz-1-j)*nx,end=start+nx
      let i=start
      while(i<end){
        if(!wet(i)){i++;continue}
        const first=i
        let open=j===0
        do{
          if(!open){
            const prev=i-direction*nx,diagonal=i-direction
            open=(mask[prev]&bit)||(diagonal>=start&&diagonal<end&&(mask[prev-direction]&bit))
          }
          i++
        }while(i<end&&wet(i))
        if(open)for(let k=first;k<i;k++)mask[k]|=bit
      }
    }
  }
  for(let i=0;i<mask.length;i++)mask[i]=mask[i]===3?1:0
  return mask
}
export function current(chart,nx,nz,step,{width,depth,speed=.64},through){
  assert(Number.isInteger(nx)&&Number.isInteger(nz)&&nx>=2&&nz>=2&&nx*nz*4===chart.length&&step>0)
  assert(speed>=0&&Number.isFinite(speed)&&depth>0&&width>0)
  const flux=new Float64Array(nx*nz),weight=new Float64Array(nx),amount=new Float64Array(nx),cap=new Float64Array(nx)
  assert(!through||through.length===nx*nz)
  const stage=i=>through&&!through[i]?0:Math.max(0,chart[4*i+1]-chart[4*i])
  const aim=width*depth*.61*speed
  let lo=Infinity,hi=0,wet=0,peak=0,total=0,still=0
  for(let j=0;j<nz;j++){
    const start=j*nx
    for(let x=0;x<nx;x++){
      const d=stage(start+x),edge=ramp(0,.14,d)
      weight[x]=(.24+.76*Math.pow(d/depth,.46))*edge
      cap[x]=limit*edge
      amount[x]=d*step
    }
    const gain=redistribute(0,nx,aim,weight,amount,cap)
    let sum=0
    for(let x=0;x<nx;x++){
      const i=start+x,v=bounded(weight[x],gain,cap[x])
      const slice=amount[x]*v
      chart[4*i+3]=v
      flux[i]=sum+.5*slice
      sum+=slice
    }
    if(sum>0){lo=Math.min(lo,sum);hi=Math.max(hi,sum)}
  }
  const span=Math.max(1,Math.round(2.5/step))
  for(let i=0;i<flux.length;i++){
    const d=stage(i),z=Math.floor(i/nx)
    const a=Math.min(z,span),b=Math.min(nz-1-z,span)
    const slope=(flux[i-a*nx]-flux[i+b*nx])/(a+b)
    const v=chart[i*4+3]
    const u=d>0?clamp(slope/(d*step),-.91*v,.91*v):0
    chart[i*4+2]=u
    if(d>0){const s=Math.hypot(u,v);wet++;peak=Math.max(peak,s);total+=s}
    else if(chart[4*i]<chart[4*i+1])still++
  }
  return {method:'cross-section',targetM3s:aim,rangeM3s:[hi?lo:0,hi],samples:wet+still,
    ...(through?{disconnectedSamples:still}:{}),meanMs:wet?total/(wet+still):0,peakMs:peak}
}

// Preserve the shape and sign of a wake, spreading its lost discharge
// across the remaining current. Open chart margins are reported separately
// from complete cross sections. Every reported flow uses stored f32 values.
export function balance(chart,nx,nz,step,target,guard=0,through){
  assert(Number.isFinite(target)&&target>=0&&step>0&&chart.length===nx*nz*4)
  assert(!through||through.length===nx*nz)
  assert(Number.isInteger(guard)&&guard>=0&&nx>guard*2&&nz>guard*2)
  const weight=new Float64Array(nx),amount=new Float64Array(nx),cap=new Float64Array(nx)
  let wetRows=0,limited=0,open=0,min=Infinity,max=0,error=0,peak=0
  for(let j=guard;j<nz-guard;j++){
    let sum=0,reverse=0
    for(let x=0;x<nx;x++){
      const i=j*nx+x,k=i*4,d=through&&!through[i]?0:Math.max(0,chart[k+1]-chart[k]),v=chart[k+3]
      amount[x]=d*step
      weight[x]=Math.max(0,v)
      cap[x]=v>0?limit*ramp(0,.14,d):0
      sum+=amount[x];reverse+=amount[x]*Math.min(0,v)
    }
    if(!sum)continue
    if(amount[guard]||amount[nx-1-guard]){open++;continue}
    const gain=redistribute(0,nx,target-reverse,weight,amount,cap)
    let q=0
    for(let x=0;x<nx;x++){
      const k=4*(j*nx+x)
      if(weight[x]>0){
        const v=bounded(weight[x],gain,cap[x])
        chart[k+2]=clamp(chart[k+2]*v/weight[x],-limit,limit)
        chart[k+3]=v
      }
      q+=amount[x]*chart[k+3]
      peak=Math.max(peak,Math.hypot(chart[k+2],chart[k+3]))
    }
    wetRows++
    if(Math.abs(q-target)>.0001)limited++
    min=Math.min(min,q);max=Math.max(max,q);error=Math.max(error,Math.abs(q-target))
  }
  return {targetM3s:target,closedRows:wetRows,clippedRows:open,limitedRows:limited,
    rangeM3s:[wetRows?min:0,max],maxErrorM3s:error,peakMs:peak}
}

// A flow band can legitimately sleep while the entire river is out of
// shot. This independent conservative check includes every wet sample
// plus a cell of shore and a height margin. It never credits occlusion.
export async function visibleFlow({shots,extent:[width,height]},water,bytes){
  const {PerspectiveCamera,Frustum,Matrix4,Vector3,Box3}=await import('three')
  const {origin:[x,z],size:[w,h],step}=water
  assert(bytes.length===16*w*h)
  const boxes=[]
  const a=new Vector3(),b=new Vector3()
  for(let j=2;j<h-2;j++)for(let i=2;i<w-2;i++){
    const k=16*(j*w+i),y=bytes.readFloatLE(k+4)
    if(y<=bytes.readFloatLE(k))continue
    a.set(x+(i-1)*step,y-.28,z+(j-1)*step)
    b.set(x+(i+1)*step,y+.28,z+(j+1)*step)
    boxes.push(new Box3(a.clone(),b.clone()))
  }
  assert(boxes.length,'No wet samples in flow chart')
  const view=new PerspectiveCamera(50,width/height,.001,10000)
  const frustum=new Frustum(),matrix=new Matrix4()
  const held=[],missed=[]
  for(const [i,s] of shots.entries()){
    if(s.water?.flow===true)continue
    assert.equal(s.water?.flow,false,'Missing flow-band report')
    view.position.fromArray(s.eye)
    view.lookAt(...s.at)
    view.fov=s.fov
    view.updateProjectionMatrix();view.updateMatrixWorld()
    frustum.setFromProjectionMatrix(matrix.multiplyMatrices(view.projectionMatrix,view.matrixWorldInverse))
    if(boxes.some(box=>frustum.intersectsBox(box)))missed.push(i)
    else held.push(i)
  }
  return {heldOffscreen:held,possibleMisses:missed,wetSamples:boxes.length}
}
