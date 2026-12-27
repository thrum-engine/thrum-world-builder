// The terrain survey controls the discharge. Obstructions split the surface
// velocity locally. This is a steady visual approximation, not a flood solver.
// Texture channels are signed XZ speed, rough water and the breaking lip.
import assert from 'node:assert/strict'
import {balance,current,throughFlow} from './current.mjs'
import {clamp,ramp} from './math.mjs'

const SPEED=2.5
const bell=x=>Math.exp(-x*x)

// Modify the same [bed, stage, vx, vz] chart that the engine consumes. Gather
// driving speeds before stamping to keep neighbouring obstacles independent.
export function obstructions(chart,nx,nz,step,[left,near],solids,marks=null,power=null,through){
  assert(Number.isInteger(nx)&&Number.isInteger(nz)&&nx>=2&&nz>=2&&nx*nz*4===chart.length&&step>0)
  assert(!marks||marks.length===nx*nz*2)
  assert(!power||power.length===nx*nz)
  assert(!through||through.length===nx*nz)
  const anchors=[]
  for(const p of solids){
    if(!p.asset.startsWith('rock-')&&!p.asset.startsWith('column-'))continue
    const radius=p.radius
    if(!(radius>=.129&&radius<=6))continue
    // The stream responds around the stone rather than the first cap of
    // its walking collider. Long bodies retain their original centre.
    const [cx,cz]=p.root??[p.x,p.z]
    const x=(cx-left)/step,z=(cz-near)/step
    if(x<0||z<0||x>nx-1||z>nz-1)continue
    const i=4*(Math.round(x)+nx*Math.round(z)),d=chart[i+1]-chart[i]
    if(d<-.45*radius||d>1.91*radius)continue
    // The centre may be on dry gravel. Sample the riverward part of the
    // footprint, including the leading edge, to find the approaching flow.
    let vx=0,vz=0,sum=0
    const r=Math.ceil((radius+.49)/step)
    for(let k=Math.max(0,Math.floor(z)-r);k<=Math.min(nz-1,z+.41*r);k++){
      for(let j=Math.max(0,Math.floor(x)-r);j<=Math.min(nx-1,x+r);j++){
        if((j-x)**2+(k-z)**2>r*r)continue
        const n=4*(k*nx+j)
        if(through&&!through[n/4])continue
        if(chart[n+1]<=chart[n]+.018)continue
        const w=Math.min(1,(chart[n+1]-chart[n])*4)
        vx+=w*chart[n+2];vz+=w*chart[n+3];sum+=w
      }
    }
    const speed=Math.hypot(vx,vz)/Math.max(sum,1.e-6)
    if(speed<.035)continue
    const mass=ramp(-.45,.15,d/radius)*(1-ramp(.78,1.91,d/radius))
    anchors.push({id:p.id||'',x,z,r:radius/step,speed,a:vx/(speed*sum),b:vz/(speed*sum),mass})
  }
  anchors.sort((a,b)=>a.z-b.z||a.x-b.x||a.r-b.r)
  let changed=0
  for(const {x,z,r,speed,a,b,mass} of anchors){
    const R=Math.ceil(r*9.5)
    for(let k=Math.max(0,Math.floor(z)-R);k<=Math.min(nz-1,z+R);k++){
      for(let j=Math.max(0,Math.floor(x)-R);j<=Math.min(nx-1,x+R);j++){
        const i=4*(j+k*nx)
        if(through&&!through[i/4])continue
        const height=chart[i+1]-chart[i]
        if(height<=0)continue
        const u=(j-x)/r,v=(k-z)/r
        const along=u*a+v*b,side=u*b-v*a
        if(along< -3.4||along>9||Math.abs(side)>4.4)continue
        const d2=Math.max(.001,u*u+v*v),reach=Math.sqrt(d2)
        const effect=mass*ramp(0,.063,height)*ramp(.41,.78,reach)
        if(effect<=0)continue
        const divisor=Math.max(d2,1.1)
        const radial=(1-ramp(2,3.4,reach))/divisor
        const wake=ramp(.57,1.91,along)*(1-ramp(2.35,8.5,along))
        const core=bell(side/(.61+.083*Math.max(0,along)))
        // The current widens around both shoulders and slows in the lee.
        const du=speed*effect*(.79*radial*(side*side-along*along)/divisor-.73*wake*core)
        const dv=speed*effect*(-1.64*side*along*radial/divisor+.147*side*wake*core*Math.sin(3.1*along))
        chart[i+2]=clamp(chart[i+2]+a*du+b*dv,-SPEED,SPEED)
        chart[i+3]=clamp(chart[i+3]+b*du-a*dv,-SPEED,SPEED)
        if(marks||power){
          const bow=bell((reach-1.08)/.37)*(1-ramp(-.42,.84,along))
          const ridge=wake*bell((Math.abs(side)-(.96+.282*along))/.47)
          const strength=effect*ramp(.043,.39,speed)
          const rough=clamp(strength*(.74*bow+ridge+.68*wake*core))
          const lip=clamp(strength*(bow+.69*ridge/(1+.24*Math.max(0,along))))
          if(marks){
            marks[i/2]=Math.max(marks[i/2],Math.round(rough*255))
            marks[i/2+1]=Math.max(marks[i/2+1],Math.round(lip*255))
          }
          // Kinetic power intercepted by the crest per unit surface (W/m²).
          // Use incident velocity, before the lee slows. Overlapping wakes
          // share the flow so keep the strongest source. The engine moves it.
          if(power){
            const width=Math.max(step,.66*r*step)
            const capture=Math.min(height,1.3*r*step)/width
            const watts=500*speed**3*capture*lip
            power[i/4]=Math.max(power[i/4],watts)
          }
        }
        changed++
      }
    }
  }
  return {stones:anchors.length,visits:changed}
}

// The engine's chart and the portable atlas use the same flow pass.
export function driveWater(chart,nx,nz,step,origin,world,solids,{marks,power,guard=0}={}){
  const through=world.features?.some(f=>f.kind==='pond'||f.kind==='stream')?
    throughFlow(chart,nx,nz):undefined
  const velocity=current(chart,nx,nz,step,world.river,through)
  const wake=obstructions(chart,nx,nz,step,origin,solids,marks,power,through)
  const flow=balance(chart,nx,nz,step,velocity.targetM3s,guard,through)
  return {velocity,wake,flow}
}

// Keep the water atlas tight around the entire channel. Increase the cell
// pitch in larger worlds instead of letting an optional surface exceed 8 MiB.
export function surfaceField(data,world,solids,{maxCells=2097152,subdivision=4}={}){
  if(world.river.enabled===false)return null
  assert(Number.isInteger(maxCells)&&maxCells>=4&&Number.isInteger(subdivision)&&subdivision>0&&subdivision<=8)
  const {h,nx,nz}=data
  assert(h.length===nx*nz&&nx>1&&nz>1)
  const {grid,river}=world,[x0,z0]=grid.origin,dx=grid.step
  let l=nx,r=-1,t=nz,b=-1
  for(let j=0;j<nz;j++){
    const stage=(river.datum??0)-(z0+dx*j)*river.fall
    for(let i=0;i<nx;i++)if(h[i+nx*j]<stage){
      l=Math.min(l,i);r=Math.max(r,i);t=Math.min(t,j);b=Math.max(b,j)
    }
  }
  if(r<0)return null
  l=Math.max(l-2,0);r=Math.min(r+2,nx-1);t=Math.max(t-2,0);b=Math.min(b+2,nz-1)
  const origin=[x0+dx*l,z0+dx*t]
  let step=dx/subdivision
  const size=()=>[1+Math.ceil((r-l)*dx/step),1+Math.ceil((b-t)*dx/step)]
  let [w,d]=size()
  while(w*d>maxCells||Math.max(w,d)>8192){
    step*=2;[w,d]=size()
  }
  const chart=new Float32Array(w*d*4)
  for(let j=0;j<d;j++){
    const row=Math.min(nz-1,t+j*step/dx),y=Math.min(nz-2,Math.floor(row)),v=row-y
    const stage=(river.datum??0)-(origin[1]+j*step)*river.fall
    for(let i=0;i<w;i++){
      const col=Math.min(nx-1,l+i*step/dx),x=Math.min(nx-2,Math.floor(col)),u=col-x
      const k=x+y*nx,a=4*(i+j*w)
      const mid=u>v?k+1:k+nx
      chart[a]=h[k]*(1-Math.max(u,v))+h[k+nx+1]*Math.min(u,v)+h[mid]*Math.abs(u-v)
      chart[a+1]=stage
    }
  }
  const marks=new Uint8Array(w*d*2)
  const {velocity:stats,wake,flow}=driveWater(chart,w,d,step,origin,world,solids,{marks})
  const bytes=Buffer.alloc(w*d*4)
  const encode=v=>128+Math.round(clamp(v/SPEED,-1,1)*127)
  let peak=0,moving=0,fastest=0,crest=0,crossing=0
  for(let i=0;i<bytes.length;i+=4){
    const x=chart[i+2],z=chart[i+3]
    bytes[i]=encode(x);bytes[i+1]=encode(z)
    bytes[i+2]=marks[i/2];bytes[i+3]=marks[i/2+1]
    if(x||z){
      const speed=Math.hypot(x,z)
      if(speed>peak){peak=speed;fastest=i}
      if(bytes[i+3]>bytes[crest+3])crest=i
      if(Math.abs(x)>Math.abs(chart[crossing+2]))crossing=i
      moving++
    }
  }
  // Three exact metre-space probes catch channel swaps, sign and orientation
  // errors at the game boundary. The primary data remains the atlas.
  const checks=Array.from(new Set([fastest,crossing,crest,0,bytes.length-4]),i=>{
    const location=[origin[0]+(i/4%w)*step,origin[1]+Math.floor(i/4/w)*step]
    const velocity=[bytes[i],bytes[i+1]].map(k=>(k-128)*SPEED/127)
    return {location,velocity}
  })
  return {bytes,info:{origin,step,size:[w,d],speed:SPEED,preWake:stats,wake,flow,peak,moving,checks}}
}

