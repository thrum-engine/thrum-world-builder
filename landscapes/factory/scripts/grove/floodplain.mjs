// Derive a trough or braided floodplain from the same surveyed course and
// stage as the main channel. All controls are metres in plan and elevation.
import {clamp,mix,noise,ramp,random} from './math.mjs'

export function carveTrough({grid:{origin:[x0]}},{nx,nz,rows,h},mobility,{width,depth}){
  const half=width/2
  for(let j=1;j<nz-1;j++){
    const axis=rows[j].center-x0
    const l=Math.max(1,Math.ceil(axis-half)),r=Math.min(nx-2,Math.floor(axis+half))
    if(l>r)continue
    const y=h[j*nx+clamp(Math.round(axis),l,r)]
    for(let i=l;i<=r;i++){
      const k=j*nx+i,t=Math.abs(i-axis)/half
      // Broaden a V-shaped cross-section into a parabolic ice trough.
      // Taper into the surrounding valley, leaving its rims untouched.
      const bed=y+depth*(2*t*t-1)
      h[k]=mix(h[k],Math.min(h[k],bed),ramp(1,.62,t)*mobility[k]/255)
    }
  }
}

function braid(world,rows,index,{width,braids,armWidth},flip=1,span=1){
  const rng=random(world.seed,'side-channel',index)
  const {length,origin:[,z0]}=world.grid
  const side=((index+(world.seed&1))%2?1:-1)*flip
  const reach=length/(braids+.72),start=reach*(index+rng(.13,.27))
  const end=Math.min(length-1,start+reach*rng(1.16,1.42))
  const peak=width*rng(.54,.91)*span,turn=rng(-.27,.27),samples=[]
  const lag=rng(-.23,.23)*Math.min(reach,2*width)
  const swell=rng(.7,1.3),phase=rng(0,5)
  for(let j=Math.max(1,Math.round(start));j<=Math.round(end);j++){
    const t=clamp((j-start)/(end-start)),{center,half}=rows[j],z=z0+j
    const crest=Math.sin(Math.PI*t)**swell
    // Let each tributary cut across meander necks rather than tracing
    // a parallel copy of every bend on the parent channel.
    const s=clamp(j+lag*crest,0,rows.length-1)
    const track=mix(rows[Math.floor(s)].center,rows[Math.ceil(s)].center,s%1)
    const bend=.66+.58*noise(z/17,index,world.seed+612)+turn*Math.sin(Math.PI*2*t+phase)
    const offset=.35*half+crest*(peak*bend+.65*half+side*(track-center)*.82)
    const radius=Math.max(1.5,armWidth*(.23+.72*noise(z/10,index,world.seed+89)))
    samples.push({x:center+side*offset,z,radius})
  }
  return samples
}

// Rasterise the complete segments instead of one disc per row. Even a
// hairpin joining the parent channel must have a continuous wet bed.
function excavate(world,{rows,h,nx,nz},mobility,samples,depth){
  const [x0,z0]=world.grid.origin
  for(let n=1;n<samples.length;n++){
    const {x,z,radius}=samples[n-1],b=samples[n],dx=b.x-x,dz=b.z-z
    const reach=1.8*Math.max(radius,b.radius)+1
    const l=Math.max(1,Math.ceil(Math.min(x,b.x)-reach-x0)),r=Math.min(nx-2,Math.floor(Math.max(x,b.x)+reach-x0))
    const t=Math.max(1,Math.ceil(z-reach-z0)),bottom=Math.min(nz-2,Math.floor(b.z+reach-z0))
    for(let j=t;j<=bottom;j++)for(let i=l;i<=r;i++){
      const px=i+x0-x,pz=j+z0-z,u=clamp((px*dx+pz*dz)/(dx*dx+dz*dz))
      const q=mix(radius,b.radius,u),d=Math.hypot(px-dx*u,pz-dz*u)
      if(d>q*1.8+1)continue
      const k=j*nx+i,stage=rows[j].stage
      const edgeNoise=(noise((i+x0)/5,(j+z0)/3.2,world.seed+621)-.5)
      const edge=Math.max(1.5,q+edgeNoise*Math.min(2,q*.76))
      const bed=stage-depth*ramp(edge,1.05,d)
      const y=d<=edge?bed:mix(stage,stage+.68,ramp(edge,q*1.8+1,d))
      h[k]=Math.min(h[k],mix(h[k],y,mobility[k]/255))
    }
  }
}

export function floodplain(world,data,mobility,controls){
  const {width,relief,braids,depth}=controls,{rows,nx,nz,h}=data
  const {seed,grid:{origin:[x0,z0]}}=world
  for(let j=1;j<nz-1;j++){
    const {center,half,stage}=rows[j],z=z0+j
    const l=Math.max(1,Math.ceil(center-x0-half-width))
    const r=Math.min(nx-2,Math.floor(center-x0+half+width))
    for(let i=l;i<=r;i++){
      const k=j*nx+i,x=x0+i,bank=Math.abs(x-center)-half
      if(bank<=0||!mobility[k])continue
      const texture=1.15*noise(x/10,z/15,seed+21)+.75*noise(x/3.5,z/5,seed+108)+.35*noise(x/1.8,z/2,seed+99)-1.12
      const weight=ramp(0,2.4,bank)*ramp(width,width*.63,bank)*mobility[k]/255
      // Preserve high islands while allowing shallow backwaters to form
      // in hollows. Rocky ridges do not subside to the waterline.
      const y=h[k]-stage,bench=Math.min(y,.095+.13*bank/width)
      const low=mix(bench,y,ramp(.4,2.4,y))
      h[k]=mix(h[k],stage+low+relief*texture,weight)
    }
  }
  const arms=[]
  for(let i=0;i<braids;i++){
    // Choose the least obstructed bank before carving. A surveyed pad or
    // dry pedestrian route can divert a braid to the opposite bank.
    let samples,best=Infinity
    for(const [flip,span] of [[1,1],[1,.62],[1,1.22],[-1,1],[-1,.62],[-1,1.22]]){
      const axis=braid(world,rows,i,controls,flip,span)
      let cost=0
      for(const {x,z} of axis){
        const u=Math.round(x-x0),v=z-z0
        if(u<=0||u>=nx-1)cost+=512
        else cost+=255-mobility[v*nx+u]
      }
      if(cost<best){best=cost;samples=axis}
      if(!best)break
    }
    excavate(world,data,mobility,samples,depth)
    arms.push(samples.map(({x,z})=>[x,z]))
  }
  return arms
}
