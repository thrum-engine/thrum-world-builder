// Shape optional channels in generated, fractured rock, before loose stone
// moves downhill. All lengths are in metres on the one metre survey.
import {hash} from '../world/terrain.mjs'
import {clamp,noise,ramp} from './math.mjs'
import {requireValue} from './problems.mjs'

export function incisionControls(value){
  const at='strata/incision',names=['depth','span']
  const valid=(ok,path,got,limit,how)=>requireValue(ok,how,'INCISION',path,got,limit,how)
  valid(value&&typeof value==='object'&&!Array.isArray(value),at,value,names,'Supply a cut depth and optional joint span in metres.')
  for(const key of Object.keys(value))valid(names.includes(key),at+'/'+key,key,names,'Use depth and span.')
  const {depth,span=18}=value
  valid(Number.isFinite(depth)&&depth>=0&&depth<=16,at+'/depth',depth,[0,16],'Choose a maximum cut of 0 to 16 metres.')
  valid(Number.isFinite(span)&&span>=6&&span<=64,at+'/span',span,[6,64],'Choose a joint span of 6 to 64 metres.')
  return {depth,span}
}

// A small difference in distance to the two closest blocks puts a
// sample near a joint. Warping the frame breaks up straight segments.
function faults(x,z,seed){
  const i=Math.floor(x),j=Math.floor(z)
  let a=10,b=10
  for(let m=j-2;m<=j+2;m++)for(let n=i-2;n<=i+2;n++){
    const nearX=Math.max(0,Math.abs(n+.5-x)-.41),nearZ=Math.max(0,Math.abs(m+.5-z)-.41)
    if(nearX*nearX+nearZ*nearZ>=b)continue
    const dx=n+.09+.82*hash(n,m,seed)-x,dz=m+.09+.82*hash(n,m,seed+7)-z
    const d=dx*dx+dz*dz
    if(d<a){b=a;a=d}
    else if(d<b)b=d
  }
  return Math.sqrt(b)-Math.sqrt(a)
}

// Trace one jittered drop per square metre. A smoothed downhill vector
// and short momentum avoid long compass-aligned grooves. Deposit the
// trace bilinearly and stop on flats, a reversal or the survey edge.
// The count measures converging traces, not discharge or water depth.
function runoff({nx,nz},h,x0,z0,seed,dx,dz,flow){
  flow.fill(0)
  for(let j=1;j<nz-1;j++)for(let i=1;i<nx-1;i++){
    const k=j*nx+i
    dx[k]=.35*(h[k-1]-h[k+1])+.075*(h[k-nx-1]+h[k+nx-1]-h[k-nx+1]-h[k+nx+1])
    dz[k]=.35*(h[k-nx]-h[k+nx])+.075*(h[k-nx-1]+h[k-nx+1]-h[k+nx-1]-h[k+nx+1])
  }
  for(let j=1;j<nz-2;j++)for(let i=1;i<nx-2;i++){
    let x=i+hash(x0+i,z0+j,seed),z=j+hash(x0+i,z0+j,seed+2),vx=0,vz=0
    for(let n=0;n<80;n++){
      if(x<1||z<1||x>=nx-2||z>=nz-2)break
      const u=x-Math.floor(x),v=z-Math.floor(z),k=Math.floor(x)+Math.floor(z)*nx
      const a=(1-u)*(1-v),b=u*(1-v),c=(1-u)*v,d=u*v
      const gx=dx[k]*a+dx[k+1]*b+dx[k+nx]*c+dx[k+nx+1]*d
      const gz=dz[k]*a+dz[k+1]*b+dz[k+nx]*c+dz[k+nx+1]*d
      const grade=Math.sqrt(gx*gx+gz*gz)
      if(grade<.13||gx*vx+gz*vz<-.1*grade)break
      vx=.38*vx+gx/grade;vz=.38*vz+gz/grade
      const inv=1/Math.sqrt(vx*vx+vz*vz)
      vx*=inv;vz*=inv
      flow[k]+=a;flow[k+1]+=b;flow[k+nx]+=c;flow[k+nx+1]+=d
      x+=vx;z+=vz
    }
  }
}

// Let each cut widen according to the slope it can support. Keep the
// previous and next buffers apart to give either bank the same treatment.
function shoulders(nx,mask,cut,reach,scratch,steps){
  for(let pass=0;pass<steps;pass++){
    scratch.set(cut)
    let moved=false
    for(let k=nx;k<cut.length-nx;k++){
      if(!mask[k])continue
      const cross=Math.max(scratch[k-1],scratch[k+1],scratch[k+nx],scratch[k-nx])
      const corner=Math.max(scratch[k-nx-1],scratch[k-nx+1],scratch[k+nx-1],scratch[k+nx+1])
      const value=Math.max(cross-reach[k],corner-Math.SQRT2*reach[k])
      if(value>cut[k]){cut[k]=value;moved=true}
    }
    if(!moved)break
  }
}

export function incise(world,base,h,mask,{depth,span},{above,c,s,dip}){
  const [x0,z0]=world.grid.origin,{nx,nz,rows}=base,seed=world.seed
  const turn=Math.sin(dip*Math.PI/180),side=2-.64*Math.abs(turn)
  const field=()=>new Float32Array(h.length)
  const top=h.slice(),soft=field(),weak=field(),floor=field()
  const bits=new Uint32Array(floor.buffer)
  // First open the more exposed joints. Use the same strike and dip as
  // the parent beds. Stronger rock separates the neighbouring gullies.
  for(let j=1;j<nz-1;j++)for(let i=1;i<nx-1;i++){
    const k=i+j*nx,x=x0+i,z=z0+j,y=top[k]
    if(!mask[k])continue
    const u=c*x+s*z,v=c*z-s*x
    const a=(u+.18*turn*y)/span,b=(v-1.6*turn*y)/span
    const block=noise(a*.57,b*.68,seed+33)
    const grain=noise((u-.61*turn*y)*.096,(v+.29*turn*y)*.095,seed+261)
    const breakage=noise(.19*a,.25*b,seed+158)
    const cut=faults(a+.19*grain,b-.23*grain,seed+43)
    const crack=faults((v+.3*turn*y)/span*2.7+.24*block,(u+.75*turn*y)/span*2.7-.16*grain,seed+150)
    const scar=(1-ramp(.025,.25,cut))*ramp(.13,.74,grain+.25*block)
    const chip=(1-ramp(.015,.23,crack))*ramp(.16,.83,block+.21*scar)
    weak[k]=clamp(.65*scar+.38*chip+.29*ramp(.28,.65,block+.15*grain))
    soft[k]=clamp(.8*block+.45*grain-.16)
    const cap=Math.min(mask[k]*depth,.77*Math.max(0,y-rows[j].stage-above))
    // Round the floor toward the surface. A nearest Float32 can otherwise
    // exceed the requested depth by half a unit in the last place.
    floor[k]=y-cap
    if(y-floor[k]>cap){
      if(floor[k]===0)floor[k]=2**-149
      else bits[k]+=floor[k]>0?1:-1
    }
    h[k]=Math.max(floor[k],y-mask[k]*depth*weak[k]*(.32+.12*breakage))
  }
  // Re-route once on the new relief. Reuse the two gradient arrays for
  // slope limits and a second cut buffer after the traces are complete.
  const dx=field(),dz=field(),flow=field(),cut=field()
  for(let pass=0;pass<2;pass++){
    runoff(base,h,x0,z0,seed+pass*2171,dx,dz,flow)
    for(let k=nx;k<h.length-nx;k++){
      if(!mask[k])continue
      const grade=Math.sqrt(dx[k]*dx[k]+dz[k]*dz[k])
      dx[k]=side*(1.05+.47*grade)
      const exposure=ramp(.04,.97,grade)
      const wash=ramp(.05,.81,1-Math.exp(-flow[k]/37))*(.5+.8*Math.abs(turn))
      const scour=.04*soft[k]+.45*weak[k]+wash*(.12+1.12*soft[k])
      cut[k]=depth*clamp(scour)*(.18+.82*exposure)
    }
    shoulders(nx,mask,cut,dx,dz,Math.ceil(depth/side))
    for(let k=nx;k<h.length-nx;k++)if(mask[k]){
      const mean=.25*(cut[k-1]+cut[k+1]+cut[k-nx]+cut[k+nx])
      const amount=top[k]-h[k]+(.95*cut[k]+.05*mean)*mask[k]/2
      h[k]=Math.max(floor[k],top[k]-amount)
    }
  }
  // The border is fixed. Each interior vertex contributes one square
  // metre in total across its six incident half-metre triangles.
  let peak=0,removedM3=0,changed=0
  for(let k=0;k<h.length;k++){
    const delta=top[k]-h[k]
    if(!delta)continue
    removedM3+=delta;changed++
    peak=Math.max(peak,delta)
  }
  return {depth,span,changed,peak,removedM3}
}
