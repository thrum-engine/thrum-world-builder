// Centred channel through [z,x] knots. X east, Y elevation, -Z upstream.
const clamp = t => Math.max(0, Math.min(1,t))
const smooth = t => clamp(t)**2*(3-2*clamp(t))
const mix = (a,b,t) => a+(b-a)*t
export function hash(i,j,seed) {
  let n = Math.imul(i,374761393) ^ Math.imul(j,668265263) ^ Math.imul(seed,1442695)
  n = Math.imul(n ^ n>>>13,1274126177)
  return ((n ^ n>>>16)>>>0)/4294967296
}
function noise(x,z,seed) {
  const i=Math.floor(x), j=Math.floor(z), u=smooth(x-i)
  const row=k=>mix(hash(i,k,seed),hash(i+1,k,seed),u)
  return mix(row(j),row(j+1),smooth(z-j))*2-1
}
function course(knots,z) {
  let i=1
  while(i<knots.length-1 && z>knots[i][0]) i++
  const [a,x]=knots[i-1], [b,y]=knots[i], t=(z-a)/(b-a)
  const slope=k=>{
    const p=knots[Math.max(0,k-1)], q=knots[Math.min(knots.length-1,k+1)]
    return (q[1]-p[1])/(q[0]-p[0])
  }
  return mix(x,y,smooth(t))+(b-a)*t*(1-t)*((1-t)*slope(i-1)-t*slope(i))
}
export function section(r,z) {
  const center=course(r.river.course,z)
  const half=r.river.width*(0.5+0.07*noise(0,z/39,r.seed))
  return {center, half, stage:-z*r.river.fall,
          path:center+r.trail.side*(half+r.trail.offset+1.4*noise(21,z/21,r.seed))}
}
function validate(r) {
  const {width,length,step,origin:[x,z]}=r.grid, {course:c}=r.river
  if(![width/step,length/step].every(v=>Number.isInteger(v)&&v>=8&&v<=2048) ||
     !(step>0 && r.river.width>=step*6 && r.river.depth>0 && r.river.fall>=0) ||
     ![1,-1].includes(r.trail.side) || !(r.trail.width>0 && r.trail.offset>0) ||
     !(r.relief.height>0 && r.relief.slope>0 && Number.isInteger(r.relief.weathering) &&
       r.relief.weathering>=0 && r.relief.weathering<=100) || !Number.isInteger(r.seed) ||
     c.length<2 || c[0][0]>z || c.at(-1)[0]<z+length ||
     c.some(([a,b],i)=> !Number.isFinite(a+b) || b<=x || b>=x+width || i && a<=c[i-1][0]) ||
     !r.views.length || r.views.some(v=>!(v.x>=x && v.x<=x+width && v.z>=z && v.z<=z+length &&
      Number.isFinite(v.pitch+v.yaw) && v.height>0))) throw Error('Invalid grid, course, relief or camera')
}
// Transfer loose material on oversteep slopes. Never move the surveyed channel.
function relax(h,n,passes,locked,step) {
  const delta=new Float32Array(h.length)
  for(let p=0;p<passes;p++) {
    delta.fill(0)
    for(let i=n+1;i<h.length-n-1;i++){
      if(locked[i]||i%n===0||i%n===n-1) continue
      for(const j of [i-1,i+1,i-n,i+n]){
        if(locked[j]) continue
        const loss=Math.max(0,h[i]-h[j]-0.73*step)*0.115
        delta[i]-=loss
        delta[j]+=loss
      }
    }
    for(let i=0;i<h.length;i++) h[i]+=delta[i]
  }
}
export function build(r) {
  validate(r)
  const {width,length,step,origin:[x0,z0]}=r.grid
  const nx=width/step+1,nz=length/step+1
  const h=new Float32Array(nx*nz), surface=new Uint32Array(h.length)
  const locked=new Uint8Array(h.length), rows=[]
  for(let j=0;j<nz;j++){
    const z=z0+j*step, s=section(r,z)
    rows.push(s)
    for(let i=0;i<nx;i++){
      const x=x0+i*step,k=j*nx+i, dx=x-s.center
      const n=(scale,id=0)=>noise(x/scale,z/scale,r.seed+id)
      let edge=Math.abs(dx)-s.half+1.3*n(13)+0.4*n(3)
      let bar=0
      for(const b of r.bars) if(dx*b.side>0) bar+=b.width*Math.exp(-(((z-b.z)/b.length)**2))
      const d=edge+bar
      const bank=d<0 ? -r.river.depth*smooth(-d/(s.half*0.86)) - 0.045*Math.min(-d,3) :
        Math.min(d,6)*(0.18-0.09*smooth(bar/6))+Math.max(0,d-6)*0.047
      const foot=12+8*n(53,8)+7*n(97,3)
      const hills=Math.max(0,edge-foot)
      const ridge=0.76+0.44*n(105)+0.23*n(44)+0.12*n(23)+0.055*n(9)+0.028*n(4)
      let relief=Math.min(r.relief.height,hills*r.relief.slope)*Math.max(0.19,ridge)
      // Preserve the channel, footpath and bank. Fade the new ridges in beyond them.
      if(r.uplands && edge>8){
        const {seed,strength}=r.uplands
        const local=0.83+0.52*noise(x/95,z/95,seed)+0.28*noise(x/40,z/40,seed+1)
          +0.16*noise(x/14,z/14,seed+2)+0.045*n(4)
        const target=Math.min(r.relief.height,hills*r.relief.slope)*Math.max(.18,local)*strength
        relief=mix(relief,target,smooth((edge-8)/18))
      }
      const path=1-smooth((Math.abs(x-s.path)-r.trail.width/2)/3.2)
      const y=bank+relief+(0.19*n(4)+0.07*n(1.7)+0.28*n(12))*smooth(Math.abs(d)/4)
      h[k]=s.stage+mix(y,1.52+0.21*n(22)+0.025*n(3),path)
      locked[k]=Number(edge<8 || path>0)
    }
  }
  relax(h,nx,r.relief.weathering,locked,step)
  // Local layers run after weathering so an edit cannot propagate beyond
  // its radius. Keep the bed and trail heights fixed unless explicitly unlocked.
  const density=new Float32Array(h.length).fill(1)
  for(const layer of r.edits??[]){
    const {x,z,radius,raise=0,planting=1}=layer
    if(![x,z,radius,raise,planting].every(Number.isFinite)||radius<=0||planting<0 ||
      x<x0||x>x0+width||z<z0||z>z0+length) throw Error('Invalid terrain edit')
    const bounds=(value,start,max)=>[Math.max(0,Math.floor((value-start-radius)/step)),
      Math.min(max-1,Math.ceil((value-start+radius)/step))]
    const [left,right]=bounds(x,x0,nx), [top,bottom]=bounds(z,z0,nz)
    for(let j=top;j<=bottom;j++)for(let i=left;i<=right;i++){
      const k=j*nx+i,wx=x0+i*step
      const t=smooth(1-Math.hypot(wx-x,z0+j*step-z)/radius)
      if(!t)continue
      const row=rows[j]
      const margin=Math.abs(wx-row.center)-row.half
      const route=Math.abs(wx-row.path)-r.trail.width/2
      const fade=layer.unlock===true?1:smooth((margin-2)/6)*smooth((route-1)/4)
      h[k]+=raise*t*fade
      density[k]*=mix(1,planting,t)
    }
  }
  for(let j=0;j<nz;j++) for(let i=0;i<nx;i++){
    const k=j*nx+i,x=x0+i*step,z=z0+j*step,s=rows[j],dy=h[k]-s.stage
    const slope=Math.hypot(h[k+(i<nx-1?1:0)]-h[k-(i?1:0)],h[k+(j<nz-1?nx:0)]-h[k-(j?nx:0)])/(2*step)
    const trail=Math.abs(x-s.path)-r.trail.width/2
    const cls=trail<0?0:dy<0.7?2:slope>0.94?3:1
    const wt=cls===1 ? smooth((dy-0.7)/0.82)*smooth(trail/2)*smooth((1-slope)/0.5)*
      clamp(0.72+noise(x/14,z/14,r.seed)*0.48):0
    surface[k]=cls|(Math.round(255*clamp(wt*density[k]))<<8)|([8,11,18,24][cls]<<16)
  }
  return {nx,nz,h,surface,rows}
}
// Thrum's 00–11 diagonal, also used for walking and planting in the review.
export function sample(data,r,x,z) {
  const {nx,nz,h}=data, {step,origin:[x0,z0]}=r.grid
  const a=clamp((x-x0)/step/(nx-1))*(nx-1),b=clamp((z-z0)/step/(nz-1))*(nz-1)
  const i=Math.min(nx-2,Math.floor(a)),j=Math.min(nz-2,Math.floor(b)),u=a-i,v=b-j,k=j*nx+i
  return h[k]*(1-Math.max(u,v))+h[k+nx+1]*Math.min(u,v)+h[k+(u>v?1:nx)]*Math.abs(u-v)
}
