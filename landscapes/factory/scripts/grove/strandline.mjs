// The last couple of floods leave broken lines of twigs and leaf packets.
// Trace heights above the local water surface on the survey triangles.
// Seeds belong to contour segments, never to the page requesting them.
import assert from 'node:assert/strict'
import {mix,noise,random,ramp,rounded,clamp} from './math.mjs'

export function crossing(a,b,c){
  const cut=(u,v)=>{
    const t=u.d/(u.d-v.d)
    return [mix(u.x,v.x,t),mix(u.z,v.z,t)]
  }
  const i=a.d<0,j=b.d<0,k=c.d<0
  if(i===j&&j===k)return null
  const p=i===j?cut(c,a):cut(a,b),q=k===j?cut(c,a):cut(b,c)
  return [p,q,Math.hypot(p[0]-q[0],p[1]-q[1])]
}

// Positive x of a horizontal model with yaw theta points towards -z.
function pieces(segment,seed,side,strength,habitat){
  const {bank,allowed,nearest,density,put,leaves,wood,duff}=habitat
  const {key,p,q,len}=segment
  if(len<.013)return
  const r=random(seed,key),t=r(.11,.89),x=mix(p[0],q[0],t),z=mix(p[1],q[1],t)
  const h=bank(x,z)
  if(h.dy<.003||h.dy>.355||h.slope>.54||h.shore>9)return
  const trap=1-ramp(.25,1.66,nearest(x,z))
  const pocket=ramp(.31,.77,.71*noise(x*.182,z*.191,seed+720)+.29*noise(x*.84,z*.91,seed+422))
  const supply=h.stranding==null?1:.24+1.68*h.stranding
  const rate=strength*supply*(side?.79:.73)*(.11+.99*pocket+.41*trap)*(1-ramp(.18,.48,h.slope))
  if(r()>rate*len)return
  const heading=Math.atan2(q[1]-p[1],q[0]-p[0])
  const fall=heading+(r()<.5?Math.PI:0)
  const long=r()<(side?.35:.26)+.24*trap,burst=r(.5,1.16)
  const count=Math.floor(r(4,10)+6*pocket+5*trap)
  const timber=wood.length?r()<.76+(long?.24:0):false
  for(let n=0;n<count;n++){
    const id=key+'/'+n,f=random(seed,id)
    const stick=timber&&(n===0||n===2&&f()<.42||n===4&&f()<.23)
    const ids=stick?wood:duff.length&&f()<.38?duff:leaves
    if(!ids.length)continue
    const v=n===0&&long&&ids.includes(1)?1:ids[Math.floor(f()*ids.length)]
    // Intact cones and brightly coloured leaves are less common than shed needles.
    if((v===0||v>=9)&&random(seed,id,'intact')()>(v===0?.12:.69))continue
    const main=stick&&n===0
    const s=main&&long?f(1.48,2.52):main?f(.79,1.49):stick?f(.42,.91):f(.64,1.21)
    const along=n?f(-.83,.77)*burst*f(.17,1):0
    const across=n?f(-.17,.23)*burst:0
    const u=rounded(x+along*Math.cos(fall)-across*Math.sin(fall),4)
    const w=rounded(z+along*Math.sin(fall)+across*Math.cos(fall),4)
    const footprint=(stick?.227:.066)*s
    if(!allowed(u,w,footprint)||f()>density(u,w)||nearest(u,w)<footprint)continue
    const k=bank(u,w)
    if(k.shore===Infinity||k.dy<.002||Math.abs(k.dy-h.dy)>.082||k.slope>(stick?.34:.53))continue
    const jitter=main?.29:stick?.87:1.75
    const axis=fall+f(-jitter,jitter)+(n%2?Math.PI:0)
    if(stick){
      const dx=Math.cos(axis)*footprint,dz=Math.sin(axis)*footprint
      const a=bank(u+dx,w+dz),b=bank(u-dx,w-dz)
      if(Math.min(a.dy,b.dy)<-.023||Math.abs(a.y+b.y-2*k.y)>.07*s)continue
    }
    const tone=(side?1:.69)*f(.69,1.16)
    put(id,'litter-'+v,u,w,s,-axis,{tone,y:k.y+.0018,range:main?clamp(s*1.1,1,2.4):.91,tilt:[-k.dz,k.dx]})
  }
}

export function strandline({strength,seed,level,bank,nearest,density,allowed,put,litter,bands},bounds){
  assert(Number.isFinite(strength)&&strength>=0&&strength<=3,'ground.wrack must be between 0 and 3')
  if(!strength||!litter?.length)return
  const leaves=litter.filter(k=>[2,9,10,11].includes(k)),wood=litter.filter(k=>[1,3,4].includes(k))
  const duff=litter.filter(k=>k===5||k===0)
  const [l,t,r,b]=bounds
  const inside=(x,z,radius)=>x>=l&&z>=t&&x<r&&z<b&&allowed(x,z,radius)
  const env={bank,nearest,density,allowed:inside,put,leaves,wood,duff}
  const left=Math.floor(l)-2,right=Math.ceil(r)+2
  function line(z){
    const low=(bands?.[0].level??level)(z),high=bands?.[1].level(z),cells=[]
    for(let x=left;x<=right;x++){
      const d=low(x)
      cells.push({x,z,levels:[d,high?high(x):d]})
    }
    return cells
  }
  let top=line(Math.floor(t)-2)
  for(let j=Math.floor(t)-2;j<Math.ceil(b)+2;j++){
    const bottom=line(j+1)
    for(let i=left;i<right;i++){
      const k=i-left
      const nodes=[top[k],top[k+1],bottom[k],bottom[k+1]]
      for(const side of [0,1]){
        if(nodes.every(p=>p.levels[side]>.32)||nodes.every(p=>p.levels[side]<.012))continue
        const local=bands?{...env,bank:bands[side].bank}:env
        const [a,c,d,e]=nodes.map(({x,z,levels})=>({x,z,
          d:levels[side]-(side?.126:.032)-(side?.119:.039)*noise(x*.138,z*.124,seed+68+side)}))
        for(const [triangle,span] of [crossing(a,c,e),crossing(a,e,d)].entries()){
          if(!span)continue
          const [p,q,len]=span
          pieces({key:'strand/'+side+'/'+i+'/'+j+'/'+triangle,p,q,len},seed,side,strength,local)
        }
      }
    }
    top=bottom
  }
}

