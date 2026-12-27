// Sample cross sections of the graded bank. Let heavy blocks settle into
// the break in the slope, then let mobile fragments fan out below them.
// The palette, plant exclusions and final hull seating belong to the game.
import {clamp,random,ramp} from './math.mjs'
import {bearingMargin,foundationDistance,worldXZ} from './foundation.mjs'
import {formation} from './formation.mjs'

export function bankTalus(f,{seed,variants,registry,bank,free,place,density}){
  if(!variants?.length||f.talus===0)return
  const slabs=variants.filter(v=>v>=6),grit=variants.filter(v=>v<6)
  const key='scree/foundation/'+f.id,level=bank(...f.center).y
  const blocks=[]
  const reach=bearingMargin+Math.min(5,f.feather)
  function deposit(id,x,z,s,slab){
    const r=random(seed,id,'piece'),k=bank(x,z)
    if(k.dy<.07||k.slope>(slab?1.06:.76))return
    s=Math.min(s,(k.clearance-.1)/1.7)
    if(s<(slab?.16:.04)||foundationDistance(f,x,z)>reach+3.6)return
    const pool=slab?slabs:grit,stock=pool.length?pool:variants
    const asset='rock-'+stock[Math.floor(r()*stock.length)]
    const sy=s*(slab?r(.83,1.23):r(.65,1.02)),sz=s*r(.65,.97)
    const [bound]=formation([{id,asset,x,z,scale:[s,sy,sz]}],registry)
    const radius=bound?.radius??s*1.65
    if(k.clearance<radius+(slab?.15:.06)||!free(x,z,radius)||density(x,z)<=0)return
    // Keep bedding along the contour. Small pieces turn while falling.
    const turn=slab?.23:.89,yaw=Math.atan2(k.dx,k.dz)+(r()<.5?Math.PI:0)+r(-turn,turn)
    const bury=slab?.07+.30*ramp(.32,1.05,k.slope):r(.035,.18)
    return place(id,asset,x,z,s,yaw,{loose:true,sy,sz,y:k.y-s*bury,
      tilt:[-.14*k.dz+r(-.12,.12),.14*k.dx+r(-.12,.12)],tone:r(.68,.97),
      range:clamp(Math.sqrt(s)*1.3,.51,1.55)})
  }
  for(let edge=0;edge<4;edge++){
    const alongX=edge<2,sign=edge%2?1:-1
    const length=f.size[alongX?0:1]+2.7,half=f.size[alongX?1:0]/2
    const n=Math.ceil(length/.84)
    for(let i=0;i<n;i++){
      const id=key+'/'+edge+'/'+i,q=random(seed,id)
      const along=length*((i+q(.04,.96))/n-.5)
      const line=d=>{
        const v=sign*(half+d)
        return alongX?worldXZ(f,along,v):worldXZ(f,v,along)
      }
      const [x0,z0]=line(0),[x1,z1]=line(1)
      let face
      for(let d=.96+q(0,.37);d<reach;d+=.42){
        const [x,z]=line(d)
        if(foundationDistance(f,x,z)<d-.15)continue
        const k=bank(x,z)
        const normal=Math.abs((x1-x0)*k.dx+(z1-z0)*k.dz)
        if(normal<.32||Math.abs(k.y-level)<.15||k.slope>2.16)continue
        const rank=normal*q(.53,1.17)
        if(!face||rank>face.rank)face={rank,normal,x,z,k}
      }
      if(!face)continue
      let {x,z,normal,k}=face
      const rate=(f.talus??1)*density(x,z)
      if(q()>=rate*(.24+.64*ramp(.38,1.37,normal)))continue
      const s=q(.41,1.04)*(.74+.31*ramp(.41,1.57,normal))
      // On an abrupt cut a stone in contact with the wall can still
      // look suspended. Seek a load-bearing shelf downhill. A trail
      // directly under the scarp can leave no safe room for a deposit.
      const limit=q(.55,.95)
      let down=Math.atan2(-k.dz,-k.dx)
      for(let j=0;j<20&&k.slope>limit;j++){
        const speed=.16/k.slope,a=x-k.dx*speed,b=z-k.dz*speed
        const h=bank(a,b)
        if(h.y>=k.y-.01||h.clearance<.32||foundationDistance(f,a,b)<=0)break
        x=a;z=b;k=h
        if(k.slope>.04)down=Math.atan2(-k.dz,-k.dx)
      }
      const p=deposit(id,x,z,s,true)
      if(p)blocks.push({id,x,z,s:p.scale[0],k,down})
    }
  }
  // Process all large seats first. No fragment can evict a bearing block.
  for(const {id,x,z,s,k,down} of blocks){
    for(let i=0;i<21;i++){
      const name=id+'/toe/'+i,r=random(seed,name)
      const size=s*r(.071,.43),angle=down+r(-1.14,1.14)
      const d=s*r(.63,1.98)
      let a=x+d*Math.cos(angle),b=z+d*Math.sin(angle),h=bank(a,b)
      for(let step=0;step<15&&h.slope>.68;step++){
        const speed=(.16+size*.49)/h.slope
        const u=a-h.dx*speed,v=b-h.dz*speed,next=bank(u,v)
        if(next.y>=h.y-.015||next.clearance<.18)break
        a=u;b=v;h=next
      }
      if(h.y>k.y)continue
      deposit(name,a,b,size,false)
    }
  }
}
