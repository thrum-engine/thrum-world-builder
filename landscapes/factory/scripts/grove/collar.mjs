// Rain falls in streaks off a wall. Debris settles in small pockets at its
// base. Seed the pocket in wall space and give the final root to one tile.
import {random,TAU} from './math.mjs'
import {worldXZ,foundationDistance} from './foundation.mjs'
import {seedbed} from './land.mjs'

export function collar(f,bounds,{seed,stock,density,bank,put,margin}){
  const [l,t,r,b]=bounds,[x,z]=f.center
  if(x+f.reach<l||x-f.reach>r||z+f.reach<t||z-f.reach>b)return
  const types=['rock','litter','tuft','sorrel','fern'].filter(k=>stock[k]?.length)
  if(!types.length)return
  for(let edge=0;edge<4;edge++){
    const across=edge<2,sign=edge%2?1:-1
    const length=f.size[across?0:1],half=f.size[across?1:0]*.5
    const n=Math.ceil(length/.39)
    for(let j=0;j<n;j++){
      const key='collar/'+f.id+'/'+edge+'/'+j,q=random(seed,key)
      const along=((j+q())/n-.5)*length
      const reach=q(.095,.33),leaves=q()<.32
      const count=q()<.28?1:Math.floor(q(4,11))
      for(let i=0;i<count;i++){
        const id=key+'/'+i,p=random(seed,id)
        const kind=i===0&&stock.fern?.length&&p()<.18?'fern':
          i===0&&stock.tuft?.length?'tuft':
          leaves&&stock.litter?.length&&p()<.78?'litter':
          stock.rock?.length&&p()<.78?'rock':types[Math.floor(p()*types.length)]
        const ids=stock[kind],asset=kind+'-'+ids[Math.floor(p()*ids.length)]
        const size=kind==='rock'?p(.021,.095):kind==='fern'?p(.32,.68):
          kind==='tuft'?p(.42,.92):p(.55,1.08)
        const radius=margin(asset)*size+.004
        const u=along+p(-.24,.24),d=Math.max(radius,reach*p(.5,1.9))
        if(d>1)continue
        const v=sign*(half+d)
        const [a,c]=across?worldXZ(f,u,v):worldXZ(f,v,u)
        if(a<l||a>=r||c<t||c>=b||foundationDistance(f,a,c)<radius-.001)continue
        if(p()>=density(kind,a,c))continue
        const h=bank(a,c)
        if(h.dy<.09||h.slope>.68||h.clearance<radius)continue
        const stone=kind==='rock',leaf=kind==='litter'
        put(id,asset,a,c,size,p(0,TAU),{collar:true,sy:stone?size*p(.52,.96):size,
          y:h.y+(stone?-size*.075:leaf?.001:-.007),tilt:[-h.dz,h.dx],
          tone:p(.64,1.09),range:stone?.41:.92})
      }
    }
  }
}

// Each pier catches a pocket of stone chips. Let growth colonise the lip
// only where soil remains. Generate from the same pier on either side of
// a tile seam and assign each root to its own half-open tile.
export function wallCollar(f,bounds,{seed,stock,density,bank,put,margin,soil}){
  const [l,t,r,b]=bounds
  for(const [index,s] of f.bodies.entries()){
    const pad=f.radius+2
    if(Math.max(s.x,s.endX)<l-pad||Math.min(s.x,s.endX)>r+pad||
      Math.max(s.z,s.endZ)<t-pad||Math.min(s.z,s.endZ)>b+pad)continue
    const length=Math.hypot(s.endX-s.x,s.endZ-s.z)
    const u=(s.endX-s.x)/length,v=(s.endZ-s.z)/length
    for(const sign of [-1,1])for(let j=0;j<Math.ceil(length/.64);j++){
      const key='abutment/'+f.id+'/'+index+'/'+sign+'/'+j
      const q=random(seed,key)
      const a=j?Math.min(j*.64+q(-.19,.19),length):q(.04,.21)
      const side=f.radius+q(.25,1.14)
      const count=q()<.18?2:Math.floor(q(7,15))
      for(let i=0;i<count;i++){
        const id=key+'/'+i,p=random(seed,id)
        const kind=i===0&&stock.fern?.length?'fern':i<3?'tuft':
          stock.sorrel?.length&&p()<.28?'sorrel':stock.litter?.length&&p()<.22?'litter':'rock'
        const pool=stock[kind]
        if(!pool?.length)continue
        const asset=kind+'-'+pool[Math.floor(p()*pool.length)]
        const stone=kind==='rock',leaf=kind==='litter'
        const size=stone?p(.036,.16):kind==='fern'?p(.42,.79):p(.53,1.13)
        const radius=margin(asset)*size+.008
        const along=Math.max(.02,Math.min(length-.02,a+p(-.41,.41)))
        const d=sign*Math.max(f.radius+radius,side+p(-.41,.51))
        if(Math.abs(d)>pad)continue
        const x=s.x+along*u-d*v,z=s.z+along*v+d*u
        if(x<l||x>=r||z<t||z>=b||p()>=density(kind,x,z))continue
        const h=bank(x,z)
        if(h.dy<.09||h.clearance<radius||h.slope>(leaf?.72:stone?1.24:1.55))continue
        if(!stone&&!leaf&&p()>=seedbed(soil(x,z),kind==='tuft'?.1:.18))continue
        const dx=Math.atan(h.dx),dz=Math.atan2(h.dz,Math.hypot(1,h.dx))
        put(id,asset,x,z,size,p(0,TAU),{collar:true,sy:stone?size*p(.5,.91):size,
          y:h.y+(stone?-size*.12:leaf?.001:-.009),tilt:[-dz,dx],
          tone:p(.63,1.06),range:stone?.54:.95})
      }
    }
  }
}
