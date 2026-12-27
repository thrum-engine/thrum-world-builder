// Grading passes sample the original relief. A bend belongs to its nearest
// span, so neighbouring spans cannot pile their earthworks on each other.
import {noise,ramp,mix,clamp,seed} from './math.mjs'
import {sample} from '../world/terrain.mjs'
import assert from 'node:assert/strict'

function ribbon(f,visit,apply){
  const half=f.width/2,r=half+f.feather,closest=new Map()
  for(const s of f.segments){
    const dx=s.dx/s.length,dz=s.dz/s.length
    visit(s.x+Math.min(s.dx,0)-r,s.z+Math.min(s.dz,0)-r,
      s.x+Math.max(s.dx,0)+r,s.z+Math.max(s.dz,0)+r,(k,x,z,row)=>{
        const a=x-s.x,b=z-s.z,along=clamp(a*dx+b*dz,0,s.length)
        const d=Math.hypot(a-along*dx,b-along*dz)
        if(d>=r||closest.get(k)?.d<=d)return
        closest.set(k,{x,z,row,d,cx:s.x+along*dx,cz:s.z+along*dz,side:dx*b-dz*a})
      })
  }
  for(const [k,q] of closest)apply(k,q)
}

// The back of the shelf keys into the hillside. Weathering opens a short
// scarp on the requested face and leaves a lower apron at its foot.
export function liftLedges(world,data,sites,h,visit){
  for(const f of sites)if(f.kind==='ledge'){
    const half=f.width/2,sign=f.face==='right'?1:-1
    const key=seed(world.seed,f.id,'shelf')
    let aboveWater=false
    ribbon(f,visit,(k,{x,z,row,d,cx,cz,side})=>{
      const dry=world.river.enabled===false?1:ramp(0,.52,data.h[k]-row.stage)
      if(!dry)return
      if(d<=half)aboveWater=true
      const exposed=ramp(.1,.85,side*sign/Math.max(.001,d))
      const bedding=noise(x*.47,z*.41,key)-.5
      const joints=noise(x*.91,z*.83,key+1)-.5
      const edge=d-half+exposed*(.67*bedding+.32*joints)
      const shoulder=1-ramp(0,f.feather,d-half)
      const scarp=1-ramp(-.26,Math.min(f.feather,1.08),edge)
      const shelf=mix(shoulder,Math.min(shoulder,scarp),exposed*.86)
      const crest=sample(data,world,cx,cz)+f.rise
      const wear=clamp(d/half)*(.097*bedding+.062*joints)
      h[k]=Math.max(h[k],mix(data.h[k],crest+wear,shelf*dry))
    })
    assert(aboveWater,f.id+' needs dry ground along the ledge')
  }
}

// All basins share the stage the motor and renderer see. Use the deeper
// bed at confluences. A wet channel can never be plugged by a later bank.
export function cutWater(world,water,h,visit){
  if(!water.length)return
  const base=water.length>1?h.slice():h
  for(const f of water){
    const key=seed(world.seed,f.id,'shore')
    function cut(k,{x,z,row,d,r=f.width/2,lobe=0}){
      // Protect a full cell diagonal along the centreline. Even a narrow
      // oblique channel needs wet corners wherever a triangle crosses it.
      const shore=ramp(Math.SQRT2,r,d)
      const gravel=noise(x*.73,z*.73,key+1)-.5
      const bend=noise(x*.24,z*.24,key)-.5
      const grain=Math.min(.36*r,.73*f.feather,1.65)*(.97*bend+.36*gravel)
      const edge=d-r+shore*(1-ramp(0,f.feather,d-r))*(grain+lobe)
      const basin=clamp(1+edge/r)
      const depth=f.depth*(1-basin*basin)*(1+basin*(.13*gravel+.18*bend))
      const bank=ramp(0,f.feather,edge)
      const y=mix(row.stage-depth,base[k],bank)
      if(y>=h[k])return
      if(world.trail.enabled!==false&&Math.abs(x-row.path)<=world.trail.width/2&&
        y<=row.stage&&base[k]>row.stage)
        assert.fail(f.id+' floods the trail at '+x+','+z+'; move the bank or author an explicit ford')
      h[k]=y
    }
    if(f.segments)ribbon(f,visit,cut)
    else{
      const [a,b]=f.center,rx=f.radius??f.size[0]/2,rz=f.radius??f.size[1]/2
      const reach=Math.max(rx,rz)+f.feather
      visit(a-reach,b-reach,a+reach,b+reach,(k,x,z,row)=>{
        const u=((x-a)*f.cos+(z-b)*f.sin)/rx,v=((z-b)*f.cos-(x-a)*f.sin)/rz
        const d=Math.hypot(x-a,z-b),r=d?d/Math.hypot(u,v):Math.min(rx,rz)
        if(d>=r+f.feather)return
        // A broad inlet and smaller points break up the surveyed oval.
        // Fade them before the edge of the game-owned blend distance.
        const t=Math.atan2(v,u),phase=key*.0001
        const lobe=Math.min(.16*r,.4*f.feather)*(.77*Math.sin(3*t+phase)+.36*Math.cos(5*t-phase))
        cut(k,{x,z,row,d,r,lobe})
      })
    }
  }
}

// Integrate the difference of the two surveyed surfaces on their shared
// 00–11 diagonal. A triangle can contain both a cut and a fill. Split it
// at zero height difference before measuring either volume.
export function earthwork({nx,nz,h},result,step=1){
  assert(h.length===nx*nz&&h.length===result.length,'Mismatched survey grids')
  let cut=0,fill=0,touched=0,maxCut=0,maxFill=0
  function triangle(a,b,c){
    if(!a&&!b&&!c)return
    touched++
    const low=Math.min(a,b,c),high=Math.max(a,b,c)
    const sum=a+b+c
    if(low>=0)fill+=sum
    else if(high<=0)cut-=sum
    else{
      const middle=sum-low-high
      // The isolated corner's similar triangle has two edge ratios
      // high / (high - other). Its three differences are high, 0, 0.
      if(middle<=0){
        const above=high**3/((high-low)*(high-middle))
        fill+=above;cut+=above-sum
      }else{
        const below=(-low)**3/((high-low)*(middle-low))
        cut+=below;fill+=below+sum
      }
    }
  }
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const k=j*nx+i,a=result[k]-h[k]
    assert(Number.isFinite(a),'Grading produced a non-finite survey elevation')
    maxCut=Math.max(maxCut,-a);maxFill=Math.max(maxFill,a)
    if(i===nx-1||j===nz-1)continue
    const d=result[k+nx+1]-h[k+nx+1]
    triangle(a,result[k+1]-h[k+1],d)
    triangle(a,result[k+nx]-h[k+nx],d)
  }
  const m=v=>+v.toFixed(3)
  return {areaM2:m(touched*step*step/2),cutM3:m(cut*step*step/6),fillM3:m(fill*step*step/6),
    maxCutM:m(maxCut),maxFillM:m(maxFill)}
}
