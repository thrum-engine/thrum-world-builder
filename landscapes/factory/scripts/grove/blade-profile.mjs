// Fit the triangles around the coverage, including the filter margin.
// Sampling just a few widths from a smooth outline cuts straight facets
// across it. Each tier instead encloses the same complete alpha mask.
import {fitBlade} from './leaf-fit.mjs'
import {mix,plus,ramp,scale} from './math.mjs'

const cache=new WeakMap()
const knots=[[0,.22,.52,.79,1],[0,.54,1],[0,1]]

export function bladeProfile(stages,lod,size=256){
  const levels=cache.get(stages)??[]
  if(levels[lod])return levels[lod]
  const span=size-16
  const rows=[]
  for(let i=0;i<=span;i++){
    const t=i/span
    let l=.5,r=.5
    for(const stage of stages){
      const {half,bend=0}=stage.form(t)
      const width=Math.max(1.7,span*half)/size
      l=Math.min(l,.5+span*bend/size-width)
      r=Math.max(r,.5+span*bend/size+width)
    }
    const y=size-9-i
    rows.push([(y-1)/size,(y+2)/size,l-1/size,r+1/size])
  }
  // The stalk ends at the centre of an opaque row, where it shares a
  // literal vertex with the midrib. Leave room at the opposite extremity.
  const at=t=>mix((size-8.5)/size,6.5/size,t)
  const bounds=fitBlade(rows,knots[lod].map(at))
  levels[lod]=stages.map(({form},idx)=>bounds.map(([v,left,right],i)=>{
    const t=knots[lod][i]
    const b=form(t).bend??0
    const centre=.5+b*span/size
    const samples=[left,centre,right].map(u=>({u:(idx%2+u)/2,x:(u-.5)*size/span,fold:(u-centre)*size/span}))
    return {t,v:(Math.floor(idx/2)+v)/2,samples}
  }))
  cache.set(stages,levels)
  return levels[lod]
}

export function foldedBlade(part,profile,start,frame,size,colour,paint,{curl,cup,roll,flutter,flatTip=false}){
  const {along,normal,across}=frame
  const first=part.count
  const simple=flatTip&&profile.length===2
  for(const {t,v,samples} of profile){
    const side=across.clone().applyAxisAngle(along,roll*t)
    const n=normal.clone().applyAxisAngle(along,roll*t)
    const mid=plus(start,along,size*t).addScaledVector(normal,size*curl*t*t)
    const ridge=cup*(.68+.46*ramp(0,.35,t)-.43*ramp(.69,1,t))
    for(const [k,{x,fold,u}] of samples.entries()){
      if(simple&&t===1&&k===1)continue
      const p=plus(mid,side,size*x).addScaledVector(n,size*ridge*Math.abs(fold))
      const face=plus(n,side,-ridge*(k-1)).addScaledVector(along,-2*curl*t-roll*x).normalize()
      const pigment=scale(colour,(.74+.28*ramp(0,.62,t))*(k===1?1.06:.93))
      // All three tip samples bend at the same rate. Using the cutout
      // margin to set peak flutter would change which shoots lead a gust.
      const move=mix(paint[2],flutter,.82*t+.61*Math.abs(fold)*(1-t))
      const wind=[paint[0],paint[1],move,paint[3]]
      const j=part.vertex(p,face,u,v,pigment,wind)
      if(simple){
        // Keep the basal midrib vertex planted on its host. The far tip
        // spans a single edge when its crease is smaller than a pixel.
        if(j===first+4)part.i.push(j-4,j-3,j-1, j-3,j,j-1, j-3,j-2,j)
      }else if(j>=first+3&&k)part.quad(j-4,j-3,j,j-1)
    }
  }
}
