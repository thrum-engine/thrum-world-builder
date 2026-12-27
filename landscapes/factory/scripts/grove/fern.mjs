import {Model} from './mesh.mjs'
import {random,point,UP,TAU,polar,plus,scale,mix,clamp} from './math.mjs'
import {spine,tip} from './leaves.mjs'

// A frond is a bent, folded strip following the rachis. The fold becomes
// shallower at the tip. Both the full and reduced models use the same path.
export function fern(variant,level){
  const tree=new Model('fern-'+variant+'-'+level)
  const rich=variant>=2
  const m=tree.part('fern'),count=rich?[28,22,32][variant%3]:[14,11,16][variant%3]
  const width=[.26,.22,.21][variant%3],height=[.88,.59,.79][variant%3]
  const rows=[12,6,3][level],cols=level===0?4:level===1?2:1
  const frame=(variant%2)*.5,inspect=[]
  for(let i=0;i<count;i++){
    if(level===2&&i%3===2)continue
    const r=random('fern',variant,i)
    const extra=random('mature',variant,i),quill=rich&&extra()<.36?.5-frame:frame
    const age=i/count,angle=i*2.399963+r(-.23,.23)
    const length=height*(.84+.23*Math.sin(age*Math.PI))*r(.81,1.12)*(rich?extra(.75,1.19):1)
    const arc=mix(.39,rich?1.57:1.72,age)*r(.83,1.23),lift=mix(1.48,rich?.86:.93,age)+r(-.09,.09)
    const twist=r(-.53,.53)*(rich?1.68:1)
    const e=polar(angle),across=polar(angle+Math.PI*.5)
    const root=polar(angle,rich?.007+.047*age:.011+.068*age,-.032)
    const tint=i<2?[.89,1,.65]:i===count-1?[.82,.52,.33]:[r(.46,.79),r(.63,.91),r(.47,.8)]
    const phase=r(),curl=r(-.075,.075)
    for(let j=0;j<=rows;j++){
      const t=j/rows,phi=lift-t*arc
      const center=plus(root,e,length*(Math.sin(lift)-Math.sin(phi))/arc)
        .addScaledVector(UP,length*(Math.cos(phi)-Math.cos(lift))/arc).addScaledVector(across,curl*t*t)
      const tan=polar(angle,Math.cos(phi),Math.sin(phi))
      const side=across.clone().applyAxisAngle(tan,twist*t)
      const normal=point().crossVectors(side,tan).normalize()
      if(rich&&i===count-2&&[rows/2,rows-1].includes(j)){
        const high=j===rows/2,w=width*length
        const camera=plus(plus(center,normal,high?w*2:-w*1.9),side,w*.52)
        inspect.push({name:high?'rachis':'tip-below',point:center.toArray(),eye:camera.toArray(),width:w*(high?1.39:1.04),requires:['fern']})
      }
      for(let k=0;k<=cols;k++){
        const s=k/cols,v=s-.5
        const fold=cols===1?0:Math.abs(v)*(.38-.17*t)
        const q=plus(center,side,width*length*v*(rich?1.08:1)).addScaledVector(normal,width*length*fold)
        if(rich)q.addScaledVector(normal,.009*Math.sin(16*t+angle)*(v*2)*t)
        const n=plus(normal,side,-v*.79).normalize()
        m.vertex(q,n,quill+.5*s,(1012-1006*t)/1024,scale(tint,.48+.5*Math.sqrt(t)),[spine(t),tip(t),t*.36,phase])
        if(k&&j){
          const b=m.count-1
          m.quad(b-cols-2,b-cols-1,b,b-1)
        }
      }
    }
  }
  if(rich)inspect.push({name:'crown',point:[0,.06,0],eye:[-.15,-.31,.16],width:.29,requires:['fern']})
  tree.tags={growth:'sword fern',fronds:count,root:[0,0,0],level,variant,...(rich?{inspect}:{})}
  return tree
}

