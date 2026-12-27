// Wild sword fern. Different cohorts lean into the gap above the
// growing tip. Last year's outer fronds recurve and lose their colour.
// All three meshes share paths, pinna placement and sway.
import {Model,limb} from './mesh.mjs'
import {random,point,UP,polar,plus,scale,mix,blend,ramp} from './math.mjs'
import {spine,tip} from './leaves.mjs'

const forms=[
  // count, length, width, lean, curvature, old fronds, young and mature
  // launch angles above horizontal. The canopy is carried by last year's
  // growth while tips of the next flush rise through it.
  [26,.94,.171,.19,1.48,.23,1.37,1.06], // arching
  [21,.84,.159,.36,1.05,.095,1.54,1.26], // upright fan
  [17,.61,.215,.21,1.29,.17,1.16,.83], // spreading
  [10,.39,.204,.28,.96,.04,1.38,1.12], // young
  [23,.81,.165,.67,1.46,.29,1.31,.91] // one-sided, cascading
]
export function shield(variant,level,sword){
  const [count,height,wide,lean,curl,dry,first,outer]=forms[variant-2]
  const model=new Model('fern-'+variant+'-'+level)
  // Hide the cut ends inside the rhizome even where soil drops away.
  // Mount the fronds just inside the ring tested against the actual bank.
  const base=model.part('blade')
  const s=.62+height*.48
  const p=y=>point(0,y*s,0)
  limb(base,[-.12,-.04,-.006,.032].map(p),[.031,.066,.058,.018].map(v=>v*s),[13,8,6][level],{
    cap:'both',pith:true,tile:.21,
    color:t=>blend([.029,.017,.007],[.066,.037,.012],t),
    flute:(_,d,a)=>1+.054*Math.cos(5*a+variant),
    shade:(_,d)=>.86+.087*Math.sin(13*d.x+6*d.z)
  })
  // Fibrous bases of broken stalks break up the soil line. Everything that
  // projects above the soil has a fixed root inside the solid core.
  if(level===0)for(let i=0;i<2+count;i++){
    const r=random('fern-scale',variant,i)
    const a=2.39996323*i+r(-.32,.32),lean=r(.031,.085)
    const side=r(-.28,.28),length=r(.013,.083),width=r(.002,.0068)
    const brown=blend([.032,.021,.015],[.13,.061,.021],r())
    limb(base,[polar(a,.028,-.022),polar(a+side*.4,lean*.71,length*.55),
      polar(a+side,lean,length)].map(v=>v.multiplyScalar(s)),
      [width,width*.74,width*.42],4,{cap:true,tile:.052,color:t=>scale(brown,.47+t*.76)})
  }
  const m=model.part('fern'),inspect=[]
  // Each half of a folded frond is linear across the midrib. Give the
  // extra segments to its curve rather than splitting those halves again.
  const rows=[14,7,4][level],cols=[2,2,1][level]
  const tilt=variant*1.52
  let longest=0,detail
  for(let i=0;i<count;i++){
    const r=random('shield',variant,i)
    const age=i/(count-1),spent=age>1-dry
    const a=2.39996323*i+r(-.42,.42)
    const face=Math.cos(a-tilt)
    const axis=a+.89*lean*Math.sin(tilt-a)
    const expanded=ramp(.02,.36,age)
    const blade=height*(.46+.56*expanded-.29*age**3)*r(.79,1.18)*(1+face*lean*.49)
    const opening=mix(first,outer,ramp(.1,.76,age))+r(-.178,.162)-face*lean*.48
    const sag=(.39+curl*(.44*expanded+.39*age))*r(.72,1.27)+(spent?.32:0)
    // Keep tips of living fronds off level ground. Rain-weighted fronds
    // can return to the litter while stems still leave the crown upright.
    const lift=Math.max(spent?.66:.73,opening-(spent?.16:0))
    const arc=Math.min(sag,2*lift-(spent?.06:.32))
    const width=wide*blade*r(.84,1.17)
    const twist=r(-.88,.88),bank=r(-.45,.45),yaw=r(-.28,.28)
    const phase=r(),half=r()<(.42-.21*age)?.5:0
    const stem=polar(a,s*(.004+.044*age),-.033*s)
    const head=polar(axis),across=polar(axis+Math.PI*.5)
    let tint=blend([.69,.99,.69],[.45,.59,.64],ramp(.02,.827,age))
    if(half)tint=blend(tint,[.43,.88,.79],.59)
    if(spent)tint=blend(tint,[1,.36,.19],r(.33,.86))
    const wear=spent?r(.05,.24):r()<.12?r(.012,.074):0
    // Keep every rachis in all tiers. Losing a scattered handful costs
    // the smallest crowns a third of their silhouette in a single step.
    const envelope=sword?.span(half,rows,wear)
    for(let j=0;j<=rows;j++){
      const t=j/rows*(1-wear),phi=lift-t*arc
      const center=plus(stem,head,blade*(Math.sin(lift)-Math.sin(phi))/arc)
        .addScaledVector(UP,blade*(Math.cos(phi)-Math.cos(lift))/arc)
        .addScaledVector(across,yaw*blade*t*t)
      const tan=polar(axis,Math.cos(phi),Math.sin(phi)).addScaledVector(across,2*yaw*t).normalize()
      const side=across.clone().applyAxisAngle(tan,bank+twist*t+.14*Math.sin(6*t+phase*6))
      const normal=point().crossVectors(side,tan).normalize()
      const fold=.164+.27*(1-t)+.091*Math.cos(9*t+2*a)
      if(j===Math.floor(rows*.53)&&blade>longest){
        longest=blade
        const camera=(name,h,v)=>({name,point:center.toArray(),width:width*1.56,requires:['fern'],
          eye:plus(plus(center,normal,width*h),side,width*v).toArray()})
        detail=[camera('pinnae',1.85,.29),camera('below-rachis',-1.44,.72)]
      }
      for(let k=0;k<=cols;k++){
        const v=(k/cols-.5)*(envelope?.[j]??1),s=.5+v
        const offset=width*v
        const q=plus(center,side,offset)
        if(cols>1)q.addScaledVector(normal,Math.abs(offset)*fold)
        const n=plus(normal,side,-v*fold*2).normalize()
        const bloom=.31+.76*Math.sqrt(t)
        m.vertex(q,n,half+.5*s,(1012-1006*t)/1024,scale(tint,bloom),
          [spine(t),tip(t),t*.36,phase])
        if(k&&j){
          const b=m.count-1
          m.quad(b-cols-2,b-cols-1,b,b-1)
        }
      }
    }
  }
  inspect.push(...detail,{name:'crown',point:[0,.033,0],eye:[-.18,-.034,.138],width:.246,requires:['fern','blade']},
    {name:'shoulder',point:[0,.054,0],eye:[.18,.093,.13],width:.22,requires:['fern','blade']})
  model.tags={growth:'western sword fern',fronds:count,root:[0,0,0],level,variant,inspect}
  return model
}
