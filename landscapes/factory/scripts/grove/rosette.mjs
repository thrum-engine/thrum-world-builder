import {Model} from './mesh.mjs'
import {shell} from './shell.mjs'
import {clamp,point,arr,polar,random,mix,UP,plus,scale,blend,TAU,ramp} from './math.mjs'

// A waxy rosette with sheathing juvenile leaves and recurved older leaves.
// Each blade grows along a circular arc. Separate curl, twist, channel,
// margin and underside thickness keep a grazing silhouette from collapsing.
// Reduce stations on each living blade, never the number of blades.
// When a smooth arc becomes two chords the middle of the arc flattens.
// Pull its central rib away from the straight line through the poles.
// A parabolic arc in least squares would use .25 for a lone rib. Allow
// for the raised edges and extra width of the rolled leaf too.
const detail=[null,
  {marks:[.153,.409,.609,.815],pull:.017,width:1.034,lip:.90},
  {marks:[.512],pull:.21,width:1.221,lip:.78}]
export function glass(variant,level){
  const tier=detail[level]
  const plant=new Model('glass-'+variant+'-'+level)
  const count=[22,16,27,19,12,31][variant],inspect=[]
  const compact=variant>=3,baseScale=[1,1,1,.41,.53,.42][variant]
  const extent=[.74,.87,.49,.21,.38,.285][variant]
  const young=[[.99,.38,.28],[.95,.32,.49],[.43,.59,.79],[.23,.54,.51],[.92,.454,.13],[.61,.71,.399]][variant]
  const mature=[[.069,.38,.38],[.13,.37,.31],[.091,.23,.27],[.052,.124,.198],[.26,.072,.054],[.023,.235,.22]][variant]
  const edgeColour=compact?[.61,.47,.23]:[1,.66,.42]
  const {sin,cos,PI}=Math
  // A single short rhizome catches the overlapping sheaths at all three
  // detail levels. Its shoulder is used for seating, even on a steep bank.
  const bud=scale(blend(mature,[.22,.11,.056],.53),.53)
  const base=(h,c)=>({p:point(0,h*baseScale,0),color:scale(bud,c),
    wind:[0,0,0,0],uv:()=>[.51,h>0?.09:.91]})
  // Lift the crown through the soil. The protected shoulder still sits
  // below grade. Inner leaves emerge from a tightly wrapped bud even on
  // compact forms whose contact depth exceeds the stem's first collar.
  const sections=[[-.108,.039,.41],[-.049,.082,.79],[-.026,.085,1],[.042,.078,1.09],[.074,.052,1.17],[.108,.023,1.32]]
  if(level>0)sections.splice(4,1)
  if(level>1)sections.splice(2,1)
  if(level>0)sections.splice(0,1)
  shell(plant,sections.map(([y,r,c])=>({material:'wax',steps:[14,8,6][level],at:t=>{
    const a=TAU*t,flute=1+(level===0?.044:.021)*cos(a*5+variant-18*Math.max(0,y))
    return {p:polar(a,r*baseScale*flute,y*baseScale),color:scale(bud,c*flute),
      wind:[0,0,0,0],uv:(_,s)=>[.29+s*.41,.59-3.32*y]}
  }})),base(-.14,.28),base(.129,1.37))
  let shells=1,highest
  for(let i=0;i<count;i++){
    const age=i/(count-1),r=random('cinder-blade',variant,i)
    const a=2.399963*i+r(-.046,.046)+variant*1.1
    const base=polar(a,baseScale*(.01+.058*Math.sqrt(age)),baseScale*(-.041+.015*age)-.003)
    const length=extent*r(.67,1.12)*(.78+.43*Math.sin(age*PI*.87))
    // Even increments of solid angle give the innermost leaves more
    // room than equal increments of inclination. Short leaves cannot
    // spread as far through neighbouring blades as a long one can.
    const crowd=ramp(19,27,count)
    const roll=r(-.38,.36),nominal=r(.037,.069)*[1.13,.93,.732,.398,.50,.302][variant]*(.65+.35*ramp(0,.27,age))
    const width=Math.min(nominal,length*mix(.148,.098,crowd))*(tier?.width??1)
    const arc=variant===3?.387:count>=27?.317:.271
    const open=PI/2-Math.acos(1-arc*age)+r(-.047,.048)*mix(1,.27,crowd)
    const curl=(1+r(-.09,.08)*mix(1,.36,crowd))*(.12+age*[1.18,1.016,1.137,.904,1.28,1.076][variant])
    const shift=r(.21,.59),phase=r(),tilt=baseScale*r(-.062,.062)
    const path=t=>plus(base,polar(a,length*(sin(open)-sin(open-curl*t))/curl,length*(cos(open-curl*t)-cos(open))/curl))
      .addScaledVector(polar(a+PI/2),tilt*t*t)
    const tint=blend(young,mature,ramp(.03,.93,age))
    const wind=t=>[t*t*.085,t*t*.145,t*t*t*.093,phase]
    const steps=tier?4:compact?8:10,n=tier?tier.marks.length:compact?7:11
    const rows=arr(n,j=>{
      const t=tier?tier.marks[j]:.051+.907*j/(n-1)
      const tan=path(t+.001).sub(path(t-.001)).normalize()
      const side=polar(a+PI/2).applyAxisAngle(tan,roll*t)
      const normal=point().crossVectors(side,tan).normalize()
      const center=path(t)
      if(tier)center.addScaledVector(center.clone().sub(path(0).lerp(path(1),t)),tier.pull)
      const w=width*(.277+.734*sin(t*PI)**1.11)*(1-(variant===3?.64:.93)*ramp(variant===4?.43:.68,1,t))
      return {steps,normal,side,material:'wax',at:u=>{
        const angle=TAU*u,k=cos(angle),up=sin(angle)
        const edge=Math.abs(k)**4
        // Let the raised margin flatten into the point as the blade
        // narrows. A pronounced lip there creases across the triangles.
        const flare=edge*(.36+Math.sin(31*t+age*7)*.073)*(1-.61*ramp(.36,.9,t))
        const volume=up*(.31-.16*t)+.126*up**3+(compact?.14*up*(1-.42*t):0)
        const p=plus(plus(center,side,w*k),normal,w*(flare*(tier?.lip??1)+volume))
        const rim=.18*edge+.41*Math.pow(t,6)+.14*edge*t
        // A subtle wax bloom down the outer face, bounded by the lip.
        const wax=compact?.068*ramp(.19,.89,up)*Math.sin(11*t+3*age):0
        const stripe=compact?.098*Math.exp(-52*(k-.38)**2):0
        const color=scale(blend(tint,edgeColour,clamp(rim+wax+stripe)),.26+.73*ramp(.03,.54,t))
        return {p,color,wind:wind(t),uv:(_,s)=>[shift+s*.32,1-t]}
      }}
    })
    const tip=t=>({p:path(t),normal:path(t).sub(path(t?1-.017:.017)).normalize(),color:t?(compact?edgeColour:[.87,.52,.34]):scale(tint,.16),wind:wind(t),uv:()=>[tier?shift+.16:.5,1-t]})
    if(tier)folded(plant,rows,tip(0),tip(1))
    else shell(plant,rows,tip(0),tip(1))
    shells++
    if(!highest||path(1).y>highest.h)highest={h:path(1).y,center:path(.93),angle:a,w:width}
    if(i===count-2){
      const center=path(.82),off=polar(a+.59,.28,-.38)
      inspect.push({name:'lower-margin',point:center.toArray(),eye:plus(center,off).toArray(),width:width*4.85,requires:['wax']})
    }
  }
  inspect.unshift({name:'central-tip',point:highest.center.toArray(),width:highest.w*4.27,
    eye:plus(highest.center,polar(highest.angle+.73,.33,.29)).toArray(),requires:['wax']})
  inspect.push({name:'basal-sheath',point:[0,.058,0],eye:[-.34,-.16,.19],width:.29,requires:['wax']},
    {name:'whorl',point:[0,.29,0],eye:[.02,1.21,-.03],width:.71,requires:['wax']})
  if(compact)for(const view of inspect){
    if(view.name==='basal-sheath'||view.name==='whorl'){
      view.point=view.point.map(x=>x*baseScale)
      view.eye=view.eye.map(x=>x*baseScale)
      view.width*=baseScale
    }
  }
  plant.tags={growth:'succulent rosette',variant,level,shells,inspect}
  return plant
}

// A thick blade reduces to a closed diamond, one continuous chart.
// Its shallow upper channel and curved underside have different slopes.
// Share the rim in space and wind, split its two lighting normals. One
// radial normal here would blacken a wide band on the sunlit surface.
function folded(plant,rows,origin,apex){
  const m=plant.part('wax')
  for(const sign of [1,-1]){
    const slope=sign===1?.42:2.08
    function pole({p,normal,uv,color,wind},row){
      const n=plus(row.normal.clone().multiplyScalar(sign),normal,.24).normalize()
      return m.vertex(p,n,...uv(),color,wind)
    }
    const start=pole(origin,rows[0]),end=pole(apex,rows.at(-1))
    let last
    for(const [j,row] of rows.entries()){
      const ring=arr(3,i=>{
        const u=i*.25+(sign===1?0:.5)
        const {p,color,uv,wind}=row.at(u%1)
        const n=plus(row.normal.clone().multiplyScalar(sign),row.side,Math.cos(u*TAU)*slope).normalize()
        return m.vertex(p,n,...uv(null,u),color,wind)
      })
      for(let i=0;i<2;i++){
        if(j===0)m.i.push(start,ring[i],ring[i+1])
        else m.quad(last[i],ring[i],ring[i+1],last[i+1])
        if(j===rows.length-1)m.i.push(end,ring[i+1],ring[i])
      }
      last=ring
    }
  }
}

