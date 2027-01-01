// A branching plan shared by all detail tiers. Reserve every piece of wood
// before expanding leaves so a changed LOD never changes a bud direction.
import {point,plus,polar,UP,mix,random,TAU,clamp} from '../../math.mjs'
import {LeafSpace} from '../../leaf-space.mjs'

const turn=Math.PI*(3-Math.sqrt(5))
const lerp=(a,b,t)=>a.map((v,i)=>mix(v,b[i],t))

export function grow({size_m:[w,h,d],observations:{blade,crown},options},variant){
  const {form,density,seed,arrangement,droop}=options
  const tree=form==='tree',rosette=form==='rosette'
  const f=random('growth',seed,variant),space=new LeafSpace(),stems=[],buds=[]
  const length=blade.length_m,width=blade.width_m
  const reach=blade.petiole_m/length||.095
  const stemTop=Math.max(.56*h,h-.65*length)
  const rootRadius=Math.max(.003,h*(tree?.020:rosette?.033:.022))*(.92+f()*.16)
  const bearing=f()*TAU
  const crownBase=crown?.bottom_up.findIndex(([l,r])=>r-l>.30)
  const start=crownBase>=0?clamp(crownBase/16-.085,.1,.56):.25
  const spike=h*(rosette?.094:tree?start+.21+.1*f():.115)
  const layers=tree?12:rosette?4:6
  const lean=(tree?.042+.047*f():.018)*h
  const leader=Array.from({length:layers+1},(_,i)=>{
    const t=(i/layers)**1.2
    const r=lean*(.94*t+.094*Math.sin(t*7))*Math.min(1,4*t)
    const offset=polar(bearing+.57*Math.sin(t*4.12),r,t*spike)
    return offset.add(polar(bearing+1.8,(f()-.5)*t*rootRadius*.38))
  })
  leader[1].x=0
  leader[1].z=0

  function stem(parent,node,path,r,tip,order){
    const radii=path.map((_,j)=>{
      const t=j/(path.length-1)
      const butt=order===0?1+.39*Math.exp(-t*15):1
      return butt*mix(tip,r,(1-t)**.81)
    })
    const start=parent?parent.motion(node/(parent.path.length-1),path[0]):[0,0,0,0]
    const ending=order===0?0:Math.min(.94,start[1]+.13+.20*f())
    const motion=(t,p)=>[clamp(p.y/h)**2,mix(start[1],ending,t),0,0]
    const record={parent:parent?.id,id:stems.length,path,radii,motion,order}
    stems.push(record)
    for(let i=1;i<path.length;i++)space.path([path[i-1],path[i]],Math.max(radii[i-1],radii[i]))
    return record
  }
  const main=stem(null,0,leader,rootRadius,.45*rootRadius,0)
  function twig(parent,node,a,run,rise,n,r,order){
    const path=[parent.path[node]]
    const kink=(f()-.5)*.97,arch=(f()-.52)*.58
    const bowAngle=a+1.57,curve=(f()-.5)*.37
    for(let i=1;i<=n;i++){
      const t=i/n,bow=t*(1-t),bend=kink*(t-.5)+.095*(f()-.5)
      const q=polar(a+bend,run*t,t*rise+run*bow*arch)
      q.add(polar(bowAngle,Math.hypot(run,rise)*curve*Math.sin(t*5)*bow))
      q.x*=w/Math.max(w,d);q.z*=d/Math.max(w,d)
      path.push(q.add(path[0]))
    }
    const root=Math.min(parent.radii[node]*.74,r)
    const tip=order<2?.13*root:Math.min(root*.55,.00094)
    return stem(parent,node,path,root,tip,order)
  }

  function flush(parent,first,heading){
    const {path}=parent,start=f()*.38
    for(let i=first;i<path.length;i++){
      const axis=path[i].clone().sub(path[i-1]).normalize()
      const frac=i/(path.length-1)
      const opposite=arrangement==='opposite',position=i-first
      const a=heading+start+(opposite?position*1.571:position*Math.PI*.89)
      const roll=f()*.65-.32,leafSize=length*(.78+.34*f())*(frac>.92?.8:1)
      const widthAxis=point().crossVectors(UP,axis)
      if(widthAxis.lengthSq()<.0001)widthAxis.set(1,0,0)
      widthAxis.normalize().applyAxisAngle(axis,roll)
      for(const sign of opposite?[1,-1]:[1]){
        const side=opposite?widthAxis.clone().applyAxisAngle(axis,a):widthAxis.clone().multiplyScalar(i%2?-1:1)
        const dir=plus(side.multiplyScalar(sign),axis,.18+.84*f())
        dir.y=dir.y*.49+(f()-.39)*1.13
        if(!opposite)dir.applyAxisAngle(UP,.46*Math.sin(a))
        enqueue(parent,i,dir.normalize(),leafSize*(.94+.12*f()),frac)
      }
    }
  }

  function enqueue(parent,i,dir,size,frac){
    const p=parent.path[i],across=point().crossVectors(dir,UP)
    if(across.lengthSq()<.0001)across.set(1,0,0)
    across.normalize().applyAxisAngle(dir,(f()-.5)*.88)
    const face=point().crossVectors(across,dir)
    const age=frac>.87&&f()<.82?1:f()>.78?2:f()>.80?3:0
    const motion=parent.motion(i/(parent.path.length-1),p)
    const stiffness=clamp(.65+.45*f(),.5,1.05)
    const curl=(.116*(f()-.6)-droop)*stiffness
    buds.push({p,dir,across,face,size,curl,age,phase:f(),turn:(f()-.5)*.72,order:parent.order,
      width:.49*width/length,cup:.14+f()*.24,motion,ordinal:i,terminal:i===parent.path.length-1,
      tint:lerp([.77,.82,.78],[1,.99,.94],f())})
  }

  // Read widths from the observed silhouette. The depth is an explicit
  // assumption unless all three plant dimensions were supplied.
  const extent=t=>{
    if(!crown)return Math.sqrt(Math.max(.12,Math.sin(Math.PI*clamp((t-(tree?.14:0))/(tree?.86:1)))))
    const [left,right]=crown.bottom_up[Math.min(15,Math.floor(t*16))]
    return clamp((right-left)*1.10,.12,1.1)
  }

  if(rosette){
    const n=Math.round(17*density)
    for(let i=0;i<n;i++){
      const t=i/n,run=polar(bearing+i*turn,.30+.88*t,.98-.55*t+.10*f())
      enqueue(main,Math.min(3,Math.max(1,3-Math.floor(t*3))),run.normalize(),
        length*(.84+.19*f()),1-t)
    }
  }else{
    // Geometry grows with measured canopy area, with an explicit cap
    // on organ count. This keeps a heroic crown affordable to author.
    const foliage=clamp(h**2/Math.max(.0005,blade.area_m2)*.87,tree?380:165,tree?1770:300)*density
    const forks=tree?4:7,arms=tree?16:9,prongs=tree?4:2
    const leaves=arrangement==='opposite'?8:6
    const tips=clamp(foliage/(arms*prongs*leaves),.5,tree?5:3)
    const radius=.5*Math.max(w,d)
    // Divide the leader at the crown rather than continuing a straight
    // pole through the canopy. A shrub grows several oblique canes from
    // a low stool. Every one has a supported basal collar.
    const families=[]
    for(let i=0;i<forks;i++){
      const node=tree?Math.max(2,layers-1-i*2):1+i%4
      const heading=bearing+turn*i+.32*(f()-.5)
      const tip=stemTop*(i===0?.97:tree?.70+.28*f():.54+.34*f())
      const run=radius*(i===0?.12:tree?.31+.24*f():.31+.46*f())
      const cane=twig(main,node,heading,run,tip-leader[node].y,tree?10:7,h*(tree?.011:.0073),1)
      families.push({heading,cane})
      flush(cane,cane.path.length-(tree?5:6),heading)
      const buds=tree?4:3
      for(let j=0;j<buds;j++){
        const from=cane.path.length-2-j
        const a=heading+j*turn+f()*.3
        const spread=(tree?.17:.32)*radius*(.64+.65*f())
        const climb=(.049+.051*f())*(h-cane.path[from].y)-droop*spread*.21
        const fan=twig(cane,from,a,spread,climb,4,h*.0027,2)
        flush(fan,1,a)
      }
    }
    for(let i=0;i<arms;i++){
      const {heading:base,cane}=families[i%forks]
      const sector=Math.floor(i/forks)
      const node=tree?1+2*sector+Math.floor(2*f()):1+Math.floor(4*f())
      const anchor=cane.path[node],y=anchor.y
      const angle=(sector%2?1:-1)*(.18+1.11*f())
      const heading=base+angle
      const rise=(stemTop-y)*(tree?.09+.39*f():.13+.62*f())
      const measure=radius*extent((y+.8*rise)/h)
      const available=measure-.66*length-.73*Math.hypot(anchor.x,anchor.z)
      const spread=Math.max(.18*radius,available)*(.95+.22*f())
      const branch=twig(cane,node,heading,.58*spread,.71*rise,6,h*(tree?.0068:.0097),2)
      for(let j=0;j<prongs;j++){
        const side=j%2?-1:1,k=2+Math.floor(4*j/prongs)
        const az=heading+side*(.84-.38*j/prongs)+.35*(f()-.5)
        const twigLength=spread*(.43+.08*f())
        const shoot=twig(branch,k,az,twigLength,.12*rise+.23*rise*f(),5,h*.0035,3)
        const countTips=Math.floor(tips)+Number(f()<tips%1)
        for(let l=0;l<countTips;l++){
          const base=Math.min(4,1+Math.floor(4*l/countTips))
          const drift=(l%2?1:-1)*(.48+1.12*f())
          const count=arrangement==='opposite'?4:6
          const a=az+drift,rise=(.06+.20*f()-droop*.40)*spread+.14*length
          const run=(.16+.22*f())*spread
          const tip=twig(shoot,base,a,run,rise,count+1,.0015*h,4)
          flush(tip,2,a)
        }
        flush(shoot,4,az)
      }
      flush(branch,4,heading)
    }
  }

  const leaves=[]
  for(const bud of buds){
    const leaf=space.sprout(bud.p,bud)
    const petiole=Math.max(reach,leaf.reach)*leaf.size
    const min=(.018*h-bud.p.y-leaf.size*leaf.curl)/(petiole+leaf.size)
    if(leaf.dir.y<min)leaf.dir.y=Math.max(min+.045,.12)
    leaf.dir.normalize()
    leaf.across.addScaledVector(leaf.dir,-leaf.across.dot(leaf.dir)).normalize()
    leaf.face.crossVectors(leaf.across,leaf.dir)
    leaves.push({...leaf,origin:plus(bud.p,leaf.dir,petiole)})
  }
  return {stems,leaves,spacing:space.stats}
}
