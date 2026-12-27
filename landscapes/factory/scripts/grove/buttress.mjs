// Root collars leave the trunk as fluted shoulders, then lie progressively
// flatter as the wood spreads into the soil. Count in trunk radii, not world
// metres. Short trees should not have a full-size root system.
import {Model} from './mesh.mjs'
import {point,arr,polar,random,mix,clamp,ramp,plus,scale,TAU} from './math.mjs'

const knots=[0,.052,.11,.18,.264,.353,.446,.551,.67,.794,.904,1]
const split=xs=>xs.flatMap((x,i)=>i?[(x+xs[i-1])*.5,x]:[x])
const steps=(n,level)=>arr((level?1:2)*n+1,i=>i/(level?n:2*n))

// Between consecutive x, z and x-z grid crossings the height difference
// is affine. Most short root spans stay in a single floor triangle.
function crosses(soil,p,q,test){
  const grid=soil.grid
  if(!grid)return test(.5)||test(.25)||test(.75)
  const {step,x0,z0}=grid
  const x=(p.x+x0)/step,z=(p.z+z0)/step,X=(q.x+x0)/step,Z=(q.z+z0)/step
  function range(a,b){
    for(let i=Math.floor(Math.min(a,b))+1;i<Math.max(a,b);i++)
      if(test((i-a)/(b-a)))return true
    return false
  }
  return range(x,X)||range(z,Z)||range(x-z,X-Z)
}

// Draw only the visible side of a root. Bury its skirt along both margins
// and close each exposed end inside the trunk, its parent or the ground.
// Longitudinal slices never turn back on themselves, even on a steep bank.
// A coarse ribbon can bridge a gulley even when every vertex is seated.
// Bisect only the spans which cross a significant break in grade. Preserve
// the parent knots and child origins so the root stays put across tiers.
function followBank(grid,soil,across=false){
  function extend(a,b,depth){
    if(depth<6&&a.some(({p,bed},i)=>{
      for(let j=Math.max(i-1,0);j<=i+1&&j<b.length;j++){
        if(across&&j!==i)continue
        const {p:q,bed:other}=b[j]
        const h=p.y-bed,g=q.y-other
        const seen=Math.min(h,g)>.004
        if(j!==i&&(!seen||depth>2))continue
        // Subdividing in the direction of growth does little once the
        // width of a span dominates. Seat those short edges across the
        // grain in the final pass.
        if((b[i].p.x-p.x)**2+(b[i].p.z-p.z)**2<.0001)continue
        if(crosses(soil,p,q,t=>{
          const mid={x:mix(p.x,q.x,t),z:mix(p.z,q.z,t)}
          const gap=mix(bed,other,t)-soil(mid)
          // Both ends can be visible and the crest buried halfway along
          // an edge. Test both diagonals before choosing the winding.
          if(across)return gap>soil.tolerance*.71||seen&&-gap>soil.tolerance*.81
          return gap>soil.tolerance||seen&&(-gap>soil.tolerance||mix(h,g,t)+gap< -.009)
        }))return true
      }
      return false
    })){
      const mid=a.map((v,i)=>{
        const w=b[i],p=v.p.clone().lerp(w.p,.5)
        const bed=soil(p)
        p.y+=bed-.5*(v.bed+w.bed)
        return {p,bed,tex:(v.tex+w.tex)*.5,along:(v.along+w.along)*.5,light:(v.light+w.light)*.5}
      })
      extend(a,mid,depth+1)
      extend(mid,b,depth+1)
    }else refined.push(b)
  }
  const refined=[grid[0]]
  for(let i=1;i<grid.length;i++)extend(grid[i-1],grid[i],0)
  return refined
}
// A buried edge can cross a hollow and resurface. A visible crest can
// disappear at a grade break across the grain. Adjust the height of both
// endpoints by the worst overlap. Use the unmodified endpoints and leave
// natural emergence, where the edge changes sides, alone.
function seatEdges(skin,soil){
  function seal(a,b){
    const p=a.p,q=b.p,h=p.y-a.bed,g=q.y-b.bed
    const open=Math.min(h,g)>.004
    if(!open&&Math.max(h,g)>=-.0004)return
    crosses(soil,p,q,t=>{
      const delta=mix(p.y,q.y,t)-soil({x:mix(p.x,q.x,t),z:mix(p.z,q.z,t)})
      if(open&&delta<.001){
        a.lift=Math.max(a.lift||0,.001-delta)
        b.lift=Math.max(b.lift||0,.001-delta)
      }else if(!open&&delta>0){
        a.sink=Math.max(a.sink||0,delta+.001)
        b.sink=Math.max(b.sink||0,delta+.001)
      }
      return false
    })
  }
  for(const [i,row] of skin.entries())for(let j=0;j<row.length;j++){
    if(j)seal(row[j-1],row[j])
    if(i)for(let k=Math.max(0,j-1);k<=Math.min(row.length-1,j+1);k++)
      seal(skin[i-1][k],row[j])
  }
  for(const row of skin)for(const v of row){
    if(v.lift)v.p.y+=v.lift
    if(v.sink)v.p.y-=v.sink
  }
}
// Sweep the whole shoulder in world metres, including its wider side.
// The sweep is independent of mesh detail. After entering a stone seam
// a root stays below ground. Its offshoots cannot emerge on the far side.
function refuge(soil,origin,u,v,trace){
  if(!soil.hard)return
  if(origin.tucked)return ()=>0
  const run=Math.max(.08,trace(1).x-trace(0).x)
  const n=Math.max(9,Math.ceil(run/.048))
  for(let j=0;j<=n;j++){
    const t=j/n,{x,z,wide,asym=0}=trace(t)
    const a=origin.x+u.x*x+v.x*z,b=origin.z+u.z*x+v.z*z
    const l=z-wide*(1-asym),width=2*wide
    const m=Math.max(2,Math.ceil(width/.048))
    for(let i=0;i<=m;i++){
      const d=(l-z)+width*i/m
      if(!soil.hard(a+d*v.x,b+d*v.z))continue
      // An edge between two rings can reach the obstruction before
      // the centreline. Finish below grade one sample ahead of it.
      const last=t-.067/run
      const fade=clamp(.189*run,.099,.563)/run
      soil.stops++
      const open=s=>s>=last?0:ramp(last,last-fade,s)
      open.turns=[last-fade*.7,last-fade*.35,last]
      return open
    }
  }
}

function mantle(part,soil,origin,angle,rows,count,trace,grain,tone){
  const u=polar(angle),v=polar(angle+Math.PI*.5)
  const cover=refuge(soil,origin,u,v,trace)
  const grid=[],centres=[]
  let distance=0,ended=false,previous
  // Keep the biological branch points at their original coordinates.
  // Additional cross sections are only for shaping the visible taper.
  const path=rows.slice()
  for(const t of cover?.turns??[])if(t>0&&t<1&&path.every(q=>Math.abs(q-t)>.014))path.push(t)
  if(path.length>rows.length)path.sort((a,b)=>a-b)
  for(const [i,t] of path.entries()){
    const {x,z,rise,wide,buried,asym=0,crest=0}=trace(t)
    const core=plus(plus(origin,u,x),v,z)
    const show=cover?cover(t):1
    core.y=soil(core)+(show<1?mix(-buried,rise,show):rise)
    if(show<.6)core.tucked=true
    if(i>0)distance+=core.distanceTo(previous)
    previous=core
    if(rows[centres.length]===t)centres.push(core)
    if(ended)continue
    if(show===0)ended=true
    grid.push(arr(count+1,j=>{
      const a=j/count,s=2*a-1,side=s*(1+asym*s)
      const p=plus(core,v,wide*side*(.29+.71*show))
      const ridge=1+.089*Math.cos(8*a+grain+t*4)+.064*Math.cos(17*a+2*grain-t*6)
      const bed=soil(p)
      const crown=clamp(1-Math.abs(s+crest*(1-s*s))**1.84)**.72
      p.y=bed+soil.expose(p,show*(rise+buried)*crown*ridge-buried)
      const light=(.56+.37*crown+.063*Math.sin(grain*3+9*s+t*4.4))*(.81+.16*ramp(0,.27,t))
      return {p,bed,along:-distance*1.11+grain*.58,light}
    }))
    // Measure the surface across each arch. The steep sides of a
    // shoulder need much more bark than the horizontal footprint.
    const row=grid.at(-1)
    let arc=0
    for(let k=0;k<row.length;k++){
      if(k)arc+=row[k].p.distanceTo(row[k-1].p)
      row[k].arc=arc
    }
    const ratio=part.material==='moss'?2.17:1.04
    for(const v of row)v.tex=grain+(v.arc-arc*.5)*ratio
  }
  if(grid.length<2)return centres
  function face(a,b,c){
    const n=b.p.clone().sub(a.p).cross(c.p.clone().sub(a.p)).normalize()
    return n.dot(a.n)+n.dot(b.n)+n.dot(c.n)
  }
  let skin=followBank(grid,soil)
  if(soil.grid){
    // Wide shoulders on a cliff can cross a grade break sideways. Add
    // columns only when the error would consume the step allowance.
    const flip=rows=>rows[0].map((_,i)=>rows.map(row=>row[i]))
    const across=followBank(flip(skin),soil,true)
    if(across.length!==count+1){
      skin=flip(across)
      count=across.length-1
    }
  }
  if(soil.grid)seatEdges(skin,soil)
  for(const [i,row] of skin.entries())for(const [j,vertex] of row.entries()){
    const {p,tex,along,light}=vertex
    const a=skin[Math.min(i+1,skin.length-1)][j].p.clone().sub(skin[Math.max(i-1,0)][j].p)
    const b=row[Math.min(j+1,count)].p.clone().sub(row[Math.max(j-1,0)].p)
    const n=b.cross(a).normalize()
    vertex.n=n
    const k=part.vertex(p,n,tex,along,scale(tone,light))
    if(i&&j){
      const a=skin[i-1][j-1],b=skin[i-1][j],d=row[j-1]
      // Follow the contour around a twisting ridge or a hollow. A
      // constant diagonal can invert a face against the smooth normal.
      if(Math.min(face(a,b,vertex),face(a,vertex,d))>Math.min(face(a,b,d),face(b,vertex,d))){
        part.quad(k-count-1,k,k-1,k-count-2)
      }else part.quad(k-count-2,k-count-1,k,k-1)
    }
  }
  return centres
}
function lateral(part,soil,base,angle,R,level,r){
  const grain=r(0,12),distance=r(5.96,10.96)*R
  const diameter=R*r(.083,.173),phase=r(0,6),curve=r(-.45,.45)
  const peaks=r(.21,.41),lean=r(-1,1)
  const forks=mantle(part,soil,base,angle,steps(14,level),level?3:6,t=>{
    const f=.24+.76*(1-t)**.7
    const bend=.26*Math.sin(6.7*t+phase)+.095*Math.cos(14.5*t+grain)
    const emerge=1.09*Math.sin(15*t+grain)+.41*Math.cos(25*t+phase)
    return {x:t*distance,z:t*distance*(curve*t*.37+(.55-.27*t)*bend),
      rise:diameter*(.52+peaks*emerge)*f-ramp(.74,.97,t)*.09*R,
      wide:diameter*f*(1+.139*Math.sin(t*23+phase)),buried:diameter*(.22+.16*f)+.008,
      crest:lean*.126,asym:.15*Math.cos(t*7+grain)}
  },grain,[.622,.572,.466])
  const dir=angle+curve*.42+(r()<.5?1:-1)*r(.47,.88)
  const start=forks[(level?1:2)*(r()<.5?5:8)]
  mantle(part,soil,start,dir,steps(5,level),level?2:4,t=>{
    const f=1-.72*t
    return {x:t*distance*.316,z:distance*.038*Math.sin(7*t)*t,
      rise:diameter*.47*f-R*.071*ramp(.45,1,t),wide:diameter*.58*f,
      buried:diameter*.27+.007}
  },grain*.57,[.558,.527,.422])
}

// Reduce exposed relief outside the collision body to below a step.
// The inner flare can climb the trunk as high as it needs to.
export function walkable(p,h,player,stem){
  if(!player)return h
  const shoulder=player.stepHeight*.41
  if(h<=shoulder)return h
  const slack=player.stepHeight*.381
  const cap=shoulder+slack*(1-Math.exp((shoulder-h)/slack))
  const reach=stem+player.radius
  return mix(h,cap,ramp(.79*stem,.895*reach,Math.hypot(p.x,p.z)))
}

export function buttress({x,y,z,id,radius:R,player,stemRadius,floor,hard},ground,level){
  const model=new Model('roots-'+id+'-'+level),bark=model.part('bark'),moss=model.part('moss')
  const soil=p=>ground(x+p.x,z+p.z)-y
  soil.stops=0
  if(hard)soil.hard=(u,v)=>hard(x+u,z+v)
  if(floor)soil.grid={step:floor.step,x0:x-floor.origin[0],z0:z-floor.origin[1]}
  soil.tolerance=Math.min(.083,(player?.stepHeight??.23)*.323)
  soil.expose=(p,h)=>walkable(p,h,player,stemRadius??R*1.16)
  const trails=[]
  const f=random('flare',id),size=f(.88,1.12)
  const angle0=f(0,TAU),count=5+Math.floor(f(0,3))
  const rows=level?knots:split(knots)
  for(let n=0;n<count;n++){
    const r=random('rib',id,n)
    const theta=angle0+(n+r(-.17,.17))*TAU/count
    const span=R*r(3.45,6.33),curve=r(-.22,.22),grain=r(0,13)
    const width=R*r(.29,.571),height=R*r(1.02,1.81)*size
    const toss=r(.05,.13),phase=r(0,TAU),age=r(-.23,.23)
    const emergence=r(.13,.41),top=r(.72,1.04)
    const trace=t=>{
      const swell=1+.19*Math.sin(9*t+phase)+.064*Math.cos(20*t+grain)
      const lateral=curve*t+.085*Math.sin(8*t+phase)+.025*Math.cos(17*t+grain)
      const rise=height*Math.exp(-t*span/(top*R))+emergence*width*(1-t)*(.7+.59*Math.sin(12*t+phase))
      const root=width*(.124+1.007*(1-t)**1.27)
      return {x:R*.61+span*t,z:span*t*lateral,
        wide:root*swell,rise:rise*(1+toss*Math.sin(15*t+grain))+.042*R*Math.cos(18*t+phase)-R*.144*ramp(.648,.975,t),
        buried:R*(.103-.044*t)+.011,asym:age,crest:.15*Math.sin(t*6+phase)}
    }
    const line=mantle(bark,soil,point(),theta,rows,level?5:9,trace,grain,[.68,.632,.519])
    trails.push(line.map(p=>p.toArray()))
    const origin=line[(level?1:2)*4]
    if(!n||r()<.64)lateral(bark,soil,origin,theta+r(-.36,.21),R,level,r)
    if(!n||r()<.71){
      const side=r()<.5?1:-1,start=r(.074,.21),end=r(.48,.92)
      const off=r(.52,1.035),width=r(.69,1.27)
      // The lobes rise along one side of the buttress and peter out in
      // the earth. The same radial sweep keeps them attached on slopes.
      mantle(moss,soil,point(),theta,steps(7,level),level?4:8,t=>{
        const puff=Math.sin(t*Math.PI)**.56
        const base=trace(mix(start,end,t))
        const size=width*puff*(.96+.183*Math.cos(16*t+phase)+.132*Math.sin(9*t+grain))
        return {x:base.x,z:base.z+base.wide*side*off+R*.047*Math.cos(15*t+grain),
          wide:.047*R+size*(base.wide*.94+R*.138),
          rise:puff*(base.rise*.86+(.21+.077*Math.cos(t*16+phase))*R)-.06*R-.004,
          buried:R*.101+.009,asym:age,crest:.21*Math.sin(t*13)}
      },grain*.73,[.72,.79,.53])
    }
  }
  model.tags={growth:'root sockets',parent:id,level}
  return {model,trails,stops:soil.stops}
}

// A collector spreads broad low flutes into branching cords. The exposed
// edge and centreline both follow the surveyed bed, even on a cross slope.
// Measure distance in stem radii so a young colony has a small footprint.
export function rhizomes({x,y,z,id,radius:R,player,stemRadius,floor,hard},ground,level){
  const model=new Model('roots-'+id+'-'+level),part=model.part('stipe')
  const soil=p=>ground(x+p.x,z+p.z)-y
  soil.stops=0
  if(hard)soil.hard=(u,v)=>hard(x+u,z+v)
  const body=stemRadius??R*1.16
  if(floor)soil.grid={step:floor.step,x0:x-floor.origin[0],z0:z-floor.origin[1]}
  soil.tolerance=Math.min(.083,(player?.stepHeight??.23)*.323)
  soil.expose=(p,h)=>walkable(p,h,player,body)
  const trails=[]
  const f=random('runners',id),theta=f(0,TAU),count=Math.floor(f(6,9))
  // Where soil has collected, only the upper shoulder breaks through.
  // The downhill side of an eroding bank exposes a longer, branching cord.
  const erosion=angle=>{
    const d=polar(angle,R*2.35)
    return ramp(-.24,.32,(soil(point())-soil(d))/(R*2.35))
  }
  const rings=[0,.036,.081,.139,.207,.295,.39,.49,.59,.69,.78,.855,.926,1]
  const rows=level?rings:split(rings)
  for(let n=0;n<count;n++){
    const r=random('filament',id,n)
    const a=theta+(n+r(-.175,.175))*TAU/count,curve=r(-.42,.42),phase=r(0,TAU)
    const length=R*r(3.21,6.41),lobe=R*r(.34,.55),shoulder=R*r(1.05,1.56)
    const time=r(0,11),lean=r(-.14,.14),hook=r(-.1,.1)
    const wake=random('exposure',id,n)
    const span=.425+.298*erosion(a)+wake(.04,.31)
    const depth=wake(.057,.131)*R
    const lobeEnd=t=>ramp(.3*span,span,t)
    const line=mantle(part,soil,point(),a,rows,level?6:9,t=>{
      const flat=Math.sin(t*Math.PI),pulse=Math.sin(9*t+phase)
      const shoulderRise=shoulder*Math.exp(-t*length/(.604*R))
      const girth=(.26+.78*(1-t)**1.53)*(1+.12*pulse+.073*Math.cos(t*22+time))
      const spine=lobe*(.25+.13*Math.cos(12*t+phase))*(1-t)**.45
      const fold=1+.249*Math.cos(17*t+time)-.21*Math.sin(10*t+phase)
      const lift=shoulderRise+spine*fold-depth*lobeEnd(t)-.084*R*ramp(.72,.975,t)
      return {x:.49*R+length*t,z:length*t*(t*curve+.052*pulse+hook*flat),
        wide:girth*lobe*(1-.46*lobeEnd(t)),rise:lift,buried:.015+.066*R,
        asym:lean,crest:.11*Math.cos(7*t+phase)}
    },time,[.308,.29,.26])
    trails.push(line.map(p=>p.toArray()))
    // Side branches leave from inside the shoulder, then sink smoothly.
    if(n&&r()>.72)continue
    const origin=line[(level?1:2)*(r()<.65?5:7)]
    if(origin.y<soil(origin)-.012)continue
    const nudge=curve*.44+(r()<.5?-1:1)*r(.39,.91)
    const spare=length*r(.31,.67),wide=lobe*r(.225,.432)
    mantle(part,soil,origin,a+nudge,steps(8,level),level?4:6,t=>{
      const pulse=Math.sin(t*7+phase)
      return {x:spare*t,z:spare*t*(.15*pulse+.11*t),
        wide:wide*(1-.83*t)*(1+.063*pulse),buried:.014+.04*R,
        rise:wide*(.54+.203*Math.cos(11*t+time))*Math.sin(Math.PI*t)**.54-.068*R*(1-ramp(0,.27,t)+ramp(.67,1,t)),
        crest:.14*pulse,asym:lean}
    },time+.35,[.255,.238,.215])
  }
  model.tags={growth:'collector holdfast',parent:id,level}
  return {model,trails,stops:soil.stops}
}
