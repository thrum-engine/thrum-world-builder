// Observe only published pages. Nothing here participates in placement, the
// survey, terrain relief or collision. The route is a replayable QA sample.
import {section} from './survey.mjs'
import {distanceTo} from '../world/habitat.mjs'
import {cellAt,cellKey} from './pages.mjs'
import {rounded,random} from './math.mjs'

const hypot=Math.hypot
const dist=(a,b)=>hypot(a[0]-b[0],a[1]-b[1])
const lerp=(a,b,t)=>[a[0]*(1-t)+b[0]*t,a[1]*(1-t)+b[1]*t]
export function scout(world,layout,{height,page},seed,player={radius:.24},hidden=()=>false,blocked){
  const capsule=player.radius,head=player.eyeHeight??1.65,dry=world.river.enabled===false
  const {origin:[ax,az],width,length}=world.grid
  const loaded=new Set(),solids=new Map()
  const key=(x,z)=>Math.floor(x/4)+','+Math.floor(z/4)
  // Load solid footprints for a probe without decoding the instance stream.
  function clearance(x,z){
    if(blocked?.(x,z,capsule+.6))return -1
    if(x<ax+1||x>ax+width-1||z<az+1||z>az+length-1)return -1
    const [a,b]=cellAt(layout,x,z)
    const here=cellKey(a,b)
    if(!loaded.has(here)){
      const rect=layout.index[here]
      const items=new Map()
      for(let i=Math.max(0,a-1);i<=Math.min(a+1,layout.columns-1);i++)
        for(let j=Math.max(0,b-1);j<=Math.min(b+1,layout.rows-1);j++)
          for(const s of page(cellKey(i,j)).meta.solids){
            const r=s.radius+3
            if(s.endX==null&&(s.x<rect.x-r||s.x>rect.x+rect.w+r||s.z<rect.z-r||s.z>rect.z+rect.h+r))continue
            const l=Math.min(s.x,s.endX??s.x)-r,t=Math.min(s.z,s.endZ??s.z)-r
            const u=Math.max(s.x,s.endX??s.x)+r,v=Math.max(s.z,s.endZ??s.z)+r
            for(let m=Math.floor(l/4);m<=Math.floor(u/4);m++)
              for(let n=Math.floor(t/4);n<=Math.floor(v/4);n++){
                const k=m+','+n
                if(!items.has(k))items.set(k,[])
                items.get(k).push(s)
              }
          }
      solids.set(here,items);loaded.add(here)
    }
    let d=3
    for(const s of solids.get(here).get(key(x,z))||[]){
      d=Math.min(d,s.endX==null?hypot(x-s.x,z-s.z)-s.radius:distanceTo(s,x,z))
    }
    return d
  }
  function reframe(v){
    if(v.height>3)return v
    const a=v.yaw*Math.PI/180
    const clear=(x,z)=>{
      if(clearance(x,z)<capsule+.25||!dry&&height(x,z)+z*world.river.fall-(world.river.datum??0)<-.13)return false
      const eye=height(x,z)+v.height
      for(const d of [0,.28,.59,.9,1.25,1.67,2.1,2.54]){
        const u=x+Math.sin(a)*d,w=z-Math.cos(a)*d
        if(d<=1.35&&clearance(u,w)<capsule+.12)return false
        if(hidden(u,eye+Math.tan(v.pitch*Math.PI/180)*d,w,.18+.07*d))return false
      }
      return true
    }
    if(clear(v.x,v.z))return v
    for(let i=1;i<=360;i++){
      const d=.32*Math.sqrt(i),x=rounded(v.x+d*Math.cos(i*2.4),3),z=rounded(v.z+d*Math.sin(i*2.4),3)
      if(clear(x,z))return {...v,x,z,requested:[v.x,v.z]}
    }
    return {...v,obstructed:true}
  }
  function free(a,b,margin=capsule+.12,checkEye=true,wade=-.045,step=.098){
    const steps=Math.ceil(dist(a,b)/.088)
    let old=height(a[0],a[1]),prevBoard=height.deck?.(a[0],a[1])!==undefined
    for(let i=1;i<=steps;i++){
      const [x,z]=lerp(a,b,i/steps),h=height(x,z)
      if(checkEye&&hidden(x,h+head,z))return false
      const onBoard=height.deck?.(x,z)!==undefined
      const limit=onBoard||prevBoard?(player.stepHeight??.23)+1e-6:step
      if(clearance(x,z)<margin||!dry&&h+z*world.river.fall-(world.river.datum??0)<-wade||Math.abs(old-h)>limit)return false
      old=h;prevBoard=onBoard
    }
    return true
  }
  // Least-cost strip along a bank. Costs favour stable footing and open
  // sightlines. An obstructed bank can fail without changing its habitat.
  function tryBank(z0,side,metres,strip,checkEye){
    const step=.5,bands=Math.round(metres/step),inland=strip!=null
    let front=new Map()
    for(let j=0;j<=bands;j++){
      const z=z0-j*step,{center,half,stage}=section(world,z),edge=inland?strip:center+side*half
      const next=new Map()
      for(let i=0;i<42;i++){
        const x=Math.round(edge/step)*step+(i-4)*step*side
        const d=clearance(x,z)
        if(d<capsule+.17)continue
        const h=height(x,z)-stage
        if(!dry&&(h<.085||!inland&&h>5.3))continue
        if(checkEye&&hidden(x,h+stage+head,z))continue
        const slope=hypot(height(x+.3,z)-height(x-.3,z),height(x,z+.3)-height(x,z-.3))/.6
        if(slope>.87)continue
        const bank=side*(x-edge),target=4+2.6*Math.sin((j+seed)*.048)
        const cost=.028*(bank-target)**2+(inland?0:.13*(h-.69)**2)+slope*slope*3.1+1.6/(d*d+.55)
        const p=[x,z]
        if(!j){next.set(x,{p,cost,dx:0});continue}
        let best
        for(const dx of [0,step,-step]){
          const last=front.get(x-dx)
          if(!last)continue
          const score=cost+last.cost+Math.abs(dx)*.84+Math.abs(dx-last.dx)*.67
          if((!best||score<best.cost)&&free(last.p,p,undefined,checkEye))best={p,cost:score,last,dx}
        }
        if(best)next.set(x,best)
      }
      if(!next.size)return null
      front=next
    }
    let end=Array.from(front.values()).sort((a,b)=>a.cost-b.cost)[0]
    const path=[]
    for(;end;end=end.last)path.push(end.p)
    path.reverse()
    // Round bends only if the swept camera capsule still clears the same
    // terrain and colliders. Preserve the unmodified endpoints.
    for(let j=0;j<12;j++){
      for(let i=1;i<path.length-1;i++){
        const a=path[i-1],b=path[i+1],q=lerp(path[i],lerp(a,b,.5),.64)
        if(free(a,q,undefined,checkEye)&&free(q,b,undefined,checkEye))path[i]=q
      }
    }
    let travel=0,minClearance=Infinity
    const points=path.map((q,i)=>{
      if(i)travel+=dist(q,path[i-1])
      minClearance=Math.min(minClearance,clearance(...q))
      return [...q.map(x=>rounded(x,4)),rounded(travel,5)]
    })
    return {points,side,checkedCanopy:checkEye,metres:rounded(travel,3),clearance:rounded(minClearance,3)}
  }
  // When the game has a long designed route, exercise it first. Probe
  // the actual centre line (including each bend) against delivered pages
  // using the same clearance, eye height and dry-foot rules as a bank.
  function follow({id,points:knots},metres){
    const points=[]
    let remaining=metres,space=Infinity
    for(let i=1;i<knots.length&&remaining>1e-6;i++){
      const a=knots[i-1],b=knots[i],span=dist(a,b),length=Math.min(span,remaining)
      const n=Math.ceil(length/.5)
      for(let j=i===1?0:1;j<=n;j++){
        const q=lerp(a,b,j/n*length/span).map(v=>rounded(v,4))
        const prev=points.at(-1)
        if(prev&&!free(prev,q))return
        // free starts after its first argument. Sweep the first span
        // back once to include the starting position in the test.
        if(points.length===1&&!free(q,prev))return
        space=Math.min(space,clearance(...q))
        points.push([...q,rounded(metres-remaining+j/n*length,5)])
      }
      remaining-=length
    }
    if(remaining>1e-6)return
    return {points,path:id,checkedCanopy:true,metres:rounded(metres,3),clearance:rounded(space,3)}
  }
  function traverse(metres=68){
    if(metres>=4&&world.paths?.length){
      const options=world.paths.map(path=>({path,
        length:path.points.slice(1).reduce((n,q,i)=>n+dist(q,path.points[i]),0)}))
      options.sort((a,b)=>b.length-a.length||(a.path.id<b.path.id?-1:1))
      for(const row of options){
        if(row.length<metres)break
        const course=follow(row.path,metres)
        if(course)return course
      }
    }
    metres=Math.min(metres,Math.floor(length-16))
    if(metres<4)return null
    const rng=random('scout',seed)
    for(let i=0;i<18;i++){
      const z=Math.round(rng(az+metres+8,az+length-8))
      const bank=tryBank(z,i<8?-world.trail.side:world.trail.side,metres,dry?rng(ax+.24*width,ax+.76*width):null,i<12)
      if(bank)return bank
    }
    // Imported lakes, islands and town plots need not have an accessible
    // riverbank. Search the interior for a continuous walk on actual ground.
    for(const n of new Set([metres,Math.min(metres,32),Math.min(metres,12)])){
      for(let i=0;i<24;i++){
        const z=az+Math.ceil(rng(n+6,length-6))
        const inland=tryBank(z,i%2?1:-1,n,rng(ax+3,ax+width-3),i<16)
        if(inland)return {...inland,inland:true}
      }
    }
    return null
  }
  return {clearance,reframe,free,traverse}
}
