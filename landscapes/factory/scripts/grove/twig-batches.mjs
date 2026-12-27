// The runtime's shared placement buffer exposes scale and heading. A
// snapped stick can rest closer to the contour, or keep its original
// heading and a pitched rigid transform where that makes the difference.
// Test both detail levels against the same physical surface.
import {washedPiece,twigFoot,grounding,balance} from './balance.mjs'

const canTurn=p=>/^(catch|litter|sweep)\//.test(p.id)
function stance(p,foot,ground,quick=false){
  const c=Math.cos(p.yaw)*p.scale[0],s=Math.sin(p.yaw)*p.scale[0]
  const [a,b]=foot.ends
  const centre=(a+b)*.5,w=.267*(b-a)
  let left=Infinity,right=Infinity,butt=Infinity,tip=Infinity
  const low=quick?foot.probes:foot.all
  for(const [x,y,z] of low){
    const d=p.y+p.scale[0]*y-ground(p.x+c*x+s*z,p.z+c*z-s*x)
    if(x<centre)left=Math.min(left,d)
    else right=Math.min(right,d)
    if(x<centre-w)butt=Math.min(butt,d)
    if(x>centre+w)tip=Math.min(tip,d)
  }
  return {min:Math.min(left,right),max:Math.max(left,right),ends:Math.max(butt,tip)}
}
function rating(p,feet,ground,quick=false){
  const [near,far=near]=feet.map(foot=>stance(p,foot,ground,quick))
  const low=Math.min(near.min,far.min),high=Math.max(near.max,far.max)
  const sink=Math.min(.004,.0024*p.scale[0])
  const ends=Math.max(near.ends,far.ends)
  const shift=Math.max(near.min+sink,far.min+.001,high-.016,ends-.033)
  const hanging=Math.max(0,high-low-.019),over=Math.max(0,ends-low-.037)
  const cost=hanging+over*.57+.11*(high-low)+.032*(ends-low)
  return {shift,low,high,ends,cost}
}

function laid(p,scale,feet,ground){
  const pose={...p,scale:[scale,scale,scale],tilt:[0,0]}
  const raw=rating(pose,feet,ground)
  let result=raw
  if(canTurn(p)&&raw.cost>.0026){
    let best=Infinity,heading=p.yaw
    // Include the downhill normal's perpendicular on either side. The
    // residual search handles cambers and changes of grade under the tip.
    const d=.169*scale
    const x=ground(p.x+d,p.z)-ground(p.x-d,p.z)
    const z=ground(p.x,p.z+d)-ground(p.x,p.z-d)
    const along=Math.atan2(x,z)
    const contour=Math.atan(Math.tan(along-p.yaw))
    const sample=delta=>{
      pose.yaw=p.yaw+delta
      const {cost}=rating(pose,feet,ground,true)
      const score=cost+Math.abs(delta)*.0034
      if(score<best){best=score;heading=pose.yaw}
    }
    for(const delta of [0,contour,contour-.11,contour+.11,-.27,.27,-.54,.54,-.84,.84,-1.23,1.23,Math.PI+contour])sample(delta)
    const winner=heading-p.yaw
    for(const delta of [-.045,.045,-.164,.164])sample(winner+delta)
    pose.yaw=heading
    result=rating(pose,feet,ground)
    if(result.cost+Math.abs(heading-p.yaw)*.0034>=raw.cost){
      pose.yaw=p.yaw
      result=raw
    }
  }
  // Soak a few millimetres into the soil. Bound sink where the upper
  // half would otherwise pull the whole object deep into a steep bank.
  pose.y-=Math.min(result.shift,result.low+.009)
  return {pose,raw,result}
}

export function bankTwigs(groups,registry,ground,cap=56,models){
  const stats={count:0,washed:0,turned:0,rigid:0,limited:0,baselineDeep:0,deepest:0,high:0,loose:0,overLimit:0}
  const fitted=new Map(),rough=[]
  for(const [type,plants] of groups){
    const entry=registry[type],foot=entry.twig
    if(type==='litter-0'&&models){
      const cone=entry.levels.map(l=>twigFoot(models[l.name].parts[0].attributes.POSITION))
      stats.cones=plants.length
      for(const {p,scale} of plants){
        const pose={...p,scale:[scale,scale,scale],tilt:[0,0]}
        let best=Infinity,angle=pose.yaw,shift=0
        for(const delta of [0,.38,-.38,.8,-.8,1.31,-1.31,1.64]){
          const test={...pose,yaw:pose.yaw+delta}
          const support=cone.map(f=>stance(test,f,ground))
          const first=Math.min(...support.map(a=>a.min)),last=Math.max(...support.map(a=>a.max))
          const cost=last-first+.001*Math.abs(delta)
          if(cost<best){
            best=cost;angle=test.yaw
            shift=Math.max(...support.map(a=>a.min))+.002*scale
            if(last-shift<.014||!canTurn(p)&&!p.id.startsWith('strand/'))break
          }
        }
        pose.yaw=angle
        pose.y-=shift
        fitted.set(p.key,{pose,nominated:p.yaw,feet:cone,rigid:false})
      }
    }
    if(!foot)continue
    const feet=[foot]
    if(models&&entry.levels.length>1){
      const shape=models[entry.levels[1].name].parts.find(p=>p.material==='bark')
      feet.push(twigFoot(shape.attributes.POSITION))
    }
    for(const {p,scale} of plants){
      const {pose,raw,result}=laid(p,scale,feet,ground)
      stats.count++
      stats.washed+=Number(washedPiece(p))
      stats.baselineDeep+=Number(raw.low<-.025)
      const score=Math.max(result.high-result.low-.021,result.ends-result.low-.044,
        washedPiece(p)?Math.abs(result.low)-.022:0)
      const sample={pose,nominated:p.yaw,feet,rigid:false}
      fitted.set(p.key,sample)
      if(score>0)rough.push({p,scale,foot,sample,score})
    }
  }
  rough.sort((a,b)=>b.score-a.score||(a.p.key<b.p.key?-1:a.p.key>b.p.key?1:0))
  stats.limited=Math.max(0,rough.length-cap)
  for(const {p,scale,foot,sample} of rough.slice(0,cap)){
    const held=balance({...p,scale:[scale,scale,scale]},foot,ground)
    const lowest=sample.feet.map(f=>grounding(held,f,ground).deepest)
    held.y-=Math.max(0,Math.max(...lowest)+.0005)
    sample.pose=held
    sample.rigid=true
    stats.rigid++
  }
  for(const {pose,feet,nominated} of fitted.values()){
    if(pose.asset==='litter-0')continue
    const s=feet.map(f=>grounding(pose,f,ground))
    const deepest=Math.min(...s.map(q=>q.deepest)),high=Math.max(...s.map(q=>q.higherHalf))
    stats.deepest=Math.min(stats.deepest,deepest)
    stats.high=Math.max(stats.high,high)
    stats.turned+=Number(pose.yaw!==nominated)
    stats.loose+=Number(s.some(q=>q.deepest>.002))
    stats.overLimit+=Number(high>.02)
  }
  return {stats,fitted}
}

