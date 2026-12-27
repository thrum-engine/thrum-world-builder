// A soft silhouette should leave the stem intact from below. Fit the
// footprint to the original alpha at build time. Store only mesh and UVs.
import assert from 'node:assert/strict'
import {mix,clamp,scale,plus,random,point,UP} from './math.mjs'

import {planeFit,representative,patches} from './shoot-fit.mjs'
import {maskQuad,taper} from './mask-quad.mjs'
export {taper}

const rectangle=[[0,0,1],[.5,0,1],[1,0,1]]

function branchRows(data,side,gutter,frame,pad=.018){
  const n=side-2*gutter,pivot=frame[4],end=frame[5]
  assert(data.length===n*n*4&&pivot>0&&pivot<1&&end>.5&&end<1)
  const rows=[]
  for(let y=n-1;y>=0;y--){
    let l=n,r=-1
    for(let i=0;i<n;i++)if(data[(y*n+i)*4+3]>35){l=Math.min(i,l);r=i}
    if(r>=0)rows.push([clamp(1-(y+gutter+.5)/side/end),clamp((l+gutter)/side-pad),clamp((r+gutter+1)/side+pad)])
  }
  return rows
}

export function fitBranch(data,side,gutter,frame){
  const rows=branchRows(data,side,gutter,frame)
  const pivot=frame[4]
  frame.fine=fit(rows,pivot,[0,.15,.37,.57,.79,1])
  frame.fold=fit(rows,pivot,[0,.37,1])
  frame.taper=taper(rows,pivot)
  frame.crown=planeFit(frame.fold,frame,data,side,gutter)
  frame.branch=planeFit(frame.fine,frame,data,side,gutter)
  frame.patches=patches(frame,data,side,gutter)
  // Fit the tip too. The full width of the parent joint lies on t=0,
  // pinning it to the same bark and wind as the high resolution mesh.
  // A planar spray needs only the alpha filter margin. The folded high
  // mesh retains the wider allowance because it also carries curvature.
  const pad=4/side
  const support=branchRows(data,side,gutter,frame,pad).flatMap(([t,l,r])=>[[clamp(t-pad),l,r],[clamp(t+pad),l,r]])
  frame.quad=maskQuad([...support,[0,pivot-.025,pivot+.025]],taper(support,pivot))
}

export function envelope(data,side,gutter,frame,levels){
  return fit(branchRows(data,side,gutter,frame),frame[4],levels)
}

function fit(rows,pivot,levels){
  assert(rows.length&&levels[0]===0&&levels.at(-1)===1)
  if(levels.length===2)return taper(rows,pivot)
  // Fit a containing strip. Widen the nearest knot first. Keep a little
  // room on both sides of the axis even if one side has no growth.
  const stations=levels.map(t=>[t,pivot-.027,pivot+.027])
  for(const [j,sign] of [[1,-1],[2,1]]){
    const ceiling=j===1?0:1
    for(let i=1;i<levels.length;i++){
      const a=stations[i-1],b=stations[i]
      assert(b[0]>a[0])
      const samples=rows.filter(v=>v[0]>=a[0]&&v[0]<=b[0])
      samples.sort((x,y)=>Math.abs(y[0]-(a[0]+b[0])*.5)-Math.abs(x[0]-(a[0]+b[0])*.5))
      for(const row of samples){
        const f=(row[0]-a[0])/(b[0]-a[0])
        const [u,v,w]=f<.5?[a,b,1-f]:[b,a,f]
        const d=row[j]-mix(a[j],b[j],f)
        if(d*sign<=0)continue
        const delta=sign*Math.min(sign*(ceiling-u[j]),d*sign/w)
        u[j]=clamp(u[j]+delta)
        if(w<1)v[j]=clamp(v[j]+sign*Math.max(0,sign*(d-delta*w)/(1-w)))
      }
      for(const row of samples){
        const f=(row[0]-a[0])/(b[0]-a[0])
        assert((row[j]-mix(a[j],b[j],f))*sign<1e-6,'Alpha crop reached a needle')
      }
    }
  }
  return stations
}
export function footprint(stations){
  let sum=0
  for(let i=1;i<stations.length;i++){
    const [t,x,y]=stations[i],[s,l,r]=stations[i-1]
    sum+=(t-s)*(y-x+r-l)*.5
  }
  return sum
}

// The vertical axis terminates exactly on the interpolated parent limb.
// Smaller side sprays meet the same wood with the same wind at their joint.
function fold(m,frame,strips,sh,rest,shade,wind,size,tilt,twist){
  const [u0,v0,u1,v1,pivot=.5,end=1]=frame
  const forward=sh.along.clone().normalize(),right=sh.across.clone().normalize()
  const width=sh.across.length()*size,len=sh.along.length()*size
  const normal=sh.normal,roll=sh.roll,arc=sh.tip*size
  for(const [t,l,r] of strips){
    const across=right.clone().applyAxisAngle(forward,twist*t)
    const up=normal.clone().applyAxisAngle(forward,twist*t)
    const mid=plus(rest,forward,t*len).addScaledVector(right,roll*width*t*t).addScaledVector(normal,arc*t*t)
    const bend=-2*arc*t/len
    const light=.64+.36*t
    for(const u of [l,pivot,r]){
      const x=(u-pivot)*sh.flip
      const p=plus(mid,across,width*x).addScaledVector(up,-tilt*width*x*x)
      const n=plus(up,across,2*tilt*x).addScaledVector(forward,bend-width*x*twist/len).normalize()
      const a=m.vertex(p,n,mix(u0,u1,u),mix(v0,v1,end*(1-t)),scale(shade,light*(1-.09*Math.abs(x))),wind(t,x,p))
      if(t>0&&u!==l){
        if(sh.flip>0)m.quad(a-4,a-3,a,a-1)
        else m.quad(a-4,a-1,a,a-3)
      }
    }
  }
}

// The side buds face out of the plane of the parent. Young exposed tips
// are paler and shorter. Restrict additional faces to close, low growth.
export function spray3d(m,atlas,variant,sh,rest,shade,wind,level){
  const frame=atlas[sh.small?'fan':'bough']
  const direct=rest.y<4.2&&level===0
  const r=random('fir-whorl',variant,sh.id)
  const strips=direct?frame.fine??rectangle:frame.fold??rectangle
  const size=level===0?1:1.19
  fold(m,frame,strips,sh,rest,shade,wind,size,r(.32,.68),r(-.36,.36))
  if(!direct||sh.rank>2||sh.along.length()<.23)return 0
  const sign=r()<.5?-1:1
  const axis=sh.along.clone().normalize(),side=sh.across.clone().normalize()
  const angle=r(.68,1.4)*sign
  const aim=axis.clone().addScaledVector(side,r(-.48,.46))
  aim.addScaledVector(sh.normal,r(.19,.62)*sign).addScaledVector(UP,r(.03,.31)).normalize()
  side.applyAxisAngle(axis,angle)
  side.addScaledVector(aim,-side.dot(aim)).normalize()
  const normal=point().crossVectors(side,aim).normalize()
  const length=Math.min(.48,sh.along.length()*r(.44,.77))
  const bud={along:aim.multiplyScalar(length),across:side.multiplyScalar(r(.7,1.16)*length),
    normal,flip:-sh.flip,tip:length*r(-.124,.087),roll:r(-.12,.12)}
  const tone=scale(shade,r(.94,1.23))
  fold(m,atlas.fan,atlas.fan.fold??rectangle,bud,rest,[tone[0]*1.18,tone[1]*1.04,tone[2]*.94],wind,1,.47,r(-.29,.29))
  return 1
}

// Preserve the outer profile and the negative spaces of a tree from any
// direction. Measure the cost of dropping each spray in several projections
// of the *plant*, independent of game cameras or a predefined walk.
const views=[0,1,2,3,4,5].map(i=>{
  const az=i*Math.PI/6,tilt=[0,.58,-.38,0,.38,-.58][i]
  const x=Math.cos(az),z=Math.sin(az)
  return [point(x,0,z),point(-z*Math.sin(tilt),Math.cos(tilt),x*Math.sin(tilt))]
})
function samples(sh,frame,cell,variant){
  const keys=new Set()
  const rand=random('fir-whorl',variant,sh.id)
  const tilt=rand(.32,.68),twist=rand(-.36,.36)
  const width=sh.across.length(),p=point()
  for(const {x,t} of frame.patches??[{x:0,t:.5}]){
    const offset=x*sh.flip,c=Math.cos(t*twist),s=Math.sin(t*twist)
    p.copy(sh.base).addScaledVector(sh.along,t)
      .addScaledVector(sh.across,c*offset+sh.roll*t*t-tilt*s*x*x)
      .addScaledVector(sh.normal,sh.tip*t*t-width*(s*offset+tilt*c*x*x))
    for(let v=0;v<views.length;v++){
      const [u,w]=views[v]
      keys.add((v*4096+Math.floor(p.dot(u)/cell))*4096+Math.floor(p.dot(w)/cell))
    }
  }
  return [...keys]
}
const selection=new WeakMap()
export function silhouette(graph,atlas){
  if(selection.get(graph)?.atlas===atlas)return selection.get(graph)
  const {shoots,form}=graph,cell=Math.max(.035,form.height/104,form.reach/37)
  const counts=new Map()
  const rows=shoots.map((sh,index)=>{
    const ids=samples(sh,sh.small?atlas.fan:atlas.bough,cell,graph.variant)
    for(const id of ids)counts.set(id,(counts.get(id)??0)+1)
    // Prefer a small spray when it protects as much of the outline
    // as a broad one. Very wide cards cost more shading work.
    const weight=Math.pow(sh.across.length()*sh.along.length(),-.23)
    return {sh,index,ids,score:0,weight}
  })
  // Each living branch keeps its terminal. Rank other sprays by marginal
  // loss, updating the estimate as neighbours disappear. As the shell is
  // thinned, its exposed tips and contours therefore become more valuable.
  function score(r){
    let value=0
    for(const k of r.ids)value+=1/(counts.get(k)**1.26)
    return value*r.weight
  }
  const queue=rows.filter(r=>r.sh.rank>0)
  for(const r of queue)r.score=score(r)
  const cmp=(a,b)=>a.score-b.score||a.index-b.index
  queue.sort(cmp)
  const alive=new Set(shoots)
  function trim(n){
    while(alive.size>n&&queue.length){
      const r=queue.shift(),cost=score(r)
      if(queue.length&&cost>queue[0].score+1.e-6){
        r.score=cost
        let l=0,h=queue.length
        while(l<h){
          const k=(l+h)>>1
          if(cmp(queue[k],r)<0)l=k+1
          else h=k
        }
        queue.splice(l,0,r)
      }else{
        alive.delete(r.sh)
        for(const k of r.ids)counts.set(k,counts.get(k)-1)
      }
    }
    return new Set(alive)
  }
  const child=form.height<3,young=form.height<7
  // Keep the gaps between neighbouring whorls. On taller trees retaining
  // more narrow fans limits how far the cards have to spread
  // enough to fill in for two lost neighbours. Young crowns thin later.
  const medium=trim(Math.round(shoots.length*(child?.96:young?.81:.68)))
  const far=trim(Math.round(shoots.length*(child?.59:young?.445:.395)))
  const result={atlas,medium,far}
  selection.set(graph,result)
  return result
}

// A reduced crown keeps each selected shoot's attachment. Enlarge the
// sides more than the length so reducing density does not extend the tips.
export function simplified(m,frame,sh,rest,shade,wind,level,form,variant){
  const young=form.height<7,child=form.height<3
  // Low branches also shed their side buds. Recover some of that width
  // while keeping the tallest tips stable at the first transition.
  const spread=level===1?(child?.197:young?.041:0):(child?.462:.268)
  const forward=sh.along.clone().normalize(),r=random('fir-whorl',variant,sh.id)
  const [l,v0,u,v1,pivot=.5,end=1]=frame
  const tilt=r(.32,.68),twist=r(-.36,.36)
  const fit=sh.base.y<4.2?frame.branch:frame.crown
  const {axis,across}=fit?representative(fit,sh,rest,tilt,twist):
    {axis:sh.along.clone(),across:sh.across.clone()}
  // The new joint may sit off the original axis once wood has fewer
  // segments. Ease the correction to avoid pulling the far tip back
  // through a short stem or stretching it beyond the next branch.
  axis.addScaledVector(sh.base.clone().sub(rest),level===1&&!child?-.19:-.12)
  const ratio=axis.dot(sh.along)/sh.along.lengthSq()
  axis.addScaledVector(sh.along,clamp(ratio,.72,1.3)-ratio)
  axis.multiplyScalar(1+spread*.04)
  across.multiplyScalar(1+spread)
  const n=point().crossVectors(across,axis).normalize()
  const a=m.count
  const corners=frame.quad??[[0,0],[0,1],[1,1],[1,0]]
  for(const index of [0,3,1,2]){
    const [x,t]=corners[index]
    const f=(x-pivot)*sh.flip
    const p=plus(rest,axis,t).addScaledVector(across,f)
    // Carry the high branch's bend into the four normals. Preserve
    // lighting variation when the central crease is too small to draw.
    const side=sh.across.clone().normalize().applyAxisAngle(forward,twist*t)
    const up=sh.normal.clone().applyAxisAngle(forward,twist*t)
    const bend=(-2*sh.tip*t-sh.across.length()*f*twist)/sh.along.length()
    const smooth=up.addScaledVector(side,2*tilt*f).addScaledVector(forward,bend).normalize()
    const lit=n.clone().lerp(smooth,smooth.dot(n)>.25?.81:.26).normalize()
    const tone=scale(shade,(.64+.36*t)*(1-.052*Math.abs(f)))
    m.vertex(p,lit,mix(l,u,x),mix(v0,v1,end*(1-t)),tone,wind(t,f,p))
  }
  if(sh.flip>0)m.quad(a,a+1,a+3,a+2)
  else m.quad(a,a+2,a+3,a+1)
}
