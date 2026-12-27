import {Model,limb} from './mesh.mjs'
import {random,point,UP,TAU,polar,plus,scale,blend,mix,arr,ramp,walkPath,clamp} from './math.mjs'

import {cone} from './cone.mjs'
import {buttress,rhizomes} from './buttress.mjs'

// A root is evaluated against the surveyed surface in metres. Only this small
// attachment changes with placement. The trunk and crown remain instanced.
export function roots(plant,ground,level=0){
  return plant.asset?.startsWith('parasol-')?rhizomes(plant,ground,level):buttress(plant,ground,level)
}

// The same scaffold persists through a reduction. Dead needles lie across
// the soil. Needles on a broken tip remain attached at the actual joint.
export function duff(variant,level){
  const model=new Model('litter-'+variant+'-'+level)
  const r=random('fir-shed',variant)
  const stick=variant!==5
  const b=model.part(stick?'blade':'straw')
  const fork=variant===3
  const tx=variant===3?.389:.208
  const twigs=model.part('bark'),points=[]
  const wood=[.74,.61,.43]
  const needle=(start,a,h,wide,lift,rgb)=>{
    const along=polar(a,h,lift),across=polar(a+Math.PI*.5)
    const normal=across.clone().cross(along).normalize()
    const sign=Math.cos(5.62*a),first=b.count
    const rows=level?[0,1]:[0,.31,.78,1]
    for(const [k,t] of rows.entries()){
      const w=wide*(level?mix(1,.17,t):[.37,1,.8,.099][k])
      const p=plus(start,along,t).addScaledVector(normal,-lift*.68*t*t)
        .addScaledVector(across,h*.061*sign*t*(1-t)*4)
      const axis=across.clone().applyAxisAngle(along.clone().normalize(),sign*(.81*t-.18))
      const bent=plus(normal,along,lift*1.1*t/(h*h)).normalize()
      for(const side of [-.5,.5]){
        const n=plus(bent,axis,side*.54).normalize()
        b.vertex(plus(p,axis,side*w),n,stick?side+.5:.53+side*.24,stick?1-t:.631-t*.46,
          scale(rgb,(.72+.21*t+.19*Math.sin(t*5.4))*(.96+side*.17)))
      }
      const j=b.count-1
      if(k)b.quad(j-3,j-2,j,j-1)
    }
    if(!stick){
      // A loose needle starts on the floor, independent of the others
      // in its catch. Keep the existing curl and leave the tip free.
      let min=Infinity
      for(let j=first;j<b.count;j++)min=Math.min(min,b.p[j*3+1])
      for(let j=first;j<b.count;j++)b.p[j*3+1]-=min
    }
  }
  if(stick){
    const path=arr(8,i=>point((i/7-.5)*tx,.0078+.0051*Math.sin(i*1.6)+.004*(1-i/8),r(-.011,.011)+.009*Math.sin(i*.88)))
    const trunk=level?[path[0],path[2],path[4],path[6],path[7]]:path
    const radius=fork?.0089:.0044
    const width=t=>radius*Math.pow(1.09-t,.73)
    limb(twigs,trunk,trunk.map((q,i)=>width(i/(trunk.length-1))*(1+.11*Math.sin(i*1.84))),level?4:9,
      {cap:'both',color:wood,shade:(q,n)=>.71+.28*n.y,tile:.21,
        flute:(t,d,a)=>1+.083*Math.sin(5*a+2.7*t)+.055*Math.cos(3*a+9*t),
        move:(q,i,k,a)=>{if(!i)q.x+=.34*radius*(Math.sin(4*a)+Math.cos(6*a))}})
    if(!level){
      for(let j=0;j<7;j++){
        const f=random('tear',variant,j)
        const a=j*TAU/7
        const base=plus(path[0],point(.002,.68*radius*Math.sin(a),.68*radius*Math.cos(a)))
        const axis=point(-1,f(-.21,.21),f(-.22,.22))
        limb(b,[base,plus(base,axis,f(.004,.016))],[radius*.31,radius*.037],4,
          {color:scale([.68,.37,.18],f(.63,1.08)),cap:'end'})
      }
    }
    for(let i=0;i<4;i++){
      const origin=path[2+i]
      const a=(i%2===0?-1:1)*r(.62,1.31)
      const length=fork?r(.044,.144):r(.048,.106)
      const side=[origin,plus(origin,polar(a,length*.53,r(.0005,.008))),plus(origin,polar(a+.21,length,r(.004,.016)))]
      if(level&&i%2===1)side[0]=plus(path[i+1],path[i+3].clone().sub(path[i+1]),.5)
      const rb=fork?.00325:.0021
      const start=width((i+2)/7)
      const fillet=level?side:[origin,plus(origin,side[1].clone().sub(origin),Math.min(.6,start*1.2/length)),
        plus(origin,side[1].clone().sub(origin),Math.min(.86,start*3.1/length)),side[1],side[2]]
      limb(twigs,fillet,level?[rb,rb*.72,.00049]:[rb*1.97,rb*1.48,rb*.96,rb*.74,.00045],
        level?3:6,{color:wood,tile:.18,cap:'end',flute:(t,n,a)=>1+.091*Math.sin(3*a-1.6*t),
          shade:(q,n,t)=>.71+.21*n.y+.09*t})
      if(!level){
        const bud=side[2],axis=side[2].clone().sub(side[1]).normalize()
        limb(b,[plus(bud,axis,-.001),plus(bud,axis,.0031),plus(bud,axis,.0074)],
          [.00023,.0021,.00031],5,{color:[.27,.064,.021],cap:'end'})
      }
      points.push(side[0].toArray())
      const count=fork?4:17
      for(let j=0;j<count;j++){
        const f=random('fallen-needle',variant,i,j)
        if(level&&j%3)continue
        const base=walkPath(side,f(.16,.88))
        const dir=a+.24+(j%2?1:-1)*f(.56,1.51)
        needle(base,dir,f(.017,.039),f(.0012,.0027)*(level?1.84:1),f(-.002,.007),
          scale(fork?[.51,.19,.04]:[.275,.21,.062],f(.58,1.47)))
      }
    }
  }else{
    // The finer layer of decayed fibres lives in the soil material.
    // These are a few fresh, separately curved needles on that surface.
    for(let i=0;i<12;i++){
      if(level&&i%3)continue
      const f=random('fallen-spray',i)
      const az=f(0,TAU)
      const base=polar(az,f(.006,.126),0)
      const colour=f()<.19?[.57,.82,.39]:f()<.24?[.96,.79,.55]:[.67,.53,.27]
      needle(base,f(0,TAU),f(.016,.038),f(.00081,.00179)*(level?1.13:1),f(-.0021,.0032),scale(colour,f(.67,1.08)))
      points.push(base.toArray())
    }
  }
  model.tags={growth:fork?'snapped fork':stick?'fallen fir tip':'needle fall',variant,level,
    inspect:[{name:stick?'joint':'straw',point:points[0],width:stick?.096:.104,yaw:48,pitch:61,requires:[stick?'bark':'straw']},
      {name:'back',point:points[0],width:.146,yaw:151,pitch:-48,requires:[stick?'bark':'straw']}]}
  return model
}
export function litter(variant,level){
  if(variant>=3)return duff(variant,level)
  const model=new Model('litter-'+variant+'-'+level)
  const r=random('forest floor',variant)
  if(variant===0)return cone(level)
  if(variant===1){
    // Broken driftwood. Keep the same knots and branch collars after
    // reduction. The angular trace of a five-segment tube used to show up
    // even from standing height.
    const twig=model.part('bark'),colour=[.81,.673,.504]
    const spine=arr(17,i=>point((i-8)*.026,
      .009+.0031*Math.cos(i*.86)+.0034*Math.sin(i*.426)+r(-.0008,.0008),
      .018*Math.sin(i*.459)+.008*Math.cos(i*.96)+r(-.0014,.0014)))
    const trunk=level?spine.filter((_,i)=>!(i%2)):spine
    const collar=t=>Math.max(0,Math.cos((t-.25)*TAU*4))**12
    const radius=t=>.0098*(1-.706*t)*(1+.23*collar(t)+.064*Math.sin(t*21))
    const grain={tile:.113,taperUV:true,cap:'both',color:colour,
      shade:(q,n,t)=>(.72+.21*n.y)*(.96+.094*Math.sin(q.x*98)+.1*t),
      flute:(t,d,a)=>1+.073*Math.cos(3*a+5*t)+.042*Math.sin(5*a+2*t)}
    limb(twig,trunk,trunk.map((q,i)=>radius(i/(trunk.length-1))),level?5:9,
      {...grain,pith:true,move:(q,i,k,a)=>{
        if(i===0)q.x+=.0032*(Math.sin(a*4)+.74*Math.cos(5*a))
      }})
    for(const j of [4,8,12]){
      const root=spine[j],side=j===8?1:-1
      const length=j===4?.105:j===8?.071:.045
      const offset=point(length*r(.57,.98),r(-.003,.009),length*side)
      const curve=arr(6,k=>{
        const t=k/5
        return plus(root,offset,t).add(point(-.016*Math.sin(t*2.83),.003*Math.sin(t*3.1),side*.004*Math.sin(t*6.8)))
      })
      const stem=level?[curve[0],curve[2],curve[5]]:curve
      limb(twig,stem,stem.map((_,k)=>radius(j/16)*.69*(1-.86*k/(stem.length-1))),level?3:6,{...grain,cap:'end'})
      if(!level||j===4){
        const spur=plus(curve[2],point(.041,.011,side*.008))
        limb(twig,[curve[2],spur],[.0023,.00078],level?3:5,{...grain,cap:'end'})
      }
    }
    const breakPoint=spine[0]
    if(!level)for(let k=0;k<6;k++){
      const a=TAU*k/6,root=plus(breakPoint,point(.003,.0064*Math.cos(a),.0064*Math.sin(a)))
      const tip=plus(root,point(r(-.022,-.009),r(-.002,.002),r(-.002,.002)))
      limb(twig,[root,tip],[.0023,.00053],4,{...grain,cap:'end',color:[1,.8,.55]})
    }
    model.tags={growth:'twig',variant,level,inspect:[
      {name:'splinters',point:breakPoint.toArray(),width:.074,pitch:29,yaw:121,requires:['bark']},
      {name:'join',point:spine[4].toArray(),width:.121,pitch:-51,yaw:13,requires:['bark']}]}
    return model
  }
  throw Error('A shed leaf requires an atlas outline')
}

// Fallen trunk with broken collars and a torn end. The straight trunk bears on
// high spots. Fitting every point to the surface would make solid wood floppy.
export function fall(log,ground,level=0){
  const {start:[x,z],end:[x2,z2],radius:R,id}=log
  const result=new Model('fall-'+id+'-'+level)
  const surface=log.washed?'drift':'bark'
  const b=result.part(surface),cut=result.part('heartwood'),moss=result.part('moss')
  const r=random('deadfall',id)
  const a=point(x,ground(x,z)+R*.66,z),d=point(x2,ground(x2,z2)+R*.56,z2).sub(a)
  const side=point().crossVectors(d,UP).normalize()
  const ref=t=>plus(a,d,t).addScaledVector(side,R*.34*Math.sin(t*4))
  const steps=log.washed?(level===2?9:level?22:47):level===2?3:level?6:16
  const lift=Math.max(...arr(33,k=>ref(k/32)).map(p=>ground(p.x,p.z)+R*.69-p.y))
  a.y+=lift
  const tip=d.clone().normalize()
  const stem=arr(steps+1,i=>ref(i/steps))
  const foot=t=>log.fan?(1-ramp(.01,.157,t))**1.46:0
  const w=t=>R*(1.12-.38*t+.048*Math.sin(t*24)+.61*foot(t))
  const sides=log.washed?(level===2?9:level?19:36):level===2?6:level?11:24
  limb(b,stem,stem.map((_,i)=>w(i/steps)),sides,{tile:log.washed?.49:.83,color:log.washed?[.83,.77,.71]:[.79,.72,.64],
    flute:(t,d,a)=>1+.088*Math.sin(a*7+t*3)+foot(t)*(.106*Math.cos(a*4+t*19)+.043*Math.sin(a*10)),shade:(q,n)=>.57+.36*ramp(-.45,.54,n.y),
    move:(q,i,k,a)=>{
      if(log.washed){
        const t=i/steps
        // Ease the split axially through several rings. This keeps the torn
        // rim continuous even when the mesh uses fewer radial segments.
        const split=.31*Math.sin(a*3+1.23)+.091*Math.cos(a*9)+.114*Math.cos(5*a+.5)
        const lift=.48*Math.sin(a*3+.4)+.176*Math.sin(a*8+t*4)
        const reach=(1-ramp(0,.144,t))*lift+ramp(.876,1,t)*split
        q.addScaledVector(tip,reach*R)
      }else if(i===0||i===steps){
        const tear=random('tear',id,i===0,k)
        const span=(.24*Math.sin(a*2)+tear(-.26,.19))*(i?.54:.86)
        q.addScaledVector(tip,span*R)
      }
    }})
  for(const s of [-1,1]){
    const t=(s+1)/2,c=ref(t),n=tip.clone().multiplyScalar(s)
    if(log.fan&&!t)c.addScaledVector(n,.51*R)
    const base=cut.vertex(c,n,.5,.5,[.86,.75,.63])
    const start=t*steps*(sides+1)
    let last
    for(let i=0;i<=sides;i++){
      const theta=TAU*i/sides
      // Weld the radial cut face to the actual transported bark loop.
      const q=point().fromArray(b.p,3*(start+i))
      const v=cut.vertex(q,n,.5+.487*Math.cos(theta),.5+.487*Math.sin(theta),[.47,.38,.28])
      // Splinters below share this primitive. Their vertices may come
      // between adjacent rim vertices in the buffer, so keep the actual ID.
      if(i)cut.i.push(base,s>0?last:v,s>0?v:last)
      last=v
      if(!level&&i<sides&&r()<(log.fan&&!t?.09:log.washed?.38:.72)){
        const p=c.clone().lerp(q,r(.47,.98)).addScaledVector(n,-.14*R)
        const len=R*(.29+(log.washed?.59:1.01)*r()**2)
        limb(cut,[p,plus(p,n,len*.6),plus(p,n,len).addScaledVector(UP,r(-.056,.056)*R)],
          [R*r(.041,.125),R*.041,.00085],5,{color:scale([.93,.74,.56],r(.42,.93)),cap:'both'})
      }
    }
  }
  for(let i=0;i<(log.washed?0:level===2?3:11);i++){
    const r=random('broken collar',id,i)
    const t=r(.06,.97),a=r(-1.6,1.6),c=ref(t)
    const n=side.clone().multiplyScalar(Math.sin(a)).addScaledVector(UP,Math.cos(a))
    const branch=plus(c,n,w(t)+r(.02,.31)).addScaledVector(tip,.14)
    limb(b,[c,branch],[r(.037,.079),.018],level?4:8,{tile:.59,cap:'both',color:[.72,.72,.62]})
  }
  // Swollen moss cushions sit in seams along the upper side. Their ends
  // sink back beneath the bark instead of stopping in a hard triangle.
  for(let i=0;i<(level===2||log.washed?0:18);i++){
    const f=random('velvet',id,i)
    const t=f(.12,.88),a=f(-1.11,1.12),length=f(.12,.34)
    const levels=level?5:8
    const path=[],sizes=[]
    for(let j=0;j<=levels;j++){
      const u=j/levels,k=t+(u-.5)*length
      const az=a+.18*Math.sin(t*23+u*5)
      const n=side.clone().multiplyScalar(Math.sin(az)).addScaledVector(UP,Math.cos(az))
      const weight=Math.sin(u*Math.PI)**.72
      const p=plus(ref(k),n,w(k)*(.62+.19*weight))
      path.push(p);sizes.push(w(k)*(.024+weight*f(.27,.44)))
    }
    limb(moss,path,sizes,level?5:8,
      {tile:.32,cap:'both',color:scale([.69,.75,.48],f(.63,1.19)),flute:(t,n,a)=>1+.126*Math.sin(5.1*t+a*3)})
  }
  const inspect=[{name:'break',point:a.toArray(),eye:plus(plus(a,tip,-5.7*R),UP,.91*R).toArray(),width:4.7*R,requires:['heartwood']},
    {name:'rim',point:ref(1).toArray(),eye:plus(plus(ref(1),tip,4.27*R),side,3.8*R).toArray(),width:4.2*R},
    {name:'top',point:ref(.51).toArray(),eye:plus(ref(.51),UP,6.41*R).toArray(),width:6.37*R},
    {name:'belly',point:ref(.37).toArray(),eye:plus(plus(ref(.37),UP,-4.8*R),side,1.81*R).toArray(),width:4.41*R,requires:[surface]}]
  if(log.washed)floodwood(log,level,b,ref,side,tip,w,inspect)
  result.tags={growth:log.washed?'stranded timber':'fallen trunk',closed:true,id,level,start:a.toArray(),end:ref(1).toArray(),radius:R,inspect}
  return result
}


// Broken root fans and leached limbs. Use the same centreline samples
// for forks and their parent across tiers, even as the side count changes.
function floodwood({id,radius:R,fan},level,b,ref,side,tip,w,inspect){
  const directions=fan?[-.03,.82,-1.34,-.52,1.46,1.81,-1.91]:[1.02,-.41,-1.03]
  const steps=level===2?4:level?8:16
  const sides=level===2?4:level?7:12
  const color=[.89,.83,.648]
  const opts={color,cap:'both',pith:true,tile:.39,
    flute:(t,n,a)=>1+.107*Math.sin(a*4+t*3)+.042*Math.cos(a*7-t*1.1),
    shade:(q,n,t)=>.57+.27*ramp(0,.3,t)+.165*n.y}
  for(const [i,az] of directions.entries()){
    if(level===2&&i>4)continue
    const f=random('water-worn',id,i)
    const t=fan?f(.013,.079):f(.12,.77)
    const p=ref(t),radial=plus(UP.clone().multiplyScalar(Math.cos(az)),side,Math.sin(az))
    const roll=point().crossVectors(tip,radial)
    const len=fan?R*f(2.4,5.63):R*f(3.1,8.15)
    const sweep=fan?f(-.67,-.39):f(.44,.94)
    const direction=i%2?-1:1
    const bend=f(.56,1.4)
    function reach(u){
      const offset=len*(u-.25*u*u+.035*Math.sin(u*9))*1.13
      const v=plus(p,radial,offset).addScaledVector(tip,sweep*len*(u*.19+.81*u*u))
      return plus(v,roll,direction*len*(.156*u*Math.sin(6*u+bend)-.136*u*u))
    }
    const root=R*(fan?f(.63,.82):f(.28,.53))
    const size=t=>root*(.124+1.25*(1-t)**1.97+.026*Math.cos(t*10))
    const path=arr(steps+1,k=>reach(k/steps))
    limb(b,path,path.map((_,k)=>size(k/steps)),sides,opts)
    if(fan&&level<2){
      // A fibrous buttress sweeps from the wood into each structural root.
      const far=t+.125
      const origin=plus(ref(far),radial,.62*w(far))
      const middle=plus(ref(t+.031),radial,1.04*w(t+.031))
      const target=reach(.487)
      const shoulder=arr(steps+1,j=>{
        const u=j/steps
        return origin.clone().lerp(middle,u).lerp(middle.clone().lerp(target,u),u)
      })
      limb(b,shoulder,shoulder.map((_,j)=>root*(.11+.42*Math.sin(Math.PI*j/steps)**.71)),sides,
        {...opts,shade:(q,n,t)=>.51+.26*(1-t)+.18*n.y})
    }
    if(i===0){
      const p=reach(.43)
      inspect.push({name:'fork',point:p.toArray(),eye:plus(plus(p,side,-R*4.77),tip,-2.14*R).toArray(),width:3.71*R,requires:['drift']})
    }
    for(let j=0;j<(level===2?1:fan?3:2);j++){
      const u=[.5,.75,.375][j]
      const anchor=reach(u),orient=roll.clone().multiplyScalar(j%2?-1:1)
      const length=len*f(.23,.48),bias=f(-.72,.38)
      const k=level?3:6
      const branch=arr(k+1,q=>{
        const v=q/k
        return plus(plus(anchor,orient,length*(.8*v+.13*Math.sin(4*v))),radial,length*v*v*.74)
          .addScaledVector(tip,length*bias*v)
      })
      const thickness=size(u)*.6
      limb(b,branch,branch.map((_,q)=>thickness*(1.07-.86*q/k)),Math.max(3,sides-3),opts)
    }
  }
  for(let i=0;i<(level===2?2:5);i++){
    const f=random(id,'knot',i),t=f(.16,.95),a=f(-1.43,1.43)
    const out=plus(side.clone().multiplyScalar(Math.sin(a)),UP,Math.cos(a))
    const base=ref(t),r=w(t)*f(.16,.29),L=w(t)*f(1.05,1.69)
    limb(b,[base,plus(base,out,L*.81),plus(base,out,L).addScaledVector(tip,R*.39)],
      [r*1.5,r,r*.79],sides,opts)
  }
}
