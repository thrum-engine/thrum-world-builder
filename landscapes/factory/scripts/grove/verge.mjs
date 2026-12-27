export {sward} from './sward.mjs'
import {twig,twigPath,twigRadius} from './broadleaf.mjs'
import {LeafSpace} from './leaf-space.mjs'
import {Model,limb,spray} from './mesh.mjs'
import {random,point,UP,TAU,polar,plus,scale,blend,mix,arr,walkPath,clamp} from './math.mjs'

// Curved ribbons with independent base, heading and bend. The same geometry
// supplies grass blades and seed heads.
function ribbon(m,p,angle,run,lift,fall,w,c,phase,rows,bell=false,bend=0,live=1,parent=null){
  const n=polar(angle),s=polar(angle+TAU/4)
  for(let i=0;i<=rows;i++){
    const t=i/rows,h=lift*t-fall*t*t
    const a=plus(p,n,run*(.56*t+.44*t*t)).addScaledVector(UP,h).addScaledVector(s,bend*t*t)
    const tangent=polar(angle,run*(.56+.88*t),lift-2*fall*t)
    const normal=point().crossVectors(s,tangent).normalize()
    const width=w*(bell?.09+.96*Math.sin(t*2.85):1-.97*t**1.5)
    for(const k of [-1,1]){
      const q=plus(a,s,k*width*.5)
      const N=plus(normal,s,-k*(bell?.41:.23)).normalize()
      const light=(bell?.47+.53*t:.36+.58*Math.sqrt(t))*(k===1?.93:1)
      m.vertex(q,N,(k+1)/2,1-t,scale(c,light),parent?[parent[0],parent[1],parent[2]+t*live*.31,phase]:[live*t*t*.66,live*t*.73,live*t*.54,phase])
    }
    const b=m.count-1
    if(i)m.quad(b-3,b-2,b,b-1)
  }
}
export function tuft(variant,level){
  const m=new Model('tuft-'+variant+'-'+level)
  const dry=variant%3===1,arc=variant%3===2
  const height=dry?.43:arc?.33:.215
  const c=m.part('verge'),u=arc||dry?.5:0
  const count=level===2?2:3
  const end=u?.94:.782
  for(let i=0;i<count;i++){
    const a=(count===2?Math.PI:TAU)*i/count
    const r=random('fan',variant,i)
    const n=polar(a,-.88,.475).normalize()
    const p=polar(a,r(-.029,.029),-.021)
    const color=dry?[.79,.52,.314]:arc?[.71,.86,.665]:[.86,.99,.73]
    const len=height*r(.92,1.14)
    spray(c,[u,.002,u+.5,.496,.5,end],p,polar(a,len*r(.12,.48),len),
      polar(a+TAU/4,len*(u?1.14:1.75)),n,scale(color,r(.73,1.07)),t=>[t*t*.51,t*.49,t*.34,a/TAU],
      {rows:level===2?1:2,cols:level===0?2:1,arc:.023,cup:.013,flip:i%2?1:-1,tipLight:.39})
  }
  if(level===0){
    const b=m.part('blade')
    const count=arc?21:15
    for(let i=0;i<count;i++){
      const a=i*2.39996,r=random('blade',variant,i),flop=Math.sqrt(r())
      const p=polar(a,r(.005,.053)*flop,-.014)
      const h=height*r(.64,1.12)
      const color=dry||r()<.13?[.64,.42,.134]:arc?[.125,.211,.024]:[.202,.327,.062]
      const c=scale(color,r(.55,1.38))
      const bent=(arc?.82:.61)*flop**2
      ribbon(b,p,a,h*flop*r(.31,arc?.99:.64),h,bent*h,r(.006,.013),c,r(),arc?5:3,false,r(-.041,.041))
      if(dry&&i%7===0){
        const d=polar(a,.098,h*1.1)
        const end=plus(p,d),top=plus(end,polar(a,.027,.063))
        limb(b,[p,end,top],[.0014,.0014,.0005],3,{color:c,wind:t=>[t*t*.63,t,.25*t,.5]})
        for(let j=0;j<6;j++){
          const q=end.clone().lerp(top,j*.17)
          ribbon(b,q,j*2.4,.009,.021,.006,.0038,[.9,.7,.35],.5,2,true,0,.2,[.63*(.25+.75*j*.17),.5+.5*j*.17,.25*(.5+.5*j*.17)])
        }
      }
    }
  }
  m.tags={growth:dry?'seed heads':arc?'sedge':'bank grass',variant,level,inspect:[
    {name:'tillers',point:[0,.035,0],width:height*.74,pitch:-11,yaw:-61},
    {name:'blades',point:[0,height*.54,0],width:height*.95,pitch:19,yaw:109},
    {name:'tip',point:[0,height*.8,0],width:height*1.03,pitch:66,yaw:21}
  ]}
  return m
}

// A short wandering rhizome carries a few older canes. Young shoots
// break from low joints, then turn up into the available gaps. Keep
// their emergence, forks and terminal buds fixed across all tiers.
export function salalWood(variant,h,stems){
  const axis=random('rhizome',variant)(0,TAU)
  const count=Math.ceil(stems*.48),parts=[]
  for(let i=0;i<stems;i++){
    const r=random('salal',variant,i),theta=i*2.39996+r(-.37,.37)
    const run=r(.17,.61)*h,up=h*r(.61,1.08)*(1-.28*run/h),phase=r()
    const spur=i>=count,leader=spur?parts[(i-count)%count]:null
    const birth=spur?r(.115,.319):0
    const base=spur?walkPath(leader.path,birth):
      polar(axis,(i/(count-1)-.5)*.177,-.053).add(polar(axis+TAU/4,r(-.057,.057)))
    const reach=polar(theta,run),rise=Math.max(up-base.y,.28*h)
    const side=polar(theta+TAU/4,h*r(-.154,.154))
    const offset=r(-.096,.074),hook=spur?r(.14,.41):r(-.31,.16)
    const path=arr(6,k=>{
      if(!k)return base.clone()
      const t=k*.2
      const along=t+hook*Math.sin(t*Math.PI)+.061*Math.sin(6.7*t)
      const u=plus(base,reach,along)
      u.addScaledVector(side,Math.sin(t*4.97)+.23*Math.sin(t*13.9))
      u.y+=rise*(t+offset*Math.sin(Math.PI*t)+.024*Math.sin(8.7*t))
      return u
    })
    parts.push({path,phase:leader?.phase??phase,theta,spur,birth,parent:spur?(i-count)%count:null})
  }
  return parts
}

import {growStem,junctionStats} from './shoot-junction.mjs'
export function salal(variant,lod,shape){
  const level=Math.max(0,lod-1)
  const bush=new Model('salal-'+variant+'-'+lod)
  const b=bush.part('cane'),l=bush.part(lod>1?'verge':'salal')
  const h=[.93,.48,1.36][variant%3],stems=[8,7,10][variant%3]
  const detail=level===0,inspect=[]
  const clearance=.0063,branchSupport=Math.min(clearance,.0037+.00235*h)
  const twigs=[],space=detail?new LeafSpace():null
  let outer=-Infinity,witness
  const wood=salalWood(variant,h,stems),axes=[],joints=junctionStats()
  for(const [i,{path,theta,phase,spur,birth}] of wood.entries()){
    if(spur&&!inspect.length){
      const p=path[0]
      inspect.push({name:'basal-fork',point:p.toArray(),eye:plus(p,polar(theta-1.6,.39,-.101)).toArray(),width:.24,requires:['cane'],search:true})
    }
    for(let j=0;j<(lod===3?2:3);j++){
      const child=random('side',i,variant,j)
      const az=theta+j*2.39+child(-.47,.47)
      const origin=j===1?child(.147,.436):j===2?child(.42,.736):0
      const y=j?walkPath(path,origin):null
      const sway=v=>{
        const w=birth+(1-birth)*(origin+v*(j?.34:1))
        return [.07*w,.25*w,0,phase]
      }
      const spread=child(.107,.273)*(.69+.31*h)
      const growth=h*child(.155,.299),twist=child(-.39,.31)
      const stem=j?arr(4,k=>{
        const t=k/3
        return plus(y,polar(az+twist*t,spread*(t+.122*Math.sin(t*Math.PI)),growth*(.62*t+.38*t*t)))
      }):path
      // A shoot thinner than one sample vanishes before the attached leaves.
      // Keep the taper while reserving coverage at each reduction's far edge.
      const support=[.00315+.00146*h,branchSupport,.0117,.0196][lod]*(j?.84:1)
      const radius=k=>(j?.0039:spur?.0076:.0112)*(1-.811*k/(stem.length-1))
      // Test leaves against the thickest of the two rendered stems. A
      // constant line probe misses the swollen base of a daughter shoot.
      if(detail)for(let k=1;k<stem.length;k++){
        const pad=clearance*(j?.84:1)
        space.path([stem[k-1],stem[k]],Math.hypot(radius(k-1),pad))
      }
      const host=growStem(b,stem,stem.map((_,k)=>Math.hypot(radius(k),support)),detail?6:3,
        {color:t=>blend([.129,.085,.057],[.218,.079,.03],t),wind:sway,cap:true,
          // Fine scale around the tube and along the fibres. Vary the
          // origin at each joint without consuming a growth decision.
          u:phase+j*.67,v:.31*theta+j*.91,taperUV:true,repeats:1,tile:.087,
          radialError:detail?.00131:undefined,minSides:4,
          flute:(_,n,a,k)=>k===0?1:1+.067*Math.sin(3*a+theta+k*.64)},
        {report:joints,detail:lod===0,support:!j,parent:j?axes[i]:spur?axes[wood[i].parent]:null})
      if(!j)axes.push(host)
      const leaves=6
      for(let k=0;k<leaves;k++){
        const t=mix(j?.13:spur?.19:.304,1,k/(leaves-1))
        const pos=walkPath(stem,t),ang=k*2.4+az,phi=child(-.12,.54)
        const len=child(.159,.272)*(j?.97:1.12)*(lod===3?1.56:lod===2?1.04:1)
        const u=0,old=child()<.084
        const color=scale(old?[1,.46,.32]:[.61,.71,.72],child(.5,1.18)*(.68+.38*t))
        const dir=polar(ang,Math.cos(phi)*len,Math.sin(phi)*len)
        if(t===1)dir.lerp(stem.at(-1).clone().sub(stem.at(-2)).normalize().multiplyScalar(len),.68).setLength(len)
        const side=point().crossVectors(dir,UP).normalize().multiplyScalar(len*.88).applyAxisAngle(dir.clone().normalize(),child(-.67,.67))
        const normal=point().crossVectors(side,dir).normalize()
        const motion=sway(t)
        pos.addScaledVector(dir,-.014)
        const arc=len*child(-.21,.115),turn=child(-.11,.11)
        if(lod<=1){
          const out=pos.length()+pos.y*.43
          const check=!j&&k===leaves-1&&out>outer
          const review=check?[]:null
          if(check){outer=out;witness=review}
          const route=twigPath(pos,dir,side,normal,arc,turn)
          for(let a=1;a<route.length;a++){
            const thickness=twigRadius(len,(a-1)/(route.length-1))
            space.path([route[a-1],route[a]],thickness)
          }
          twigs.push([b,l,shape,pos,dir,side,normal,color,motion,arc,turn,[variant,i,j,k],review,lod===1,space,old])
          continue
        }
        if(i===0&&j===0&&k===leaves-1){
          const aim=plus(pos,dir,.44)
          inspect.push({name:'leaf',point:aim.toArray(),eye:plus(aim,normal,.32).toArray(),width:len*1.29,requires:['verge']})
          const eye=plus(plus(pos,normal,-.245),side,.68)
          inspect.push({name:'leaf-stem',point:pos.toArray(),eye:eye.toArray(),width:len*.47,requires:['verge','cane'],tolerance:len*.11,search:true})
        }
        // Draw the same shoots in all tiers. Drop alternating sprigs only
        // after their random choices so the surviving ones keep their axes.
        if(lod===3&&k%2===0)continue
        spray(l,[u,.5,u+.5,1,.492,.89],pos,dir,side,normal,color,v=>[motion[0],motion[1],v*.73,phase],
          {arc,cup:len*.096,rows:1,cols:lod===2?2:1,turn})
      }
    }
  }
  for(const args of twigs)twig(...args)
  if(witness)inspect.push(...witness)
  inspect.push({name:'foot',point:[0,.022,0],width:.29,pitch:-12,yaw:75,requires:['cane']})
  bush.tags={junctions:joints,growth:'evergreen understory',variant,level:lod,inspect,clearance:space?.stats}
  return bush
}
