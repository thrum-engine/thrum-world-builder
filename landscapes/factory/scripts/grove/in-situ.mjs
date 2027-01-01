import {traceLeafAtlas,traceBlades} from './blade-fit.mjs'
export {traceLeafAtlas}
import {trailEdge} from './layout.mjs'
// Grow selected high-salience plants directly into the finished environment:
// terrain relief, boulders, outcrops, fallen timber, buttress roots, soil depth,
// moisture and 3D raymarched sky openings. Instanced stamping carries the bulk
// forest; in-situ morphogenesis takes over where rigid stamping visibly breaks.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import sharp from 'sharp'
import {Matrix4,Vector3} from 'three'
import {arrays} from './integration/root-clearance.mjs'
import {substrate} from './substrate.mjs'
import {spatialBatches} from './spatial-batches.mjs'
import {instanceKey} from './probe.mjs'
import {openLand} from './land.mjs'
import {section} from './survey.mjs'
import {walkable} from './buttress.mjs'
import {frondSpans} from './rachis.mjs'
import {spine,tip} from './leaves.mjs'
import {leaf} from './broadleaf.mjs'
import {LeafSpace} from './leaf-space.mjs'
import {growStem,junctionStats} from './shoot-junction.mjs'
import {Surface,limb} from './mesh.mjs'
import {SPECIES,ATLAS_GROUPS} from './species-registry.mjs'
import {growSpecies} from './archetypes.mjs'
import {identify} from './browser-fit.mjs'
import {point,plus,polar,scale,blend,mix,clamp,ramp,random,walkPath,UP,TAU} from './math.mjs'

const RAD=Math.PI/180
const SOLID_MESH=/^(scarp-|joint-|mesh-(?:column|stump|windthrow|rock-[6-9])-)/

function readBankRecord(bank,i){
  const n=k=>bank.readFloatLE(i*28+8+k*4)
  return {
    key:bank.readBigUInt64LE(i*28).toString(),
    x:n(0),y:n(1),z:n(2),scale:n(3),yaw:-n(4)*RAD
  }
}

export async function loadSwordSpan(file){
  const {data,info:{width,height,channels}}=await sharp(file).ensureAlpha().raw().toBuffer({resolveWithObject:true})
  assert.equal(channels,4)
  return frondSpans(data,width,height)
}

// Unified physical environment field for in-situ morphogenesis.
export function environmentField({source,dir,floor,draws,bank,ground,openings,limits,player}){
  const world=source.scene.world
  const surf=substrate(ground)
  const root=join(dir,'source')

  // Register every solid mineral, outcrop, stump, root buttress and fallen log.
  const allDraws=[...floor,...draws]
  for(const d of allDraws){
    const name=d.mesh
    if(!SOLID_MESH.test(name))continue
    const file=join(root,name+'.glb')
    if(!existsSync(file))continue
    const kind=name.startsWith('joint-')||name.startsWith('mesh-windthrow-')||name.startsWith('mesh-stump-')?'wood':'mineral'
    const put=matrix=>surf.place(kind,name,()=>arrays(file),matrix)
    if(d.matrix)put(new Matrix4().fromArray(d.matrix.flat()))
    else if(!d.bank&&!d.instances?.length)put()
    else if(d.bank&&(!d.band||d.band[2]===0)){
      const [start,count]=d.bank
      for(let i=0;i<count;i++){
        const {x,y,z,scale:s,yaw}=readBankRecord(bank,start+i)
        if(x<limits[0]-6||x>limits[2]+6||z<limits[1]-6||z>limits[3]+6)continue
        put(new Matrix4().makeRotationY(yaw).scale(new Vector3().setScalar(s)).setPosition(x,y,z))
      }
    }
  }

  // Spatial hash of living trunks & stumps so canes/fronds avoid solid stems.
  const trunkBins=new Map()
  const tKey=(a,b)=>a+131072*b
  for(const s of source.scene.solids??[]){
    if(s.endX!=null)continue
    const assetKind=(s.asset??'').split('-')[0]
    if(!/^(fir|parasol|maple|cedar|alder|hemlock|stump)-/.test(s.asset??'')&&SPECIES[assetKind]?.layer!=='tree')continue
    const cx=Math.floor(s.x/4),cz=Math.floor(s.z/4)
    for(let dx=-1;dx<=1;dx++)for(let dz=-1;dz<=1;dz++){
      const k=tKey(cx+dx,cz+dz)
      if(!trunkBins.has(k))trunkBins.set(k,[])
      trunkBins.get(k).push({x:s.x,z:s.z,r:s.radius})
    }
  }
  function trunkRepel(x,z,margin=.16){
    const list=trunkBins.get(tKey(Math.floor(x/4),Math.floor(z/4)))
    if(!list)return null
    let rx=0,rz=0,best=Infinity
    for(const t of list){
      const dx=x-t.x,dz=z-t.z,dist=Math.hypot(dx,dz)
      const clear=dist-t.r
      if(clear<best)best=clear
      if(clear<margin&&dist>1e-4){
        const push=(margin-clear)/margin
        rx+=(dx/dist)*push;rz+=(dz/dist)*push
      }
    }
    return best<margin?{x:rx,z:rz,clearance:best}:null
  }

  // Pre-forest soil survey (soilDepth, bedrock, wetness, fertility).
  const landMeta=source.scene.ground?.land
  const land=landMeta&&existsSync(join(source.area,landMeta.file))
    ?openLand(source.area,landMeta,readFileSync(join(source.area,landMeta.file)))
    :null

  // Post-canopy habitat (moisture, sun, shelter, debris).
  const habMeta=source.scene.ground?.habitat
  const habBytes=habMeta&&existsSync(join(source.area,habMeta.file))
    ?readFileSync(join(source.area,habMeta.file))
    :null
  function habitatAt(x,z){
    if(!habBytes||!habMeta)return {moisture:.55,sun:.5,shelter:.4,debris:.4}
    const {origin:[ox,oz],step,nx,nz}=habMeta
    const u=clamp((x-ox)/step,0,nx-1),v=clamp((z-oz)/step,0,nz-1)
    const i=Math.min(nx-2,Math.floor(u)),j=Math.min(nz-2,Math.floor(v))
    const a=4*(i+j*nx),b=a+4*nx
    const ch=c=>mix(mix(habBytes[a+c],habBytes[a+4+c],u-i),mix(habBytes[b+c],habBytes[b+4+c],u-i),v-j)/255
    return {moisture:ch(0),sun:ch(1),shelter:ch(2),debris:ch(3)}
  }

  // 3D raymarched sky aperture & horizontal light-seeking vector.
  function lightAt(x,z){
    if(openings){
      const {size,data,encoding:[left,top,span]}=openings
      const u=clamp(size*(x-left)/span-.5,0,size-1),v=clamp(size*(z-top)/span-.5,0,size-1)
      const i=Math.min(size-2,Math.floor(u)),j=Math.min(size-2,Math.floor(v))
      const a=4*(i+j*size),b=a+4*size
      const ch=c=>mix(mix(data[a+c],data[a+4+c],u-i),mix(data[b+c],data[b+4+c],u-i),v-j)/255
      return {x:(ch(0)-.5)/1.5,z:(ch(1)-.5)/1.5,sky:ch(2)}
    }
    const h=habitatAt(x,z)
    return {x:0,z:0,sky:h.sun}
  }

  function slope(x,z,e=.22){
    const dx=(ground(x+e,z)-ground(x-e,z))/(2*e)
    const dz=(ground(x,z+e)-ground(x,z-e))/(2*e)
    const grade=Math.hypot(dx,dz)
    return {dx,dz,grade,downX:grade>1e-4?-dx/grade:0,downZ:grade>1e-4?-dz/grade:0}
  }

  function surface(x,z,hit){
    return surf.height(x,z,ground(x,z),hit)
  }

  function surfaceNormal(x,z,e=.09){
    const gx=(surface(x+e,z)-surface(x-e,z))/(2*e)
    const gz=(surface(x,z+e)-surface(x,z-e))/(2*e)
    return point(-gx,1,-gz).normalize()
  }

  function trailClearance(x,z){
    if(world.trail?.enabled===false&&!world.paths?.length)return 99
    const row=section(world,z)
    return trailEdge(world,row,x,z)
  }

  function aboveWater(x,z){
    if(world.river?.enabled===false)return 99
    return ground(x,z)-section(world,z).stage
  }

  // Probe surrounding ring for nearby boulders/logs/outcrops/roots.
  function nearSolid(x,z,radius=.85){
    const g0=ground(x,z)
    let maxRise=0,kind=null,bestX=0,bestZ=0
    const hit={}
    for(let k=0;k<8;k++){
      const a=k*TAU/8
      for(const r of [radius*.42,radius*.85]){
        const px=x+Math.cos(a)*r,pz=z+Math.sin(a)*r
        const g=ground(px,pz),s=surface(px,pz,hit),rise=s-g
        if(rise>maxRise){maxRise=rise;kind=hit.kind;bestX=px-x;bestZ=pz-z}
      }
    }
    const centerHit={},centerRise=surface(x,z,centerHit)-g0
    if(centerRise>maxRise){maxRise=centerRise;kind=centerHit.kind;bestX=0;bestZ=0}
    return {rise:maxRise,kind,dx:bestX,dz:bestZ}
  }

  return {
    ground,surface,surfaceNormal,slope,nearSolid,trunkRepel,
    habitatAt,landAt:land?(x,z)=>land(x,z):()=>({soilDepth:.8,bedrock:.1,wetness:.5,fertility:.6}),
    lightAt,trailClearance,aboveWater,
    stepHeight:player?.stepHeight??.23,
    playerRadius:player?.radius??.24,
    player
  }
}

// Grow one sword fern directly into its local bank, boulder seam or log edge.
// Every frond marches in 3D world space, deflecting off uphill terrain, boulders,
// logs and trunks while cascading naturally over downhill drops toward sky gaps.
export function growInSituFern(site,env,swordSpan,parts){
  const {x,z,scale:s,key}=site
  const rSeed=(...args)=>random('insitu-fern',key,...args)
  const g0=env.ground(x,z),hit={},surf0=env.surface(x,z,hit)
  const y0=Math.min(surf0,g0+(env.stepHeight-.02))
  const sl=env.slope(x,z),light=env.lightAt(x,z),hab=env.habitatAt(x,z)
  const land=env.landAt(x,z)
  const vigour=clamp(.45+.45*hab.moisture+.35*hab.debris+.25*(land?.fertility??.6)-.35*(land?.bedrock??0),.42,1.28)
  const count=Math.round(clamp((14+14*vigour)*Math.sqrt(clamp(s,.55,1.45)),12,28))
  const baseHeight=clamp((.62+.42*vigour)*s,.34,1.38)
  const baseWidth=.175
  const lightMag=Math.hypot(light.x,light.z)
  const lightDir=lightMag>.02?Math.atan2(light.z,light.x):Math.atan2(sl.downZ,sl.downX)
  const downDir=Math.atan2(sl.downZ,sl.downX)

  // Seated fibrous basal rhizome
  const rhizome=parts.cane
  const rScale=.58+baseHeight*.42
  limb(rhizome,
    [point(x,y0-.08*rScale,z),point(x,y0-.02*rScale,z),point(x,y0+.024*rScale,z)],
    [.036*rScale,.052*rScale,.019*rScale],7,{
      cap:'both',tile:.12,u:rSeed('u')(),
      color:t=>blend([.04,.025,.012],[.09,.05,.02],t)
    })

  const frondMesh=parts.fern
  const rows=7,cols=2
  let deflected=0,cascaded=0
  const skyNormal=point(light.x*.65,1,light.z*.65).normalize()

  for(let i=0;i<count;i++){
    const r=rSeed('frond',i)
    const age=i/Math.max(1,count-1)
    const spent=age>.82&&r()<.68
    // Golden angle phyllotaxis biased gently away from steep uphill walls
    let az=i*2.39996323+r(-.34,.34)
    const uphillDot=Math.cos(az)*(-sl.downX)+Math.sin(az)*(-sl.downZ)
    if(sl.grade>.22&&uphillDot>.25){
      const side=Math.sin(az-downDir)>=0?1:-1
      az+=side*ramp(.22,.85,sl.grade)*uphillDot*.72
    }
    const downAlign=Math.cos(az)*sl.downX+Math.sin(az)*sl.downZ
    const lightAlign=lightMag>.02?(Math.cos(az)*light.x+Math.sin(az)*light.z)/lightMag:0

    const expanded=ramp(.03,.38,age)
    const cascadeBoost=downAlign>0?1+downAlign*ramp(.2,.8,sl.grade)*.26:1-Math.max(0,-downAlign)*ramp(.25,.9,sl.grade)*.22
    const lightBoost=1+.14*lightAlign*clamp(lightMag*2.5)
    const bladeLen=baseHeight*(.48+.54*expanded-.22*age**3)*r(.82,1.16)*cascadeBoost*lightBoost
    const width=baseWidth*bladeLen*r(.85,1.15)
    const launch=clamp(mix(1.36,.84,ramp(.08,.78,age))+r(-.14,.14)-Math.max(0,downAlign)*sl.grade*.28+(spent?-.16:0),.46,1.48)
    const droop=clamp((.58+1.18*(.4*expanded+.48*age))*r(.78,1.22)+(spent?.28:0)+Math.max(0,downAlign)*sl.grade*.32,.45,2.15)
    const half=r()<(.44-.2*age)?.5:0
    const wear=spent?r(.05,.22):r()<.1?r(.015,.07):0
    const phase=r()
    const envelope=swordSpan?swordSpan(half,rows,wear):null

    // March spine in 3D world space with real terrain/boulder/log/trunk avoidance
    const stepLen=bladeLen*(1-wear)/rows
    const pos=point(x+Math.cos(az)*.032*rScale*age,y0-.015*rScale,z+Math.sin(az)*.032*rScale*age)
    let yaw=az,pitch=launch
    const yawCurve=r(-.24,.24)
    const spinePts=[pos.clone()],tangents=[]
    let hitObstacle=false

    for(let j=1;j<=rows;j++){
      const t=j/rows
      pitch=Math.max(spent?-.95:-.65,pitch-droop/rows*(.55+.9*t))
      yaw+=yawCurve/rows
      const dir=point(Math.cos(yaw)*Math.cos(pitch),Math.sin(pitch),Math.sin(yaw)*Math.cos(pitch))
      const next=pos.clone().addScaledVector(dir,stepLen)

      // Test against tree trunks
      const trunk=env.trunkRepel(next.x,next.z,.22)
      if(trunk){
        next.x+=trunk.x*stepLen*.85
        next.z+=trunk.z*stepLen*.85
        yaw=Math.atan2(next.z-pos.z,next.x-pos.x)
        hitObstacle=true
      }

      // Test against composite surface (ground + boulders + logs + roots)
      const sHit={},sh=env.surface(next.x,next.z,sHit)
      const minClear=spent?.006:(.028+.045*t)
      if(next.y<sh+minClear){
        const deficit=sh+minClear-next.y
        if(deficit<.24){
          // Curve tangentially up and slightly along the surface normal
          const sn=env.surfaceNormal(next.x,next.z)
          next.y=sh+minClear
          next.x+=sn.x*deficit*.45
          next.z+=sn.z*deficit*.45
          const step=next.clone().sub(pos)
          const horiz=Math.hypot(step.x,step.z)
          pitch=Math.max(pitch,Math.atan2(step.y,Math.max(1e-4,horiz)))
          yaw=Math.atan2(step.z,step.x)
          hitObstacle=true
        }else{
          // Steep wall/boulder face: deflect sideways along the rock face
          const sn=env.surfaceNormal(pos.x,pos.z)
          const tx=-sn.z,tz=sn.x
          const sign=(dir.x*tx+dir.z*tz)>=0?1:-1
          yaw=Math.atan2(tz*sign,tx*sign)
          pitch=Math.max(.18,pitch+.25)
          const alt=point(Math.cos(yaw)*Math.cos(pitch),Math.sin(pitch),Math.sin(yaw)*Math.cos(pitch))
          next.copy(pos).addScaledVector(alt,stepLen*.85)
          const sh2=env.surface(next.x,next.z)
          if(next.y<sh2+minClear)next.y=sh2+minClear
          hitObstacle=true
        }
      }
      if(j===rows&&next.y<y0-.18)cascaded++
      tangents.push(next.clone().sub(pos).normalize())
      pos.copy(next)
      spinePts.push(pos.clone())
    }
    if(hitObstacle)deflected++
    tangents.push(tangents.at(-1).clone())

    const bankAngle=r(-.28,.28),twist=r(-.45,.45)
    let tint=blend([.7,.98,.7],[.46,.6,.64],ramp(.02,.83,age))
    if(half)tint=blend(tint,[.44,.88,.79],.55)
    if(spent)tint=blend(tint,[1,.38,.2],r(.3,.82))

    for(let j=0;j<=rows;j++){
      const t=j/rows*(1-wear)
      const cPos=spinePts[j],tan=tangents[j]
      // Orient upper face toward real sky opening normal
      let across=point().crossVectors(skyNormal,tan)
      if(across.lengthSq()<1e-4)across=point().crossVectors(UP,tan)
      across.normalize().applyAxisAngle(tan,bankAngle+twist*t+.1*Math.sin(6*t+phase*6))
      const normal=point().crossVectors(tan,across).normalize()
      const fold=.16+.26*(1-t)+.08*Math.cos(9*t+2*az)
      for(let k=0;k<=cols;k++){
        const v=(k/cols-.5)*(envelope?.[j]??1),uFrac=.5+v
        const offset=width*v
        const q=plus(cPos,across,offset)
        if(cols>1)q.addScaledVector(normal,Math.abs(offset)*fold)
        const n=plus(normal,across,-v*fold*2).normalize()
        const bloom=.34+.72*Math.sqrt(Math.max(0,t))
        frondMesh.vertex(q,n,half+.5*uFrac,(1012-1006*t)/1024,scale(tint,bloom),[spine(t),tip(t),t*.36,phase])
        if(k&&j){
          const b=frondMesh.count-1
          frondMesh.quad(b-cols-2,b-cols-1,b,b-1)
        }
      }
    }
  }
  return {fronds:count,deflected,cascaded}
}

// Grow a phototropic, obstacle-avoiding multi-cane woodland shrub (salal) directly
// into a sloped bank or rock/log pocket. Canes root at actual surface elevation,
// steer toward sky openings, avoid boulders/trunks and populate LeafSpace blades.
export function growInSituShrub(site,env,leafForms,parts){
  const {x,z,scale:s,key}=site
  const rng=(...args)=>random('insitu-shrub',key,...args)
  const sl=env.slope(x,z),light=env.lightAt(x,z),hab=env.habitatAt(x,z)
  const H=clamp((.72+.48*hab.moisture)*s,.42,1.58)
  const caneCount=Math.round(clamp(5+4*s,5,10))
  const wood=parts.cane,leaves=parts.salal
  const space=new LeafSpace(),joints=junctionStats()
  const lightDir=point(light.x,0,light.z)
  const lightLen=lightDir.length()
  if(lightLen>1e-3)lightDir.divideScalar(lightLen)
  const downDir=point(sl.downX,0,sl.downZ)
  const skyVec=point(light.x*.7,1,light.z*.7).normalize()
  const axes=[],twigs=[]
  const rootAxis=rng('axis')(0,TAU)
  let totalLeaves=0,avoided=0

  for(let i=0;i<caneCount;i++){
    const r=rng('cane',i)
    const spur=i>=Math.ceil(caneCount*.55)
    const parentIdx=spur?(i-Math.ceil(caneCount*.55))%Math.ceil(caneCount*.55):null
    const theta=i*2.399963+r(-.35,.35)
    const phase=r()
    const steps=6
    const run=r(.24,.68)*H,rise=H*r(.62,1.08)

    let origin
    if(spur&&axes[parentIdx]){
      origin=walkPath(axes[parentIdx].path,r(.14,.38))
    }else{
      const bx=x+Math.cos(rootAxis)*(i*.035-.08)+Math.cos(theta)*r(.02,.09)
      const bz=z+Math.sin(rootAxis)*(i*.035-.08)+Math.sin(theta)*r(.02,.09)
      origin=point(bx,env.surface(bx,bz)-.048,bz)
    }

    // March cane through 3D space with phototropism + obstacle repulsion
    const path=[origin.clone()]
    const heading=point(Math.cos(theta),0,Math.sin(theta))
    if(lightLen>.04)heading.addScaledVector(lightDir,clamp(lightLen*1.2,0,.55))
    if(sl.grade>.2)heading.addScaledVector(downDir,ramp(.2,.85,sl.grade)*.52)
    heading.normalize()

    const stepH=run/steps,stepY=rise/steps
    const cur=origin.clone()
    const sideBend=r(-.16,.16)
    for(let k=1;k<=steps;k++){
      const t=k/steps
      const lateral=point(-heading.z,0,heading.x).multiplyScalar(sideBend*Math.sin(t*Math.PI))
      const next=cur.clone()
        .addScaledVector(heading,stepH*(.85+.3*t))
        .addScaledVector(lateral,stepH)
      next.y+=stepY*(1.12-.28*t)

      // Repel from canopy trunks
      const trunk=env.trunkRepel(next.x,next.z,.28)
      if(trunk){
        next.x+=trunk.x*.14;next.z+=trunk.z*.14
        heading.set(next.x-cur.x,0,next.z-cur.z).normalize()
        avoided++
      }
      // Keep cane above boulders/cutbank/ground
      const sh=env.surface(next.x,next.z)
      const minClear=.05+.12*t
      if(next.y<sh+minClear){
        const sn=env.surfaceNormal(next.x,next.z)
        next.y=sh+minClear
        next.x+=sn.x*.06;next.z+=sn.z*.06
        avoided++
      }
      cur.copy(next)
      path.push(cur.clone())
    }

    const baseR=(spur?.0072:.0108)*clamp(s,.75,1.25)
    const radii=path.map((_,k)=>Math.max(.0024,baseR*(1-.78*k/steps)))
    for(let k=1;k<path.length;k++)space.path([path[k-1],path[k]],radii[k-1]+.005)
    const host=growStem(wood,path,radii,5,{
      color:t=>blend([.13,.085,.055],[.22,.08,.032],t),
      wind:t=>[.06*t,.22*t,0,phase],cap:true,tile:.088,repeats:1,u:phase,
      flute:(_,n,a,k)=>k?1+.06*Math.sin(3*a+theta+k*.6):1
    },{parent:spur?axes[parentIdx]?.host:null,support:!spur,detail:true,report:joints})
    axes.push({path,host,phase,theta})

    // Lateral shoots + leaf buds along upper 75% of cane
    const budCount=4
    for(let b=0;b<budCount;b++){
      const f=rng('bud',i,b),terminal=b===budCount-1
      const t=terminal?1:mix(.28,.94,b/(budCount-1))
      const at=walkPath(path,t)
      const tang=walkPath(path,Math.min(1,t+.05)).sub(walkPath(path,Math.max(0,t-.05))).normalize()
      const sideSign=b%2?1:-1
      const az=Math.atan2(tang.z,tang.x)+sideSign*f(.55,1.25)*(terminal?.15:1)
      const len=f(.11,.21)*clamp(s,.75,1.25)
      const dir=point(Math.cos(az),f(.15,.55),Math.sin(az)).normalize()
      if(terminal)dir.lerp(tang,.65).normalize()
      const tipPt=plus(at,dir,len)
      const sh=env.surface(tipPt.x,tipPt.z)
      if(tipPt.y<sh+.04)tipPt.y=sh+.04
      const shootPath=[at,at.clone().lerp(tipPt,.5).addScaledVector(UP,.015),tipPt]
      const shootR=[.0034,.0025,.0018]
      space.path(shootPath,.004)
      growStem(wood,shootPath,shootR,3,{color:[.14,.065,.03],wind:u=>[.07*t,.24*t,u*.45,phase],cap:true,tile:.03},
        {parent:host,detail:false,report:joints})
      twigs.push({shootPath,dir:tipPt.clone().sub(at).normalize(),phase,t,f,aged:f()<.12})
    }
  }

  // Expand 3D LeafSpace-validated leaves after all wood is reserved
  const compactForms=leafForms.map(f=>f.length>=7?[f[0],f[2],f[4],f[6]]:f)
  for(const {shootPath,dir,phase,t,f,aged} of twigs){
    const leafCount=4
    for(let k=0;k<leafCount;k++){
      const u=k===leafCount-1?1:.2+k*.25
      const origin=walkPath(shootPath,u)
      const sign=k===leafCount-1?0:(k%2?-1:1)
      let across0=point().crossVectors(dir,UP)
      if(across0.lengthSq()<1e-4)across0=point(1,0,0)
      across0.normalize()
      const axis=plus(plus(dir,across0,sign*f(.9,1.8)),skyVec,f(.15,.55)).normalize()
      const len=f(.062,.108)*(k===leafCount-1?.86:1)
      let span=point().crossVectors(axis,skyVec)
      if(span.lengthSq()<1e-4)span=point().crossVectors(axis,UP)
      span.normalize().applyAxisAngle(axis,f(-.45,.45))
      const face0=point().crossVectors(span,axis).normalize()
      if(face0.y<0){face0.negate();span.negate()}
      const stage=f()
      const slot=k===leafCount-1&&stage<.72?1:stage<(aged?.36:.08)?3:stage<.52?2:0
      const shape=compactForms[slot]
      const curl=f(-.22,.12),cup=f(.05,.28),twist=f(-.3,.3)
      const sprouted=space.sprout(origin,{dir:axis,size:len,across:span,face:face0,width:.26,curl})
      const end=plus(origin,sprouted.dir,sprouted.size*sprouted.reach)
      const tipPos=plus(end,sprouted.dir,sprouted.size)
      const surfTip=env.surface(tipPos.x,tipPos.z)
      if(tipPos.y<surfTip+.012){
        sprouted.dir.y+=clamp((surfTip+.016-tipPos.y)/sprouted.size,0,.6)
        sprouted.dir.normalize()
      }
      // Short 3D petiole connecting shoot to leaf base
      limb(wood,[origin,plus(end,sprouted.dir,.003)],[.0014,.001],3,{color:[.16,.07,.03],wind:()=>[.07*t,.24*t,.2,phase],tile:.02})
      const tint=scale(blend([.72,.82,.76],[.95,.76,.28],slot===1?.18:0),f(.78,1.12))
      leaf(leaves,shape,end,sprouted.dir.clone().multiplyScalar(sprouted.size),sprouted.across,sprouted.face,
        tint,[.07*t,.24*t,.35,phase],curl,cup,twist)
      totalLeaves++
    }
  }
  return {canes:caneCount,leaves:totalLeaves,avoided}
}

// Grow geodesic surface-crawling vines / brambles (River Bend) or basalt-clinging
// succulent tendrils (Cinder Reach) directly across exposed banks, boulders, logs
// and tree root shoulders. Impossible with static instancing.
export function growInSituCreeper(site,env,leafForms,parts,alien=false){
  const {x,z,key}=site
  const rng=(...args)=>random('insitu-creeper',key,...args)
  const r0=rng('root')
  const hab=env.habitatAt(x,z),light=env.lightAt(x,z),sl=env.slope(x,z)
  const skyVec=point(light.x*.75,1,light.z*.75).normalize()
  const runners=Math.round(r0(3,5.4))
  const compactForms=leafForms?leafForms.map(f=>f.length>=7?[f[0],f[2],f[4],f[6]]:f):null
  const wood=alien?parts.stipe:parts.cane
  const foliage=alien?parts.wax:parts.salal
  const space=new LeafSpace()
  const baseAz=Math.atan2(sl.downZ,sl.downX)+r0(-.9,.9)
  let segments=0,leaves=0,onSolid=0

  function traceRunner(startX,startZ,az,length,baseRad,depth,phase,runIdx){
    const rr=rng('runner',depth,runIdx)
    const stepLen=.095,steps=Math.max(4,Math.round(length/stepLen))
    const h0={},y0=env.surface(startX,startZ,h0)
    const origin=point(startX,y0-(depth===0?.024:.003),startZ)
    const path=[origin],normals=[env.surfaceNormal(startX,startZ)]
    const hits=[h0.kind]
    let cx=startX,cz=startZ,cy=y0,heading=az
    const meander=rr(-.32,.32),freq=rr(3.2,6.4)

    for(let i=1;i<=steps;i++){
      const t=i/steps
      heading+=meander/steps+.14*Math.sin(t*freq+phase*TAU)/steps
      // Gently bias toward downhill cascades on steep banks or toward solid seams
      if(sl.grade>.3){
        const da=Math.atan2(sl.downZ,sl.downX)-heading
        heading+=.12*Math.atan2(Math.sin(da),Math.cos(da))
      }
      let nx=cx+Math.cos(heading)*stepLen
      let nz=cz+Math.sin(heading)*stepLen

      // Stay off worn walking trail centre and out of deep water
      if(env.trailClearance(nx,nz)<.18||env.aboveWater(nx,nz)<.16)break
      const trunk=env.trunkRepel(nx,nz,.08)
      if(trunk){
        // Skirt around trunk collar rather than entering it
        const tx=-trunk.z,tz=trunk.x
        const sign=(Math.cos(heading)*tx+Math.sin(heading)*tz)>=0?1:-1
        heading=Math.atan2(tz*sign,tx*sign)
        nx=cx+Math.cos(heading)*stepLen
        nz=cz+Math.sin(heading)*stepLen
      }

      const hit={},sh=env.surface(nx,nz,hit)
      // Avoid jumping across sheer rock overhangs; turn along the contour instead
      if(Math.abs(sh-cy)>.22){
        const sn=env.surfaceNormal(cx,cz)
        const tx=-sn.z,tz=sn.x
        const sign=(Math.cos(heading)*tx+Math.sin(heading)*tz)>=0?1:-1
        heading=Math.atan2(tz*sign,tx*sign)
        nx=cx+Math.cos(heading)*stepLen
        nz=cz+Math.sin(heading)*stepLen
        const sh2=env.surface(nx,nz,hit)
        if(Math.abs(sh2-cy)>.26)break
      }

      const nh=env.surface(nx,nz,hit)
      const lift=hit.kind==='ground'
        ?walkable(point(nx-x,0,nz-z),baseRad*1.35+.008,env.player,0)
        :baseRad*1.45+.009
      const ny=nh+lift
      if(hit.kind!=='ground')onSolid++
      path.push(point(nx,ny,nz))
      normals.push(env.surfaceNormal(nx,nz))
      hits.push(hit.kind)
      cx=nx;cz=nz;cy=nh
    }
    if(path.length<4)return

    // Sink runner tip into soil/crevice cleanly
    const last=path.at(-1)
    if(hits.at(-1)==='ground')last.y=env.ground(last.x,last.z)-.008

    // Catmull-Rom smooth the runner path so bends across boulders & banks stay organic!
    const smoothPath=[path[0]]
    for(let i=0;i<path.length-1;i++){
      const p0=path[Math.max(0,i-1)],p1=path[i],p2=path[i+1],p3=path[Math.min(path.length-1,i+2)]
      const mid=p1.clone().multiplyScalar(.5625).addScaledVector(p2,.5625)
        .addScaledVector(p0,-.0625).addScaledVector(p3,-.0625)
      smoothPath.push(mid,p2)
    }
    const radii=smoothPath.map((_,i)=>Math.max(.0026,baseRad*(1-.74*i/(smoothPath.length-1))))
    for(let i=1;i<smoothPath.length;i++)space.path([smoothPath[i-1],smoothPath[i]],radii[i-1]+.004)
    limb(wood,smoothPath,radii,depth===0?5:4,{
      color:t=>alien?blend([.28,.24,.21],[.36,.32,.26],t):blend([.12,.075,.045],[.19,.11,.045],t),
      wind:()=>[0,0,0,phase],cap:true,tile:alien?.14:.08,repeats:1,u:phase
    })
    segments+=path.length-1

    // Lateral fork on longer primary runners
    if(depth===0&&path.length>=8&&rr()<.68){
      const forkIdx=Math.floor(path.length*rr(.35,.65))
      const fp=path[forkIdx]
      const sign=rr()<.5?1:-1
      const forkAz=Math.atan2(fp.z-path[forkIdx-1].z,fp.x-path[forkIdx-1].x)+sign*rr(.52,1.08)
      traceRunner(fp.x,fp.z,forkAz,length*rr(.42,.68),radii[forkIdx]*.82,1,rr(),runIdx)
    }

    // Populate alternating 3D phototropic leaves (or succulent scales on Cinder)
    const leafStep=alien?2:1
    for(let i=1;i<path.length-1;i+=leafStep){
      const p=path[i],nSurf=normals[i]
      const tang=path[i+1].clone().sub(path[i-1]).normalize()
      const side=point().crossVectors(nSurf,tang)
      if(side.lengthSq()<1e-4)continue
      side.normalize()
      const pairs=alien?2:(rr()<.38?2:1)
      for(let m=0;m<pairs;m++){
        const sign=(i+m)%2?1:-1
        const f=rng('cl',depth,runIdx,i,m)
        const outDir=plus(plus(side.clone().multiplyScalar(sign),tang,f(.25,.85)),nSurf,f(.32,.82)).normalize()
        if(alien){
          // Curved succulent scale / mini-rosette blade on basalt
          const len=f(.042,.088)*(1-.28*i/path.length)
          const wid=len*f(.34,.52)
          const up=nSurf.clone().lerp(skyVec,.45).normalize()
          const ac=point().crossVectors(outDir,up).normalize()
          const nm=point().crossVectors(ac,outDir).normalize()
          const rows=4
          for(let r=0;r<=rows;r++){
            const u=r/rows,w=wid*Math.sin(Math.max(.08,u)*Math.PI)**.7
            const mid=plus(p,outDir,len*u).addScaledVector(nm,len*.16*u*u)
            for(const k of [-1,0,1]){
              const q=plus(mid,ac,k*w*.5).addScaledVector(nm,Math.abs(k)*w*.12)
              const nn=plus(nm,ac,-k*.28).normalize()
              foliage.vertex(q,nn,.5+k*.22,u,[.72,.85,.82],[0,0,u*.15,phase])
              if(r&&k>-1){
                const b=foliage.count-1
                foliage.quad(b-4,b-3,b,b-1)
              }
            }
          }
          leaves++
          continue
        }
        const len=f(.054,.098)*(1-.22*i/path.length)*(.85+.25*hab.moisture)
        const face0=nSurf.clone().lerp(skyVec,.62).normalize()
        let span=point().crossVectors(outDir,face0)
        if(span.lengthSq()<1e-4)span=point().crossVectors(outDir,UP)
        span.normalize().applyAxisAngle(outDir,f(-.35,.35))
        const face=point().crossVectors(span,outDir).normalize()
        if(face.dot(nSurf)<0){face.negate();span.negate()}
        const tipCheck=plus(p,outDir,len*1.05)
        const sTip=env.surface(tipCheck.x,tipCheck.z)
        if(tipCheck.y<sTip+.01){
          outDir.y+=clamp((sTip+.014-tipCheck.y)/len,0,.55)
          outDir.normalize()
        }
        const tFrac=i/path.length
        const stage=f()
        const slot=tFrac>.74&&stage<.78?1:tFrac<.28&&stage<.45?3:stage<.55?2:0
        const shape=compactForms[slot]
        const sprouted=space.sprout(p,{dir:outDir,size:len,across:span,face,width:.26,curl:f(-.14,.16)})
        const end=plus(p,sprouted.dir,sprouted.size*sprouted.reach)
        limb(wood,[p,plus(end,sprouted.dir,.002)],[.0014,.001],3,{color:[.16,.07,.03],wind:()=>[0,0,0,phase],tile:.02})
        const tint=scale(blend([.74,.84,.76],[.94,.76,.26],slot===1?.22:0),f(.8,1.12))
        leaf(foliage,shape,end,sprouted.dir.clone().multiplyScalar(sprouted.size),sprouted.across,sprouted.face,
          tint,[0,0,.22,phase],f(-.15,.16),f(.06,.26),f(-.25,.25))
        leaves++
      }
    }
  }

  for(let k=0;k<runners;k++){
    const az=baseAz+(k+r0(-.28,.28))*TAU/runners
    const len=r0(.62,1.65)*(.72+.45*hab.moisture)
    const rad=r0(.0055,.0092)
    traceRunner(x,z,az,len,rad,0,r0(),k)
  }
  return {runners,segments,leaves,onSolid}
}

// Grow a site-adapted landmark hero tree (cedar, alder, hemlock) directly into
// its real light gap and surrounding stand: leans toward river/sky openings,
// prunes/deflects boughs for crown shyness, and emits normal-mapped rigid wood!
export function growInSituHeroTree(site,env,parts,leafForms=null){
  const {x,z,scale:s,yaw=0,speciesId,variant}=site
  const cy=Math.cos(yaw),sy=Math.sin(yaw)
  const y0=env.ground(x,z)-.04
  const light=env.lightAt(x,z)
  const lightMag=Math.hypot(light.x,light.z)
  // Growth works in plant space. Project the gap back through the same
  // yaw used to place the finished tree, and query soil and neighbours
  // in world space even on turned, scaled stock.
  const lightAzimuth=lightMag>.02?Math.atan2(light.z,light.x)-yaw:0
  const forms=leafForms??site.leafForms??null
  let pruned=0
  const treeEnv={
    lightAzimuth,
    leanBoost:lightMag>.04?1.65:1.15,
    ...(Array.isArray(forms)?{leafForms:forms}:forms),
    supportFloor(u,v){
      return (env.ground(x+s*(u*cy-v*sy),z+s*(u*sy+v*cy))-y0)/s
    },
    boughScale(lx,ly,lz,dx,dz,len){
      const u=(lx+dx*len)*s,v=(lz+dz*len)*s
      const tipX=x+u*cy-v*sy,tipZ=z+u*sy+v*cy
      const repel=env.trunkRepel(tipX,tipZ,.65)
      if(repel&&Math.hypot(tipX-x,tipZ-z)>1.2){
        pruned++
        return .52
      }
      const lTip=env.lightAt(tipX,tipZ)
      return clamp(.82+.42*lTip.sky,.65,1.24)
    }
  }
  const model=growSpecies(speciesId,variant,0,treeEnv)
  let verts=0
  for(const surf of model.parts()){
    const dst=parts[surf.material]??=new Surface(surf.material)
    const base=dst.count
    for(let i=0;i<surf.count;i++){
      const px=surf.p[3*i]*s,py=surf.p[3*i+1]*s,pz=surf.p[3*i+2]*s
      const nx=surf.n[3*i],ny=surf.n[3*i+1],nz=surf.n[3*i+2]
      dst.p.push(x+px*cy-pz*sy,y0+py,z+px*sy+pz*cy)
      dst.n.push(nx*cy-nz*sy,ny,nx*sy+nz*cy)
      dst.uv.push(surf.uv[2*i],surf.uv[2*i+1])
      for(let c=0;c<4;c++)dst.c.push(surf.c[4*i+c])
      for(let c=0;c<4;c++)dst.wind.push(surf.wind[4*i+c])
      verts++
    }
    for(const idx of surf.i)dst.i.push(base+idx)
  }
  return {species:speciesId,pruned,verts}
}

// For y' = y + bed(x,z), the inverse transpose subtracts the local bed
// gradient times ny from the horizontal normal. Recover the gradient from
// the same heights used for the drape, weighted by projected face area.
// An edge spanning a drop off the host would stretch into a skirt of moss.
function drape(surface,x,z,c,s,env) {
  const {p,i:indices,count}=surface,bed=new Float64Array(count)
  const slope=new Float64Array(3*count)
  for(let i=0;i<count;i++){
    const u=p[3*i],v=p[3*i+2]
    bed[i]=env.surface(x+u*c-v*s,z+u*s+v*c)
    if(!Number.isFinite(bed[i]))return
  }
  for(let k=0;k<indices.length;k+=3){
    const a=indices[k],b=indices[k+1],d=indices[k+2]
    const u=p[3*b]-p[3*a],v=p[3*b+2]-p[3*a+2]
    const l=p[3*d]-p[3*a],r=p[3*d+2]-p[3*a+2]
    const ax=u*c-v*s,az=u*s+v*c,bx=l*c-r*s,bz=l*s+r*c
    const h=bed[b]-bed[a],j=bed[d]-bed[a]
    if(Math.abs(h)>.012+2*Math.hypot(ax,az)||Math.abs(j)>.012+2*Math.hypot(bx,bz)||
      Math.abs(h-j)>.012+2*Math.hypot(ax-bx,az-bz))return
    const area=ax*bz-az*bx,sign=Math.sign(area)
    const dx=(h*bz-j*az)*sign,dz=(ax*j-bx*h)*sign
    for(let n=k;n<k+3;n++){
      const index=3*indices[n]
      slope[index]+=dx;slope[index+1]+=Math.abs(area);slope[index+2]+=dz
    }
  }
  return {bed,slope}
}

function surfaceCost(surfaces){
  let cost=0
  for(const s of surfaces)cost+=s.count*32+s.i.length*4
  return cost
}

// One prototype for each form in a stand. Only placement and draping
// depend on the host. Never write through to the shared prototype.
export function growInSituNurseFlora(site,env,parts,prototypes=new Map(),remaining=Infinity){
  const {x,z,kind,key}=site
  const r=random('insitu-nurse',key)
  const hit={},y0=env.surface(x,z,hit)
  const mat=kind==='cushionmoss'
  if(!Number.isFinite(y0)||hit.kind&&hit.kind!=='wood'&&!(mat&&hit.kind==='mineral'))return {kind,verts:0}
  const variant=r()<.5?0:1,id=kind+'-'+variant
  if(!prototypes.has(id))prototypes.set(id,growSpecies(kind,variant,0))
  const model=prototypes.get(id)
  const surfaces=model.parts()
  if(surfaceCost(surfaces)>remaining)return {kind,verts:0,budget:true}
  const sc=mat?r(.72,1.28):r(.78,1.35)
  const nSurf=mat?null:env.surfaceNormal(x,z)
  // The shelf grows towards local +Z, which rotates to (-sin, cos).
  const yaw=mat?r(0,TAU):Math.atan2(-nSurf.x,nSurf.z)+r(-.28,.28)
  const cy=Math.cos(yaw),sy=Math.sin(yaw)
  const drapes=mat?surfaces.map(surf=>drape(surf,x,z,cy*sc,sy*sc,env)):null
  if(drapes?.some(fit=>!fit))return {kind,verts:0}
  let verts=0
  for(const [j,surf] of surfaces.entries()){
    const dst=parts[surf.material]??=new Surface(surf.material)
    const base=dst.count,fit=drapes?.[j]
    for(let i=0;i<surf.count;i++){
      const k=3*i,px=surf.p[k]*sc,py=surf.p[k+1]*sc,pz=surf.p[k+2]*sc
      const nx=surf.n[k],ny=surf.n[k+1],nz=surf.n[k+2]
      const f=fit&&fit.slope[k+1]>1e-12?ny/fit.slope[k+1]:0
      const u=nx*cy-nz*sy-(f?fit.slope[k]*f:0),v=nx*sy+nz*cy-(f?fit.slope[k+2]*f:0)
      const length=f?Math.hypot(u,ny,v):1
      dst.p.push(x+px*cy-pz*sy,(fit?fit.bed[i]:y0)+py,z+px*sy+pz*cy)
      dst.n.push(u/length,ny/length,v/length)
      dst.uv.push(surf.uv[2*i],surf.uv[2*i+1])
      for(let c=0;c<4;c++)dst.c.push(surf.c[4*i+c])
      for(let c=0;c<4;c++)dst.wind.push(surf.wind[4*i+c])
      verts++
    }
    for(const idx of surf.i)dst.i.push(base+idx)
  }
  return {kind,verts}
}

// Compact promoted instance keys out of plants.bin, preserving nested LOD prefixes.
export function retirePromoted(draws,bankBytes,promotedKeys){
  if(!promotedKeys.size)return {draws,bytes:bankBytes,retired:0}
  const groups=new Map()
  for(const d of draws){
    if(!d.bank)continue
    const [start,n]=d.bank
    const g=groups.get(start)??{rows:[],count:0}
    g.rows.push(d);g.count=Math.max(g.count,n)
    groups.set(start,g)
  }
  const output=Buffer.alloc(bankBytes.length)
  let cursor=0,retired=0
  const replacement=new Map()
  for(const [start,{rows,count}] of groups){
    const offset=cursor
    const prefix=new Uint32Array(count+1)
    for(let i=0;i<count;i++){
      const idx=(start+i)*28
      const key=bankBytes.readBigUInt64LE(idx).toString()
      if(promotedKeys.has(key)){
        retired++
      }else{
        bankBytes.copy(output,cursor*28,idx,idx+28)
        cursor++
      }
      prefix[i+1]=cursor-offset
    }
    for(const d of rows){
      const n=prefix[d.bank[1]]
      replacement.set(d,n?{...d,bank:[offset,n]}:null)
    }
  }
  const nextDraws=draws.flatMap(d=>!d.bank?[d]:(replacement.get(d)?[replacement.get(d)]:[]))
  return {draws:nextDraws,bytes:output.subarray(0,cursor*28),retired}
}

// Partition each material surface into centroid-local spatial batches so Thrum gets
// accurate frustum culling, distance LOD retirement, wind and thin leaf transmission.
export function emitSpatialBatches({entries,dir,floor,saveMesh,material,alien,maxBatches=12}){
  const draws=[],stats={batches:0,triangles:0,vertices:0,bytes:0}
  const style={
    fern:{color:'sword',tint:[.62,.79,.64,1],rough:.813,cutout:true,mask:'sword-motion',wind:[1.45,.58],
      transmission:[.34,.62,.86,.28],far:34,shadow:true},
    salal:{color:'salal',tint:[.88,.93,.92,1],rough:.823,cutout:true,mask:'salal-breeze',wind:[1.2,.48],
      transmission:[.26,.54,.78,.24],far:36,shadow:true},
    cane:{color:'cane',tint:[.22,.16,.11,1],rough:.886,cutout:false,mask:'still',wind:[0,0],far:34,shadow:true},
    stipe:{color:'stipe',tint:[.31,.26,.22,1],rough:.77,cutout:false,mask:'still',wind:[0,0],far:34,shadow:true},
    wax:{color:'wax',tint:[.68,.84,.8,1],rough:.49,cutout:false,mask:'wax-breeze',wind:[.9,.35],
      transmission:[.22,.56,.88,.76],far:32,shadow:true},
    pnwleaves:{color:'pnw-leaves',tint:[.96,.98,.94,1],rough:.79,cutout:true,mask:'pnwleaves-breeze',wind:[1.35,.54],
      transmission:[.32,.64,.84,.28],far:96,shadow:true},
    pnwforbs:{color:'pnw-forbs',tint:[.96,.96,.94,1],rough:.74,cutout:true,mask:'pnwforbs-breeze',wind:[1.0,.42],
      transmission:[.38,.78,.72,.58],far:28,shadow:true},
    pnwbark:{color:'pnw-bark',normal:'pnw-bark-normal',relief:[.76,.64],tint:[.94,.92,.90,1],rough:.88,
      cutout:false,mask:'still',wind:[0,0],far:96,shadow:true,rigid:true}
  }
  function resolveStyle(mat){
    if(Object.hasOwn(style,mat))return style[mat]
    let sp=null,group=null
    for(const candidate of Object.values(SPECIES)){
      if(candidate.foliageMat!==mat&&candidate.accentMat!==mat&&candidate.woodMat!==mat)continue
      sp=candidate
      for(const id of candidate.atlas??[]){
        const g=ATLAS_GROUPS[id]
        if(g&&(g.material===mat||identify(g.file)===mat||id===mat)){group=g;break}
      }
      if(!group){
        for(const [id,g] of Object.entries(ATLAS_GROUPS)){
          if(g&&(g.material===mat||identify(g.file)===mat||id===mat)){group=g;break}
        }
      }
      if(!group&&candidate.woodMat!==mat){
        const primary=ATLAS_GROUPS[candidate.atlas?.[0]]
        if(primary?.cutout)group=primary
      }
      if(group)break
    }
    if(!group){
      for(const [id,g] of Object.entries(ATLAS_GROUPS)){
        if(g&&(g.material===mat||identify(g.file)===mat||id===mat)){group=g;break}
      }
    }
    if(!group)return null
    const isAccent=Boolean(sp&&mat===sp.accentMat)
    const isWood=Boolean(sp&&mat===sp.woodMat&&!group.cutout)
    const rough=(isAccent?(sp.roughness?.accent??sp.roughness?.foliage):isWood?sp.roughness?.wood:sp?.roughness?.foliage)??group.rough??.84
    const transmission=group.transmission??sp?.transmission
    const far=sp?.layer==='tree'?96:36
    return {
      color:identify(group.file),
      tint:[.96,.98,.94,1],
      rough,
      cutout:!!group.cutout,
      mask:group.cutout?mat+'-breeze':'still',
      wind:group.cutout?[1.35,.54]:[0,0],
      ...(transmission?{transmission}:{}),
      far,
      shadow:true,
      ...(isWood?{rigid:true}:{})
    }
  }
  for(const [mat,items] of entries){
    if(!items.length)continue
    const cfg=resolveStyle(mat)
    assert(cfg,'Unsupported in-situ material '+mat)
    const groups=spatialBatches(items,maxBatches,360)
    for(const [idx,group] of groups.entries()){
      const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
      for(const it of group)for(let k=0;k<3;k++){
        lo[k]=Math.min(lo[k],it.lo[k]);hi[k]=Math.max(hi[k],it.hi[k])
      }
      const cx=(lo[0]+hi[0])*.5,cy=(lo[1]+hi[1])*.5,cz=(lo[2]+hi[2])*.5
      const positions=[],normals=[],uv=[],indices=[]
      for(const it of group){
        const base=positions.length/3
        const s=it.surface
        for(let i=0;i<s.p.length;i+=3)positions.push(s.p[i]-cx,s.p[i+1]-cy,s.p[i+2]-cz)
        for(let i=0;i<s.n.length;i++)normals.push(s.n[i])
        for(let i=0;i<s.uv.length;i++)uv.push(s.uv[i])
        for(let i=0;i<s.i.length;i++)indices.push(base+s.i[i])
      }
      if(!indices.length)continue
      const name='insitu-'+mat+'-'+idx
      const tris=saveMesh(name,join(dir,'source'),positions,indices,new Float32Array(uv),new Float32Array(normals))
      const spanY=Math.max(.35,hi[1]-lo[1])
      const hasNormal=cfg.normal&&existsSync(join(dir,'source',cfg.normal+'.linear.jpg'))
      if(cfg.rigid&&floor){
        // Rigid placement lets hero tree trunks sample real PBR tangent detail normals on Thrum (TE-04).
        const m=new Matrix4().makeTranslation(cx,cy,cz)
        const matrix=Array.from({length:4},(_,j)=>m.elements.slice(4*j,4*j+4))
        floor.push({...material(name,cfg.color,cfg.tint,cfg.rough),...(hasNormal?{normal:cfg.normal,relief:cfg.relief}:{}),matrix})
      }else{
        const maskFile=cfg.mask==='still'?null:join(dir,'source',cfg.mask+'.linear.png')
        const hasMask=maskFile&&existsSync(maskFile)
        const draw={
          ...material(name,cfg.color,cfg.tint,cfg.rough),
          cutout:cfg.cutout,mask:hasMask?cfg.mask:'still',wind:hasMask?cfg.wind:[0,0],shadow:cfg.shadow,
          ...(cfg.transmission?{transmission:cfg.transmission}:{}),
          band:[spanY,spanY*.35,0,cfg.far],
          instances:[{key:instanceKey('insitu/'+name),root:[cx,cy,cz],scale:1,yaw:0}]
        }
        draws.push(draw)
      }
      stats.batches++
      stats.triangles+=tris
      stats.vertices+=positions.length/3
      stats.bytes+=positions.length/3*32+indices.length*4
    }
  }
  return {draws,stats}
}

function surfaceBounds(s){
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
  for(let i=0;i<s.p.length;i+=3){
    lo[0]=Math.min(lo[0],s.p[i]);hi[0]=Math.max(hi[0],s.p[i])
    lo[1]=Math.min(lo[1],s.p[i+1]);hi[1]=Math.max(hi[1],s.p[i+1])
    lo[2]=Math.min(lo[2],s.p[i+2]);hi[2]=Math.max(hi[2],s.p[i+2])
  }
  return {lo,hi}
}

// Main projection-stage entry point: promote high-salience ferns & shrubs,
// colonize exposed banks/boulders/logs with geodesic creepers, retire replaced
// instanced records, and emit budgeted spatial batches.
export async function growInSitu({source,dir,floor,draws,ground,openings,limits,saveMesh,material,options={}}){
  const cfg=options===true?{}:options
  const maxFern=cfg.maxFern??84
  const maxShrub=cfg.maxShrub??36
  const maxCreeper=cfg.maxCreeper??64
  const maxMeshMiB=cfg.maxMeshMiB??4
  const maxBatches=cfg.maxBatches??12
  const alien=source.scene.canopy==='parasol'

  const bankPath=join(dir,'plants.bin')
  const bank=readFileSync(bankPath)
  const env=environmentField({
    source,dir,floor,draws,bank,ground,openings,limits,
    player:source.scene.game?.player
  })

  const root=join(dir,'source')
  const hasSword=!alien&&existsSync(join(root,'sword.cutout.png'))
  const hasSalal=!alien&&existsSync(join(root,'salal.cutout.png'))
  const hasCane=!alien&&existsSync(join(root,'cane.png'))
  const hasStipe=alien&&existsSync(join(root,'stipe.jpg'))
  const hasWax=alien&&existsSync(join(root,'wax.jpg'))
  const hasSpeciesAtlas=id=>{
    const sp=SPECIES[id]
    if(!sp)return false
    const primary=ATLAS_GROUPS[sp.atlas?.[0]]
    return !!(primary&&existsSync(join(root,primary.file)))
  }
  const hasPolypore=!alien&&hasSpeciesAtlas('polypore')
  const hasCushionMoss=!alien&&hasSpeciesAtlas('cushionmoss')
  const hasPnwBark=!alien&&existsSync(join(root,'pnw-bark.jpg'))
  const swordSpan=hasSword?await loadSwordSpan(join(root,'sword.cutout.png')):null
  const leafForms=hasSalal?await traceLeafAtlas(join(root,'salal.cutout.png'),2):null
  const maxTrees=cfg.maxTrees??6
  const maxNurse=cfg.maxNurse??36

  function matchHeroTreeDraw(meshName){
    if(alien)return null
    const m=/^mesh-([a-z0-9_]+)-(\d+)-0-([a-z0-9_-]+)$/.exec(meshName)
    if(!m)return null
    const [,speciesId,variantStr,mat]=m
    const sp=SPECIES[speciesId]
    if(!sp||sp.layer!=='tree')return null
    const woodMat=sp.woodMat??'pnwbark'
    if(mat!==woodMat)return null
    const primaryGroup=ATLAS_GROUPS[sp.atlas?.[0]]
    if(!primaryGroup||!existsSync(join(root,primaryGroup.file)))return null
    const woodGroup=sp.atlas?.map(id=>ATLAS_GROUPS[id]).find(g=>g&&!g.cutout)
    if(woodGroup){
      if(!existsSync(join(root,woodGroup.file)))return null
    }else if(woodMat==='pnwbark'&&!hasPnwBark){
      return null
    }
    return {speciesId,variant:Number(variantStr)}
  }

  // Collect candidate fern, salal, and landmark hero tree sites from near-tier instanced banks.
  const fernCandidates=[],shrubCandidates=[],treeCandidates=[]
  const seenKeys=new Set()
  for(const d of draws){
    if(!d.bank||(d.band&&d.band[2]!==0))continue
    const isFern=hasSword&&hasCane&&/^mesh-fern-\d+-0-fern$/.test(d.mesh)
    const isSalal=hasSalal&&hasCane&&/^mesh-salal-\d+-0-salal$/.test(d.mesh)
    const treeMatch=matchHeroTreeDraw(d.mesh)
    if(!isFern&&!isSalal&&!treeMatch)continue
    const [start,n]=d.bank
    for(let i=0;i<n;i++){
      const rec=readBankRecord(bank,start+i)
      if(seenKeys.has(rec.key))continue
      if(rec.x<limits[0]+1||rec.x>limits[2]-1||rec.z<limits[1]+1||rec.z>limits[3]-1)continue
      seenKeys.add(rec.key)
      const sl=env.slope(rec.x,rec.z)
      const light=env.lightAt(rec.x,rec.z)
      const dirLight=Math.hypot(light.x,light.z)
      if(treeMatch){
        const edge=ramp(.15,.75,dirLight)*1.4+(env.aboveWater(rec.x,rec.z)<3.5?.9:0)+ramp(.15,.7,sl.grade)*.6
        if(edge>.35)treeCandidates.push({...rec,score:edge,speciesId:treeMatch.speciesId,variant:treeMatch.variant})
        continue
      }
      const solid=env.nearSolid(rec.x,rec.z,isFern?.85:1.05)
      // Salience = how much rigid instancing visibly breaks at this site
      const score=ramp(.18,.75,sl.grade)*1.2+ramp(.05,.45,solid.rise)*1.5+ramp(.08,.35,dirLight)*.6+(solid.kind==='wood'?.55:0)
      if(score<.22)continue
      ;(isFern?fernCandidates:shrubCandidates).push({...rec,score,slope:sl.grade,solidRise:solid.rise})
    }
  }
  fernCandidates.sort((a,b)=>b.score-a.score||(a.key<b.key?-1:1))
  shrubCandidates.sort((a,b)=>b.score-a.score||(a.key<b.key?-1:1))
  treeCandidates.sort((a,b)=>b.score-a.score||(a.key<b.key?-1:1))

  // Candidate deadwood polypore & cushion moss sites on 3D logs, stumps, roots & boulders
  const nurseCandidates=[]
  if(maxNurse>0&&cfg.nurseShare!==0&&(hasPolypore||hasCushionMoss)){
    const step=2.1
    for(let gx=Math.floor(limits[0]/step);gx*step<limits[2];gx++){
      for(let gz=Math.floor(limits[1]/step);gz*step<limits[3];gz++){
        const id='nurse/'+gx+'/'+gz
        const r=random(source.scene.world.seed??883,id)
        const x=(gx+r(.1,.9))*step,z=(gz+r(.1,.9))*step
        if(x<limits[0]+1.5||x>limits[2]-1.5||z<limits[1]+1.5||z>limits[3]-1.5)continue
        if(env.trailClearance(x,z)<.38||env.aboveWater(x,z)<.18)continue
        const hit={},g0=env.ground(x,z),s0=env.surface(x,z,hit),rise=s0-g0
        if(rise<.05||hit.kind==='ground')continue
        const nSurf=env.surfaceNormal(x,z)
        const hab=env.habitatAt(x,z)
        // Polypores colonize vertical/sloped faces of dead wood; cushion moss hugs tops of logs & mossy stones
        const wantsPolypore=hit.kind==='wood'&&nSurf.y<.86&&r()<.62
        const kind=wantsPolypore?(hasPolypore?'polypore':null):(hasCushionMoss?'cushionmoss':null)
        if(!kind)continue
        const score=rise*(hit.kind==='wood'?1.8:1.1)*(.4+.6*hab.moisture)
        nurseCandidates.push({key:instanceKey(id),id,x,z,kind,score})
      }
    }
    nurseCandidates.sort((a,b)=>b.score-a.score||(a.id<b.id?-1:1))
  }

  // Candidate surface-hugging creeper sites on steep banks, boulder seams & logs.
  const creeperCandidates=[]
  if((!alien&&hasSalal&&hasCane)||(alien&&hasStipe&&hasWax)){
    const step=2.6
    for(let gx=Math.floor(limits[0]/step);gx*step<limits[2];gx++){
      for(let gz=Math.floor(limits[1]/step);gz*step<limits[3];gz++){
        const id='creeper/'+gx+'/'+gz
        const r=random(source.scene.world.seed??731,id)
        const x=(gx+r(.15,.85))*step,z=(gz+r(.15,.85))*step
        if(x<limits[0]+1.5||x>limits[2]-1.5||z<limits[1]+1.5||z>limits[3]-1.5)continue
        if(env.trailClearance(x,z)<.42||env.aboveWater(x,z)<.22)continue
        const sl=env.slope(x,z),solid=env.nearSolid(x,z,.85),hab=env.habitatAt(x,z)
        if(sl.grade>1.25)continue
        const bankScore=ramp(.24,.82,sl.grade)*1.25
        const solidScore=ramp(.06,.48,solid.rise)*(solid.kind==='wood'?1.75:1.25)
        const moistureFactor=.35+.65*hab.moisture
        const score=(bankScore+solidScore)*moistureFactor
        if(score<.32)continue
        creeperCandidates.push({key:instanceKey(id),id,x,z,score,slope:sl.grade,solidKind:solid.kind})
      }
    }
    creeperCandidates.sort((a,b)=>b.score-a.score||(a.id<b.id?-1:1))
  }

  const byteLimit=Math.floor(maxMeshMiB*1048576)
  const hasExtendedTrees=treeCandidates.length>0
  const hasNurse=nurseCandidates.length>0
  const shareTree=cfg.treeShare??(hasExtendedTrees?.24:0)
  const shareNurse=cfg.nurseShare??(hasNurse?.10:0)
  const remain=1-shareTree-shareNurse
  const shareFern=cfg.fernShare??(alien?0:.28*remain)
  const shareShrub=cfg.shrubShare??(alien?0:.32*remain)
  const shareCreeper=cfg.creeperShare??(alien?1:.40*remain)
  let usedBytes=0
  const promoted=new Set()
  const buckets=new Map()
  function addParts(modelParts,classLimit=byteLimit,classUsed={bytes:0}){
    const cost=surfaceCost(Object.values(modelParts))
    if(usedBytes+cost>byteLimit||classUsed.bytes+cost>classLimit)return false
    usedBytes+=cost
    classUsed.bytes+=cost
    for(const [mat,s] of Object.entries(modelParts)){
      if(!s.i.length)continue
      if(!buckets.has(mat))buckets.set(mat,[])
      const {lo,hi}=surfaceBounds(s)
      buckets.get(mat).push({surface:s,lo,hi,cost:s.i.length/3})
    }
    return true
  }

  const report={
    trees:{candidates:treeCandidates.length,grown:0,pruned:0},
    nurse:{candidates:nurseCandidates.length,grown:0,polypore:0,cushionmoss:0},
    ferns:{candidates:fernCandidates.length,grown:0,fronds:0,deflected:0,cascaded:0},
    shrubs:{candidates:shrubCandidates.length,grown:0,canes:0,leaves:0,avoided:0},
    creepers:{candidates:creeperCandidates.length,grown:0,runners:0,leaves:0,onSolid:0}
  }

  const heroLeafForms=new Map()
  const treeUsed={bytes:0},treeLimit=Math.floor(byteLimit*shareTree)
  for(const site of treeCandidates.slice(0,maxTrees)){
    const sp=SPECIES[site.speciesId]
    const primary=ATLAS_GROUPS[sp?.atlas?.[0]]
    let treeForms=null
    if(primary&&(primary.traceGrid||sp?.compound==='trifoliate')){
      const grid=primary.traceGrid??2
      const cacheKey=`${primary.file}:${grid}`
      if(!heroLeafForms.has(cacheKey)){
        heroLeafForms.set(cacheKey,await traceBlades(join(root,primary.file),grid))
      }
      treeForms=heroLeafForms.get(cacheKey)
    }
    const parts={}
    const res=growInSituHeroTree(site,env,parts,treeForms)
    if(!addParts(parts,treeLimit,treeUsed))break
    promoted.add(site.key)
    report.trees.grown++
    report.trees.pruned+=res.pruned
  }

  const prototypes=new Map()
  const nurseUsed={bytes:0},nurseLimit=Math.floor(byteLimit*shareNurse)
  for(const site of nurseCandidates.slice(0,maxNurse)){
    const remaining=Math.min(byteLimit-usedBytes,nurseLimit-nurseUsed.bytes)
    if(remaining<=0)break
    const parts={}
    const res=growInSituNurseFlora(site,env,parts,prototypes,remaining)
    if(!res.verts||!addParts(parts,nurseLimit,nurseUsed))continue
    report.nurse.grown++
    report.nurse[res.kind]++
  }

  const fernUsed={bytes:0},fernLimit=Math.floor(byteLimit*shareFern)+(treeLimit-treeUsed.bytes)+(nurseLimit-nurseUsed.bytes)
  for(const site of fernCandidates.slice(0,maxFern)){
    const parts={cane:new Surface('cane'),fern:new Surface('fern')}
    const res=growInSituFern(site,env,swordSpan,parts)
    if(!addParts(parts,fernLimit,fernUsed))break
    promoted.add(site.key)
    report.ferns.grown++
    report.ferns.fronds+=res.fronds
    report.ferns.deflected+=res.deflected
    report.ferns.cascaded+=res.cascaded
  }

  const shrubUsed={bytes:0},shrubLimit=Math.floor(byteLimit*shareShrub)+(fernLimit-fernUsed.bytes)
  for(const site of shrubCandidates.slice(0,maxShrub)){
    const parts={cane:new Surface('cane'),salal:new Surface('salal')}
    const res=growInSituShrub(site,env,leafForms,parts)
    if(!addParts(parts,shrubLimit,shrubUsed))break
    promoted.add(site.key)
    report.shrubs.grown++
    report.shrubs.canes+=res.canes
    report.shrubs.leaves+=res.leaves
    report.shrubs.avoided+=res.avoided
  }

  const creeperUsed={bytes:0},creeperLimit=byteLimit-usedBytes
  for(const site of creeperCandidates.slice(0,maxCreeper)){
    const parts=alien?{stipe:new Surface('stipe'),wax:new Surface('wax')}:{cane:new Surface('cane'),salal:new Surface('salal')}
    const res=growInSituCreeper(site,env,leafForms,parts,alien)
    if(!addParts(parts,creeperLimit,creeperUsed))break
    report.creepers.grown++
    report.creepers.runners+=res.runners
    report.creepers.leaves+=res.leaves
    report.creepers.onSolid+=res.onSolid
  }

  // Retire promoted ferns/shrubs/trees cleanly from the instanced plants.bin banks.
  const compacted=retirePromoted(draws,bank,promoted)
  if(compacted.retired){
    writeFileSync(bankPath,compacted.bytes)
    draws.splice(0,draws.length,...compacted.draws)
  }

  const emitted=emitSpatialBatches({entries:buckets,dir,floor,saveMesh,material,alien,maxBatches})
  draws.push(...emitted.draws)

  return {
    ...report,
    retiredInstances:compacted.retired,
    batches:emitted.stats.batches,
    triangles:emitted.stats.triangles,
    vertices:emitted.stats.vertices,
    meshBytes:emitted.stats.bytes,
    budgetBytes:byteLimit
  }
}
