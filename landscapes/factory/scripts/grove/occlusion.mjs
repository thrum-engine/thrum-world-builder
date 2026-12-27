// Close contact for the static-ground fallback. Draw in world space with a
// border so plants influence adjacent texture pages too. The full runtime
// supplies the wider canopy and drift fields independently of this pass.
import {fallenBlade} from './drape.mjs'
import {clamp} from './math.mjs'
import {rimShade} from './contact-rim.mjs'
import {layoutFor} from './layout.mjs'
import {wallBodies} from './foundation.mjs'
import {printPlant} from './plant-contact.mjs'
import {distanceTo} from '../world/habitat.mjs'
const footprints={
  maple:[.57,.71],willow:[.46,.65],tuft:[.131,.155],glass:[.216,.48],fern:[.198,.61],salal:[.244,.51],
  sorrel:[.121,.42],flower:[.13,.53],litter:[.101,.34],
  stump:[.626,.77],column:[1.21,.86],rock:[1.43,.88]
}
export function localContact(source,side,gutter=0,plants){
  const [x0,z0,x1,z1]=source.scene.patch
  const dx=(side-2*gutter)/(x1-x0),dz=(side-2*gutter)/(z1-z0)
  const data=new Float32Array(side*side).fill(1)
  function spot(x,z,metres,opacity){
    const u=(x-x0)*dx+gutter-.5,v=(z-z0)*dz+gutter-.5
    const a=Math.max(1.05,metres*dx),b=Math.max(1.05,metres*dz)
    if(u+a<0||v+b<0||u-a>=side||v-b>=side)return
    const area=Math.min(1,dx*dz*metres*metres)
    const il=Math.max(Math.ceil(u-a),0),ir=Math.min(Math.floor(u+a),side-1)
    for(let j=Math.max(Math.ceil(v-b),0);j<=Math.min(v+b,side-1);j++){
      const tall=(j-v)**2/(b*b)
      for(let i=il;i<=ir;i++){
        const d=(i-u)**2/(a*a)+tall
        if(d>1)continue
        const k=i+j*side
        data[k]=Math.max(.26,data[k]*(1-area*opacity*(1-d)**2))
      }
    }
  }
  for(const {l,t,r,b,points} of source.patchContacts??[]){
    if(l>x1+2||r<x0-2||t>z1+2||b<z0-2)continue
    for(const [x,z,radius,shade] of points)spot(x,z,radius,shade)
  }
  // Cast from the same world-space root scaffold as the ground-fitted
  // bark. Step in metres so two neighbouring contact plates agree.
  for(const {x,y,z,radius,trails} of source.rootTraces??[]){
    if(x<x0-9||x>x1+9||z<z0-9||z>z1+9)continue
    for(const line of trails)for(let k=1;k<line.length-1;k++){
      const [u,h,v]=line[k-1],du=line[k][0]-u,dv=line[k][2]-v
      const visible=y==null||!source.ground?1:clamp((h+y-source.ground(x+u,z+v))/.034)
      if(!visible)continue
      const t=k/(line.length-1),span=radius*(.779-.604*t)
      const n=Math.max(1,Math.ceil(Math.hypot(du,dv)/span))
      for(let j=0;j<n;j++){
        const f=(j+.5)/n
        spot(x+u+f*du,z+v+f*dv,span,.48*(1-t*t)*visible)
      }
    }
  }
  const spans=new Map()
  for(const p of source.instances){
    const {x,z,asset,scale:[s],yaw}=p
    if(x<x0-12||x>x1+12||z<z0-12||z>z1+12)continue
    const e=source.registry[asset]
    if(e.canopy){spot(x,z,s*e.radius*2.82,.74);continue}
    if(e.bole){
      const count=Math.ceil(e.bole.length/e.bole.radius)
      for(let k=0;k<=count;k++){
        const off=(k/count-.5)*e.bole.length*s
        spot(x+Math.cos(yaw)*off,z-Math.sin(yaw)*off,s*e.bole.radius*1.7,.54)
      }
      continue
    }
    if(e.twig){
      const wood=source.settled?.get(p.key)??p
      const [a,b]=e.twig.ends,c=Math.cos(wood.yaw)*wood.scale[0],d=-Math.sin(wood.yaw)*wood.scale[0]
      // Thin, tapering contact along the measured span of the wood.
      const count=Math.ceil((b-a)/.044)
      for(let j=0;j<count;j++){
        const f=(j+.5)/count,u=a+(b-a)*f
        spot(x+u*c,z+u*d,(.077-.04*f)*s,.48-.17*f)
      }
      continue
    }
    if(fallenBlade(asset)&&source.models){
      // A curled blade extends to one side of the petiole. Its contact
      // follows the measured midrib so a different yaw moves the shadow.
      if(!spans.has(asset)){
        const part=source.models[e.levels[0].name].parts.find(v=>v.material===fallenBlade(asset))
        const a=part.attributes.POSITION
        let u=0,v=0
        for(let i=0;i<a.length;i+=3){u+=a[i];v+=a[i+2]}
        spans.set(asset,[u*3/a.length,v*3/a.length])
      }
      const {x:ox,z:oz,yaw:angle}=source.settled?.get(p.key)??p
      const [u,v]=spans.get(asset),c=Math.cos(angle),d=Math.sin(angle)
      const dx=c*u*s+d*v*p.scale[2],dz=c*v*p.scale[2]-d*u*s
      const extent=asset==='litter-2'?.53*s:s
      spot(ox+dx*.42,oz+dz*.42,.105*extent,.58)
      spot(ox+dx*1.21,oz+dz*1.21,.118*extent,.68)
      spot(ox+dx*2.15,oz+dz*2.15,.087*extent,.54)
      continue
    }
    const plant=plants?.get(asset)
    if(plant){
      printPlant(data,side,dx,dz,(x-x0)*dx+gutter-.5,(z-z0)*dz+gutter-.5,p,plant)
      continue
    }
    const contact=footprints[asset.split('-')[0]]
    if(contact){
      if(source.rims?.has(p.key)){
        // Keep only broad shelter here. The crevice follows the solid.
        spot(x,z,contact[0]*s,.42)
        spot(x,z,2.38*s,.137)
        continue
      }
      const exposed=source.scarp&&asset.startsWith('column-')
      spot(x,z,contact[0]*s,contact[1]*(exposed?.53:1))
      if(asset.startsWith('rock')&&s>.04)spot(x,z,2.38*s,.244)
      // Water and ash collect in the scallops where each individual
      // pillar enters the soil. Use its actual footprint in the final yaw.
      if(!exposed&&asset.startsWith('column-')&&e.foot?.length){
        const c=Math.cos(yaw),d=Math.sin(yaw)
        const points=e.foot.filter(([u,,v])=>Math.hypot(u,v)>.57)
        for(const [u,,v] of points){
          spot(x+(c*u+d*v)*s,z+(c*v-d*u)*s,.42*s,.24)
        }
      }
      if(asset.startsWith('tuft')&&e.foot?.length){
        const c=Math.cos(yaw),d=Math.sin(yaw)
        // A clump owns one contact budget. Several tillers in the same
        // footprint must not compound into a black spot. The broad sky
        // term is already accounted for by the terrain survey.
        const opacity=1-.625**(1/e.foot.length)
        for(const [u,,v] of e.foot)spot(x+(c*u+d*v)*s,z+(c*v-d*u)*s,.068*s,opacity)
      }
    }
  }
  // Continuous penumbra in metres, with an open threshold. Take the
  // closest surface at corners so crossing walls do not double the shade.
  if(source.scene.embeds){
    const design=layoutFor(source.scene.world)
    for(const f of design.lines)if(!f.wall)for(const {center:[x,z]} of f.posts){
      const reach=f.radius+.41
      const a=Math.max(0,Math.floor((x-reach-x0)*dx+gutter)),b=Math.min(side,Math.ceil((x+reach-x0)*dx+gutter))
      const c=Math.max(0,Math.floor((z-reach-z0)*dz+gutter)),d=Math.min(side,Math.ceil((z+reach-z0)*dz+gutter))
      for(let j=c;j<d;j++)for(let i=a;i<b;i++){
        const u=x0+(i+.5-gutter)/dx,v=z0+(j+.5-gutter)/dz
        const gap=Math.max(0,Math.hypot(u-x,v-z)-f.radius*.55)
        data[i+j*side]*=1-.5*Math.exp(-gap*13)
      }
    }
    function strip(x,z,reach,walls){
      if(x+reach<x0-1||x-reach>x1+1||z+reach<z0-1||z-reach>z1+1)return
      const a=Math.max(0,Math.floor((x-reach-x0)*dx+gutter)),b=Math.min(side,Math.ceil((x+reach-x0)*dx+gutter))
      const c=Math.max(0,Math.floor((z-reach-z0)*dz+gutter)),d=Math.min(side,Math.ceil((z+reach-z0)*dz+gutter))
      for(let j=c;j<d;j++)for(let i=a;i<b;i++){
        const u=x0+(i+.5-gutter)/dx,v=z0+(j+.5-gutter)/dz
        let gap=1
        for(const wall of walls)gap=Math.min(gap,distanceTo(wall,u,v))
        data[i+j*side]*=1-.48*Math.exp(-Math.max(0,gap)*9.4)
      }
    }
    for(const f of design.embeds)strip(...f.center,f.reach,wallBodies(f))
    for(const f of design.lines)if(f.wall)for(const p of f.bodies){
      const {x,z,endX,endZ,radius}=p
      strip((x+endX)/2,(z+endZ)/2,Math.hypot(endX-x,endZ-z)/2+radius+.5,[{...p,radius:radius*.43}])
    }
  }
  if(source.rims?.size){
    const shade=rimShade(source.rims.values(),source.scene.patch,side,gutter)
    for(let i=0;i<data.length;i++)data[i]=Math.max(.145,data[i]*(1-shade[i]))
  }
  return data
}
export function continuousCover(p,x,z,out){
  const {meta:{origin:[x0,z0],step,nx,nz},surface}=p
  const u=clamp((x-x0)/step,0,nx-1),v=clamp((z-z0)/step,0,nz-1)
  const i=Math.min(Math.floor(u),nx-2),j=Math.min(Math.floor(v),nz-2)
  const f=u-i,g=v-j,k=4*(i+j*nx),d=4*nx
  for(let a=0;a<4;a++){
    out[a]=(1-g)*((1-f)*surface[k+a]+f*surface[k+4+a])+g*((1-f)*surface[k+d+a]+f*surface[k+d+4+a])
  }
  return out
}

