// Bake regional ground colour on the existing terrain. Each material is
// sampled in metres, across the rock face as well as over its top. The
// fixed map is shared by the apron and the outer rangeline at every LOD.
import {join} from 'node:path'
import sharp from 'sharp'
import {clamp,ramp,mix,noise} from './math.mjs'
import {requireValue} from './problems.mjs'
import {mountainChart,paintFaces,padChart} from './mountain-chart.mjs'
import {chartBeds} from './fracture.mjs'

const sat=n=>Math.max(0,Math.min(255,Math.round(n)))
const inside=(n,a,b)=>Number.isFinite(n)&&n>=a&&n<=b
const fail=(ok,name,value,limit,message)=>requireValue(ok,message,'UPLANDS','projection/uplands'+name,value,limit,message)
function keys(q,allowed,path){
  fail(q&&typeof q==='object'&&!Array.isArray(q),path,null,allowed,'Supply an object with terrain controls.')
  for(const name of Object.keys(q))fail(allowed.includes(name),path+'/'+name,name,allowed,'Use a listed terrain control.')
}
export function controls(options,world){
  keys(options,['side','snow','turf','bands','rock','weathering'], '')
  const {side=1536,turf=.68,snow,bands=world.transects?.beds?.strength??0,rock=.56,weathering=0}=options
  fail([512,1024,1536,2048].includes(side),'/side',side,[512,1024,1536,2048],'Choose a chart size for the device budget.')
  for(const [name,value] of Object.entries({turf,bands,rock,weathering}))
    fail(inside(value,0,1),'/'+name,value,[0,1],'Use a value between zero and one.')
  if(snow!==undefined){
    keys(snow,['line','fade','hold'],'/snow')
    const {line,fade=18,hold=.56}=snow
    fail(Number.isFinite(line),'/snow/line',line,null,'Supply the snowline in world metres.')
    fail(inside(fade,1,2048),'/snow/fade',fade,[1,2048],'Use a positive snow transition in metres.')
    fail(inside(hold,.1,1),'/snow/hold',hold,[.1,1],'Use a minimum upward normal between 0.1 and 1.')
  }
  return {side,snow,turf,bands,rock,weathering}
}

// Compare opposite horizon angles in the delivered survey at three
// scales. A tilted plane cancels. A recessed seam retains more snow and
// stain than a bare spine at the same elevation and slope. The last few
// metres fade back to neutral before the outer ridges start.
export function shelterField({width,length,origin:[x0,z0]},h){
  const nx=width+1
  fail(h?.length===nx*(length+1),'/weathering',h?.length,nx*(length+1),'Bake weathering on the whole one metre survey.')
  const field=new Float32Array(h.length)
  function shelter(k,r){
    let curve=0
    for(const dir of [1,nx,nx-1,nx+1]){
      const delta=dir*r,m=dir>1&&dir!==nx?r*Math.SQRT2:r
      curve+=Math.atan((h[k+delta]-h[k])/m)+Math.atan((h[k-delta]-h[k])/m)
    }
    return curve*.25
  }
  for(let j=1;j<length;j++)for(let i=1;i<width;i++){
    const k=j*nx+i,d=Math.min(i,j,width-i,length-j)
    const shape=.45*shelter(k,1)+.47*shelter(k,Math.min(d,4))+.32*shelter(k,Math.min(d,12))
    field[k]=ramp(0,8,d)*clamp(shape,-1,1)
  }
  return (x,z)=>{
    const u=x-x0,v=z-z0
    if(u<=0||v<=0||u>=width||v>=length)return 0
    const i=Math.floor(u),j=Math.floor(v),k=i+nx*j,fx=u-i,fz=v-j
    return mix(mix(field[k],field[k+1],fx),mix(field[k+nx],field[k+nx+1],fx),fz)
  }
}

// The soil material caps even pure white at its dark multiplier. Allow
// snow to reflect more light on both sides of the weld. Remap bare ground
// in linear space so its product with the new tint stays the same.
export function snowLight(tint,amount){
  if(!amount)return {tint}
  const decode=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4
  const encode=x=>x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055
  const next=[.84,.875,.94,1].map((n,i)=>mix(tint[i],Math.max(n,tint[i]),amount))
  const bare=[0,1,2].map(i=>Uint8Array.from({length:256},(_,x)=>
    sat(255*encode(decode(x/255)*tint[i]/next[i]))))
  const expose=(rgb,k,frost)=>{
    for(let i=0;i<3;i++){
      const v=rgb[k+i]
      rgb[k+i]=sat(mix(bare[i][v],v,frost))
    }
  }
  return {tint:next,expose}
}

const edge=512,mask=edge-1
const offset=(x,y)=>(Math.floor(x*edge)&mask)+(Math.floor(y*edge)&mask)*edge
const texture=(kit,role)=>sharp(join(kit,role+'.jpg')).removeAlpha().resize(edge,edge).raw().toBuffer()
export function uplandPaint(world,options,{gneiss,duff,moss,gravel},heights){
  const {snow,turf,bands,rock,weathering=0}=options
  const shelter=weathering?shelterField(world.grid,heights):null
  const {line=0,fade=18,hold=.56}=snow??{}
  const {interval,strike,dip,above}=chartBeds(world)
  const {seed,river}=world
  const angle=strike*Math.PI/180,tan=Math.tan(dip*Math.PI/180)
  const sx=Math.sin(angle)*tan,sz=-Math.cos(angle)*tan
  // The normals point out of the land. Protected swales retain soil and
  // late snow, while steep spines show the actual stone in the kit.
  return (rgb,k,x,y,z,nx,up,nz,weight=1)=>{
    const a=.838*x+.545*z,b=.838*z-.545*x
    const cloud=noise(a*.046,b*.046,seed+941)-.5
    const patch=noise(a*.183,b*.197,seed+942)-.5
    const fresh=noise(x*.81,z*.81,seed+943)-.5
    const grain=cloud+.61*patch+.31*fresh
    const pocket=shelter?weathering*shelter(x,z):0
    const loose=up+.23*grain
    const slab=1-ramp(.47+.25*rock,.971,loose)
    const wet=river.enabled===false?0:1-ramp(.17,1.22,y+river.fall*z-(river.datum??0)+.56*grain)
    const green=turf*ramp(.68,.982,loose+.12*cloud)
    const stone=3*offset(.21*x-.05*a,.197*z+.04*a)
    const cliff=3*offset(.143*z+.026*y,.207*y-.012*z)
    const face=3*offset(.167*x-.011*y,.214*y+.026*x)
    const chip=3*offset(.079*a+.019*grain,.102*y+.023*b)
    const root=3*offset(.183*a,.183*b),soil=3*offset(.27*x-.29*z,.27*z+.29*x)
    const axis=nx*nx/(nx*nx+nz*nz+.00001)
    let frost=0
    if(snow){
      const drift=grain+.4*(noise(a*.088,b*.039,seed+703)-.5)-.24*nz
      const depth=ramp(-.53,.61,(y-line)/fade+.99*drift+.94*pocket)
      const grip=ramp(hold-.1,hold+.28,up+.27*drift+.39*pocket)
      frost=ramp(.122,.772,depth*grip)
      if(weathering)frost=mix(frost,ramp(.29,.62,depth*grip)*ramp(.06,.32,up),weathering)
    }
    const strength=bands*ramp(above,above+interval*1.3,y)*ramp(.16,.76,slab)
    let band=0,cap=0,cut=0
    if(strength>0){
      const level=(y-x*sx-z*sz)/interval
      const shift=weathering?.47*(noise(.55*level,.022*a,seed+704)-.5)+.095*patch:0
      const phase=level+.14*cloud+.053*patch+.023*fresh+weathering*shift
      const f=phase-Math.floor(phase)
      const part=noise(phase*1.63,.022*(a+b),seed+101)-.5
      const fleck=noise(phase*7.41,.054*a,seed+112)-.5
      cut=(1-ramp(.022,.126,Math.abs(f-.31)))*(.73+.46*patch)
      cap=ramp(.61,.72,f)*ramp(.91,.762,f)*(.84+.51*part)
      band=(.38*part+.115*fleck+.117*cap-.32*cut)*strength
      if(weathering){
        const vein=noise(.144*level,.016*(a+b),seed+284)-.5
        const show=ramp(.17,.79,noise(phase*1.83,.061*a-.033*b,seed+357)+.43*patch+.23*pocket)
        const shade=.47*vein+.22*part+.14*fleck+show*(.17*cap-.29*cut)
        band=mix(band,shade*strength,weathering)
      }
    }
    const light=1+.192*grain+.112*patch+.047*fresh
    for(let f=0;f<3;f++){
      const ground=mix(duff[soil+f],moss[root+f],green)
      const floor=mix(ground*light,gravel[root+f]*.822,wet)
      const wall=mix(gneiss[face+f],gneiss[cliff+f],axis)
      const rockFace=mix(wall,gneiss[stone+f],up*up)
      const base=mix(rockFace,gneiss[chip+f],.36)
      const stain=(f-1)*strength*(.061*cap-.14*cut+.17*cloud)
      const mineral=base*(.934+.19*grain+band+stain-.31*pocket)
      const bed=mix(floor*1.31,mineral,slab)
      const white=(232+7*f)*(1+.08*patch+.044*fresh+.043*cloud-.115*pocket)
      rgb[k+f]=sat(mix(rgb[k+f],mix(bed,white,frost),weight))
    }
    return frost*weight
  }
}

// Blend the edge of the detailed walkable tiles into the same material
// field. Derivatives use the same metre span as the near geology bake.
export function transition(bounds,paint,settings){
  const [l,t,r,b]=bounds
  const {snow}=settings
  return (rgb,k,x,y,z,dx,dz,grade,wear)=>{
    const distance=Math.min(x-l,r-x,z-t,b-z)
    const seam=1-ramp(.3,8,distance)
    const frost=snow?ramp(snow.line-(snow.fade??18)*1.6,snow.line,y):0
    // At a cliff the near and far material must agree even if the rock
    // has no bands. Foreshortened pages otherwise stretch a soil colour
    // all the way up the near part of an exposed face.
    const face=clamp(Math.max(ramp(.62,1.45,grade),frost))*(1-wear)
    const weight=Math.max(seam,face)
    if(weight<=0)return 0
    const inv=1/Math.sqrt(dx*dx+.68*.68+dz*dz)
    return paint(rgb,k,x,y,z,-dx*inv,.68*inv,-dz*inv,weight)
  }
}

export async function uplands({world,kit,outer,range,bounds,dir,normals,options,heights,tint=[1,1,1,1]}){
  const settings=controls(options,world)
  fail(!!outer,'',null,'apron','Use an apron for a continuous uplands map.')
  const {side}=settings
  const roles=['gneiss','duff','moss','gravel']
  const maps=await Promise.all(roles.map(role=>texture(kit,role)))
  const light=snowLight(tint,settings.snow&&settings.weathering)
  const paint=uplandPaint(world,settings,Object.fromEntries(roles.map((name,i)=>[name,maps[i]])),heights)
  const chart=mountainChart(world.grid,outer,range,side)
  const rgb=Buffer.alloc(side*side*3),mask=new Uint8Array(side*side)
  let snow=0
  function deposit(k,x,y,z,nx,up,nz){
    const frost=paint(rgb,k,x,y,z,nx,up,nz)
    if(frost>.5)snow++
    light.expose?.(rgb,k,frost)
  }
  const shade=(positions,indices,uv)=>paintFaces({positions,indices,uv,normals:normals(positions,indices)},side,mask,deposit)
  const apron=shade(outer.positions,outer.indices,chart.apron)
  const ridges=shade(range.pos,range.indices,chart.ridges)
  padChart(rgb,mask,side)
  await sharp(rgb,{raw:{width:side,height:side,channels:3}})
    .jpeg({quality:95,chromaSubsampling:'4:4:4'}).toFile(join(dir,'uplands.jpg'))
  return {stats:{side,apron,ridges,snow},chart,blend:transition(bounds,paint,settings),bands:settings.bands,light}
}
