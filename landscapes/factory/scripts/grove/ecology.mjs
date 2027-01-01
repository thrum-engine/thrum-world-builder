import {trapping} from './formation.mjs'
import {landSurvey} from './land.mjs'
import {clamp,ramp,noise,mix} from './math.mjs'
import {SPECIES} from './species-registry.mjs'
import assert from 'node:assert/strict'

// The sowing pass owns a disc for each competing crown. A subsequent
// surface fit can use spare room without shifting a neighbour's claim.
export function crownRadius(kind,variant){
  switch(kind){
    case 'willow':return .388
    case 'fern':return variant===5?.134:variant===4?.188:.237
    case 'salal':return .32
    case 'flower':return .129
    case 'glass':return variant>=3?.129:.253
    default:
      if(Object.hasOwn(SPECIES,kind))return SPECIES[kind].crownRadius
      throw Error('Missing crown radius for '+kind)
  }
}

// Steepest-descent drainage. One unit of rain per sample. Count pending
// upstream cells so a long valley needs neither recursion nor a global sort.
// Flats and pits retain water. This is a relative habitat signal, not the
// engine's hydraulic solution or a source of river heights.
export function drainage(h,nx,nz,routing=false){
  const n=nx*nz
  assert.equal(h.length,n)
  const pending=new Uint8Array(n),outlet=new Int32Array(n).fill(-1)
  const flow=new Uint32Array(n).fill(1),queue=new Int32Array(n)
  let count=0,sinks=0,total=0
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const p=j*nx+i,z=h[p]
    let best=0,next=-1
    for(let b=-1;b<=1;b++)for(let a=-1;a<=1;a++){
      if(a+i<0||a+i>=nx||b+j<0||b+j>=nz||!(a||b))continue
      const k=p+b*nx+a,grade=(z-h[k])*(a&&b?Math.SQRT1_2:1)
      if(grade>best){best=grade;next=k}
    }
    if(next>=0){pending[next]++;outlet[p]=next}
  }
  for(let p=0;p<n;p++)if(!pending[p])queue[count++]=p
  for(let i=0;i<count;i++){
    const p=queue[i],q=outlet[p]
    if(q<0){sinks++;total+=flow[p];continue}
    flow[q]+=flow[p]
    if(!--pending[q])queue[count++]=q
  }
  assert.equal(count,n);assert.equal(total,n)
  return routing?{flow,sinks,order:queue,outlet}:{flow,sinks}
}

// A coarse physical context shared by the forest, its lower storeys and
// the soil. All four channels are continuous across work rectangles.
// Each can be inspected later at a rejected or surviving candidate.
export function habitat(spec,world,data,rocks=[],plates){
  const {h,nx,nz,rows}=data,{step,origin:[ax,az]}=world.grid
  const {moisture=0,cover=1,sun=188}=spec.climate||{}
  const direction=sun*Math.PI/180
  const X=Math.sin(direction),Z=-Math.cos(direction)
  const pockets=trapping(rocks,world.grid,data)
  const {fields}=data
  const {flow,sinks}=fields?{flow:fields.flow,sinks:data.sinks}:drainage(h,nx,nz)
  const buffer=new Uint8Array(h.length*4)
  const shade=new Float32Array(h.length),woody=new Float32Array(h.length)
  const moistureAt=new Float32Array(h.length),lightAt=new Float32Array(h.length)
  let closed=false
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const p=j*nx+i,x=ax+i*step,z=az+j*step
    const l=h[p-(i>0?1:0)],r=h[p+(i+1<nx?1:0)]
    const a=h[p-(j>0?nx:0)],b=h[p+(j+1<nz?nx:0)]
    const face=((l-r)*X+(a-b)*Z)/(2*step)
    const hollow=clamp((l+r+a+b-4*h[p])/(2*step),-.6,.6)
    const sunlit=fields?.insolation[p]??clamp((.835+.6*face)/Math.hypot(1,(l-r)/(2*step),(a-b)/(2*step)))
    const water=1-ramp(.17,2.38,h[p]-rows[j].stage)
    const seeps=ramp(.72,5.1,Math.log(flow[p]))
    const patch=noise(x*.067,z*.079,spec.seed+100)
    const wet=.262+moisture+.14*pockets[p]+.34*water+.313*seeps+.34*(patch-.5)+.28*hollow+.125*(1-sunlit)
    const soil=fields?.wetness[p]
    lightAt[p]=sunlit
    moistureAt[p]=clamp(fields?wet+.44*(soil-.38)-.18*fields.bedrock_exposure[p]:wet)
  }
  function deposit(field,x,z,radius,value){
    const u=(x-ax)/step,v=(z-az)/step,w=Math.max(1.05,radius/step)
    for(let j=Math.max(0,Math.ceil(v-w));j<nz&&j<=v+w;j++)
      for(let i=Math.max(0,Math.ceil(u-w));i<nx&&i<=u+w;i++){
        const d=((i-u)**2+(j-v)**2)/(w*w)
        if(d<1)field[j*nx+i]+=value*(1-d)**2
      }
  }
  function nurse(p,entry){
    assert(!closed)
    const {x,z,scale:[s],yaw}=p
    if(entry.canopy){
      const size=entry.reach*s
      const age=ramp(1,14,entry.height*s)
      const live=entry.role==='snag'?.06:1
      // Integrate an overhead crown and its offset projection toward shade.
      deposit(shade,x,z,size*1.25,live*cover*mix(.49,1.52,age))
      deposit(shade,x-X*size*.61,z-Z*size*.61,size*1.56,live*cover*.59)
      deposit(woody,x,z,size*1.66,mix(.26,.77,age))
    }else if(entry.bole){
      for(let j=-4;j<=4;j++){
        const off=j*.125*entry.bole.length*s
        deposit(woody,x+off*Math.cos(yaw),z-off*Math.sin(yaw),1.51*s,.63)
      }
    }else if(p.asset.startsWith('maple')){
      const size=s*[.84,1.56,1.73,2.13][Number(p.asset.split('-')[1])]
      deposit(shade,x,z,size,.84*cover)
      deposit(woody,x,z,size*1.14,.47)
    }else if(SPECIES[p.asset.split('-')[0]]?.layer==='tree'){
      const sp=SPECIES[p.asset.split('-')[0]]
      const size=s*(entry.reach??sp.crownRadius)
      deposit(shade,x,z,size*1.15,(sp.archetype==='conifer'?1.08:.82)*cover)
      deposit(woody,x,z,size*1.35,.54)
    }else if(p.asset.startsWith('stump'))deposit(woody,x,z,1.95*s,1.1)
    else if(p.asset.startsWith('column')||p.asset.startsWith('rock')&&s>.61){
      deposit(shade,x-X*s,z-Z*s,2.58*s,p.asset.startsWith('column')?.97:.38)
    }
  }
  // Resolve a layer before the next inherits its light and litter.
  function resolve(){
    assert(!closed)
    for(let i=0;i<h.length;i++){
      const over=1-Math.exp(-shade[i]),food=1-Math.exp(-woody[i])
      const wet=clamp(moistureAt[i]+.13*over+.111*food)
      const sun=lightAt[i]*(1-.91*over)
      buffer[i*4]=Math.round(255*wet)
      buffer[i*4+1]=Math.round(255*sun)
      buffer[i*4+2]=Math.round(255*over)
      buffer[i*4+3]=Math.round(255*food)
    }
  }
  function close(){resolve();closed=true}
  function at(x,z,channel){
    const u=clamp((x-ax)/step,0,nx-1),v=clamp((z-az)/step,0,nz-1)
    const i=Math.min(nx-2,Math.floor(u)),j=Math.min(nz-2,Math.floor(v)),p=i+j*nx
    const a=4*p+channel,b=a+4*nx
    return mix(mix(buffer[a],buffer[a+4],u-i),mix(buffer[b],buffer[b+4],u-i),v-j)/255
  }
  const land=landSurvey(spec,world,data,moistureAt,rocks,pockets,plates)
  return {nurse,resolve,close,at,buffer,land,meta:{nx,nz,step,origin:[ax,az],channels:['moisture','sunlight','canopy shelter','organic debris'],sinks}}
}

