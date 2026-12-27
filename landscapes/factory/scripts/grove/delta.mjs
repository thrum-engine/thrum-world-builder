// Closed-loop example in a game-owned folder. The circuit, vehicle limits
// and height source are independently editable. Nothing in the builder
// knows which corner holds a jump, how many jumps exist or which bank is wet.
import {mkdirSync,writeFileSync,existsSync} from 'node:fs'
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {save,sha} from './files.mjs'
import {noise,ramp} from './math.mjs'

export function reservoir({width,length,origin:[ax,az]},seed){
  const nx=width+1,nz=length+1,h=new Float32Array(nx*nz)
  for(let i=0;i<nx;i++)for(let j=0;j<nz;j++){
    const x=i+ax,z=j+az
    const f=(r,k=0)=>noise(x/r,z/r,seed+k)-.5
    const bench=ramp(80,158,z+29*f(54,2))
    const fold=1-Math.abs(2*f(51,7))
    const escarpment=ramp(-16,77,x+42*f(98,3)-.19*z)
    const peaks=escarpment*(24+41*fold)*(1-ramp(53,195,z))*ramp(-241,-137,z+17*f(36,9))
    const lake=Math.hypot((x+120)/109,(z+73)/136)+.14*f(59,2)+.087*f(13,1)
    const cliffs=ramp(.96,1.35,lake)
    const rise=ramp(.67,1.2,lake)
    const fen=ramp(-114,-187,z+39*f(88,2))*ramp(149,90,x)
    const scree=ramp(200,254,Math.abs(x))+ramp(245,286,Math.abs(z))
    const grain=15*f(39)+3.6*f(14,2)+1.4*f(6,4)+.44*f(2,7)
    const ridges=12*cliffs*fold+23*scree
    const channel=-5+rise*8+(ridges+grain)*(.2+.8*cliffs)
    const bog=.3+4*f(44)+2*f(11)+.63*f(4)
    h[i+nx*j]=channel*(1-fen)+bog*fen+peaks+bench*(13+5*f(75,7))+scree*19
  }
  return h
}
export function delta(){
  const handling={topMps:36,minMps:18,lateralMps2:18,accelMps2:9,brakeMps2:13,
    gravityMps2:10.4,recoveryMps2:28,width:3.3,maxGrade:.31,clearance:1.55}
  const course={schema:1,width:12,verge:3.2,points:[
    {id:'spillway',x:-146,z:176,y:28,radius:55,run:'falls'},
    {id:'skerries',x:-146,z:-151,y:0,radius:71,run:'lake'},
    {id:'reeds',x:-39,z:-232,y:0,radius:53,run:'marsh'},
    {id:'limestone',x:98,z:-210,y:0,radius:51,run:'cave'},
    {id:'fault',x:181,z:-98,y:9,radius:49,run:'tunnel'},
    {id:'lift',x:109,z:36,y:21,radius:51,run:'viaduct'},
    {id:'traders',x:166,z:180,y:28,radius:63,run:'city'},
    {id:'quay',x:53,z:225,y:28,radius:64,run:'city'},
    {id:'gates',x:-38,z:206,y:28,radius:59,run:'city'}
  ],jumps:[{from:'spillway',offset:69,rampM:25,degrees:6.4,speedMps:32}],
    districts:[{id:'quays',bounds:[-232,129,223,277],spacing:26,density:.81,height:[30,117]}],
    landmarks:[{id:'lighthouse',x:-70,z:157,width:16,height:154,yaw:.29,style:'beacon'}]}
  return {handling,course}
}
export function deltaGame(root,{seed=38207}={}){
  const dir=join(root,'circuit')
  assert(!existsSync(join(root,'grove.json'))&&!existsSync(dir),'Choose a game without a Grove profile or merge the example deliberately')
  const {handling,course}=delta()
  const grid={origin:[-256,-288],width:512,length:576,step:1}
  const bytes=Buffer.from(reservoir(grid,seed).buffer)
  const survey={grid,seed,views:[
    {name:'Plateau',x:56,z:152,yaw:25,pitch:-4,height:1.68},
    {name:'Basin',x:-92,z:89,yaw:-34,pitch:-18,height:41},
    {name:'Inlet',x:-53,z:-158,yaw:-140,pitch:-8,height:2.4}
  ],river:{width:159,depth:5,fall:0,course:[[-288,-51],[-211,-82],[-140,-126],[77,-120],[288,-154]]}}
  const habitat={id:'delta',name:'Delta Circuit',terrain:'reservoir.json',surface:{file:'survey.f32',sha256:sha(bytes)},
    course:'course.json',seed:seed+909,canopy:'fir',variants:[0,2,3,4,5],
    understory:{tuft:[0,1,2],rock:[1,3,5],willow:[0,1,3],maple:[0,1,2],litter:[1,2]},
    forest:{density:.77,maturity:.64,spacing:6.47},
    floor:{density:{tuft:8.1,rock:9,litter:.74,willow:.96,maple:.04}},
    patch:[-156,48,-136,68],ground:{resolution:2,drift:.95,outcrops:1.18,relief:1,cell:32},
    climate:{moisture:.15,cover:1,sun:235},
    sky:{valleyFog:.23,azimuth:-62,altitude:21,light:[1,.8,.58],horizon:[1,.47,.246],upper:[.138,.334,.563],
      water:[.028,.051,.056],mist:[.294,.317,.428],air:.0034}}
  mkdirSync(dir,{recursive:true})
  save(join(dir,'reservoir.json'),survey)
  save(join(dir,'habitat.json'),habitat)
  save(join(dir,'course.json'),course)
  writeFileSync(join(dir,'survey.f32'),bytes)
  save(join(root,'grove.json'),{schema:1,game:'Delta',engine:'godot',
    intent:'Race from a plateau city over a spillway and across a reservoir. Skim the wetlands and climb back through limestone.',
    worlds:{delta:'circuit/habitat.json'},handling,
    player:{eyeHeight:1.61,radius:.28,walkMps:1.71,sprintMps:5.82,stepHeight:.24,wadingDepth:.34},
    delivery:{terrainSamplesPerMetre:2,qualityCellMetres:16,maxInstances:8192,maxPlacementKiB:512,maxShapes:256,
      devices:{mac:{meshMiB:112,textureMiB:64,uploadMiBPerFrame:8}}}})
}
