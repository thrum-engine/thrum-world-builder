// Small receiving-game example. Generate a separate survey file first.
// Grove gets raw elevations exactly as it would from another tool.
import {mkdirSync,writeFileSync,existsSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {family,json,sha,save} from './files.mjs'
import {noise,ramp} from './math.mjs'

export function heights({width,length,origin:[ax,az]},seed){
  const nx=width+1,nz=length+1
  const h=new Float32Array(nx*nz)
  for(let i=0;i<nx;i++)for(let j=0;j<nz;j++){
    const x=i+ax,z=j+az
    const n=(radius,k=0)=>noise(x/radius,z/radius,seed+k)-.5
    const ridge=x*.26+z*.74+8*n(29,13)
    const bluff=1-Math.abs(2*n(45,5))
    const crags=12*ramp(18,65,Math.abs(ridge))*bluff
    const wall=9*ramp(6,14,Math.abs(x+13*n(26,11))-23)
    h[i+nx*j]=-6+.085*x-.041*z+crags+wall+14*n(39)+3.6*n(13,2)+1.4*n(6,4)+.44*n(2,7)
  }
  return h
}
export function ridgeGame(root,{engine='godot',name='Windward',seed=7028}={}){
  const dir=join(root,'windward')
  assert(!existsSync(join(root,'grove.json'))&&!existsSync(dir),'Choose a fresh game folder or merge the example deliberately')
  assert(['godot','thrum','preview'].includes(engine)&&Number.isSafeInteger(seed))
  mkdirSync(dir,{recursive:true})
  const grid={origin:[-80,-96],width:160,length:160,step:1}
  const bytes=Buffer.from(heights(grid,seed).buffer)
  writeFileSync(join(dir,'saddle.f32'),bytes)
  const survey={grid,seed,views:[
    {name:'Saddle',x:1.75,z:13,yaw:-18,pitch:-2,height:1.68},
    {name:'Ledge',x:39,z:8,yaw:-66,pitch:-16,height:1.68},
    {name:'Scrub',x:-5,z:-12,yaw:14,pitch:-32,height:1.45},
    {name:'North',x:12,z:-66,yaw:155,pitch:-4,height:1.68},
    {name:'Aerial',x:43,z:51,yaw:-27,pitch:-36,height:55}
  ]}
  const habitat={id:'ridge',name:'Windward Saddle',terrain:'survey.json',surface:{file:'saddle.f32',sha256:sha(bytes)},
    seed:seed+7357,canopyBrief:'windswept.json',understory:{tuft:[0,1,2],rock:[0,2,3,5],windthrow:[1,3],flower:[1],litter:[1,2]},
    forest:{density:.41,maturity:.62,spacing:6.16},
    floor:{density:{tuft:14.89,rock:27,litter:1.72,flower:1.34,windthrow:.0037}},
    patch:[-10,-4,10,16],ground:{resolution:4,drift:.95,outcrops:2.17,relief:1,cell:32},
    climate:{moisture:-.16,cover:.91,sun:235},
    sky:{azimuth:-53,altitude:27,light:[1,.8,.58],horizon:[.7,.67,.67],upper:[.168,.329,.618],
      water:[.028,.051,.056],mist:[.294,.317,.428],air:.0034}}
  save(join(dir,'survey.json'),survey)
  save(join(dir,'habitat.json'),habitat)
  save(join(dir,'windswept.json'),json(join(family,'recipes','windswept.json')))
  save(join(root,'grove.json'),{schema:1,game:name,engine,
    intent:'Free traversal on an exposed saddle. Keep the existing dry terrain and favour wind damaged trees.',
    worlds:{ridge:'windward/habitat.json'},
    player:{eyeHeight:1.68,radius:.29,walkMps:1.71,sprintMps:5.82,stepHeight:.24,wadingDepth:0},
    delivery:{terrainSamplesPerMetre:4,qualityCellMetres:16,maxInstances:8192,maxPlacementKiB:512,maxShapes:256,
      devices:{mac:{meshMiB:64,textureMiB:48,uploadMiBPerFrame:6}}}})
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv[2],'Usage: ridge.mjs <new game folder> [godot|thrum|preview]')
  ridgeGame(resolve(process.argv[2]),{engine:process.argv[3]})
}
