import test from 'node:test'
import assert from 'node:assert/strict'
import {target,lens,terrainPass,terrainLight,shadows,propPass} from './survey-render.mjs'
import {paintView} from './blueprint-views.mjs'
import {shot} from './survey-camera.mjs'
import {sample} from './survey.mjs'

const close=(a,b,tol=1e-6)=>assert(Math.abs(a-b)<tol,a+' vs '+b)
function project(camera,x,y,z,light=1){
  const v={}
  camera.place(v,x,y,z,light)
  return v
}
const forward={eye:[0,0,0],at:[0,0,-1],fov:90}

test('the eye, azimuth and vertical lens recover positions in all four quadrants',()=>{
  const screen=target(801,451)
  for(const yaw of [-172,-90,0,32,89,177]){
    for(const pitch of [-83,-36,0,23,85]){
      const pose=shot({name:'observer',x:-100,z:17,height:1.75,yaw,pitch,fov:57},{ground:()=>1459})
      const eye=lens(screen,pose)
      const focus=project(eye,...pose.at)
      close(focus.x,400);close(focus.y,225);close(focus.q,1)
      for(const [x,y,q] of [[121.5,9,.09],[320,270,6],[33,440,.006]]){
        const p=project(eye,...eye.point([],x,y,q))
        close(p.x,x);close(p.y,y);close(p.q,q)
      }
    }
  }
  const eye=lens(screen,forward),p=project(eye,1,1,-2)
  close(p.x,400+451/4)
  close(p.y,225-451/4)
})

test('camera clips crossing triangles at the near plane and accepts either winding',()=>{
  const render=(z,reverse=false)=>{
    const screen=target(113,81),camera=lens(screen,forward)
    const points=[[-.42,-.45,z[0]],[.38,-.46,z[1]],[0,.43,z[2]]].map(p=>project(camera,...p,.63))
    camera.draw(...(reverse?points.reverse():points),8)
    let hit=0
    for(const [k,q] of screen.depth.entries()){
      assert(Number.isFinite(q)&&q>=0&&q<=20)
      if(!q)continue
      hit++
      close(screen.values[k],.63)
      assert.equal(screen.owner[k],8)
    }
    return hit
  }
  assert.equal(render([1,-.01,0]),0)
  for(const z of [[-.5,-.4,.15],[.3,.25,-.9],[-.05,-.8,.2],[-1,-1,-1]]){
    assert(render(z)>200)
    assert.equal(render(z),render(z,true))
  }
})

test('nearest fragments carry perspective-correct brightness and object identity',()=>{
  const screen=target(9,9)
  const vertex=(x,y,q,light)=>({x,y,q,light:q*light})
  const draw=(id,q)=>screen.triangle(vertex(0,0,q,0),vertex(8,0,q*2,.4),vertex(0,8,q*4,1),id)
  draw(5,1);draw(7,3);draw(9,.5)
  const k=2+2*9
  assert.equal(screen.owner[k],7)
  close(screen.depth[k],6)
  close(screen.values[k],.6)
})

test('span clipping agrees with an exhaustive edge test even on a thin oblique rail',()=>{
  const width=67,height=43
  const point=([x,y])=>({x,y,light:.76,q:1})
  const triangles=[
    [[-900,-379],[510,254],[513,254]],[[49,8],[6,35],[35,8]],
    [[9,11],[9,31],[59,31]],[[0,0],[width,height],[width-1,height]],
    [[20,40],[-25000,-25000],[25000,-25000]]]
  for(const rows of triangles)for(const direction of [rows,rows.toReversed()]){
    const [a,b,c]=direction.map(point)
    const {triangle,owner}=target(width,height)
    triangle(a,b,c,3)
    const edge=(p,q,x,y)=>(x-p.x)*(q.y-p.y)-(y-p.y)*(q.x-p.x)
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){
      const e=[edge(a,b,x,y),edge(b,c,x,y),edge(c,a,x,y)]
      const inside=e.every(d=>d>=0)||e.every(d=>d<=0)
      assert.equal(owner[x+width*y],inside?3:0,'wrong coverage at '+[x,y])
    }
  }
})

function patch(datum=0){
  const nx=25,nz=21
  const data={nx,nz,rows:Array.from({length:nz},(_,i)=>({stage:datum+.025*i,path:-4})),
    h:Float32Array.from({length:nx*nz},(_,k)=>{
      const x=k%nx-12,z=Math.floor(k/nx)-10
      return datum+Math.abs(x)*.25-1.25+((x+z)&1)*.25
    })}
  const world={grid:{step:1,origin:[-12,-10],width:24,length:20},trail:{enabled:true,width:1.8},
    features:[{kind:'pad',id:'lookout',center:[8,0],size:[4,4]}]}
  const summary={bounds:[-12,-10,12,10],elevation:[datum-1.25,datum+2],water:{enabled:true}}
  const scene={world,data,summary,models:new Map(),placements:[],light:terrainLight(data)}
  scene.shadow=shadows(scene)
  return scene
}

test('visible ground agrees with the player on the 00–11 diagonal and water follows each row',()=>{
  const scene=patch(-147),screen=target(177,113)
  const camera=lens(screen,{eye:[-2,-142,9],at:[-1,-147,-2],fov:77})
  terrainPass(scene,camera)
  const check=()=>{
    let ground=0,wet=0
    for(const [k,id] of screen.owner.entries())if(id){
      const [x,y,z]=camera.point([],k%screen.width,Math.floor(k/screen.width),screen.depth[k])
      const bed=sample(scene.data,scene.world,x,z)
      if(id===1){close(y,bed,2e-5);ground++}
      else{
        assert.equal(id,2);wet++
        close(y,-147+.025*(z+10),2e-5)
        assert(y>=bed-1e-5)
      }
    }
    return {ground,wet}
  }
  const before=check(),bare=screen.owner.slice()
  assert.equal(before.wet,0)
  terrainPass(scene,camera,true)
  const after=check()
  // The river surface can rise above the distant cut edge of the survey.
  for(const [k,id] of bare.entries())if(id)assert(screen.owner[k])
  assert(after.wet>1000&&after.ground>1000)
})

test('dry views recover the submerged route and the grid follows the world across datums',()=>{
  const render=(datum,wet)=>{
    const scene=patch(datum)
    scene.summary.water.enabled=wet
    const pose={eye:[0,datum+12,9],at:[0,datum,1],fov:70}
    const result=paintView(scene,pose,249,153)
    assert(Object.values(result.counts).reduce((a,b)=>a+b,0)===249*153)
    return result
  }
  const a=render(0,true),b=render(0,false)
  assert(a.counts.water>1000&&b.counts.water===0)
  assert(b.counts.path>a.counts.path&&b.counts.footprint>250)
  assert.deepEqual(b.visible,[])
  const raised=render(4096,true)
  assert.deepEqual(raised.counts,a.counts)
  assert(raised.rgb.equals(a.rgb),'A constant elevation shift changed the light')
})

test('transformed triangles occlude one another and the raised deck casts a shadow away from the sun',()=>{
  const scene=patch()
  const geometry=[{attributes:{POSITION:[-1,0,-1,1,0,-1,1,0,1,-1,0,1]},indices:[0,2,1,0,3,2]}]
  scene.models.set('slab',{geometry})
  for(const y of [2,3])scene.placements.push({id:'slab'+y,asset:'slab',
    cooked:[[0,0,2],[0,1,0],[-1,0,0],[6,y,-5]]})
  const frame=target(101,101),pose={eye:[6,6,-5],at:[6,3,-5.1],fov:75}
  propPass(scene,lens(frame,pose))
  assert.equal(frame.owner[5100],4)
  scene.shadow=shadows(scene)
  assert(scene.shadow(6,3,-5)<.01)
  assert(scene.shadow(6-1/1.46,2,-5+1/1.46)>.99)
  assert(scene.shadow(2,2,-5)<.01)
  const {counts,visible}=paintView(scene,pose,101,101)
  assert(counts.structures>1000)
  assert.deepEqual(visible,[{id:'slab3',pixels:counts.structures}])
})
