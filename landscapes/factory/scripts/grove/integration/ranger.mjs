// The browser game owns input, steering, the lens and its simulation clock.
// It imports a dynamically selected package mounted below the game's site.
import {openWorld} from '/levels/field-station/world.js'
const canvas=document.getElementById('viewport')
const tick=1/60
const nextFrame=()=>new Promise(resolve=>requestAnimationFrame(resolve))

async function begin(){
  const world=await openWorld(canvas)
  const {ground}=world
  const [x,,z]=world.opening.eye
  let foot=ground.support(x,z)
  if(!foot)throw Error('Missing opening')
  const start=[...foot]
  const pin=world.id==='river-bend'?[26,16]:[x-8,z-12]
  let steps=0,contacts=0,metres=0,frame=0
  // Do not advance play until the camera and local ground detail settle.
  function move(){
    steps++
    const [x,,z]=foot
    const heading=Math.atan2(pin[1]-z,pin[0]-x),ds=ground.walkMps*tick
    for(const bias of [0,.46,-.46,.93,-.93,1.44,-1.44]){
      const next=ground.advance(foot,ds*Math.cos(heading+bias),ds*Math.sin(heading+bias))
      if(next){
        metres+=Math.hypot(next[0]-x,next[2]-z)
        contacts++
        foot=next
        break
      }
    }
  }
  async function draw(){
    const eye=[foot[0],foot[1]+ground.eyeHeight,foot[2]]
    const aim=[pin[0],eye[1]+.38,pin[1]]
    world.camera(eye,aim,63)
    const timeout=performance.now()+15000
    while(!world.frame(1000*tick*(++frame))){
      frame--
      if(performance.now()>timeout)throw Error('No frame slot')
      await nextFrame()
    }
    await nextFrame()
    return {eye,aim}
  }
  const game={
    async advance(target){
      let lens
      if(!frame)for(let i=0;i<16;i++)lens=await draw()
      while(steps<target){move();lens=await draw()}
      await nextFrame()
      const s=world.status()
      return {id:world.id,renderer:'Thrum WebGPU',browserAdapter:s.adapter,
        width:canvas.width,height:canvas.height,start,foot:[...foot],steps,contacts,metres,pin,lens,
        eye:s.eye,at:s.at,fov:s.fov,draw:s.draw,water:s.water,cover:s.cover,
        presented:s.presented,ready:s.ready,capacity:s.wasmCapacity,sceneTime:s.elapsed}
    },
    async checkSites(points){
      // A game owns each encounter. On this deliberately short host test
      // run a second observer across the published area to check admission
      // on arrival and eviction when the last visitor leaves.
      if(points.area!==world.area||points.world!==world.id)throw Error('Stale encounter publication')
      const [l,t,r,b]=ground.bounds
      const width=r-l,height=b-t
      const interest=[[foot[0],foot[2]],[(l+r)/2,(t+b)/2]]
      const radius=.51*Math.hypot(width,height)
      const inWorld=s=>s.x>=l&&s.x<r&&s.z>=t&&s.z<b
      const arrived=await points.update(interest,radius)
      const here=arrived.arrive.filter(s=>inWorld(s)&&(!s.access||
        [s.access.from,s.access.target].every(([x,,z])=>inWorld({x,z}))))
      let maxGroundError=0,maxWaterError=0
      const waterVisits=[]
      const rejected=[]
      for(const s of here){
        const to=ground.support(s.x,s.z)
        if(!to){rejected.push(s.id);continue}
        maxGroundError=Math.max(maxGroundError,Math.abs(to[1]-s.y))
        if(s.access){
          const {from:[u,h,v],target:[x,y,z],depth}=s.access
          const at=ground.support(u,v),d=ground.waterDepth(x,z)
          if(!at||!(d>0)||ground.waterDepth(u,v)>0||ground.waterDepth(s.x,s.z)>0||
             !ground.advance(at,s.x-u,s.z-v)||!ground.advance(to,u-s.x,v-s.z)){
            rejected.push(s.id);continue
          }
          maxGroundError=Math.max(maxGroundError,Math.abs(at[1]-h))
          maxWaterError=Math.max(maxWaterError,Math.abs(d-depth),Math.abs(y-ground.height(x,z)-d))
          waterVisits.push(s.id)
        }
      }
      const repeat=await points.update(interest,radius)
      const gone=await points.update([],radius)
      const loaded=await points.update(interest,radius)
      const keys=sites=>sites.map(s=>s.id).sort().join(',')
      if(keys(loaded.arrive)!==keys(gone.leave)||keys(arrived.arrive)!==keys(loaded.arrive))throw Error('Site identities changed')
      return {world:points.world,layer:points.id,area:points.area,appeared:here.length,
        accepted:here.length-rejected.length,rejected,duplicate:repeat.arrive.length,
        cells:loaded.cells,reloaded:loaded.arrive.length,maxGroundError,maxWaterError,waterVisits}
    },
    verify(){
      const [x,z]=ground.bounds
      return {startup:world.startup,eyeHeight:ground.eyeHeight,
        rejectsOutside:ground.support(x-1,z)===undefined&&ground.height(x,z-1)===undefined,
        rejectsLargeMove:ground.advance(foot,1000,0)===undefined,
        rejectsNaN:ground.advance(foot,NaN,0)===undefined,
        wet:ground.waterDepth(foot[0],foot[2]),height:ground.height(foot[0],foot[2]),
        obstacles:ground.obstacles.length}
    },
    close(){
      world.close();world.close()
      try{world.frame(9999)}catch{return true}
      return false
    }
  }
  return game
}
globalThis.fieldStation=begin()

