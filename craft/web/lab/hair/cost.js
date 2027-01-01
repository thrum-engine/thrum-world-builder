// What hair costs. In the console: await study.cost(). Milliseconds a frame.
//
// Other programs share the machine, so every figure is the fastest of many short runs: disturbance only ever adds time. The picture is drawn
// with hair and without in turn, so that both meet the same disturbance, and the difference is hair's part.

import {rest_ as rest} from './check.js'

const at=(a,q)=>+a.slice().sort((x,y)=>x-y)[Math.floor(q*(a.length-1))].toFixed(2)

export async function cost(study,{shots=['Face','Bust','Full'],rounds=14,runs=6,move='Around'}={}){
  const {stage}=study,R=stage.renderer,gl=R.getContext(),px=new Uint8Array(4),out={pixels:[gl.drawingBufferWidth,gl.drawingBufferHeight]}
  const drawn=()=>gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px)
  const level=stage.wind.level
  study.pause(true);study.turn(move);stage.wind.level=.6
  for(const [shot,go] of Object.entries(Array.isArray(shots)?Object.fromEntries(shots.map(s=>[s,()=>study.shoot(s,false)])):shots)){
    const {hair}=study,{long}=hair,small=Object.values(hair.short.meshes)
    go()
    for(let i=0;i<10;i++)study.advance(1/60)
    drawn()
    const o=out[shot]={}
    // The processor: one step of everything, with the head turning in wind.
    const step=hair.step,took=[]
    hair.step=(...a)=>{const t=performance.now();step(...a);took.push(performance.now()-t)}
    for(let i=0;i<60;i++){study.advance(1/60);if(i%6===5){drawn();await rest()}}
    hair.step=step
    o.processor=at(took,.1);o.processor_usual=at(took,.5)
    // The passes before the picture.
    const t=long.lit,got=new (t.texture.type===1015?Float32Array:Uint16Array)(4),sync=()=>R.readRenderTargetPixels(t,0,0,1,1,got),clock=stage.time??1
    let best=1e9
    for(let i=0;i<rounds;i++){
      long.step(1/60,clock);sync()
      const a=performance.now()
      for(let k=0;k<2*runs;k++)long.step(1/60,clock+k/60)
      sync()
      best=Math.min(best,(performance.now()-a)/runs/2)
      await rest()
    }
    o.passes=+best.toFixed(2)
    // The picture with hair and without.
    const run=()=>{stage.render();drawn();const a=performance.now();for(let k=0;k<runs;k++)stage.render();drawn();return (performance.now()-a)/runs}
    let w=1e9,n=1e9
    for(let i=0;i<rounds;i++){
      long.show(true);small.forEach(m=>{m.visible=true});w=Math.min(w,run())
      long.show(false);small.forEach(m=>{m.visible=false});n=Math.min(n,run())
      await rest()
    }
    long.show(true);small.forEach(m=>{m.visible=true})
    const parts=long.drawn??long.parts,sum=f=>parts.reduce((s,m)=>s+f(m),0)
    Object.assign(o,{picture:+(w-n).toFixed(2),rest_of_picture:+n.toFixed(2),graphics:+(best+w-n).toFixed(2),level:long.level,hairs:sum(m=>m.geometry.instanceCount),corners:sum(m=>m.geometry.instanceCount*m.geometry.attributes.position.count)})
  }
  stage.wind.level=level;study.turn('Still');study.pause(false)
  return out
}
