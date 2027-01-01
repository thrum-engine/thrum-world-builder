// What skin costs on the graphics card, asked of the card itself, pass by pass. Works on any page with a stage: the playground, or the skin page.
//   const {gauge}=await import('/lab/skin/gauge.js'); await gauge({part:play.stage.others.skin,stage:play.stage,frame:()=>play.advance(1/60),holder:play.cost,cases:{now(){}}})
// Every number is "tenth percentile / middle" in milliseconds. The first is what is left when nobody else is using the machine.

// Hidden tabs get their timers slowed down to one a second; messages are not. The card's answers do wait for those timers, so they are collected at the end.
const breath=()=>new Promise(r=>{const c=new MessageChannel();c.port1.onmessage=()=>{c.port1.close();r()};c.port2.postMessage(0)})

export async function gauge({part,stage,frame,holder,cases,rounds=16,frames=3,limit=35000}){
  const R=stage.renderer,gl=R.getContext(),ext=gl.getExtension('EXT_disjoint_timer_query_webgl2'),px=new Uint8Array(4),wait=()=>gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px),pending=[],G={}
  if(!ext)return {fault:'this browser does not tell what the graphics card spends'}
  const {step,awake}=part,render=R.render,picture=stage.render,start=performance.now(),script=[]
  let key='',on=false,mine=false,split=false
  const timed=(name,f)=>{
    if(!on)return f()
    const q=gl.createQuery()
    gl.beginQuery(ext.TIME_ELAPSED_EXT,q)
    try{return f()}finally{gl.endQuery(ext.TIME_ELAPSED_EXT);pending.push([key+' '+name,q])}
  }
  const drain=async()=>{
    for(const t=performance.now();pending.length&&performance.now()-t<15000;){
      for(let i=pending.length-1;i>=0;i--){
        const [k,q]=pending[i]
        if(!gl.getQueryParameter(q,gl.QUERY_RESULT_AVAILABLE))continue
        ;(G[k]??=[]).push(gl.getQueryParameter(q,gl.QUERY_RESULT)/1e6)
        gl.deleteQuery(q);pending.splice(i,1)
      }
      await new Promise(r=>setTimeout(r,30))
    }
  }
  if(holder){holder.hold=true;wait();for(const q of holder.waiting)gl.deleteQuery(q);holder.waiting.length=0;holder.open=holder.close=()=>{}} // the playground's own timer steps aside
  stage.render=()=>timed('picture',()=>picture.call(stage))
  R.render=function(scene,eye){
    if(!mine||!split)return render.call(R,scene,eye)
    const to=R.getRenderTarget(),name=scene.userData.pass??stage.body.material.customProgramCacheKey?.().match(/^skin-(\w+)/)?.[1]??'shadow'
    return timed(`  ${name} ${to?.width}px`,()=>render.call(R,scene,eye))
  }
  part.awake=true
  part.step=(...a)=>{
    mine=true
    const t=performance.now()
    try{return split?step(...a):timed('maps',()=>step(...a))}finally{mine=false;if(on&&!split)script.push(performance.now()-t)}
  }
  try{
    for(let r=0;r<rounds&&performance.now()-start<limit;r++)for(const k in cases){
      split=k.startsWith('split')
      const undo=cases[k](part,stage)
      frame();wait();key=k;on=true
      for(let i=0;i<frames;i++)frame()
      on=false;undo?.();wait()
      await breath()
    }
  }finally{part.step=step;part.awake=awake;R.render=render;stage.render=picture;if(holder){delete holder.open;delete holder.close;holder.hold=false}}
  await drain()
  const at=(l,q)=>+l[Math.floor(q*(l.length-1))].toFixed(2),out={}
  for(const k in G){const l=G[k].sort((a,b)=>a-b);out[k]=`${at(l,.1)} / ${at(l,.5)}`}
  script.sort((a,b)=>a-b)
  return {pixels:`${R.domElement.width}x${R.domElement.height}`,...out,'script of maps':script.length?`${at(script,.1)} / ${at(script,.5)}`:null,rounds:Math.round(Object.values(G)[0]?.length/frames)}
}
