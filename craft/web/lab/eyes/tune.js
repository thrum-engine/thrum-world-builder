// For trying a change of a shader on the running page, without the minute a reload takes: swaps pieces of its text and compiles it anew.
//   const {recut}=await import('/lab/eyes/tune.js'); recut(beside.stage.others.eyes.balls.map(b=>b.material),[['IRIS=1.42','IRIS=.9']])
// Each call starts from the shader as it was written, so say all swaps every time. An empty list brings the written one back.
export function recut(materials,swaps){
  const missed=new Set(swaps.map(s=>s[0]))
  for(const m of materials){
    const {f,k}=m.userData.uncut??={f:m.onBeforeCompile,k:m.customProgramCacheKey},id=JSON.stringify(swaps)
    m.onBeforeCompile=(s,r)=>{
      f.call(m,s,r)
      for(const [a,b] of swaps)for(const part of ['vertexShader','fragmentShader'])if(s[part].includes(a)){s[part]=s[part].replaceAll(a,b);missed.delete(a)}
    }
    m.customProgramCacheKey=()=>k.call(m)+(swaps.length?id:'')
    m.needsUpdate=true
  }
  return missed // what was found nowhere, once a picture has been drawn
}

// A study's part of the page made anew from its files as they are now, code and data, without loading the page again: await renew(beside,'eyes')
export async function renew(beside,topic,file=topic){ // or from the copies that tools/trial.py makes: 'eyes_try' and 'hair_eyes_try'
  const {features,stage}=beside,f=features.list.get(topic)??{topic,step:0,load:0,gpu:null,note:''}
  features.list.set(topic,f)
  if(f.part)features.detach(topic)
  const module=await import(/* @vite-ignore */`/lab/${file}.js?again=${Date.now()}`)
  Object.assign(f,{state:'loading',turn:(f.turn??0)+1,slow:0,since:features.frame,note:''})
  const part=await module.attach(stage)??{}
  Object.assign(f,{part,state:'on',step:0});stage.others[topic]=part
  for(const r of part.replaces??[])stage.replaced.add(r)
  return part
}

// Everything for a round of comparing, from the console of /lab/beside.html: const b=await (await import('/lab/eyes/tune.js')).bench(beside)
//   await b.two('name')      both eyes and brows beside the sharp face and the head, sent to the receiver as name_face.jpg and name_head.jpg
//   await b.one('left','x')  one eye filling the picture
export async function bench(beside){
  const fresh='?'+Date.now(),M=await import('/lab/eyes/closeup.js'+fresh),Q=await import('/lab/eyes/hairtone.js'+fresh)
  const calm=e=>{e.still=true;Object.assign(e.gaze,{on:true,yaw:0,pitch:0})}
  const still=e=>{e.still=true;e.pupil.size=3},calm3=e=>{calm(e);e.pupil.size=3},ALL=['face','head','hair_front','hair_front_west','hair_front_east'] // pupils take a while to settle, longer than a picture waits
  const b={M,Q,calm,still,calm3,get eyes(){return beside.stage.others.eyes},get balls(){return b.eyes.balls.map(b=>b.material)},get lids(){return [b.eyes.lids.mesh.material]},recut,renew:(t,file)=>renew(beside,t,file),
    async two(name,which=['face','head'],light='Photograph'){const o={};for(const p of which){const c=await M.closeup(beside,p,{wide:112,tall:50,before:calm,light,steps:4,match:true,width:1680});await M.send(c,name+'_'+p);o[p]=c.box.map(v=>+v.toFixed(6)).join(',')}return JSON.stringify(o)},
    async bareBrows(name,which){const m=beside.stage.scene.getObjectByName('Hair brow'),d=beside.stage.others.eyes.lids.uniforms.browDepth.value,had=d.clone();m.visible=false;d.setScalar(0);await this.brows(name,which);m.visible=true;d.copy(had);return name},
    async brows(name,which=['face','head','hair_front']){for(const p of which)await M.send(await M.closeup(beside,p,{wide:130,tall:56,at:[0,16,8],before:calm,light:'Photograph',steps:2,match:true,width:1300}),name+'_'+p);return name},
    async one(at,name,{photo='face',wide=36,tall=20,width=1500,light='Photograph'}={}){return M.send(await M.closeup(beside,photo,{wide,tall,at,light,match:false,width,before:calm,steps:4}),name)},
    // The same places in every portrait, for all the tools that read them. Each call takes the stem of the names, sent to the receiver as <stem>_<place>.jpg.
    get half(){return (b.eyes.forms[0].centre[0]-b.eyes.forms[1].centre[0])/2*1000}, // mm from between the eyes to the middle of one
    async settle(){for(let i=0;i<60;i++){beside.tick(1/60);if(i%10===9)await new Promise(r=>setTimeout(r,60))}},
    async shot(photo,o,name){return M.send(await M.closeup(beside,photo,{light:'Photograph',steps:3,match:true,before:photo.startsWith('hair_front_')?still:calm3,...o}),name)},
    async near3(n,o){const x=b.half;for(const [k,s] of [['west',1],['east',-1]])await b.shot('hair_front_'+k,{wide:46,tall:26,at:[s*(x+4),2,0],width:1000,...o},n+'_'+k)}, // the eye toward the camera
    async far3(n,o){const x=b.half;for(const [k,s] of [['west',-1],['east',1]])await b.shot('hair_front_'+k,{wide:46,tall:26,at:[s*(x+6),2,0],width:1000,...o},n+'_'+k)}, // the one beyond the nose
    async eyeAll(n,o){const x=b.half;for(const p of ALL)for(const [k,s] of [['left',1],['right',-1]])if(!(p==='hair_front_west'&&s<0||p==='hair_front_east'&&s>0))await b.shot(p,{wide:46,tall:26,at:[s*(x+4),2,0],width:1000,...o},n+'_'+p+'_'+k)}, // tools/tones.py
    async side3(n,o){for(const k of ['west','east'])await b.shot('hair_front_'+k,{wide:112,tall:60,at:[0,4,0],steps:4,width:1100,...o},n+'_'+k)},
    async crease(n,o){for(const [k,s] of [['left',1],['right',-1]])await b.shot('face',{wide:26,tall:15,at:[s*(b.half+13),4,2],width:1000,...o},n+'_'+k)},
    async lower(n,o){for(const [k,s] of [['left',1],['right',-1]])await b.shot('face',{wide:34,tall:14,at:[s*(b.half+2),-7,8],width:1100,...o},n+'_'+k)},
    async rims(n,o){const x=b.half;for(const [k,at] of [['a',[x+6,-5,8]],['b',[x-4,-6,8]],['c',[-x-6,-5,8]]])await b.shot('face',{wide:11,tall:6,at,match:false,width:1000,...o},n+'_'+k)},
    async browAll(n,photos=ALL,o){for(const p of photos)for(const [k,s] of [['left',1],['right',-1]])await b.shot(p,{wide:62,tall:27,at:[s*(b.half+1),19,6],steps:2,width:800,...o},n+'_'+p+'_'+k)}, // tools/browrun.py
    async without(what,f){const m=beside.stage.scene.getObjectByName('Hair '+what),d=b.eyes.lids.uniforms.browDepth.value,had=d.clone();m.visible=false;if(what==='brow')d.setScalar(0);try{return await f()}finally{m.visible=true;d.copy(had)}},
    tones:(kind='lash',o={})=>Q.tones(beside,'face',{before:calm,steps:[.005,.02,.04,.08,.16,.32,.64,1.28,2.56,8],kind,...o})}
  return b
}
