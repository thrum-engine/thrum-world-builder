// Loads what the other studies deliver, one at a time, and keeps a fault in one of them from reaching the rest of the page.

const ALL=['motion','skin','eyes','mouth','softbody','clothing','hair','living','presence','speech','expressions']
// Order inside a frame. What moves the face and jaw runs before the bones are posed, the rest after.
const EARLY=['speech','presence','expressions','mouth','motion'],LATE=['softbody','clothing','hair','eyes','living','skin']
const files=import.meta.glob(['./skin.js','./eyes.js','./mouth.js','./softbody.js','./clothing.js','./hair.js','./living.js','./motion.js','./presence.js','./speech.js','./expressions.js','./faults.js'])
export const TOPICS=ALL.filter(t=>files[`./${t}.js`]) // a study that has not written its file yet is not missed
const PLACES=['scene','actor','body'],EMPTY='part of the data for its shapes is missing'
const LONGEST=90000 // a busy machine needs most of a minute; a part that gives up leaves her with blank eyes
const SLOW=40,PATIENCE=60 // a step this many milliseconds long, for this many frames, is switched off
// Data that is not there, or not enough for every vertex: WebGL then leaves the whole mesh out of the picture without a word.
const instanced=a=>a.isInstancedBufferAttribute||a.data?.isInstancedInterleavedBuffer
const hollow=g=>Object.entries({...g?.attributes,index:g?.index}).filter(([k,a])=>a&&!a.isGLBufferAttribute&&(!(a.array??a.data?.array)||k!=='index'&&!instanced(a)&&a.count<(g.attributes.position?.count??0))).map(([k])=>k)

export class Features{
  constructor(tell){this.tell=tell;this.list=new Map();this.shaderFaults=[];this.said=[];this.frame=0;this.whose=new WeakMap();this.marks=new Map()}

  // A shader that does not compile takes the whole body out of the picture without a word. check() deals with each; `said` keeps them all for scripts.
  listen(renderer){
    renderer.debug.onShaderError=(gl,program,vs,fs)=>{
      let log=gl.getProgramInfoLog(program)??'unknown fault',line=null
      for(const s of [vs,fs]){const e=(gl.getShaderInfoLog(s)??'').split('\n').find(l=>/ERROR/.test(l));if(e){log=e.trim();line=gl.getShaderSource(s).split('\n')[+(e.match(/ERROR: \d+:(\d+)/)?.[1]??0)-1];break}}
      this.shaderFaults.push({log,program,line,by:this.stage?.shaders.by(null)??null})
      this.said.push(log+(line?' | '+line.trim().slice(0,160):''))
      console.error('shader fault',log,line??'')
    }
  }

  // state: missing, waiting, loading, on, off, broken
  async open(stage,topics,{complete=false}={}){
    this.stage=stage
    this.record(stage)
    for(const t of topics)this.list.set(t,{topic:t,state:files[`./${t}.js`]?'waiting':'missing',step:0,load:0,gpu:null,note:''})
    this.tell()
    const here=topics.filter(t=>files[`./${t}.js`])
    for(const t of here)files[`./${t}.js`]().catch(()=>{}) // all code at once; a fault is reported when its turn comes
    // Each one changes the skin's shader. They go in together, at most every second and a half.
    stage.shaders.hold()
    const apply=setInterval(()=>{stage.shaders.release();stage.shaders.hold()},1500)
    // Let the next module start after six seconds, but keep the handles of
    // slow modules. A mesh may be in the scene before its pose callback exists.
    const pending=[]
    try{
      for(const t of here){
        if(this.stage!==stage)break
        const job=this.attach(t)
        pending.push(job)
        let timer
        try{await Promise.race([job,new Promise(r=>{timer=setTimeout(r,6000)})])}
        finally{clearTimeout(timer)}
      }
    }finally{
      clearInterval(apply)
      stage.shaders.release()
    }
    if(complete)await Promise.all(pending)
  }

  async attach(topic){
    const {stage}=this,f=this.list.get(topic)
    if(f.state==='on'||f.state==='loading')return
    const turn=f.turn=(f.turn??0)+1
    Object.assign(f,{state:'loading',note:'',slow:0,since:this.frame})
    this.tell()
    const start=performance.now()
    let part=null
    try{
      const module=await files[`./${topic}.js`]()
      if(typeof module.attach!=='function')throw new Error('it has no attach(stage)')
      const coming=Promise.resolve(module.attach(stage))
      const longest=module.longest??LONGEST // a part whose shaders some cards build slowly may ask for more time
      part=await Promise.race([coming,new Promise((_,no)=>setTimeout(()=>no(new Error(`it did not finish loading in ${longest/1000} seconds`)),longest))]).catch(e=>{coming.then(p=>p?.dispose?.(),()=>{});throw e})??{}
      if(this.stage!==stage){part.dispose?.();return} // the visitor has moved on to someone else
      if(f.turn!==turn){if(!f.part&&f.state!=='loading'){try{part.dispose?.()}catch{}this.sweep(f)}return} // it was found faulty before it had finished
      if(this.empty(topic))throw new Error(EMPTY)
    }catch(e){
      if(this.stage===stage&&f.turn===turn)this.fault(f,e)
      return
    }
    Object.assign(f,{part,state:'on',load:performance.now()-start,step:0,since:this.frame})
    stage.others[topic]=part
    for(const r of part.replaces??[])stage.replaced.add(r)
    if(part.replaces?.includes('suit'))stage.uniforms.suit.value=0
    this.tell()
  }

  detach(topic,state='off'){
    const {stage}=this,f=this.list.get(topic),{part}=f
    f.part=null
    f.state=state
    delete stage.others[topic]
    if(part){
      for(const r of part.replaces??[]){let shared=false;for(const o of this.list.values())if(o.part?.replaces?.includes(r))shared=true;if(!shared)stage.replaced.delete(r)}
      if(part.replaces?.includes('suit'))stage.uniforms.suit.value=1
      try{part.dispose?.()}catch(e){console.error(`${topic} did not clean up`,e)}
    }
    this.sweep(f)
    this.tell()
  }

  fault(f,e){
    // A shape with its data missing throws in whoever draws it first, which is often somebody else.
    const cause=e?.message===EMPTY?null:[...this.list.values()].find(o=>o!==f&&this.empty(o.topic))
    if(cause)return this.fault(cause,new Error(EMPTY))
    console.error(`${f.topic} failed`,e)
    this.stop(f,'broken')
    // A plain Error was written for the visitor. Anything else is a slip in the code, and says so.
    const text=String(e?.message??e).split('\n')[0].slice(0,180),slip=e instanceof Error&&e.constructor!==Error
    Object.assign(f,{state:'broken',note:slip?`there is a mistake in its code or its data (${text}).`:text})
    f.plain=slip||/^its shader/.test(text)?'There is a mistake in it.':text[0].toUpperCase()+text.slice(1).replace(/[.\s]*$/,'.')
    this.tell()
  }

  // Off the page, whatever it was doing.
  stop(f,state='off'){
    if(f.part)return this.detach(f.topic,state)
    f.turn=(f.turn??0)+1
    f.state=state
    this.sweep(f)
  }

  // Notes who puts what into the picture or onto the body's geometry, at the moment it is put there.
  record(stage){
    const {whose,marks}=this,who=()=>{const l=[...this.list.values()].filter(f=>f.state==='loading');return stage.shaders.by(null)??(l.length===1?l[0].topic:null)}
    for(const k of PLACES){const o=stage[k],add=o.add;o.add=(...c)=>{const by=who();if(by){this.fresh=true;for(const x of c)if(!x.userData?.stage)whose.set(x,by)}return add.apply(o,c)}}
    const G=stage.body.geometry,put=G.setAttribute
    marks.clear()
    G.setAttribute=(k,a)=>{const by=G.attributes[k]&&!marks.has(k)?null:who();if(by){this.fresh=true;marks.set(k,by)}return put.call(G,k,a)}
  }
  things(topic){return PLACES.flatMap(k=>this.stage[k].children.filter(c=>this.whose.get(c)===topic))}
  empty(topic){
    let found=hollow(this.stage.body.geometry).some(k=>this.marks.get(k)===topic)
    for(const o of this.things(topic))o.traverse(c=>{found||=hollow(c.geometry).length>0})
    return found
  }

  // Take away whatever a feature left behind, whether it failed or was only switched off.
  sweep(f){
    const {stage}=this
    stage.unlayer(f.topic)
    stage.relist()
    stage.shaders.drop(f.topic)
    stage.undeform(f.topic)
    for(const c of this.things(f.topic))c.parent.remove(c)
    for(const [k,by] of this.marks)if(by===f.topic){stage.body.geometry.deleteAttribute(k);this.marks.delete(k)}
    // Whatever broke, nobody is left undressed.
    if(!this.list.get('clothing')?.part&&!stage.replaced.has('suit'))stage.uniforms.suit.value=1
  }

  // Watches one frame's draws for a program. It may be used in a scene of a feature's own, so looking through the stage is not enough.
  watch(program){
    const r=this.stage.renderer,draw=r.renderBufferDirect,seen={material:null,object:null,stop(){r.renderBufferDirect=draw}}
    r.renderBufferDirect=function(camera,scene,geometry,material,object,group){
      if(!seen.material&&r.properties.get(material).currentProgram?.program===program){seen.material=material;seen.object=object}
      draw.call(r,camera,scene,geometry,material,object,group)
    }
    return seen
  }
  ownerOf(object){for(let o=object;o&&o!==this.stage.body;o=o.parent)if(this.whose.has(o))return this.list.get(this.whose.get(o));return null}

  // A picture that throws while it is drawn would be the end of the page. Features go, the latest first, until it can be drawn. The one
  // whose going helped is to blame, and the others start again.
  draw(render){
    for(const f of this.list.values()){
      if(f.state!=='on'||!f.part?.beforeDraw)continue
      try{f.part.beforeDraw()}catch(e){this.fault(f,e)}
    }
    try{return render()}catch(e){
      const {shaders}=this.stage,on=[...this.list.values()].filter(f=>f.part||f.state==='loading').sort((a,b)=>b.since-a.since),cause=on.find(f=>this.empty(f.topic)),gone=[]
      if(cause)return this.fault(cause,new Error(EMPTY))
      for(const f of on){
        this.stop(f)
        if(shaders.held){shaders.release();shaders.hold()}
        try{render()}catch{gone.push(f);continue}
        this.fault(f,e)
        for(const g of gone)this.attach(g.topic)
        return
      }
      throw e
    }
  }

  // Shaders that do not compile show themselves only once they are drawn, and only once each. One is dealt with in every frame.
  // Whoever wrote the faulty line is to blame, or else the owner of what is drawn, or else who was drawing (a feature may make pictures of its
  // own that never reach the page), or else whoever came last.
  check(){
    this.frame++
    if(this.fresh){this.fresh=false;const f=[...this.list.values()].find(f=>f.part&&this.empty(f.topic));if(f)this.fault(f,new Error(EMPTY))}
    const Q=this.shaderFaults,by=f=>this.list.get(this.stage.shaders.whose(f.line))
    if(!Q.length)return
    // A copy of a line may fail before its author's own does, so those with a known author go first, and the others wait a frame.
    const fault=Q.find(f=>by(f)?.part)??Q[0],author=by(fault),done=f=>{Q.splice(Q.indexOf(fault),1);if(f)this.fault(f,new Error('its shader does not compile: '+fault.log))}
    if(author?.part||author?.state==='loading')return done(author)
    if(!fault.seen){fault.seen=this.watch(fault.program);return}
    const {material,object,stop}=fault.seen
    stop()
    if(author&&material&&!(this.frame-material.userData.again<90)){material.userData.again=this.frame;material.needsUpdate=true;return done()} // copied from somebody already gone: build it again without them
    if(author&&!material)return done() // nobody draws it any more
    const on=[...this.list.values()].filter(f=>f.part),last=on.sort((a,b)=>b.since-a.since)[0]
    const drew=this.list.get(fault.by)
    if(!this.ownerOf(object)&&drew)return done(drew.part||drew.state==='loading'?drew:null)
    done(this.ownerOf(object)??(last&&this.frame-last.since<30?last:on.find(f=>f.topic===this.stage.shaders.latest)??last))
  }

  run(topics,dt,t){
    for(const topic of topics){
      const f=this.list.get(topic)
      if(f?.state!=='on'||!f.part.step)continue
      const s=performance.now()
      try{f.part.step(dt,t)}catch(e){this.fault(f,e);continue}
      const ms=performance.now()-s
      f.step+=(ms-f.step)*.06
      f.slow=ms>SLOW?f.slow+1:0
      if(f.slow>PATIENCE){const cost=Math.round(f.step);this.detach(topic);f.note=`Switched off: it took ${cost} ms of every frame.`;f.plain=`It took ${cost} milliseconds of every frame.`;this.tell()}
    }
  }
  early(dt,t){this.run(this.list.has('faults')?[...EARLY,'faults']:EARLY,dt,t)}
  late(dt,t){this.run(LATE,dt,t)}

  // Which surface is nearest under the pointer: the skin at this distance, or something a feature put there.
  touched(ray,skin=Infinity){
    let best=skin,topic=skin<Infinity?'body':null
    for(const f of this.list.values()){
      if(f.state!=='on'||!f.part.touch)continue
      let d=null
      try{d=f.part.touch(ray)}catch(e){this.fault(f,e)}
      if(typeof d==='number'&&d>0&&d<best){best=d;topic=f.topic}
    }
    return {topic,distance:best}
  }

  close(){this.shaderFaults.forEach(f=>f.seen?.stop());this.shaderFaults.length=0;for(const f of this.list.values())if(f.part)this.detach(f.topic);this.stage=null;this.list.clear()}
}
