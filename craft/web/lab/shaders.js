// Several features change the same material's shader. three.js tells programs apart by a key, and skin.js pins that key, so a plain wrap of
// onBeforeCompile is never called once the skin has been drawn. Here every change gets its own mark in the key, can be taken out again,
// and is applied in one fixed order whatever order the features load in.

const ORDER=['suit','deform','touch','softbody','skin','clothing','hair','mouth','eyes','expressions','speech','water']
let serial=0

const MODULES=new Set(['skin','eyes','mouth','softbody','clothing','hair','speech','expressions','faults']),PAGE=new Set(['suit','deform','touch','water'])

export class Shaders{
  constructor(){this.known=new Map();this.latest=null;this.lines=new Map();this.claimed=new Set();this.held=null}

  // While held, changes pile up; release() applies them together, as one compile instead of one for each.
  hold(){this.held??=new Set()}
  release(){const h=this.held;this.held=null;if(h)for(const m of h)m.needsUpdate=true}
  stale(material){this.held?this.held.add(material):material.needsUpdate=true}

  // The module behind a change, whatever name it goes by there: eyes patch the skin as “lids”. Read off the call stack, in the files as written and as built.
  by(topic){
    if(MODULES.has(topic)||PAGE.has(topic))return topic // the page's own changes may be made while a module is attaching, and stay when it goes
    const most=Error.stackTraceLimit
    Error.stackTraceLimit=60 // Chrome keeps ten, and drawing in three.js alone fills nine
    const {stack}=new Error()
    Error.stackTraceLimit=most
    for(const l of (stack??'').split('\n')){const m=l.match(/\/lab\/(\w+)(?:\/[\w.\/-]+)?\.js|\/assets\/(\w+)-[\w-]+\.js/),t=m?.[1]??m?.[2];if(MODULES.has(t))return t}
    return topic
  }

  // Who wrote which line, so that a line that does not compile names its author.
  claim(topic,...texts){for(const l of texts.join('\n').split('\n')){const k=l.trim();if(k.length>5){this.lines.set(k,topic);this.claimed.add(k)}}}
  learn(topic,before,after){
    if(before===after)return
    const had=new Set(before.split('\n'))
    for(const l of after.split('\n')){const k=l.trim();if(k.length>5&&!had.has(l)&&!this.lines.has(k))this.lines.set(k,topic)} // the first to write it: a feature may copy the whole skin, others' lines included
  }
  whose(line){return this.lines.get(line?.trim())??null}

  of(material){
    const known=this.known.get(material)
    if(known)return known
    const base=material.onBeforeCompile,first=material.customProgramCacheKey.call(material),own={material,edits:[],plain:0}
    const run=(s,r)=>{base.call(material,s,r);for(const e of own.edits){const {vertexShader:a,fragmentShader:b}=s;e.edit(s,r);this.learn(e.by,a,s.vertexShader);this.learn(e.by,b,s.fragmentShader)}}
    const key=()=>`${first}|${own.edits.map(e=>e.mark).join('|')}#${own.plain}`
    let compile=run,outer=null
    // A module that wraps in the ordinary way still works: setting the property counts as a change.
    Object.defineProperty(material,'onBeforeCompile',{configurable:true,get:()=>compile,set:f=>{compile=f;own.plain=++serial;this.stale(material)}})
    Object.defineProperty(material,'customProgramCacheKey',{configurable:true,get:()=>outer?()=>key()+outer():key,set:f=>{outer=f===key?null:f}})
    this.known.set(material,own)
    material.needsUpdate=true
    return own
  }

  patch(material,topic,edit){
    const own=this.of(material),e={topic,by:this.by(topic),edit,mark:`${topic}:${++serial}`,home:own}
    this.latest=e.by
    this.put(own,e)
    return ()=>{const l=e.home.edits,i=l.indexOf(e);if(i>=0){l.splice(i,1);this.stale(e.home.material)}}
  }

  put(own,e){
    const rank=t=>{const i=ORDER.indexOf(t);return i<0?ORDER.length-1.5:i}
    e.home=own
    own.edits.push(e)
    own.edits.sort((a,b)=>rank(a.topic)-rank(b.topic))
    this.stale(own.material)
  }

  // Everyone's changes follow the mesh to its new material.
  move(from,to){
    if(from===to)return
    const a=this.of(from),b=this.of(to)
    for(const e of a.edits.splice(0))this.put(b,e)
    from.needsUpdate=true
  }

  // Take out everything one topic added, for a feature that did not clean up after itself.
  drop(topic){for(const own of this.known.values())if(own.edits.some(e=>e.by===topic)){own.edits=own.edits.filter(e=>e.by!==topic);this.stale(own.material)}}
}

// Which textures the fullest shader on the page reads, stage by stage. Each stage may read 16, both together 32.
export function slots(renderer){
  const gl=renderer.getContext(),kinds=new Set(['SAMPLER_2D','SAMPLER_3D','SAMPLER_CUBE','SAMPLER_2D_SHADOW','SAMPLER_2D_ARRAY','SAMPLER_2D_ARRAY_SHADOW','INT_SAMPLER_2D','UNSIGNED_INT_SAMPLER_2D'].map(k=>gl[k]))
  let most={vertex:[],fragment:[],both:0}
  for(const {program} of renderer.info.programs){
    if(!gl.isProgram(program))continue
    const text={vertex:'',fragment:''},out={vertex:[],fragment:[],both:0}
    for(const s of gl.getAttachedShaders(program)??[])text[gl.getShaderParameter(s,gl.SHADER_TYPE)===gl.VERTEX_SHADER?'vertex':'fragment']=gl.getShaderSource(s)
    for(let i=0;i<(gl.getProgramParameter(program,gl.ACTIVE_UNIFORMS)??0);i++){
      const u=gl.getActiveUniform(program,i),name=u.name.replace(/\[0\]$/,'')
      if(!kinds.has(u.type))continue
      out.both+=u.size
      for(const k of ['vertex','fragment'])if((text[k].match(new RegExp(`\\b${name}\\b`,'g'))??[]).length>1)out[k].push(name)
    }
    if(out.both>most.both)most=out
  }
  return most
}
