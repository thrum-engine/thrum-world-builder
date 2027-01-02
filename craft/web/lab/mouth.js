// Teeth that belong to the face, a jaw that turns where a jaw turns, lips that rest on teeth and seal, and light that only enters between
// the lips. Data: thrum_pipeline/sculpt/joint/mouth_data.py. Which numbers move it: workspace/studies/FACE.md. Why it is built this way:
// workspace/studies/mouth/PLAN.md.

import * as T from 'three'
import {readJaw,silhouette} from './mouth/capture.js'
import {loadMouth} from './mouth/data.js'
import {Jaw} from './mouth/jaw.js'
import {Lips} from './mouth/lips.js'
import {Cave} from './mouth/cave.js'
import {Tongue} from './mouth/tongue.js'
import {Red} from './mouth/red.js'
import {under,covered,firm,pulled} from './mouth/under.js'
import {lines} from './lines.js'
import {enamel,GUM,finer,crownTint,incisors,tongue as fur} from './mouth/enamel.js'

const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x))
const LONE=1.2 // seconds to wait for the expressions study before running a private copy of it

// What is being worked on lies beside this file, in mouth_try.js and mouth_try/, and shows only with &mouth=try in the address. What is live here stays whole that way.
const TRIAL=/^[a-z]+$/.exec(new URLSearchParams(globalThis.location?.search??'').get('mouth')??'')?.[0],HERE=!import.meta.url.includes('/mouth_')

export async function attach(stage){
  if(TRIAL&&HERE)return (await import(/* @vite-ignore */`${new URL(import.meta.url).origin}/lab/mouth_${TRIAL}.js`)).attach(stage)
  const id=stage.id,sets=new Map()
  let kind='fitted'
  const load=async k=>{if(!sets.has(k))sets.set(k,await loadMouth(id,k));return sets.get(k)}
  try{await load(kind)}catch(e){kind='average';await load(kind)}
  await load('average')

  const {meshes,body,skeleton}=stage,bone=n=>skeleton.bones.find(b=>b.name===n),jawBone=bone('Jaw'),head=bone('Head'),headInverse=skeleton.boneInverses[skeleton.bones.indexOf(head)]
  const jawIndex=skeleton.bones.indexOf(jawBone),headIndex=skeleton.bones.indexOf(head),jawRest=jawBone.position.clone()
  const parts={UpperTeethGums:'upper',LowerTeethGums:'lower',Tongue:'tongue'},was={}
  for(const n of Object.keys(parts))was[n]={geometry:meshes[n].geometry,material:meshes[n].material}

  let run=null,face=null,alone=null,waited=0,busy=false
  const extra={turn:new T.Matrix3(),move:new T.Vector3()},chin=new T.Vector3(),asked={},settings={contact:true}
  const stats={ms:0}

  // ---- surfaces
  const tooth=new T.MeshPhysicalMaterial({color:'#fff',roughness:.42,ior:1.55,specularIntensity:.7,clearcoat:.6,clearcoatRoughness:.24}) // in her films a tooth has one soft sheen, no spark
  const wet=new T.MeshPhysicalMaterial({color:'#fff',roughness:.55,ior:1.4,clearcoat:.9,clearcoatRoughness:.19})
  const look={mouthHands:{value:0},enamel:{value:new T.Vector3()},gum:{value:new T.Vector3(.426,.193,.165)},flesh:{value:new T.Vector3(.407,.198,.197)}}

  const lowerEnamel={value:new T.Vector3()}
  function dress(material,which){ // which: 0 upper, 1 lower, 2 tongue
    return stage.patch(material,'mouth',s=>{
      Object.assign(s.uniforms,run.cave.uniforms,look,which===2?{...run.tongue.uniforms,...fur.uniforms(run.data)}:enamel.uniforms(run.data))
      if(which===1)s.uniforms.enamel=lowerEnamel
      s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
uniform mat3 mouthTurn;uniform vec3 mouthMove;varying vec3 vMouth,vMouthNormal;varying vec4 vTone;varying vec3 vRest,vEnamel;${which<2?'attribute vec4 _tone;attribute vec3 _enamel;attribute vec4 _outer,_inner,_adjacent;varying vec4 vOuter,vInner,vAdjacent;':Tongue.pars}`)
      if(which===2)s.vertexShader=s.vertexShader.replace('#include <beginnormal_vertex>',`#include <beginnormal_vertex>
vec3 bentTo=position,inSkull;tongueBend(bentTo,objectNormal,inSkull);`)
      s.vertexShader=s.vertexShader.replace('#include <begin_vertex>',`#include <begin_vertex>
${which===2?'':which?`
vOuter=vec4(mouthTurn*_outer.xyz,_outer.w);
vInner=vec4(mouthTurn*_inner.xyz,_inner.w);
vAdjacent=vec4(mouthTurn*_adjacent.xyz,_adjacent.w);`:`
vOuter=_outer;
vInner=_inner;
vAdjacent=_adjacent;`}
vRest=position;vEnamel=${which<2?'_enamel':'vec3(0.)'};vTone=${which<2?'_tone':'vec4(tongueUnder,0.,0.,0.)'};${which===2?'transformed=bentTo;vMouth=inSkull;':`vMouth=${which?'mouthTurn*position+mouthMove':'position'};`}
vMouthNormal=${which===2?'mouthTurn*objectNormal':which?'mouthTurn*normal':'normal'};`)
      s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec3 vMouth,vMouthNormal,vRest,vEnamel;varying vec4 vTone;uniform float mouthHands;uniform vec3 enamel,gum,flesh,tooth_neck,tooth_edge,tooth_canine,tooth_between;uniform vec2 toothAxis;float mouthSoft=0.;vec3 mouthArch=vec3(0.,0.,1.);
${which<2?'varying vec4 vOuter,vInner,vAdjacent;':''}
${which===1?'#define LOWER_ARCH\nuniform mat3 mouthTurn;':''}
#define MOUTH_WALLS vec2(${['0.','1.,0.','1.'][which]})
#define MOUTH_BLUR ${which<2?'.0014':'.0009'} // light wanders in a tooth, so no shadow on it has a sharper edge than this
#define MOUTH_GRAZE ${which<2?'.12':'.30'}
#define MOUTH_STEPS ${stage.tier==='phone'?3:6}
#define MOUTH_GLASS ${which<2?'.17,1.4':'.035,.45'} // blur of what the film mirrors, in radians, and how much of a pixel's own spread is added
${Cave.pars}
${covered(33)}${Cave.glass}
float grain(vec3 p){p=fract(p*.3183+vec3(.71,.113,.419));p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float soft(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);
  return mix(mix(mix(grain(i),grain(i+vec3(1,0,0)),f.x),mix(grain(i+vec3(0,1,0)),grain(i+vec3(1,1,0)),f.x),f.y),mix(mix(grain(i+vec3(0,0,1)),grain(i+vec3(1,0,1)),f.x),mix(grain(i+vec3(0,1,1)),grain(i+vec3(1,1,1)),f.x),f.y),f.z);}
${which===2?fur.pars:''}`)
        .replace('#include <color_fragment>','if(mouthHands>.5&&mouthCovered(vMouth))discard;\n'+(which<2?enamel.colour:fur.colour))
        .replace('#include <normal_fragment_maps>','#include <normal_fragment_maps>\n'+(which<2?enamel.form:fur.form))
        .replace('#include <clearcoat_normal_fragment_begin>',which<2?enamel.film:fur.film)
        .replace(/void\s+main\s*\(/,`\n#define MOUTH_SHADES\n${Cave.shade(s.fragmentShader)}\n$&`)
        .replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
${which<2?'roughnessFactor=mix(.38,roughnessFactor,smoothstep(.35,.65,vTone.x));':''}`)
        .replace('#include <lights_physical_fragment>',`#include <lights_physical_fragment>
${which<2?enamel.gloss:''}`)
        .replace('#include <lights_fragment_end>',`#include <lights_fragment_end>
#define MOUTH_AMOUNT 1.
${which<2?'#define MOUTH_SOFT mouthSoft\n#define MOUTH_FLESH (1.-smoothstep(.35,.65,vTone.x))\n':''}#define MOUTH_KIND ${which}
#define MOUTH_DIM ${which<2?'mix(mix(1.,vTone.z,.85),1.,smoothstep(.35,.65,vTone.x)*clamp(mass,0.,1.))':'1.'} // fitted enamel already integrates neighbouring crowns
${Cave.light}`)
    })
  }

  // The lining and the inner side of the lips are part of the body, so its own material is changed there: the lip's colour carried inward,
  // a wet surface, and the light of the cave. Where the skin study is at work, its shader is asked to treat these places as not skin.
  function dressBody(){
    const {lips,cave,red}=run,hard=run.hard=firm(lips,headIndex)
    return stage.patch(body,'mouth',s=>{
      Object.assign(s.uniforms,cave.uniforms,red.uniforms,hard.uniforms)
      const at='ivec2(gl_VertexID%512,gl_VertexID/512)'
      s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
uniform mat3 mouthTurn;uniform vec3 mouthMove;varying vec3 vMouth,vMouthNormal;varying vec4 vInk;
${Red.vertex}
${hard.pars}`)
        // The point as the face has moved it is read from 'transformed', so nothing breaks while no face feature is attached.
        .replace('#include <skinnormal_vertex>',`vInk=texelFetch(mouthMaps,ivec3(${at},2),0);${Red.fetch(at)}vMouth=vec3(0.);vMouthNormal=vec3(0.,0.,1.);
float jawHeld=texelFetch(mouthMaps,ivec3(${at},3),0).z;mat3 jawTurned=mat3(1.-jawHeld)+jawHeld*mouthTurn;vMouthNormal=jawTurned*objectNormal;
#include <skinnormal_vertex>`)
        .replace('#include <skinning_vertex>',`vMouth=jawTurned*transformed+jawHeld*mouthMove;
#include <skinning_vertex>`)
        .replace('#include <project_vertex>',`${hard.code(at)}#include <project_vertex>`)
      s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec3 vMouth,vMouthNormal;varying vec4 vInk;float lined=0.,mouthIn=0.;${Red.first}
#define MOUTH_WALLS vec2(1.)
#define MOUTH_BLUR .0008
#define MOUTH_GRAZE .30
#define MOUTH_RIM 1.2 // millimetres that the red goes on past the line where closed lips meet: it is wet there, and comes into sight when they part
#define MOUTH_STEPS ${stage.tier==='phone'?3:6}
${Cave.pars}
${Red.after}`)
        .replace('#include <lights_physical_pars_fragment>',`#include <lights_physical_pars_fragment>
${Red.pars}`)
        // The coat can inline the shadow chunk first. Append after its declarations.
        .replace(/void\s+main\s*\(/,`\n${Cave.shade(s.fragmentShader)}\n$&`)
        .replace(/#define SKIN_CLOTH (\S+)/,(_,was)=>`#define SKIN_CLOTH max(lined,${was})`)
        .replace('#include <color_fragment>',`if(vInk.r>.01){ // the lip's own skin goes on round its edge, in the light of the mouth, and turns into lining over a few millimetres
  mouthIn=max(lipDeep(),12.*(1.-vLip.w));lined=smoothstep(MOUTH_RIM,MOUTH_RIM+.8,max(-lipAt().z*1000.,12.*(1.-vLip.w)));
  vec3 lip_=vInk.rgb*vInk.rgb,red_=${s.fragmentShader.includes('vec3 skinPaint(')?'mouthPigment.w>.5?skinPaint(vec3(vClear.zw+vec2(.02,.05),0.),1.)*mouthTone(vec2((vAcross-mouthLined.x)*mouthLined.y,0.))*mouthDeeper()*mouthAcross():lip_':'lip_'};
  diffuseColor.rgb=mix(diffuseColor.rgb,mix(red_,lip_,smoothstep(1.,6.,mouthIn)),smoothstep(0.,.25,max(-lipAt().z*1000.,12.*(1.-vLip.w)))); // its colour from the edge on: the body's own picture of the lining is paler than her lips, and that was a pale rim
}
#include <color_fragment>`)
        .replace('#include <metalnessmap_fragment>',`roughnessFactor=mix(roughnessFactor,.34,lined);
#include <metalnessmap_fragment>`)
        .replace('#include <clearcoat_normal_fragment_begin>',`normal=normalize(mix(normal,nonPerturbedNormal,lined)); // no pores in here
#include <clearcoat_normal_fragment_begin>`)
        .replace('#include <lights_fragment_end>',`#include <lights_fragment_end>
#define MOUTH_AMOUNT smoothstep(.2,.45,lined)*smoothstep(-.2,1.6,mouthIn) // the rim of a lip stands in the light from outside until it turns under
#define MOUTH_SLOT mouthSlot(vMouth,max(-lipAt().z*1000.,12.*(1.-vLip.w))) // the wedge between two lips takes the light quickly, at the corners above all
#define MOUTH_KIND 3
#define MOUTH_SHINE smoothstep(.2,.45,lined) // but what it mirrors, seen edge on, is the inside of the mouth
#define MOUTH_DIM mix(1.,.3,vInk.a*vInk.a) // little light passes the teeth and the lips to the pocket beside them
${Cave.light}`)
      s.fragmentShader=Red.relief(Red.colour(s.fragmentShader))
        // The hair study takes off the skin what the photographs left there. Red lips are not stubble.
        .replace('vec3 clean=vScalp.y>0.?vScalp.yzw*(255./127.):vec3(1.)','vec3 clean=vScalp.y>0.?mix(vScalp.yzw*(255./127.),vec3(1.),smoothstep(0.,.8,mouthRed)):vec3(1.)')
      const skinned=s.fragmentShader.includes('skinSphere(')
      s.fragmentShader=s.fragmentShader.replace('vec3 totalDiffuse = reflectedLight',`#define MOUTH_OWN ${skinned?'mix(skinAlbedo,diffuseColor.rgb,lined)':'diffuseColor.rgb'}
${Red.light(skinned?'dot(skinSphere(normalize(normal)),vec3(.33))':'dot(irradiance+iblIrradiance,vec3(.33))')}${Cave.rim('MOUTH_OWN')}vec3 totalDiffuse = reflectedLight`)
    })
  }

  // The skin gathers its light in a map of its own, dimmed by the pigment it enters through. Lips have to be the same lips there.
  function dressLight(skin){
    run.skin=skin;run.unlight?.();run.unlight=null
    run.red.own(stage.renderer,skin)
    if(!skin?.maps?.lamp)return
    const {red}=run
    run.unlight=stage.patch(skin.maps.lamp,'mouth',s=>{
      Object.assign(s.uniforms,red.uniforms)
      const one=s.vertexShader.includes('attribute float skinFrom')?'int(skinFrom+.5)':'gl_VertexID' // its map draws some points twice
      s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
${Red.vertex}`).replace('#include <skinnormal_vertex>',`${Red.fetch(`ivec2(${one}%512,${one}/512)`)}
#include <skinnormal_vertex>`)
      s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
${Red.first}`)
      s.fragmentShader=Red.colour(s.fragmentShader)
    })
  }

  function geometryOf(d,k){
    if(d[k+'_tone']&&stage.tier!=='phone'&&!d.about?.fine){const f=finer({position:d[k+'_position'],normal:d[k+'_normal'],index:d[k+'_index'],tone:d[k+'_tone']});d={[k+'_position']:f.position,[k+'_normal']:f.normal,[k+'_index']:f.index,[k+'_tone']:f.tone}}
    const g=new T.BufferGeometry(),n=d[k+'_position'].length/3,index=new Uint16Array(4*n),weight=new Float32Array(4*n)
    for(let i=0;i<n;i++){index[4*i]=k==='upper'?headIndex:jawIndex;weight[4*i]=1}
    g.setAttribute('position',new T.BufferAttribute(d[k+'_position'],3))
    g.setAttribute('normal',new T.BufferAttribute(d[k+'_normal'],3))
    if(d[k+'_tone']){
      g.setAttribute('_tone',new T.BufferAttribute(d[k+'_tone'],4,true))
      g.setAttribute('_enamel',new T.BufferAttribute(crownTint(d[k+'_tone'],d.about),3))
      // Unfitted mouths have no per-crown transfer. WebGL's default
      // fourth attribute is 1, so a missing direction needs a zero weight.
      for(const field of ['_outer','_inner','_adjacent']){
        const values=d[k+field]??new Float32Array(4*n)
        g.setAttribute(field,new T.BufferAttribute(values,4))
      }
    }
    g.setAttribute('skinIndex',new T.BufferAttribute(index,4));g.setAttribute('skinWeight',new T.BufferAttribute(weight,4))
    g.setIndex(new T.BufferAttribute(d[k+'_index'],1))
    return g
  }

  function bind(part){
    unbind()
    face=part.face
    const data=sets.get(kind),hinge=face.jaw.hinge
    const jaw=new Jaw(data,face.rest,hinge),lips=new Lips(stage.renderer,data,face,jaw,body.geometry.index.array),cave=new Cave(lips),tongue=new Tongue(data,jaw),red=new Red(lips,body.geometry,lines(stage))
    cave.rolls=red.rolls
    run={data,jaw,lips,cave,tongue,red,part,undo:[()=>tongue.dispose(),()=>red.dispose(),()=>cave.dispose(),under(stage.surface,data)]}
    const {row,n}=lips.motion,whole=new Float32Array(face.size),shape=k=>{ // the lower face of one expression, all its channels together
      let got=null
      for(const c of face.space.about.channels){const s=face.shape(k,c);if(s){got??=new Float32Array(n);for(let i=0;i<n;i++)got[i]+=s[row+i]}}
      return got
    }
    const {moods,rest_open:slack=2.2}=data.about,seen=films=>(films??[]).map(f=>({...f,name:`${f.film} ${f.frame}`,shape:face.pick(f.psi).slice(row,row+n)})),spoken=seen(data.films)
    jaw.learn(moods,face.names,shape,(s,o)=>{whole.fill(0);whole.set(s,row);return lips.chinMove(whole,o)},slack,[...spoken,...seen(data.turned)])
    lips.learn(moods,face.names,shape,slack,spoken)
    red.uniforms.mouthCrest.value.set(...lips.crest.map(v=>1e3*v))
    red.lines(data.lips,data.about.lips,data.portrait)
    red.deepen=data.portrait?.deepen??data.about.lips_deepen??null;(data.portrait?.hue??data.about.lips_hue??[]).forEach((v,l)=>red.uniforms.mouthHue.value[l].fromArray(v))
    lips.u.line.value=red.texture;lips.u.lined.value=1;lips.lineAt=red.map
    lips.learnBrims(spoken,red.bordered(),red.map)
    const [above,below]=incisors(data.about,data.shade)
    look.enamel.value.fromArray(above)
    lowerEnamel.value.fromArray(below)
    if(data.about.enamel_chart&&!data.shade?.gum)look.gum.value.fromArray(data.about.gum)
    else look.gum.value.copy(look.enamel.value).multiply(new T.Vector3(...(data.shade?.gum??GUM)))
    for(const [n,k] of Object.entries(parts)){
      const m=meshes[n],g=geometryOf(data,k),material=k==='tongue'?wet:tooth.clone(),old=m.geometry
      m.geometry=g
      const {receiveShadow}=m;m.receiveShadow=false // the cave asks the shadow map itself
      m.morphTargetInfluences=[];m.morphTargetDictionary={} // the stage asks every mesh which expressions it knows
      stage.wear(m,material)
      run.undo.push(dress(material,k==='upper'?0:k==='lower'?1:2),()=>{g.dispose();m.receiveShadow=receiveShadow;if(k!=='tongue')material.dispose()})
    }
    run.undo.push(dressBody(),()=>run.unlight?.())
    dressLight(stage.others.skin)
    // The face adds itself up when the bones are posed, after everybody's step. The lips have the last word on it.
    const {draw,at}=face
    face.draw=()=>{
      draw.call(face)
      if(settings.contact)lips.draw(extra)
      face.uniforms.faceMove.value=settings.contact?lips.target.texture:face.move.texture
    }
    face.at=(v,d)=>{at.call(face,settings.contact?lips.twin.get(v)??v:v,d);return settings.contact?lips.at(v,d,extra):d}
    run.undo.push(()=>{delete face.draw;delete face.at;face.uniforms.faceMove.value=face.move.texture})
  }
  // Jaw and lips for this frame, from what the face was told to do.
  function solve(dt){
    const {jaw,lips,data}=run,W=want()
    jaw.correct(face.psi,lips.motion.row,jaw.read(lips.chinMove(face.psi,chin),asked),face.still)
    if(settings.teethAt!=null){ // the test page puts the teeth where a fit had them, whatever the chin says
      jaw.pose(settings.teethAt,0,0)
      extra.turn.identity();extra.move.set(0,0,0);extra.still=true
    }else{
      // The dental gap and the recorded chin describe one pose.
      // Only a subsequent bite constraint or control moves the skin again.
      const original=readJaw(lips,jaw,asked,W.measured)
      jaw.settle(asked,W)
      const a=run.plain??=new Jaw(data,face.rest,face.jaw.hinge)
      a.pose(original,asked.forward,asked.side)
      extra.turn.copy(jaw.turn).multiply((run.M??=new T.Matrix3()).copy(a.turn).transpose())
      extra.move.copy(jaw.move).sub((run.v??=new T.Vector3()).copy(a.move).applyMatrix3(extra.turn))
      extra.still=Math.abs(jaw.open-original)<1e-3&&Math.abs(jaw.forward-asked.forward)<1e-6&&Math.abs(jaw.side-asked.side)<1e-6
    }
    lips.solve(face.psi,W,extra,dt)
    // The outer border can roll or compress during a measured closure.
    if(W.measured&&(W.seal<1||W.measured[104]>0)){
      const cover=silhouette(lips,W.measured,extra)
      if(cover)lips.solve(face.psi,W,extra,0,cover)
    }
    run.tongue.step(W,dt)
    jawBone.quaternion.copy(jaw.q);jawBone.position.copy(jawRest).add(jaw.shift)
  }
  function unbind(){
    if(!run)return
    for(const f of run.undo)f()
    run.lips.dispose()
    for(const [n,w] of Object.entries(was)){meshes[n].geometry=w.geometry;stage.wear(meshes[n],w.material)}
    run=null;face=null
  }

  // While the expressions feature is away, a private copy of it shows the face. Both wrap the same two functions of the stage, and a copy
  // that leaves puts back what it found, so when the real one has arrived in the meantime its hooks are kept and mine step out of the way.
  async function borrow(){
    const {attach}=await import('./expressions.js')
    if(stage.others.expressions||part.gone)return null
    const {pose,blink}=stage,copy=await attach(stage),mine={pose:stage.pose,blink:stage.blink}
    let here=true
    const hops={pose:()=>(here?mine:{pose}).pose(),blink:(...a)=>(here?mine:{blink}).blink?.(...a)},hook=stage.surface?.face
    Object.assign(stage,hops)
    copy.life.level=0
    const over=(copy.replaces??[]).filter(r=>stage.replaced&&!stage.replaced.has(r)) // the first build's own shapes stay away as long
    for(const r of over)stage.replaced.add(r)
    copy.leave=()=>{
      if(!stage.others.expressions)for(const r of over)stage.replaced.delete(r)
      const now={pose:stage.pose,blink:stage.blink},face=stage.surface?.face
      here=false
      copy.dispose()
      for(const k of ['pose','blink'])if(now[k]!==hops[k])stage[k]=now[k]
      if(stage.surface&&face!==hook)stage.surface.face=face
      return null
    }
    return copy
  }

  const now={}
  function want(){
    const W=run.part.now,w=stage.weights??{},g=n=>clamp(W?.[n]??w[n]??0),s=n=>clamp(W?.[n]??w[n]??0,-1,1)
    now.close=g('JawClose');now.forward=g('JawForward');now.side=s('JawSide');now.seal=g('LipSeal');now.press=g('LipPress');now.teeth=g('LipToTeeth')
    now.talk=g('Talk')
    now.open=clamp(w.JawOpen??0)
    now.measured=stage.others.speech?.now?.mouth
    now.blade=stage.others.speech?.now?.blade
    now.loose=now.open*(1-now.talk) // an open jaw nobody speaks with. Speech shapes the lips itself, and moods bring their own
    for(const n of ['TongueUp','TongueTeeth','TongueBack','TongueFront','TongueLow'])now[n]=g(n)
    return now
  }

  const part={
    settings,stats,
    asked,get jaw(){return run?.jaw},get lips(){return run?.lips},get cave(){return run?.cave},get tongue(){return run?.tongue},get red(){return run?.red},get data(){return run?.data},get hard(){return run?.hard},
    get face(){return face},look,
    wear(portrait){for(const d of sets.values())d.portrait=portrait;if(run)bind(run.part)}, // other lips on the same mouth, while portrait.js looks for this person's own
    beforeDraw(){run?.cave?.place(stage,head,headInverse)},
    step(dt,t){
      const start=performance.now()
      let ex=stage.others.expressions
      if(ex&&alone){unbind();alone=alone.leave()}
      if(!ex&&!alone&&!busy&&(waited+=dt)>LONE){
        busy=true
        borrow().then(p=>{if(stage.others.expressions||part.gone)p?.leave();else alone=p}).finally(()=>{busy=false})
      }
      ex??=alone
      if(!ex?.face)return
      if(face!==ex.face)bind(ex)
      if(run.skin!==stage.others.skin)dressLight(stage.others.skin)
      if(alone)alone.step(dt,t)
      solve(dt)
      const held=stage.touch?.live?1:0
      look.mouthHands.value=held
      if(run.hard)run.hard.uniforms.mouthHands.value=held
      run.cave.bent=held?pulled(stage.touch,run.lips,run.data,run.cave.uniforms.mouthWorld.value):null // the head of a picture ago will do
      run.cave.step(stage)
      run.red.step(dt)
      stats.ms+=(performance.now()-start-stats.ms)*.05
    },
    controls:[
      {name:'Jaw',kind:'range',main:true,min:0,max:1,step:.01,value:0,set(v){stage.layer('mouth').JawOpen=v}},
      {name:'Lips together',kind:'range',min:0,max:1,step:.01,value:0,hint:'As for m, b and p',set(v){stage.layer('mouth').LipSeal=v}},
      {name:'Lips pressed',kind:'range',min:0,max:1,step:.01,value:0,set(v){const l=stage.layer('mouth');l.LipPress=v;l.LipsIn=.5*v}},
      {name:'Lip to teeth',kind:'range',min:0,max:1,step:.01,value:0,hint:'As for f and v',set(v){stage.layer('mouth').LipToTeeth=v}},
      {name:'Teeth together',kind:'range',min:0,max:1,step:.01,value:0,set(v){stage.layer('mouth').JawClose=v}},
      {name:'Jaw sideways',kind:'range',min:-1,max:1,step:.01,value:0,set(v){stage.layer('mouth').JawSide=v}},
      {name:'Tongue up',kind:'range',min:0,max:1,step:.01,value:0,hint:'Tip behind the upper teeth, as for t, d, n and l',set(v){stage.layer('mouth').TongueUp=v}},
      {name:'Tongue between teeth',kind:'range',min:0,max:1,step:.01,value:0,hint:'As for th',set(v){stage.layer('mouth').TongueTeeth=v}},
      {name:'Tongue back',kind:'range',min:0,max:1,step:.01,value:0,hint:'As for k and g',set(v){stage.layer('mouth').TongueBack=v}},
      {name:'Tongue forward',kind:'range',min:0,max:1,step:.01,value:0,hint:'High and forward, as for ee',set(v){stage.layer('mouth').TongueFront=v}},
      {name:'Teeth',kind:'choice',options:['Their own','Average'],value:kind==='fitted'?'Their own':'Average',hint:'Fitted to pictures of this person, or the same teeth everybody would get',set(o){kind=o==='Average'?'average':sets.has('fitted')?'fitted':'average';if(run)bind(run.part)}},
      {name:'Lips rest on teeth',kind:'switch',value:true,hint:'Off shows the face without the contact step',set(on){settings.contact=on}}
    ],
    dispose(){
      part.gone=true
      unbind()
      alone?.leave()
      jawBone.quaternion.identity();jawBone.position.copy(jawRest)
      tooth.dispose();wet.dispose()
    }
  }
  return part
}
