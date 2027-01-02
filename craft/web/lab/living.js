// Skin that reacts. It pales where something presses or pulls it tight, fills again and flushes, creases where it is pushed together, turns glossy where
// it is stretched, blushes, chills, and never stands quite still. All of it follows from what the body does at that moment; nothing is painted
// for one expression or one person. How it joins the skin's shader: workspace/studies/LIVING.md. Why it is built this way: living/PLAN.md there.

import {forceOf,radiusAt} from './finger.js'
import {inflate} from './unpack.js'
import {Passes,unpack} from './living/passes.js'
import {MARKS,light,show} from './living/shader.js'
import {lines} from './lines.js'

import {animationRoot} from './animation.js'
const FORM=5,OWN=6 // forms of the shared file and of a person's own, as living.py numbers them
const PLAIN={gain:.1,tint:[.79,1.05,1.15],tint_low:[.95,1.01,1.03]} // for a face without expression pictures: what the pictures of others say
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x))
// Seconds a state takes to come and to go. A blush shows within seconds and is full after about fifteen (Shearn 1990); fear drains a face at once.
const STATES={blush:[5,16],effort:[9,30],cold:[10,25],heat:[12,30],fear:[1.2,7],sweat:[14,50],weep:[8,45]}
export const FEELINGS={Calm:{},Blushing:{blush:1},'Out of breath':{effort:1,sweat:.8},Cold:{cold:1},Hot:{heat:1,sweat:1},Afraid:{fear:1,sweat:.45},'In tears':{weep:1,blush:.25}}
// Moods of the expressions study, and what they do to the blood: embarrassment above all reddens, fear drains, sorrow and tiredness redden the edges of the
// lids and the tip of the nose. Without that study's moods, the shapes of the face say it. The shapes redden the cheeks as much as in the photographs of
// both people, which is little: 0.12 e-folds of blood in anger, 0.12 in a soft smile, 0.05 in a broad one, nothing in the others.
const FELT={Embarrassment:{blush:1},Anger:{blush:.25,effort:.1},Laughter:{blush:.15},'Holding back a laugh':{blush:.4},Joy:{blush:.15},Fear:{fear:.8,sweat:.2},Sadness:{weep:.5},Tiredness:{weep:.3}}
const SHAPED={Smile:{blush:.2},SmileTeeth:{blush:.1},Anger:{blush:.25},Sad:{weep:.3}}

async function get(url,kind,need=true){
  const r=await fetch(url,{cache:'no-cache'}).catch(()=>null)
  if(!r?.ok||/text\/html/.test(r.headers.get('content-type')??'')){if(!need)return null;throw new Error(`${url} is missing. Make it with: python -m thrum_pipeline.sculpt.joint.living shared`)}
  return r[kind]()
}
// What this person's own pictures say, if somebody has measured them (`living.py person`): the lines of their face, what squeeze brings them up, and how a fold is
// coloured.
async function person(id,HOME){
  const head=await get(`${HOME}${id}/own.json`,'json',false)
  if(!head)return null
  if(head.form!==OWN){console.warn(`living skin: ${id}'s own lines are of an older kind. Measure them again: living.py person ${id}`);return null}
  const [bin,blob]=await Promise.all([get(`${HOME}${id}/own.bin`,'arrayBuffer',false),get(`${HOME}${id}/${head.lines}`,'blob',false)])
  if(!bin||!blob)return null
  const flat={premultiplyAlpha:'none',colorSpaceConversion:'none'},fine=head.moods&&await get(`${HOME}${id}/${head.moods.file}`,'blob',false),high=head.films&&await get(`${HOME}${id}/${head.films.file}`,'blob',false)
  return {...head,image:await createImageBitmap(blob,flat),fine:fine&&await createImageBitmap(fine,flat),high:high&&await createImageBitmap(high,flat),points:unpack(head,await inflate(new Uint8Array(bin)))}
}

export async function attach(stage){
  const {T,renderer,body,skeleton,id}=stage,G=body.geometry.attributes
  const HOME=animationRoot(id)+'/lab/living/'
  const [head,bin,own]=await Promise.all([get(HOME+'shared.json','json'),get(HOME+'shared.bin','arrayBuffer'),person(id,HOME)])
  if(head.form!==FORM)throw new Error('The shared file of living skin was made by another version of this page. Make it again, or load the page again.')
  if(head.vertices!==G.position.count)throw new Error(`Living skin was made for another body than ${stage.name??id}'s.`)
  const shared=unpack(head,await inflate(new Uint8Array(bin)))
  // Lines measured along other directions than these would turn up in the wrong expressions.
  const self=own?.of===head.stamp?own:null
  if(own&&!self){own.image.close?.();console.warn(`living skin: ${stage.name??id}'s own lines were measured with another shared file. Measure them again: living.py person ${id}`)}
  // The heart lies about level with the upper chest's joint.
  const chest=skeleton.bones.findIndex(b=>b.name==='Spine2'),M=new T.Matrix4(),heartRest=new T.Vector3().setFromMatrixPosition(M.copy(skeleton.boneInverses[chest]).invert())
  const seed=[...id].reduce((s,c)=>Math.imul(s,31)+c.charCodeAt(0)|0,7)
  const passes=new Passes({T,renderer,shared,rest:G.position.array,facing:G.normal.array,heart:heartRest.y,seed,gain:self?.gain??PLAIN.gain,own:self?{...self.points,rule:self.rule}:undefined})
  if(passes.wrong>60)console.warn(`living skin: ${passes.wrong} points of this body have no patch of skin around them`)

  const drawn=lines(stage) // the texture that all fine lines read from photographs share
  const films=self?.high?self.films.names.length:0 // expressions whose folds are known from films as well
  const moods=self?.fine?self.moods.names.length:0 // expressions whose own photographs brought their finest folds
  if(self){drawn.put('living',self.image);self.image.close?.();for(let k=0;k<Math.ceil(moods/2);k++)drawn.put('moods',self.fine,k);self.fine?.close?.();for(let k=0;k<Math.ceil(films/4);k++)drawn.put('films',self.high,k);self.high?.close?.()}
  const vec=()=>Array.from({length:MARKS},()=>new T.Vector4(0,-9,0,.01))
  const u={livingNow:{value:passes.texture},livingPress:{value:vec()},livingMark:{value:vec()},livingMany:{value:0},livingOxygen:{value:new T.Vector4(...head.oxygen.rgb,head.oxygen.grows*5.9915)},livingDial:{value:new T.Vector4(1,1,0,0)},
    faceLines:drawn.uniform,livingFace:{value:new T.Vector4(...(self?.window??[0,0,1]),self?.span??0)},livingDark:{value:new T.Vector4(...(self?.tint??PLAIN.tint),0)},
    livingLow:{value:new T.Vector3(...(self?.tint_low??PLAIN.tint_low))},livingParts:{value:new T.Vector2(self?.moods?.low??0,self?.eyes??0)},
    foldNow:{value:Array.from({length:Math.max(1,moods)},()=>new T.Vector3())},foldFine:{value:new T.Vector2(self?.moods?.low??0,self?.moods?.span??0)},
    filmNow:{value:Array.from({length:Math.max(1,films)},()=>new T.Vector3())},filmFine:{value:new T.Vector2(self?.films?.low??0,self?.films?.span??0)},filmTint:{value:(self?.films?.tint??[[],[],[],[]]).map(c=>new T.Vector3(...c))}}
  const told=new Set(),tell=(what,missing)=>{for(const m of missing)if(!told.has(m)){told.add(m);console.warn(`living skin: no place for “${m}” in the skin's shader (${what}); see workspace/studies/LIVING.md`)}}
  const undo=[stage.patch(body,'living',s=>tell('picture',show(s,u,passes.rows,moods,films)))]

  const mark=`living${Math.random().toString(36).slice(2,7)}` // part of the key of the skin's light pass, which has to know the same blood

  // ---- presses, finer than the body has points. Each keeps its own history
  const marks=Array.from({length:MARKS},()=>({place:new T.Vector3(0,-9,0),wide:.01,pale:0,debt:0,front:1,held:0,deep:.6,hand:null,kPa:0}))
  const live=m=>m.pale>.004||m.debt>.01||m.hand!==null
  // How deep a fingertip sinks in there, 0 to 1 for a centimetre. It pulls the skin around it tight only where it does.
  function sinks(p){
    const soft=stage.others.softbody?.soft,a=passes.uniforms.place.value.image.data
    if(!soft)return .6
    let best=0,far=9
    for(let i=0;i<passes.points;i++){const x=a[4*i]-p.x,y=a[4*i+1]-p.y,z=a[4*i+2]-p.z,d=x*x+y*y+z*z;if(d<far){far=d;best=i}}
    return Math.min(1,Math.sqrt(soft[best]*2e6))
  }
  function markAt(p){
    let best=marks.find(m=>live(m)&&m.place.distanceTo(p)<.7*m.wide)
    if(!best){best=marks.reduce((a,b)=>a.hand===null&&(b.hand!==null||a.pale+a.debt<=b.pale+b.debt)?a:b);Object.assign(best,{pale:0,debt:0,front:1,held:0})}
    best.place.copy(p);best.deep=sinks(p)
    return best
  }
  /// Something presses here in this frame: a place on the resting body, the radius it touches with in metres, its greatest pressure in kPa.
  function press(place,wide,kPa,hand='other'){
    let m=marks.find(m=>m.hand===hand)
    if(!m)m=markAt(place)
    m.hand=hand;m.wide=wide;m.kPa=kPa;m.fresh=true
    return m
  }
  const spot=new T.Vector3()
  function fingers(dt){
    const rest=stage.touch?.uniforms?.handRest?.value
    stage.hands?.forEach((h,i)=>{
      if(!h.on||h.topic!=='body'||!(rest?.[i].w>0))return
      const N=forceOf(h),wide=radiusAt(N)
      const mark=press(spot.set(rest[i].x,rest[i].y,rest[i].z),wide,1.5*N/(Math.PI*wide*wide)/1000,i)
      // Tension follows local compression. The whole nasal framework
      // moving beneath the fingertip does not blanch the entire nose.
      if(h.site)mark.deep=clamp(h.depth/.01)
    })
    let many=0
    for(const m of marks){
      if(!m.fresh)m.hand=null
      m.fresh=false
      if(m.hand!==null){
        const empty=1-1/(1+(m.kPa/12)**6) // how empty the vessels get under its middle, as in passes.js
        m.pale+=(empty-m.pale)*(1-Math.exp(-dt/.09))
        m.front=m.kPa>12?Math.sqrt(1-(12/m.kPa)**2):.2
        m.debt=clamp(m.debt+dt*m.pale*(1-m.debt)/4) // two seconds are enough for a flush of about a minute (PMC2375471)
        m.held=1
      }else{
        m.pale*=Math.exp(-dt/.6);m.front=Math.max(-.2,m.front-dt*.62) // it fills from the rim
        m.debt*=Math.exp(-dt/(12+45*m.debt));m.held*=Math.exp(-dt/.25)
      }
      if(!live(m)){m.pale=m.debt=0;continue}
      u.livingPress.value[many].set(m.place.x,m.place.y,m.place.z,m.wide)
      u.livingMark.value[many++].set(m.pale,.08*m.debt*(1-m.pale),m.front,.42*m.deep*m.held*m.pale)
    }
    u.livingMany.value=many
  }

  // ---- states come and go slowly
  const state=Object.fromEntries(Object.keys(STATES).map(n=>[n,{now:0,goal:0}]))
  const goals={own:{},page:{}}
  const settings={feeling:'Calm',strength:1,moods:true,fine:moods?'all':'moods',talk:1,lines:moods?0:1,films:self?.films?.strength??0} // fine: whether the finest folds come with whole expressions alone or also with a face read from a film ('all'), and then how strongly (talk); lines: whether the common set of lines shows
  /// From 0 to 1; `at once` skips the wait, for tests.
  function set(name,v,atOnce=false){if(!state[name])return;goals.own[name]=clamp(v);if(atOnce)state[name].now=clamp(v)}
  function feel(name,strength=settings.strength,atOnce=false){settings.feeling=name;settings.strength=strength;goals.page={};for(const [n,v] of Object.entries(FEELINGS[name]??{})){goals.page[n]=v*strength;if(atOnce)state[n].now=v*strength}}
  function states(dt){
    const own=stage.others.expressions?.mood,mood=settings.moods?own??stage.others.expressions?.now:null,felt={}
    if(mood)for(const [m,does] of Object.entries(own?FELT:SHAPED)){const w=mood[m];if(w>0)for(const n in does)felt[n]=Math.max(felt[n]??0,does[n]*w)}
    for(const n in state){
      const s=state[n],[up,down]=STATES[n]
      s.goal=clamp(Math.max(goals.own[n]??0,goals.page[n]??0,felt[n]??0))
      s.now+=(s.goal-s.now)*(1-Math.exp(-dt/(s.goal>s.now?up:down)))
      if(Math.abs(s.goal-s.now)<1e-4)s.now=s.goal
    }
    const p=passes.uniforms
    p.mood.value.set(state.blush.now,state.effort.now,state.cold.now,state.fear.now)
    p.heat.value=state.heat.now;p.weep.value=state.weep.now
    u.livingDial.value.z=state.sweat.now
  }

  // How much of the finest folds of each expression's own photograph shows. Where two expressions meet, the stronger one's lines win: both sets at once would be
  // twice as many as anybody has.
  function fold(face,own){
    const at=self.moods.at??=self.moods.names.map(n=>own.indexOf(n))
    const every=settings.fine==='all'
    ;(every?face.shades:face.moodShares).forEach((w,i)=>{
      let most=0,all=0,sum=0,mood=0;for(const v of w){most=Math.max(most,v);all+=v}
      for(const v of face.moodShares[i])mood+=v
      const much=!every||!all?1:settings.talk+(1-settings.talk)*Math.min(1,mood/all)
      for(const v of w)sum+=most?v*(v/most)**3:0
      at.forEach((m,k)=>u.foldNow.value[k].setComponent(i,m<0||!sum?0:much*Math.min(1,all)*w[m]*(w[m]/most)**3/sum))
    })
  }

  // The folds that films have shown (furrows.py) come with faces that were read from films: whole expressions have those of their own photographs. They deepen
  // faster than the face moves.
  function furrow(face,names){
    const at=self.films.at??=self.films.names.map(n=>names.indexOf(n))
    face.shades.forEach((w,i)=>{
      const own=face.moodShares[i];let all=0;for(let m=0;m<w.length;m++)all+=Math.max(0,w[m]-own[m])
      const deep=all?settings.films*Math.min(1.25,all)**(self.films.power-1):0
      at.forEach((m,k)=>u.filmNow.value[k].setComponent(i,m<0?0:Math.min(deep*Math.max(0,w[m]-own[m]),settings.films*(self.films.most?.[k]??9)))) // never deeper than a film has shown it
    })
  }

  let now=0
  const cost={script:0},where=new T.Vector3()
  const api={
    replaces:['blood'],self,uniforms:u,passes,marks,state,settings,cost,mark,set,feel,press,FEELINGS,
    light:s=>tell('light',light(s,u,passes.rows)),
    // A number that moves when the colour of the skin does, so that whoever keeps light from one frame to the next knows it is out of date.
    get stir(){let h=0;for(const n in state)h+=state[n].now*3.1;for(const m of marks)h+=m.pale*2.3+m.debt*1.7;return Math.round(h*200)/200},
    step(dt,t){
      const start=performance.now()
      now=t
      if(dt>0){fingers(dt);states(dt)}
      api.think(dt)
      cost.script+=(performance.now()-start-cost.script)*.05
    },
    think(dt){
      const maps=stage.others.skin?.maps
      if(maps?.posed){
        const p=passes.uniforms,flesh=stage.others.softbody?.uniforms
        const who=stage.others.skin.person
        passes.fit(who?.relief)
        if(who?.lip_blood_pct>1.2*who.blood_pct)u.livingDark.value.w=clamp(Math.log(who.lip_melanin_pct/who.melanin_pct)/Math.log(who.lip_blood_pct/who.blood_pct),0,1.5)*(who.blood_log_range[1]-who.blood_log_range[0])/(who.melanin_log_range[1]-who.melanin_log_range[0])
        skeleton.bones[chest].getWorldPosition(where)
        const face=stage.others.expressions?.face
        passes.raise(face,!!moods)
        passes.uniforms.upMany.value=passes.rule?settings.lines?passes.rule.length/4:-1:0
        if(moods&&face)fold(face,stage.others.expressions.own)
        if(films&&face)furrow(face,stage.others.expressions.own)
        p.heart.value=where.y;p.clock.value=now%4096
        passes.step(Math.min(dt,.1),maps.posed.texture,flesh?.softOn?.value&&!flesh.softView?.value?flesh.softCarry?.value:null) // while it shows its coloured views it says nothing of pressure
      }
    },
    /// Time passes for the blood alone: half a minute of holding still, in one go.
    skip(seconds){for(let t=0;t<seconds;t+=.1){fingers(.1);states(.1);api.think(.1)}},
    controls:[
      {name:'Feeling',kind:'choice',main:true,options:Object.keys(FEELINGS),value:'Calm',hint:'Comes and goes as slowly as it does in people',set(v){this.value=v;feel(v)}},
      {name:'Blood follows mood',kind:'switch',value:true,hint:'Laughing and anger redden, fear pales',set(on){this.value=on;settings.moods=on}},
      {name:'Folds',kind:'range',min:0,max:2,step:.01,value:1,hint:'1 is the depth that follows from how far the skin is squeezed',set(v){this.value=v;u.livingDial.value.x=v}},
      {name:'Stretched relief',kind:'range',min:0,max:2,step:.01,value:1,hint:'Pores and fine lines flatten where skin is pulled',set(v){this.value=v;u.livingDial.value.y=v}},
      {name:'Show',kind:'choice',options:['Skin','Blood','Stretch','Folds','Oxygen'],value:'Skin',hint:'Colours for what goes on in the skin',set(v){this.value=v;u.livingDial.value.w=['Skin','Blood','Stretch','Folds','Oxygen'].indexOf(v)}}
    ],
    dispose(){undo.splice(0).reverse().forEach(f=>f());passes.dispose();if(self)drawn.drop('living');if(moods)drawn.drop('moods');if(films)drawn.drop('films')}
  }
  return api
}
