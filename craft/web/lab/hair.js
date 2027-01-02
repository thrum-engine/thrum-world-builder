// Hair: brows, lashes, down and the hair of the head. Data comes from thrum_pipeline.sculpt.joint.hair, one folder a character.

import * as T from 'three'
import {loadOptics,readRoom,turnedRoom} from './hair/light.js'
import {Probe} from './hair/probe.js'
import {ShortHair} from './hair/short.js'
import {Guides} from './hair/guides.js'
import {short as shortHairs,unpack} from './hair/unpack.js'

// `?hairtry` draws with the copy being worked on, and the hair in <id>-try if there is any, so that nobody else's page changes meanwhile.
// `?hairtry=light` draws the live hair with the light being worked on (long_light.js).
const asked=new URLSearchParams(location.search).get('hairtry'),light_=asked==='light',trial=asked!==null&&!light_
const FORM=3 // the same number as in hair.py; 2 is the same without waves of its own

async function load(id,stem='hair'){
  const base=`/lab/hair/${id}/${stem}`
  for(let tries=1;;tries++){
    const head=await fetch(base+'.json',{cache:'no-cache'}).then(r=>r.ok&&!/html/.test(r.headers.get('content-type')??'')?r.json():null).catch(()=>null)
    if(!head)throw new Error(`No ${stem} has been made for ${id} yet`)
    if(head.version!==FORM&&head.version!==2)throw new Error(`The hair of ${id} was made for ${head.version>FORM?'a newer':'an older'} version of this page and has to be made again`)
    const file=await fetch(base+'.bin',{cache:'no-cache'}).then(r=>r.arrayBuffer())
    if(file.byteLength===head.bytes){
      return {...head,arrays:await unpack(file,head.arrays)}
    }
    // Somebody is making it anew at this very moment.
    if(tries>4)throw new Error(`The two files of ${id}'s hair do not belong together; it has to be made again`)
    await new Promise(r=>setTimeout(r,800))
  }
}

export async function attach(stage){
  const {renderer,scene,camera}=stage
  // Brows, lashes or a beard in face.json (STRANDS.md) take the place of the ones made with the hair.
  const [data,face_,optics]=await Promise.all([asked!==null?load(stage.id+(light_?'-light':'-try')).catch(()=>load(stage.id)):load(stage.id),load(stage.id,'face').catch(e=>{if(!/No face/.test(e.message))console.warn(e.message)}),loadOptics()])
  if(face_){
    data.short=[...data.short.filter(p=>!face_.short.some(q=>q.kind===p.kind)),...face_.short]
    Object.assign(data.arrays,face_.arrays)
  }
  data.short.reduce((first,p)=>(p.first=first)+p.count,0)
  for(const [k,a] of Object.entries(shortHairs(data.short,data.arrays)))data.arrays['short.'+k]=a
  if(stage.about?.sha256&&data.glb_sha256!==stage.about.sha256)console.warn(`Hair for ${stage.id} was made on an older sculpt; run thrum_pipeline.sculpt.joint.hair again`)
  const used=new Set()
  for(const k of ['short.corner','short.frame'])for(const v of data.arrays[k])used.add(v)
  const probe=new Probe(stage,used)
  const v3=(...a)=>({value:new T.Vector3(...a)})
  const shared={...optics,roomLight:{value:readRoom(renderer,scene.environment,scene.environmentIntensity)},roomRound:{value:new T.Vector2(1,0)},pixels:{value:1000},wet:{value:0},
    keyWay:v3(0,0,1),keyLight:v3(),rimWay:v3(0,0,-1),rimLight:v3(),skinColour:v3(...(data.skin??[.45,.3,.22])),breath:v3()}
  // Hair that was made before fine hairs had roots of their own is drawn as it was then.
  const {LongHair}=await (light_?import('./hair/long_light.js'):trial?import('./hair/long_try.js'):data.arrays['wisp.clump']?import('./hair/long.js'):import('./hair/long_old.js'))
  const short=new ShortHair(stage,data,shared,probe),size=new T.Vector2(),P=new T.Vector3(),W=new T.Vector3()
  const light=(l,way,colour)=>{way.value.copy(l.position).sub(l.target.getWorldPosition(P)).normalize();colour.value.set(l.color.r,l.color.g,l.color.b).multiplyScalar(l.visible?l.intensity:0)}
  await (await import('./hair/down.js')).grow(stage,shared,probe,short) // the fine hair of bare skin, in place of the old kind; ?down=old shows that
  // Hair of her own hangs from guides of its own (hair_hang.py); ?ownhair=0 shows what was drawn before.
  const own=data.own&&new URLSearchParams(location.search).get('ownhair')!=='0',hung=own&&data.own.hangs?await load(stage.id,'hang'):null
  if(hung)Object.assign(hung,{scalp:{...data.scalp,...hung.scalp},arrays:{...data.arrays,...hung.arrays}})
  const guides=data.scalp?await Guides.load(stage,hung??data):null,long=guides?new LongHair(stage,data,shared,guides):null
  if(long&&own)long.own=await (await import('./hair/strands.js')).load(stage,long,data,hung) // hair by hair (strands.js)
  const fingers=hung?.ways?new (await import('./hair/fingers.js')).Fingers(guides,hung.ways):null
  let stray=null // the loose single hairs round the outline (stray.js)
  const face=stage.bone('EyeLeft')
  let room=scene.environment,still=shared.roomLight.value,round=0
  const step=(dt,t)=>{
    renderer.getDrawingBufferSize(size)
    shared.pixels.value=size.y
    light(stage.light.key,shared.keyWay,shared.keyLight)
    light(stage.light.rim,shared.rimWay,shared.rimLight)
    stage.wind?.at(face.getWorldPosition(P),W)
    // Below a stiff breeze lashes and brows only tremble; the push grows with the square of the wind.
    const s=W.length(),push=Math.min(1,s*s/160)
    shared.breath.value.copy(W).multiplyScalar(s>.1?push/s*(1+.35*Math.sin(t*61)+.25*Math.sin(t*83+1)):0)
    // Another place, or the same one turned, is another room.
    if(scene.environment!==room){room=scene.environment;still=readRoom(renderer,room,scene.environmentIntensity);round=NaN}
    if(scene.environmentRotation.y!==round){round=scene.environmentRotation.y;shared.roomLight.value=turnedRoom(still,round);shared.roomRound.value.set(Math.cos(round),Math.sin(round))}
    probe.step()
    short.step()
    if(long){
      guides.wet=shared.wet.value
      fingers?.step(dt)
      guides.step(dt)
      long.step(dt,t)
      stray?.step(dt,t)
    }
  }
  const flag=(name,kind,extra={})=>({name,kind:'switch',value:true,set:on=>short.show(kind,on),...extra})
  const controls=[
    {name:'Wet hair',kind:'range',min:0,max:1,step:.01,value:0,set:v=>{shared.wet.value=v},main:true},
    ...(long?[{name:'Hair',kind:'switch',value:true,set:on=>long.show(on)}]:[]),
    ...(fingers?[{name:'Tuck behind her ears',kind:'button',press:()=>fingers.play('tuck_left','tuck_right')},{name:'Back over her shoulders',kind:'button',press:()=>fingers.play('back_left','back_right')},{name:'Back to her style',kind:'button',press:()=>fingers.style()}]:[]),
    flag('Brows','brow'),flag('Lashes','lash'),flag('Down','down',{hint:'The fine pale hair of bare skin'})
  ]
  step(0,0)
  // Curly hair stands off in tufts of its own (`tufts` in long.js); single hairs over it would be too many (hair_stray.py holds the same number).
  if(long&&!long.own&&(data.scalp.curls??0)<=.5&&new URLSearchParams(location.search).get('stray')!=='0')stray=await (await import('./hair/stray.js')).Stray.load(stage,long)
  return {step,controls,probe,short,long,guides,fingers,shared,data,get stray(){return stray},dispose(){stray?.dispose();long?.dispose();guides?.dispose();short.dispose();probe.dispose();optics.hairLobes.value.dispose();optics.hairShares.value.dispose()}}
}
