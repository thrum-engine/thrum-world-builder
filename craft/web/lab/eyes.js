// Eyes: eyeballs of natural size, lids that close on them, tears, pupils that answer to light. Works on any character with data from
// thrum_pipeline.sculpt.joint.eyes_make. Who decides when to blink and where to look: workspace/studies/FACE.md, expressions.
//
// For others, on stage.others.eyes:
//   close.left, close.right   0..1, on top of whatever blinks ask for; wide -1..1 opens the eyes wider or narrows them
//   gaze                      {on, yaw, pitch} in degrees; while on, it decides where the eyes look
//   pupil                     {size: mm across or null for "as the light has it", now}
//   roots()                   where lashes grow, this frame, in the world: see lids.js. rootMap holds the same for a shader
//   lashPlaces                for each lash of this character's own: place along its lid, which lid, millimetres from the lash line. From lashes.py, in the order of its strands

import * as T from 'three'
import {Ball,LAMPS,loadLooks,lookTextures} from './eyes/ball.js'
import {Lashes} from './eyes/lashes.js'
import {LashShade} from './eyes/lashshade.js'
import {Levels} from './eyes/levels.js'
import {Lids,loadLids} from './eyes/lids.js'
import {Mirror,mirrorUniforms} from './eyes/mirror.js'
import {Wet} from './eyes/wet.js'

const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),DEG=Math.PI/180
const LASHES=2 // VERSION in lashes.py
const BRIGHT={Window:4.5,Shade:14,Sun:90,Evening:3.2,Studio:4.2,Flame:.12} // light on the face where 3.6 is the photograph's, going by what each place has in life
const REACH={yaw:35,down:-32,up:27} // how far eyes turn in their sockets before the head does

// Down in about an eighth of a second, up again in about a third: mean course of a spontaneous blink.
export const course=s=>s<0?0:s<.134?(x=>x*x*(3-2*x))(s/.134):s<.138?1:(x=>(1+.5*x)*Math.exp(-x))((s-.138)/.064)

export async function attach(stage){
  const [data,looks,own_]=await Promise.all([loadLids(stage.id,stage.name,stage.body),loadLooks(stage.id,stage.name),fetch(`/lab/eyes/${stage.id}/lashes.json`,{cache:'no-cache'}).then(r=>r.ok?r.json():null).catch(()=>null)])
  const {body,skeleton,meshes,scene}=stage,bone=n=>skeleton.bones.find(b=>b.name===n),head=bone('Head'),turned=[bone('EyeLeft'),bone('EyeRight')]
  const lids=new Lids(stage,data),forms=lids.eyes,about=data.about,textures=lookTextures(looks,stage.tier)
  // Between the strong hairs of the brows a portrait shows fine ones that nobody can tell apart. They lie on the skin as a stain: brow_hairs.py.
  // Beneath a brow the skin's own maps are led across from round about, browner than hers; the skin above it is paler. Between the two lies what three photographs show.
  // How deep it is in each colour settle_face.py has read from the portrait.
  // Older data belong to maps that still have the photographed brow in them: there the skin above stands in for all of it.
  if(own_?.version===LASHES&&own_.stain)new T.TextureLoader().loadAsync(`/lab/eyes/${stage.id}/brows.png?${own_.picture??own_.stain.join()}`).then(t=>{t.flipY=false;t.generateMipmaps=!!own_.stain_top;t.minFilter=own_.stain_top?T.LinearMipmapLinearFilter:T.LinearFilter;t.anisotropy=own_.stain_top?8:1;t.needsUpdate=true;lids.uniforms.browTop.value=own_.stain_top??1;lids.uniforms.browStain.value=t;lids.uniforms.browBox.value.set(...own_.stain);lids.uniforms.browBare.value=own_.picture?.7:1;if(own_.stain_depth)lids.uniforms.browDepth.value.set(...own_.stain_depth)}).catch(()=>console.warn(`${stage.name}: the stain of the brows is missing`))

  // Everything that stands still in the skull hangs here: inside, coordinates are those of the resting body.
  const rest=new T.Group(),sight={value:new T.Matrix3()},M=new T.Matrix4()
  rest.name='Eyes'
  rest.matrixAutoUpdate=false
  rest.matrix.copy(skeleton.boneInverses[skeleton.bones.indexOf(head)])
  head.add(rest)
  const see=(renderer,s,camera)=>{
    sight.value.setFromMatrix4(M.multiplyMatrices(camera.matrixWorldInverse,rest.matrixWorld)).transpose()
    lids.uniforms.lampUp.value.set(0,1,0).transformDirection(camera.matrixWorldInverse)
    mirror.follow(stage.light)
    lids.uniforms.lampShape.value.set(...(LAMPS[stage.light?.name]??LAMPS.Studio))
  }
  const white={value:new T.Vector3(...looks.about.white)},room=mirrorUniforms(),mirror=new Mirror(room)
  const balls=forms.map((f,i)=>new Ball(f,i,about,lids.uniforms,{...textures,...room,eyeSight:sight,whiteColour:white,lidColour:{value:new T.Vector3(...f.skin)},eyeHole:{value:new T.Vector3(...(looks.about.hole??[.030,.021,.029]))},irisOld:{value:looks.about.amounts?0:1},irisOwn:{value:new T.Vector2(...(looks.about.own??[0,0]))},eyeDeep:{value:looks.about.own?.14:.26},eyeOver:{value:new T.Vector2(...(looks.about.over??[0,0]))}})) // colours of an iris read before film.py came are used the way they were then
  lids.uniforms.lidTear.value=Math.max(.15,Math.min(1,looks.about.tear??1)) // who has hardly a bright line of tears has no bright drops on the rim either
  const wet=new Wet(forms,data,{...lids.uniforms,...room,eyeSight:sight,whiteColour:white,tearOwn:{value:looks.about.tear??1},whiteMap:textures.whiteMap})
  rest.add(...balls.map(b=>b.mesh),...wet.meshes)
  const middle=[0,1,2].map(c=>(forms[0].centre[c]+forms[1].centre[c])/2),levels=new Levels(stage.camera,v=>v.set(...middle).applyMatrix4(rest.matrixWorld))
  levels.pixel=lids.uniforms.eyePixel
  levels.hang(lids.mesh,about.levels)
  balls.forEach(b=>levels.hang(b.mesh,b.levels,see))
  wet.meshes.forEach((m,i)=>levels.hang(m,wet.levels[i],see))
  const old=['EyeLeft','EyeRight','EyeLeft_1','EyeRight_1','CorneaLeft','CorneaRight','TearsLeft','TearsRight','CaruncleLeft','CaruncleRight'].map(n=>meshes[n]).filter((m,i,a)=>m&&a.indexOf(m)===i&&m.visible)
  for(const m of old)m.visible=false

  const D=new T.Vector3(),P=new T.Vector3(),Q=new T.Quaternion()
  const own={next:1.4,at:-9,both:0},poke={at:-9}
  const part={
    replaces:['blink','lids'],lids,forms,balls,wet,levels,rest,about,looks:looks.about,
    close:{left:0,right:0},wide:0,gaze:{on:false,yaw:0,pitch:0},pupil:{size:null,now:looks.about.pupil_mm??3.6,light:true},idle:true,still:false,far:null, // still: nothing closes the lids but close, for pictures
    shut:[0,0],rootMap:lids.rootMap,lashPlaces:own_?.version===LASHES?own_.places:null,

    // Where lashes grow right now. May be asked before step has run in this frame.
    roots(){if(lids.time!==stage.time)settle(0,stage.time);if(grown!==lids.serial){lids.grow(rest.matrixWorld);grown=lids.serial}return lids.roots},
    blink(){own.at=stage.time;own.next=stage.time+2+4*Math.random()},

    step(dt,t){
      if(lids.time!==t||dt===0)settle(dt,t)
      if(lashes)part.roots()
      shade.step()
    },
    // How far along a ray the open eye is, so that a finger can come too near.
    touch(ray){
      let best=null
      forms.forEach((e,i)=>{
        P.set(...e.centre).applyMatrix4(rest.matrixWorld);const {origin:o,direction:d}=ray.ray,r=(e.R+.4)*.001
        D.copy(P).sub(o);const b=D.dot(d),q=b*b-D.lengthSq()+r*r
        if(q<0)return
        const s=b-Math.sqrt(q);D.copy(o).addScaledVector(d,s).applyMatrix4(M.copy(rest.matrixWorld).invert())
        const n=[D.x-e.centre[0],D.y-e.centre[1],D.z-e.centre[2]],l=Math.hypot(...n),u=n.map(v=>v/l),k=e.place(u),a=e.angle(u),at=j=>{const x=k*95,i0=Math.min(94,x|0),o=4*(j*96+i0)+1;return lids.now[o]+(lids.now[o+4]-lids.now[o])*(x-i0)}
        if(k>0&&k<1&&a<at(2*i)&&a>at(2*i+1)&&(best===null||s<best))best=s
      })
      return best
    },
    controls:[
      {name:'Close the eyes',kind:'range',main:true,min:0,max:1,step:.01,value:0,set(v){part.close.left=part.close.right=v}},
      {name:'Look sideways',kind:'range',main:true,min:-REACH.yaw,max:REACH.yaw,step:1,value:0,hint:'Both this and the next at 0 lets the character look where it likes',set(v){part.gaze.yaw=v;part.gaze.on=!!(part.gaze.yaw||part.gaze.pitch)}},
      {name:'Look up or down',kind:'range',min:REACH.down,max:REACH.up,step:1,value:0,set(v){part.gaze.pitch=v;part.gaze.on=!!(part.gaze.yaw||part.gaze.pitch)}},
      {name:'Wide or narrow',kind:'range',min:-1,max:1,step:.01,value:0,set(v){part.wide=v}},
      {name:'Pupils',kind:'range',min:0,max:7.5,step:.1,value:0,hint:'Width in millimetres. 0 leaves them to the light',set(v){part.pupil.size=v<1.6?null:v}},
      {name:'Redness',kind:'range',min:0,max:3,step:.05,value:1,set(v){balls.forEach(b=>{b.uniforms.eyeVeins.value=.75*v})}},
      {name:'Blink',kind:'button',press(){part.blink()}}
    ],
    dispose(){
      part.lashes(false)
      stage.blink=blinkWas
      for(const m of old)m.visible=true
      lids.dispose();balls.forEach(b=>b.dispose());wet.dispose();mirror.dispose();shade.dispose();rest.removeFromParent()
      for(const t of Object.values(textures))t.value.dispose()
    }
  }
  let grown=-1,lashes=null
  const shade=new LashShade(stage)
  // The page's stand-in lashes. Off unless asked for, because the hair study draws the real ones.
  part.lashes=(on,look)=>{if(lashes){lashes.dispose();lashes=null}if(on){lashes=new Lashes(lids,look);scene.add(lashes.mesh);grown=-1;part.roots()}return lashes}
  part.drawn=()=>lashes
  const blinkWas=stage.blink
  stage.blink=()=>part.blink()

  // ---- pupils: the formula of Watson and Yellott for how wide they stand in how much light, reached with a delay, faster down than up
  let flux=null
  const waiting=[]
  function pupils(dt,t){
    const place=stage.light?.now
    let f=1.1*(scene.environmentIntensity??0)*(scene.environment?1:0)*3
    head.getWorldQuaternion(Q);D.set(0,.05,1).applyQuaternion(Q).normalize()
    scene.traverse(o=>{if(o.isDirectionalLight&&o.visible){P.copy(o.position).sub(o.target.position).normalize();f+=o.intensity*Math.max(0,P.dot(D)+.12)}})
    if(place)f*=(BRIGHT[stage.light.name]??5.5)/(3.3+.6*(place.key?.E??0)) // the camera hides how bright a place is, the eye does not
    const open=Math.max(.05,1-Math.max(...part.shut));f*=open
    waiting.push([t,f]);while(waiting.length>1&&waiting[1][0]<=t-.23)waiting.shift()
    flux=waiting[0][1]
    // In the photograph's own light they stand as they did there; the formula says how they change from that.
    const curve=x=>{const p=(6.7*x)**.41;return 7.75-5.75*p/(p+2)},usual=curve(4.3),mine=looks.about.pupil_mm??usual
    const there=stage.light?.name==='Photograph'||!part.pupil.light
    let want=part.pupil.size??(there?mine:clamp(curve(Math.max(.02,flux))+(mine-usual),1.9,7.6))
    if(!part.pupil.size&&!part.still)want+=.09*Math.sin(t*1.9)+.06*Math.sin(t*3.1+1) // they are never quite still
    const s=part.pupil,k=dt?1-Math.exp(-dt/(want<s.now?.25:1.1)):1
    s.now+=(want-s.now)*(part.pupil.size&&!dt?1:k)
    balls.forEach(b=>{b.uniforms.eyePupil.value=s.now/2/(looks.about.amounts?1.14:1)}) // what one sees is the pupil through the cornea, which makes it look that much wider
  }

  function settle(dt,t){
    // ---- how far shut
    const ex=stage.others?.expressions,W=stage.weights??{}
    let left=W.BlinkLeft??0,right=W.BlinkRight??0
    if(ex?.lids){left=Math.max(left,ex.lids.left??0,ex.life?.shut?.[0]??0);right=Math.max(right,ex.lids.right??0,ex.life?.shut?.[1]??0)}
    else if(part.idle){if(t>own.next){own.at=t;own.next=t+Math.min(14,Math.exp(1.55+.62*Math.sqrt(-2*Math.log(Math.random()+1e-9))*Math.cos(6.283*Math.random())))}}
    if(!ex?.lids){const b=course(t-own.at);left=Math.max(left,b);right=Math.max(right,b)}
    if(stage.hands?.some(h=>h.on&&h.topic==='eyes'))poke.at=t
    const p=Math.exp(-Math.max(0,t-poke.at-.25)/.12)*(poke.at>=0?1:0)
    if(part.still)left=right=0
    part.shut[0]=clamp(Math.max(left,part.close.left,p));part.shut[1]=clamp(Math.max(right,part.close.right,p))
    // ---- where to look. The stage turns both eye bones by one angle; each eye is then pointed at the same spot, so near things are looked at with both.
    rest.updateWorldMatrix(true,false)
    if(part.gaze.on){const a=part.gaze.yaw*DEG,b=part.gaze.pitch*DEG;D.set(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b))}
    else D.set(0,0,1).applyQuaternion(turned[0].quaternion)
    let yaw=Math.atan2(D.x,D.z),pitch=Math.asin(clamp(D.y,-1,1))
    if(!Number.isFinite(yaw+pitch))yaw=pitch=0 // whoever turns the eyes has lost the way: they look straight ahead then, and do not vanish
    yaw=clamp(yaw,-REACH.yaw*DEG,REACH.yaw*DEG);pitch=clamp(pitch,REACH.down*DEG,REACH.up*DEG)
    D.set(Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch))
    const far=clamp((part.far??(stage.look?P.set(...middle).applyMatrix4(rest.matrixWorld).distanceTo(stage.look.target):2))||2,.14,60)
    forms.forEach((e,i)=>{
      const out=i?-1:1,v=[0,1,2].map(c=>middle[c]+far*D.getComponent(c)-e.centre[c]),l=Math.hypot(...v)
      let x=v[0]/l,y=v[1]/l,z=v[2]/l
      // While the lids are down the eye rolls a little down and in.
      const down=1.6*DEG*part.shut[i],in_=1.0*DEG*part.shut[i];y-=down;x-=out*in_
      const h=Math.hypot(x,z),sx=z/h*out,sz=-x/h*out,k=about.eye.kappa,c=Math.cos(k),s=Math.sin(k)
      const n=[x*c+sx*s,y*c,z*c+sz*s],m=Math.hypot(...n)
      e.now=n.map(q=>q/m)
      e.shut=part.shut[i];e.wide=part.wide
      balls[i].aim()
    })
    lids.solve()
    lids.serial=(lids.serial??0)+1
    pupils(dt,t)
  }
  part.settle=settle
  settle(0,stage.time??0)
  return part
}
