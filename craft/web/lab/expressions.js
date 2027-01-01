// Feelings, a face at rest that is alive, and every single movement, on any character. What a feeling does: feelings.js. What a face does by itself: life.js.
// How this shares the face with speech, mouth, eyes and skin: workspace/studies/FACE.md.

import {Face,loadFace} from './face.js'
import {ALSO,Feelings,NAMES} from './feelings.js'
import {CHANNELS,Life,Moods} from './life.js'

export const MOODS=['Smile','SmileTeeth','Laugh','Surprise','Sad','Worry','Anger','Disgust','Doubt','Smirk','Frown','Scrunch','Kiss','Yawn']
export {NAMES as FEELINGS}
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x))
// The ten names of the first build keep working, as the nearest of the new shapes.
const OLD={SmileWide:{SmileTeeth:1},Pucker:{LipsRound:1},Funnel:{LipsForward:1},Squint:{LidTightLeft:1,LidTightRight:1,CheekUpLeft:.4,CheekUpRight:.4},Snarl:{NoseWrinkleLeft:1,NoseWrinkleRight:1,UpperLipUp:.8}}
const LIMIT=.35 // how far past the strongest natural face a sum may go before it is held back
const NECK=.11 // metres from the base of the neck to where the head turns, for sliding the head forward

export async function attach(stage){
  const {T,body,skeleton,meshes}=stage,data=await loadFace(stage.id),face=new Face(stage.renderer,body,skeleton,data),shapes=new Set(face.names)
  face.setTeeth(meshes.LowerTeethGums)
  const moods=new Moods(MOODS),life=new Life(),feelings=new Feelings(life),bone=n=>skeleton.bones.find(b=>b.name===n)
  const jaw=bone('Jaw'),jawRest=jaw.position.clone(),eyes=[bone('EyeLeft'),bone('EyeRight')],head=bone('Head'),neck=bone('Neck'),chest=['Spine','Spine1','Spine2'].map(bone),shoulders=[bone('LeftShoulder'),bone('RightShoulder')]
  let seen='',turned=0 // where the presence study has her eyes
  const now={},mood={},lids={left:0,right:0},strain={},read={},given=new Map(),E=new T.Euler(0,0,0,'YXZ'),Q=new T.Quaternion(),stats={ms:0}
  const wish={look:{yaw:0,pitch:0,hold:0},head:{pitch:0,yaw:0,roll:0,forward:0},breath:{rate:1,deep:1,hold:0},shoulders:0,still:0,shake:0,tears:0}
  // Which shapes come as a pair, so that BrowDown drives BrowDownLeft and BrowDownRight.
  const pairs=new Map(face.names.filter(n=>n.endsWith('Left')&&shapes.has(n.slice(0,-4)+'Right')).map(n=>[n.slice(0,-4),[n,n.slice(0,-4)+'Right']]))
  let table,halves,most,uses
  const choose=own=>{
    table=Object.fromEntries(face.names.map(n=>[n,CHANNELS.map(c=>face.shape(n,c,own))]))
    halves=Object.fromEntries(face.names.map(n=>[n,CHANNELS.map(c=>face.half(n,c,own))]))
    // The strongest face in the library, by region: sums of several shapes are held near that.
    uses=Object.fromEntries(MOODS.map(m=>[m,table[m].map(v=>Math.hypot(...v))])) // how much each mood does with each region
    most=face.spans.map(([,row,n])=>Math.max(...MOODS.map(m=>{let s=0;for(let k=row;k<row+n;k++){let v=0;for(const c of table[m])v+=c[k];s+=v*v}return Math.sqrt(s)})))
    // Which corner of the mouth goes first and further: the side that does more in this person's own smile.
    const S=table.Smile[2],H=halves.Smile[2],[,row,n]=face.spans[2],M=data.space.measures,L=data.space.about.measures
    if(H){const a=L.indexOf('corner raise left'),b=L.indexOf('corner raise right');let l=0,r=0;for(let k=0;k<n;k++){l+=M[a*face.size+row+k]*S[row+k];r+=M[b*face.size+row+k]*S[row+k]}life.habit=l>=r?1:-1;part_.skew=l-r}
    // One-sided faces: which side it is in this person's own picture, or in the shared set.
    const sum=(name,c,what)=>{const a=L.indexOf(what);let v=0;for(let k=0;k<face.size;k++)v+=M[a*face.size+k]*table[name][c][k];return v}
    life.sides={Smirk:sum('Smirk',2,'corner raise left')+sum('Smirk',2,'corner out left')>=sum('Smirk',2,'corner raise right')+sum('Smirk',2,'corner out right')?1:-1,Doubt:sum('Doubt',0,'brow raise left')>=sum('Doubt',0,'brow raise right')?1:-1}
  }
  const part_={skew:0}
  // How this person's face rests in their own portrait: a little of some single movements, below nothing too (lips that roll out instead of in).
  const base=new Float32Array(face.size)
  let resting=data.rest?.shapes??{}
  const rest=shapes=>{base.fill(0);for(const n in resting=shapes)if(shapes[n])for(const s of table[n]??[])for(let k=0;k<base.length;k++)base[k]+=shapes[n]*s[k]}
  // And how lids and brows of each mood lie in this person's own photograph of it, beyond what her shapes make of them: {Laugh: {LidWideLeft: -.2}}.
  const TWO=2*face.spans[0][2],mend=new Float32Array(TWO),trims={}
  const trim=moods=>{for(const m of MOODS)delete trims[m];for(const m in moods??{}){const t=trims[m]=[new Float32Array(TWO),new Float32Array(TWO)];for(const n in moods[m])for(const s of table[n]??[]){const to=t[+n.startsWith('Lid')],w=moods[m][n];for(let k=0;k<TWO;k++)to[k]+=w*s[k]}}}
  choose(true);rest(resting);trim(data.rest?.moods)

  // ---- show it: the morph targets of the first build go quiet, the skin reads the moving face instead
  for(const m of Object.values(meshes))m.morphTargetInfluences?.fill(0)
  const undo=[stage.patch(body,'expressions',face.shown),stage.patch(body.customDepthMaterial,'expressions',face.edit)],hung=[]
  ;['left','right'].forEach((s,i)=>{const S=s==='left'?'Left':'Right';for(const [kind,sink] of [['Tears',.0012],['Caruncle',.0012]])if(meshes[kind+S])hung.push(face.hang(meshes[kind+S],i,data.own[kind.toLowerCase()+'_'+s],sink))})
  if(stage.surface)stage.surface.face=(v,d)=>face.at(v,d)
  // The skin is finished after mouth has had its say about the jaw, and before the bones are posed.
  const poseWas=stage.pose,moved=new T.Vector3()
  stage.pose=()=>{face.setJaw(jaw.quaternion,moved.subVectors(jaw.position,jawRest));face.draw();poseWas()}
  const blinkWas=stage.blink
  stage.blink=()=>life.blink(stage.time,1) // wind in the eyes, or a big jump of the gaze
  // While a feeling holds the gaze, the stage does not let it stray. The presence study's own gaze reads `wish` instead.
  const beforeWas=stage.before,was=new T.Vector3()
  const before=(dt,t)=>{
    const l=stage.look
    if(!l||stage.replaced.has('gaze')||life.bearing.look.hold<.5)return beforeWas(dt,t)
    const on=l.on;was.copy(l.target);l.on=true;l.target.copy(stage.camera.position);beforeWas(dt,t);l.on=on;l.target.copy(was)
  }
  if(beforeWas)stage.before=before

  // ---- One shape in one region, so much on her left and so much on her right.
  const EYE=face.spans[0][2],LOW=face.spans[2]
  const add=(name,c,l,r)=>{
    into(face.psi,name,c,l,r)
    if(whole.has(name))into(face.mooded,name,c,l,r)
  }
  const whole=new Set(MOODS),into=(psi,name,c,l,r)=>{
    const s=table[name][c]
    if(c<2){for(let k=0;k<EYE;k++){psi[k]+=l*s[k];psi[EYE+k]+=r*s[EYE+k]}return}
    const h=halves[name][c],[,row,n]=LOW,d=h?l-r:0,w=h?r:(l+r)/2
    for(let k=0;k<n;k++)psi[row+k]+=w*s[row+k]+(d?d*h[k]:0)
  }
  // What is wanted this frame: whole-face shapes by region, five for the left and five for the right, and single movements, left and right.
  const parts=Object.fromEntries(MOODS.map(m=>[m,new Float32Array(10)])),single={},where={}
  const put=(name,l,r)=>{
    if(!l&&!r)return
    let q=where[name]
    if(!q){
      const [shape,region]=name.split('.')
      q=where[name]=region?parts[shape]?{part:parts[shape],c:CHANNELS.indexOf(region)}:{}:shapes.has(name)&&!parts[name]?{one:name}:pairs.has(name)?{pair:pairs.get(name)}:OLD[name]?{old:Object.entries(OLD[name])}:parts[name]?{part:parts[name]}:{}
    }
    if(q.part){if(q.c>=0){q.part[q.c]+=l;q.part[q.c+5]+=r}else for(let c=0;c<5;c++){q.part[c]+=l;q.part[c+5]+=r}}
    else if(q.one){const w=single[q.one]??=[0,0];w[0]+=l;w[1]+=r}
    else if(q.pair){for(const i of [0,1]){const v=i?r:l,w=single[q.pair[i]]??=[0,0];w[0]+=v;w[1]+=v}}
    else if(q.old)for(const [n,k] of q.old)put(n,k*l,k*r)
  }

  const headAt=new T.Vector3();let tall=head.getWorldPosition(headAt).y,bounce=0,jumping=false // how fast the head goes up and down, in metres a second
  // Sitting for a picture (stage.portrait=true): whoever else moves the eyes, both look into the lens.
  const eyeAt=new T.Vector3(),toLens=new T.Vector3(),skull=new T.Quaternion()
  function lens(){
    head.updateWorldMatrix(true,false);eyeAt.copy(eyes[0].position).add(eyes[1].position).multiplyScalar(.5)
    toLens.copy(stage.camera.position).sub(head.localToWorld(eyeAt)).applyQuaternion(head.getWorldQuaternion(skull).invert()).normalize()
    const side=clamp(Math.atan2(toLens.x,toLens.z),-.6,.6),up=clamp(Math.asin(clamp(toLens.y,-1,1)),-.5,.4)
    for(const e of eyes)e.quaternion.setFromEuler(E.set(-up,side,0))
  }

  const part={
    replaces:['face','blink'],now,mood,lids,strain,wish,face,moods,feelings,life,stats,glance:life.glance,jaw:face.jaw,glsl:face.glsl,uniforms:face.uniforms,frozen:false,
    own:data.own.about.own??[], // the expressions this character has pictures of
    chosen:'Calm',strength:.85,  // what the visitor picked
    choose:own=>{choose(own);rest(resting);trim(own?data.rest?.moods:null)}, // choose(false) shows the shared shapes instead of her own, to compare
    trim,                        // trim({Laugh: {LidWideLeft: -.2}}): the same for lids and brows of a mood
    rest,                        // rest({LidWideLeft: .2}): how the face rests, instead of what was read from her portrait (rest_pose.py). rest({}): as sculpted
    // feel('Joy', .8), feel({Joy: .5, Surprise: .3}), feel(null). Old names of the first round still work. feel(part.mood) means: back to what the visitor picked.
    feel(m,s=1){if(m===mood)part.chosen==='Calm'?feelings.feel(null):feelings.feel(part.chosen,part.strength);else feelings.feel(m==='Calm'?null:m,s)},
    hold:mix=>moods.hold(mix),   // one face or a mix, held still: hold({Smile: 1}), hold(null)
    tell:(what,amount=1)=>life.tell(what,amount,stage.time),
    at:(v,d)=>face.at(v,d),
    // Google's own numbers from elsewhere, such as a fitted clip: fill the array, and it is added on top.
    raw(topic){if(!given.has(topic))given.set(topic,new Float32Array(face.size));return given.get(topic)},
    pick:all=>face.pick(all),

    step(dt,t){
      const start=performance.now(),W=stage.gather?.()??stage.weights,{psi}=face,has=n=>!!stage.replaced?.has(n)
      const talk=clamp(W.Talk??0)
      life.talking+=(talk-life.talking)*(1-Math.exp(-dt/.4))
      if(dt>0){ // whoever runs or hops has no small thoughts crossing their face
        const y=head.getWorldPosition(headAt).y,fast=Math.min(5,Math.abs(y-tall)/dt);tall=y;bounce+=(fast-bounce)*(1-Math.exp(-dt/.5))
        if(bounce>.35){if(!jumping)life.letGo(.3);life.nextThought=Math.max(life.nextThought,t+1.2)}
        jumping=bounce>.35
      }
      for(const m of MOODS)parts[m].fill(0)
      for(const n in single)single[n][0]=single[n][1]=0
      if(stage.portrait)lens()
      if(!part.frozen){
        life.ordered=has('blinking');life.steady=has('sway');life.guided=has('gaze') // the presence study decides then
        const there=stage.others?.presence,at=there?.now?.gaze
        if(at!==seen){if(/thing|away/.test(at)&&/eyes|mouth/.test(seen))turned=t+.07;seen=at}
        if(turned&&t>turned){turned=0;life.looked(there?.gaze?.g?.[1]??0)}
        feelings.step(dt,t);life.pose(!!stage.portrait)
        const L=feelings.muscles.get('Laugh.face');life.laugh=clamp((L?(L.x[0]+L.x[1])/2:0)+moods.level.Laugh[2]+(W.Laugh??0))*(1-talk)
        life.step(dt,t);moods.step(dt)
        for(const [n,m] of feelings.muscles)put(n,m.x[0],m.x[1])
      }
      for(const m of MOODS){const v=moods.level[m],w=W[m]??0,p=parts[m];for(let c=0;c<5;c++){p[c]+=v[c]+w;p[c+5]+=v[c]+w}}
      for(const n in life.extra){const w=life.extra[n];typeof w==='number'?put(n,w,w):put(n,w[0],w[1])}
      for(const n in W)if(W[n]&&!parts[n])put(n,W[n],W[n])
      psi.fill(0);mend.fill(0);face.mooded.fill(0)
      // ---- Whole faces share each region. One that hardly uses it takes nothing from the others: happily surprised is the mouth of one and the brows of the other.
      const felt=MOODS.filter(m=>parts[m].some(v=>Math.abs(v)>1e-4)),laugh=clamp(life.ha)
      for(let c=0;c<5;c++){
        const all=life.apex(t+3*c)*(c===3||c===4?1-talk:c===2?1-.25*talk:1)
        for(const m of felt){
          const use=uses[m][c];if(use<1e-6)continue
          const k=[0,0]
          for(const i of [0,1]){
            const w=parts[m][c+5*i];if(Math.abs(w)<1e-4)continue
            let load=0;for(const o of felt)load+=Math.max(0,parts[o][c+5*i])*Math.min(1,uses[o][c]/use)
            k[i]=all*w/Math.max(1,load)
          }
          if(!k[0]&&!k[1])continue
          // laughing goes back and forth between the open laugh and this person's big smile
          if(m==='Laugh'&&c>1){
            // A held photograph is the full recorded pose. Only spontaneous
            // laughter cycles between this pose and a smile with each breath.
            const open=c===2?.5+.5*laugh:laugh
            const closed=k.map((v,i)=>v*(1-open)*(1-clamp(moods.level.Laugh[c]/Math.max(1e-6,parts[m][c+5*i]))))
            add(m,c,k[0]-closed[0],k[1]-closed[1])
            add('SmileTeeth',c,closed[0],closed[1])
          }
          else add(m,c,k[0],k[1])
          const t=c<2&&trims[m]?.[c]
          if(t)for(let j=0;j<TWO;j++)mend[j]+=k[+(j>=TWO/2)]*t[j]
        }
      }
      // ---- single movements: sliders, speech, feelings, and what a face does by itself
      for(const n in single){const l=Math.max(0,single[n][0]),r=Math.max(0,single[n][1]);if(l||r)for(let c=0;c<5;c++)add(n,c,l,r)}
      face.press=clamp(Math.max(...single.LipsIn??[0])) // pressed lips also fold in, which no sum of numbers can do
      const lean=life.lean(t)*clamp(moods.level.Smile[2]+moods.level.SmileTeeth[2]+moods.level.Smirk[2])
      if(lean)for(let c=0;c<5;c++)add(lean>0?'CornerUpLeft':'CornerUpRight',c,Math.abs(lean),Math.abs(lean))
      face.filmed.fill(0)
      for(const g of given.values())for(let k=0;k<psi.length;k++){psi[k]+=g[k];face.filmed[k]+=g[k]}
      // ---- hold back what no face does
      face.spans.forEach(([,row,n],i)=>{let s=0;for(let k=row;k<row+n;k++)s+=psi[k]*psi[k];s=Math.sqrt(s);const top=most[i];if(s>top){const k=top*(1+LIMIT*Math.tanh((s/top-1)/LIMIT))/s;for(let j=row;j<row+n;j++){psi[j]*=k;face.mooded[j]*=k}}})
      // ---- how this person rests: sitting for a picture, and whenever she is alive. With "Alive at rest" off, the sculpt as it is
      face.still.fill(0)
      const awake=stage.portrait?1:life.level
      if(awake)face.spans.forEach(([,row,n],i)=>{
        let busy=i>1?talk:0
        // Brows and lids keep it under every mood: a mood is read as the change from this person's resting picture. Lips do not, they have to meet or part exactly
        if(i>1)for(const m of felt)for(const c of [2,3,4,7,8,9])busy=Math.max(busy,parts[m][c])
        const k=awake*(1-clamp(busy))
        if(k)for(let j=row;j<row+n;j++)psi[j]+=face.still[j]=k*(base[j]+(i<2?mend[j]:0))
      })
      // ---- lids and eyes
      const recorded=stage.others?.speech?.now?.blink??0
      lids.left=Math.max(recorded,life.shut[0],W.BlinkLeft??0);lids.right=Math.max(recorded,life.shut[1],W.BlinkRight??0)
      const mine=!has('lids') // the eyes study may close them instead
      face.shut[0]=mine?lids.left:0;face.shut[1]=mine?lids.right:0
      const led=stage.others?.eyes?.gaze // the eyes may be told where to look, past the stage's own look
      eyes.forEach((e,i)=>{const g=face.gaze[i];if(!led?.on)return g.set(0,0,1).applyQuaternion(e.quaternion);const a=clamp(led.yaw,-35,35)*Math.PI/180,b=clamp(led.pitch,-32,27)*Math.PI/180;g.set(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b))})
      face.solve()
      hung.forEach(h=>h.step())
      // ---- jaw, head, breath. The stage puts the bones back before every frame. Where the presence study moves head and chest, it adds `wish` itself.
      if(!stage.others?.mouth){jaw.quaternion.copy(face.jaw.turn);jaw.position.copy(jawRest).add(face.jaw.move)}
      const h=life.head,B=life.bearing,b=life.breath.rise+.55*life.shake
      if(!has('sway')){
        const slide=Math.asin(clamp(h.forward/NECK,-.4,.4))
        for(const [o,w] of [[neck,.45],[head,.55]])o.quaternion.multiply(Q.setFromEuler(E.set(h.pitch*w+(o===neck?slide:-slide),h.yaw*w,-h.roll*w)))
      }
      if(!has('breath')){
        chest.forEach((o,i)=>o.quaternion.multiply(Q.setFromEuler(E.set(-b*[.003,.007,.010][i],0,0))))
        neck.quaternion.multiply(Q.setFromEuler(E.set(.016*b,0,0)))
      }
      if(!has('breath')||!has('sway'))shoulders.forEach((o,i)=>o.quaternion.multiply(Q.setFromEuler(E.set(0,0,(i?-1:1)*((has('breath')?0:.010*b)+(has('sway')?0:.055*B.shoulders))))))
      // ---- for the others
      Object.assign(wish.look,B.look);Object.assign(wish.head,h);wish.breath.rate=B.rate;wish.breath.deep=B.deep;wish.breath.hold=B.hold;wish.shoulders=B.shoulders;wish.still=B.still;wish.shake=life.shake;wish.tears=B.tears
      feelings.felt(mood);for(const n of NAMES)mood[n]??=0
      for(const m of MOODS){const n=ALSO[m]??m;if(n in mood)mood[n]=clamp(Math.max(mood[n],moods.level[m][2]+(W[m]??0)))}
      face.measure(read)
      for(const S of ['Left','Right']){
        const s=S.toLowerCase(),m=k=>read[`${k} ${s}`]
        strain['BrowRaise'+S]=clamp(m('brow raise')/7);strain['Frown'+S]=clamp(m('brow draw')/8);strain['CrowsFeet'+S]=clamp((m('cheek raise')-1)/7)*clamp(1.35-face.eyes[S==='Left'?0:1].open)
        strain['SmileFold'+S]=clamp((m('corner raise')+m('corner out'))/15);strain['NoseWrinkle'+S]=clamp(m('nose raise')/4.5)
      }
      for(const n in now)if(!(n in W))now[n]=0
      Object.assign(now,W)
      for(const n in single)now[n]=clamp(Math.max(single[n][0],single[n][1]))
      for(const [n,[a,b]] of pairs)if(single[a]||single[b])now[n]=clamp(((single[a]?.[0]??0)+(single[b]?.[1]??0))/2)
      for(const m of MOODS)now[m]=clamp((parts[m][2]+parts[m][7])/2)
      now.JawOpen=clamp(read['jaw drop']/data.space.about.jaw_mm);now.BlinkLeft=lids.left;now.BlinkRight=lids.right
      stats.ms+=(performance.now()-start-stats.ms)*.05
    },

    controls:[
      {name:'Feeling',kind:'choice',main:true,options:['Calm',...NAMES],value:'Calm',set(m){part.chosen=m;feelings.feel(m==='Calm'?null:m,part.strength)}},
      {name:'How strongly',kind:'range',main:true,min:0,max:1,step:.01,value:.85,set(v){part.strength=v;if(part.chosen!=='Calm')feelings.feel(part.chosen,v)}},
      ...(data.own.about.own?.length?[{name:'Own way of moving',kind:'switch',value:true,hint:'Expressions read from pictures of this person. Off: the ones every character shares',set:choose}]:[]),
      {name:'Alive at rest',kind:'switch',value:true,hint:'Blinks, glances, breathing, swallowing and small movements',set(on){life.level=+on}},
      {name:'Blink',kind:'button',press(){life.blink(stage.time,1)}}
    ],
    dispose(){
      undo.forEach(f=>f());hung.forEach(h=>h.undo())
      if(stage.surface)stage.surface.face=null
      stage.blink=blinkWas
      stage.pose=poseWas
      if(stage.before===before)stage.before=beforeWas
      jaw.quaternion.identity();jaw.position.copy(jawRest)
      face.dispose()
    }
  }
  return part
}
