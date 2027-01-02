// Skin that light travels through. Colour comes from melanin and blood, worked out per character by thrum_pipeline/sculpt/joint/skin.py.
//
// Light is gathered on the skin itself, in the texture layout: once for lamps with their shadows, and a few directions a frame for soft light
// with the body's own shadow. Blurring that map by the distances light travels in skin gives soft shadow edges, red ones, and lit ears.
// The picture then reads the map, adds what the finest relief does to light that stays near where it went in, and the shine on top.
// Close up the lamps' map is twice as fine and both kinds of light are renewed in every frame; from a portrait's distance on they take turns.
// When nothing moves, nothing is redrawn.

import {inflate} from './unpack.js'
import {Maps} from './skin/maps.js'
import {micro} from './skin/micro.js'
import {mirror} from './skin/mirror.js'
import {creases} from './skin/creases.js'
import {hands} from './skin/hands.js'
import {nails} from './skin/nails.js'
import {CLOSE,ROUGH,SHINE,SKY,SLOPE,SPREAD,THIN,WHOLE,cloth,constants,dress} from './skin/shader.js'

const HOME='/lab/skin/',DIRECTIONS=64,FINE=1024,BROAD=512 // sides of the lamps' map close up and further away
const HAIR_BEHIND=.2 // long hair lies on the backs of ears: so much of the light from there is left. In her photographs an ear among hair does not glow, but for its very rim

async function get(url,kind,missing){
  const r=await fetch(url,{cache:'no-cache'}).catch(()=>null)
  if(!r?.ok||/text\/html/.test(r.headers.get('content-type')??''))throw new Error(missing??`${url} is missing`)
  return r[kind]()
}

export async function attach(stage){
  const {T,renderer,scene,camera,body,skeleton,id,tier}=stage
  const folder=new URLSearchParams(location.search).get('skin')??id // ?skin=… tries another bake on this body
  const none=`${stage.name??id} has no skin maps yet. Make them with: python -m thrum_pipeline.sculpt.joint.skin bake … --as ${id}`
  const [person,model,shared,tones]=await Promise.all([get(`${HOME}${folder}/skin.json`,'json',none),get(HOME+'model.json','json'),get(HOME+'shared.json','json'),get(HOME+'tones.json','json').catch(()=>({}))])
  const freckles=tier==='phone'||!person.marks_fine?person.marks:person.marks_fine
  const own=(file,kind)=>get(`${HOME}${folder}/${file}`,kind,none),all=(file,kind)=>get(HOME+file,kind)
  const [tableBin,ownTable,seeds,fieldsBlob,pigmentBlob,faceBlob,glossBlob,marksBlob,thinBin,restBlob]=await Promise.all([all('model.bin','arrayBuffer'),person.table?own(person.table,'arrayBuffer'):null,all(shared.relief.file,'arrayBuffer'),all(shared.fields.file,'blob'),own(person.pigment,'blob'),person.face?own(person.face,'blob'):null,person.face_gloss?Promise.all([own(person.face_gloss,'blob'),person.face_relief?own(person.face_relief,'blob'):null]):null,freckles?own(freckles,'blob'):null,own(person.thin,'arrayBuffer').then(b=>inflate(new Uint8Array(b))),person.rest?own(person.rest,'blob'):null])
  const k=constants(model,shared,person),trash=[],keep=o=>(trash.push(o),o)
  // Painted brows fill in where few real hairs stand, and go once there are as many as a brow has.
  const stand=await get(`/lab/hair/${id}/face.json`,'json').then(j=>j.short.reduce((n,s)=>n+(s.kind==='brow'?s.count:0),0)).catch(()=>0)
  const freckled=!!person.freckle_takes,painted=freckled?1:1-Math.min(1,Math.max(0,(stand-800)/500)) // where there are freckles, they have the place of painted brows in the maps

  // ---- what was measured, as textures
  const tex=(t,o)=>{Object.assign(t,{needsUpdate:true,flipY:false,colorSpace:T.NoColorSpace,...o});return keep(t)}
  const smooth={minFilter:T.LinearFilter,magFilter:T.LinearFilter},mip={minFilter:T.LinearMipmapLinearFilter,magFilter:T.LinearFilter,generateMipmaps:true}
  // Several pictures as the layers of one texture. A picture may hold more than one layer, one below the other.
  async function stack(side,blobs,o){
    const layers=[]
    for(const blob of blobs){
      if(blob instanceof Uint8Array){layers.push([blob,0]);continue}
      const image=await createImageBitmap(blob,{premultiplyAlpha:'none',colorSpaceConversion:'none'});for(let y=0;y<image.height;y+=side)layers.push([image,y])
    }
    const t=tex(new T.DataArrayTexture(null,side,side,layers.length),{...mip,unpackAlignment:4,...o})
    t.source.dataReady=false // room only; the layers are copied in below
    renderer.initTexture(t)
    for(const [i,[image,y]] of layers.entries()){
      const from=image instanceof Uint8Array?new T.DataTexture(image,side,side):new T.Texture(image)
      Object.assign(from,{flipY:false,colorSpace:T.NoColorSpace,generateMipmaps:false,minFilter:T.LinearFilter})
      renderer.copyTextureToTexture(from,t,new T.Box2(new T.Vector2(0,y),new T.Vector2(side,y+side)),new T.Vector3(0,0,i))
      from.dispose()
    }
    for(const [image] of layers)image.close?.()
    return t
  }
  // The face's own relief comes as a height. The shader wants how it slopes, which may be averaged over any distance, and how much it slopes, which with the
  // roughness of the surface itself makes up how wide the shine is where a pixel is too large to show the slopes.
  // It has a picture of its own, larger than the others: a tenth of a millimetre from texel to texel over the whole head. A phone makes do with half of it.
  const sharp=glossBlob?Math.round((person.face_relief_size??person.size)*(tier==='phone'?.5:1)):0
  const strip=Math.round((person.face_relief_panes?.rows??0)*sharp/(person.face_relief_size??1))
  async function relieved(){
    const n=sharp,small=n/(person.face_relief_size??n),read=async(blob,rows=n)=>{
      const image=await createImageBitmap(blob,{premultiplyAlpha:'none',colorSpaceConversion:'none'}),g=new OffscreenCanvas(n,rows).getContext('2d',{willReadFrequently:true})
      g.imageSmoothingQuality='high';g.drawImage(image,0,0,n,rows);image.close()
      return g.getImageData(0,0,n,rows).data
    }
    if(k.fine)k.fine=n
    const all_=await read(glossBlob[1]??faceBlob,n+strip),g=await read(glossBlob[0]),at=glossBlob[1]?0:3,out=new Uint8Array(4*n*(n+strip)),mm=person.relief_range_mm/127/2,code=127/SLOPE,most=255/SPREAD,rough=person.face_gloss_range[0]/255,wide=person.face_gloss_range[2]/255*(person.face_relief_size??person.size)/n
    const h=person.relief_in_two?i=>all_[i]+(all_[i+2]-128)/254:i=>all_[i+at] // whole steps in the first colour, what is left of a step in the third
    for(let y=0,i=0;y<n;y++){
      const up=y?-4*n:0,down=y<n-1?4*n:0
      for(let x=0;x<n;x++,i+=4){
        const u=(h(i+(x<n-1?4:0))-h(i-(x?4:0)))*mm,v=(h(i+down)-h(i+up))*mm,a=g[i]*rough,t=Math.max(.02,g[i+2]*wide)
        out[i]=Math.max(0,Math.min(255,128.5+u*code));out[i+1]=Math.max(0,Math.min(255,128.5+v*code))
        out[i+2]=Math.min(255,(a*a+.5*(u*u+v*v)/(t*t))*most+.5);out[i+3]=person.face_light?all_[i+1]:g[i+1]
      }
    }
    // Below it, eyes and mouth once more and finer. Slopes are written as if from texel to texel of the large picture, so the shader need not know which one it reads.
    for(const [bx,by,bw,bh,X,Y,z] of person.face_relief_panes?.of??[]){
      const x0=Math.round(X*small),y0=n+Math.round(Y*small),x1=Math.min(n,Math.round((X+bw*z)*small)),y1=Math.min(n+strip,n+Math.round((Y+bh*z)*small))
      for(let y=y0;y<y1;y++)for(let x=x0,i=4*(y*n+x0);x<x1;x++,i+=4){
        const j=4*(Math.min(n-1,Math.floor(by*small+(y-y0+.5)/z))*n+Math.min(n-1,Math.floor(bx*small+(x-x0+.5)/z))),u=(h(i+(x<x1-1?4:0))-h(i-(x>x0?4:0)))*mm*z,v=(h(i+(y<y1-1?4*n:0))-h(i-(y>y0?4*n:0)))*mm*z,a=g[j]*rough,t=Math.max(.02,g[j+2]*wide)
        out[i]=Math.max(0,Math.min(255,128.5+u*code));out[i+1]=Math.max(0,Math.min(255,128.5+v*code))
        out[i+2]=Math.min(255,(a*a+.5*(u*u+v*v)/(t*t))*most+.5);out[i+3]=all_[i+1]
      }
    }
    return out
  }
  const slopes=sharp&&faceBlob?tex(new T.DataTexture(await relieved(),sharp,sharp+strip),{...mip,anisotropy:4}):null
  // The whole body's pigment, and behind it the finer map of the face where close-ups were taken.
  const pigment=await stack(person.size,[pigmentBlob,faceBlob,marksBlob,restBlob].filter(Boolean),{anisotropy:4}),fields=await stack(shared.fields.size,[fieldsBlob])
  // The colour of skin for any melanin and blood. Who has the red kind of melanin has a table of their own; other people's skin is tried on with the plain one.
  const plainTable=new Uint16Array(tableBin),myTable=ownTable?new Uint16Array(ownTable):plainTable
  // They share a picture with the thickness of the body, 49 rows below it.
  if(person.thin_size!==THIN.side)throw new Error(`The thickness of ${id} has ${person.thin_size} texels a side, not ${THIN.side}. Bake the skin again.`)
  const row=4*THIN.side,sheet=new Uint16Array(row*THIN.high)
  sheet.set(new Uint16Array(thinBin.buffer))
  for(let y=THIN.side;y<THIN.side+THIN.gap;y++)sheet.copyWithin(y*row,(THIN.side-1)*row,THIN.side*row)
  const colours=t=>{for(let y=0;y<49;y++)sheet.set(t.subarray(256*y,256*(y+1)),(THIN.side+THIN.gap+y)*row)}
  const glass=mirror()
  for(let i=0;i<256;i++)sheet.set([glass[2*i],glass[2*i+1],0,0],(THIN.side+THIN.gap+(i>>4))*row+4*(THIN.mirror+i%16))
  colours(myTable)
  const thin=tex(new T.DataTexture(sheet,THIN.side,THIN.high,T.RGBAFormat,T.HalfFloatType),smooth)
  const relief=keep(micro(T,renderer,seeds,shared.relief))

  function panes(){
    const n=person.face_relief_size??1,list=[0,1,2].map(i=>person.face_relief_panes?.of[i])
    // A little within what the picture holds, so that its smaller copies do not mix with what lies beside it.
    return {skinPane:{value:list.map(b=>b?new T.Vector4((b[0]+4)/n,(b[1]+4)/n,(b[0]+b[2]-4)/n,(b[1]+b[3]-4)/n):new T.Vector4(9,9,9,9))},skinPaneTo:{value:list.map(b=>b?new T.Vector3((b[4]-b[0]*b[6])/n,1+(b[5]-b[1]*b[6])/n,b[6]):new T.Vector3(0,0,1))},skinHigh:{value:sharp/Math.max(1,sharp+strip)}}
  }
  const u={skinPigment:{value:pigment},skinThin:{value:thin},skinOwn:{value:new T.Vector3(...(person.own_colour??[1,1,1]))},skinFairRange:{value:person.fair_range??0},skinRosyRange:{value:person.rosy_range??0},skinClean:{value:person.from==='character sheet'?1:0},skinShared:{value:fields},skinMicro:{value:relief.texture},skinGlow:{value:null},skinSky:{value:null},skinSeen:{value:null},skinLamp:{value:new T.Vector4(0,1,1,0)},
    skinWindow:{value:new T.Vector4(0,0,1,1)},skinFace:{value:new T.Vector4(...(person.face_window??[0,0,1]),faceBlob?(person.face_light?1.6+.4*(person.relief_in_light??1):1):0)},skinClose:{value:slopes},...panes(),skinMarks:{value:new T.Vector4(marksBlob?1+!!faceBlob:0,freckled?person.marks_range??0:0,freckles&&freckles===person.marks_fine?4:2,freckled?0:person.marks_range??0)},skinHair:{value:new T.Vector3(...(person.freckle_takes??person.brow_colour??[1,1.4,1.85]))},skinLip:{value:new T.Vector3(...(person.lip_tint??[0,0,0]))},
    skinBehind:{value:1},restTip:{value:new T.Vector4(0,0,restBlob?1:0,restBlob?pigment.image.depth-1:0)},restDim:{value:0},skinDial:{value:new T.Vector4(0,0,1,person.shine??1)},skinTone:{value:new T.Vector4(0,1,0,0)},skinMouth:{value:new T.Vector4()},skinPalm:{value:new T.Vector2()},skinGrain:{value:person.fine_pigment??.3},skinRough:{value:1},skinLook:{value:CLOSE},skinMore:{value:Object.assign(new T.Vector4(1,painted,0,1),{down:person.down??0})},skinShut:{value:0},skinLobes:{value:new T.Vector4(...SHINE)},skinReady:{value:0},skinSize:{value:BROAD},skinRound:{value:Array.from({length:9},()=>new T.Vector3())},skinHalf:{value:Array.from({length:9},()=>new T.Vector3())},
    skinPress:{value:[new T.Vector4(),new T.Vector4()]},skinPale:{value:[0,0]}}
  for(const n of ['fleshShift','fleshWidth','fleshOn'])u[n]=stage.uniforms[n]
  // ---- what the body wears
  const old=body.material,skin=new T.MeshPhysicalMaterial({normalMap:old.normalMap,roughness:ROUGH,metalness:0,ior:1.4,clearcoat:old.clearcoat??0})
  skin.map=old.map // for others who ask what colour the body is; the picture does not read it
  skin.onBeforeCompile=s=>dress(s,'show',u,k)
  skin.customProgramCacheKey=()=>'skin-show'
  stage.wear(body,skin)
  const unpatch=stage.patch(body,'skin',cloth)
  const edits=()=>stage.shaders?.of(skin).edits??[]
  // ---- which part of the body the maps should spend their texels on
  const G=body.geometry.attributes,names=skeleton.bones.map(b=>b.name),count=G.position.count
  const lead=new Uint8Array(count)
  for(let v=0;v<count;v++){let b=0;for(let i=1;i<4;i++)if(G.skinWeight.getComponent(v,i)>G.skinWeight.getComponent(v,b))b=i;lead[v]=G.skinIndex.getComponent(v,b)}
  const region=(name,test)=>{
    const lo=[9,9],hi=[-9,-9],c=[0,0,0],list=[]
    for(let v=0;v<count;v++)if(test(names[lead[v]])){
      list.push(v)
      const a=G.uv.getX(v),b=G.uv.getY(v)
      lo[0]=Math.min(lo[0],a);hi[0]=Math.max(hi[0],a);lo[1]=Math.min(lo[1],b);hi[1]=Math.max(hi[1],b)
      c[0]+=G.position.getX(v);c[1]+=G.position.getY(v);c[2]+=G.position.getZ(v)
    }
    c.forEach((x,i)=>{c[i]=x/list.length})
    let far=0,mid=list[0],best=9
    for(const v of list){const d=Math.hypot(G.position.getX(v)-c[0],G.position.getY(v)-c[1],G.position.getZ(v)-c[2]);far=Math.max(far,d);if(d<best){best=d;mid=v}}
    const size=Math.min(1,Math.max(hi[0]-lo[0],hi[1]-lo[1])+.012),x=Math.min(1-size,Math.max(0,(lo[0]+hi[0]-size)/2)),y=Math.min(1-size,Math.max(0,(lo[1]+hi[1]-size)/2))
    const watch=Array.from({length:Math.min(80,list.length)},(_,i)=>list[Math.floor((i+.5)*list.length/80)]??mid)
    return {name,test,mid,watch,centre:c,radius:far*1.06,window:name==='all'?[0,0,1,1]:[x,y,size,size]}
  }
  const regions=[region('head',n=>/^(Head|Jaw|Neck|EyeLeft|EyeRight)$/.test(n)),region('left hand',n=>/^LeftHand/.test(n)),region('right hand',n=>/^RightHand/.test(n)),region('feet',n=>/(Foot|ToeBase)$/.test(n)),
    ...['Left','Right'].flatMap(s=>[region(s.toLowerCase()+' arm',n=>n.startsWith(s)&&/^(Left|Right)(Arm|ForeArm)/.test(n)),region(s.toLowerCase()+' leg',n=>n.startsWith(s)&&/^(Left|Right)(UpLeg|Leg)/.test(n))]),region('all',()=>true)]
  let focus=null
  const P=new T.Vector3(),Q=new T.Vector3()
  const place=r=>{ // the region's middle in the world, from its middle point's own bone
    const m=skeleton.bones[lead[r.mid]].matrixWorld
    return P.fromArray(r.centre).applyMatrix4(skeleton.boneInverses[lead[r.mid]]).applyMatrix4(m)
  }
  function look(){
    let best=regions.at(-1),near=99
    for(const r of regions.slice(0,-1)){
      place(r);const d=P.distanceTo(camera.position),tall=2*d*Math.tan(camera.fov*Math.PI/360)
      if(tall>(r===focus?4.4:3.8)*r.radius)continue
      Q.copy(P).project(camera)
      const off=Math.max(Math.abs(Q.x),Math.abs(Q.y))*tall/2-r.radius*1.15 // how far outside the picture its rim lies
      const away=Math.hypot(Q.x,Q.y)*tall/2+d // of two arms in the middle of the picture, the one in front
      if(Q.z<1&&off<tall/2&&away<near){near=away;best=r}
    }
    return best
  }

  // ---- fewer triangles for drawing shadows
  // The body was made by splitting every quad in four, and its numbering still shows it: first the old corners, then one point for each edge, then one
  // for each face. Joined up again it is a clean body with a quarter of the triangles. The points keep their numbers, because others look things up by them.
  function joined(){
    const from=body.geometry.index.array,n=from.length,half=n/2,faces=n/24
    if(n%24||count<4*faces)return null
    const mid=count-faces,corner=new Int32Array(4*faces),next=new Int32Array(4*faces),prev=new Int32Array(4*faces),had=new Uint8Array(faces)
    let old=0
    for(let i=0;i<half;i+=3)old=Math.max(old,1+Math.min(from[i],from[i+1],from[i+2]))
    const kind=v=>v<old?0:v<mid?1:2
    for(let i=0;i<half;i+=3){ // the two triangles of a small quad stand half the list apart
      const six=[from[i],from[i+1],from[i+2],from[i+half],from[i+half+1],from[i+half+2]],c=six.find(v=>kind(v)===0),f=six.find(v=>kind(v)===2),e=[...new Set(six.filter(v=>kind(v)===1))]
      if(c===undefined||f===undefined||e.length!==2||new Set(six).size!==4)return null
      const at=six.indexOf(c),t=3*(at>2),x=six[t+(at-t+1)%3],y=six[t+(at-t+2)%3],after=kind(x)===1?x:e[0]===y?e[1]:e[0],o=f-mid
      if(had[o]>3)return null
      const k=4*o+had[o]++
      corner[k]=c;next[k]=after;prev[k]=after===e[0]?e[1]:e[0]
    }
    const out=new Uint32Array(6*faces)
    for(let f=0;f<faces;f++){
      const ring=[0]
      while(ring.length<4){const e=next[4*f+ring.at(-1)],k=[0,1,2,3].find(k=>prev[4*f+k]===e);if(k===undefined||ring.includes(k))return null;ring.push(k)}
      const [a,b,c,d]=ring.map(k=>corner[4*f+k])
      out.set([a,b,c,a,c,d],6*f)
    }
    return out
  }
  const few=joined()??body.geometry.index.array

  // ---- directions of soft light: an even spread over the sphere, taken in an order that is even at every moment, plus soft lamps
  const spread=Array.from({length:DIRECTIONS},(_,i)=>{const n=i*37%DIRECTIONS,z=1-(2*n+1)/DIRECTIONS,a=n*2.399963,r=Math.sqrt(1-z*z);return new T.Vector3(r*Math.cos(a),z,r*Math.sin(a))})
  const cone=Math.tan(Math.acos(1-2/DIRECTIONS)) // half the angle between one direction and the next
  const rays=()=>[...spread.map(dir=>({dir,colour:null,cone})),...(stage.lamps??[])]

  // ---- maps drawn every frame
  const maps=keep(new Maps({T,stage,skin,edits,uniforms:u,k,few,phone:tier==='phone'}))
  const glows=new Map(),sky=maps.sky()
  const glow=size=>{if(!glows.has(size))glows.set(size,maps.glow(size,{...mip}));return glows.get(size)}
  // Soft light is gathered twice: for what is looked at, and more coarsely, from half as many sides, for the whole body, which carries on where the first one ends.
  const fine={at:0,rounds:0,sum:maps.heap(SKY),full:maps.heap(SKY)},wide={all:true,at:0,rounds:0,sum:maps.heap(WHOLE.sky),full:maps.heap(WHOLE.sky)}
  const again=()=>{for(const g of [fine,wide])g.at=g.rounds=0},enough=()=>list.length===DIRECTIONS?DIRECTIONS/2:list.length,ways=g=>g.all?enough():list.length
  let list=rays(),softs=0
  maps.directions(list,4*Math.PI/DIRECTIONS,enough())
  u.skinSky.value=sky.texture;u.skinGlow.value=glow(BROAD).textures[0];u.skinSeen.value=glow(BROAD).textures[1]
  const folds=keep(creases({T,stage,folder}))
  const bends=keep(hands({T,stage,u}))
  keep(nails({T,stage,u})) // they lie in the same shade as the skin under them

  function trace(n,g){ // n directions of soft light, four at a time
    const r=g.all?regions.at(-1):focus,c=place(r).clone(),reach=r.name==='all'?1.08:r.radius*1.1
    if(r.name==='all')c.set(c.x,.95,c.z)
    while(n>0){
      if(g.at===0)maps.begin(g.sum,!!g.all)
      const some=Math.min(4,ways(g)-g.at)
      maps.soft(g.at,some,ways(g),c,reach,g.rounds,g.sum,!!g.all)
      g.at+=some;n-=some
      if(g.at===ways(g)){g.at=0;g.rounds++;g.ready=true;[g.sum,g.full]=[g.full,g.sum];if(g.rounds===1)maps.settle(g.full,sky,1,!!g.all)}
    }
  }

  // How wide the lamp is, seen from here. A light says so by how soft its shadows are: 1 is the sun, 5 a window, 9 a stretch of open sky.
  function breadth(){
    const key=stage.light?.key??scene.children.find(o=>o.isDirectionalLight&&o.castShadow&&o.visible),c=key?.shadow?.camera
    const s=key?.castShadow&&key.intensity>0?Math.sin(.35*key.shadow.radius**2*Math.PI/180):0
    u.skinLamp.value.set(s>.02?Math.min(s,.35):0,c?c.right-c.left:1,c?c.far-c.near:1,0)
  }

  // A lamp that has just been switched on has no shadow yet, and a shader may not read one that is not there. One tiny picture makes it.
  const speck=keep(new T.WebGLRenderTarget(4,4))
  function shadows(){
    if(!renderer.shadowMap.enabled)return
    let blank=false
    scene.traverseVisible(o=>{if(o.isLight&&o.castShadow&&!o.shadow.map)blank=true})
    if(!blank)return
    const was=renderer.getRenderTarget()
    renderer.setRenderTarget(speck);renderer.render(scene,camera);renderer.setRenderTarget(was)
  }

  // ---- has anything moved?
  let last=0,still=0
  function motion(){
    let h=0
    for(const b of skeleton.bones){const e=b.matrixWorld.elements;h+=e[0]*1.3+e[1]*2.1+e[2]*3.7+e[5]*.7+e[6]*1.9+e[12]*5.3+e[13]*7.9+e[14]*11.3}
    // Where the skin really is, whoever moved it: expressions, flesh, a finger, cloth.
    focus.watch.forEach((v,i)=>{stage.posed(v,P);h+=P.x*(3+i%7)+P.y*(5+i%5)+P.z*(4+i%11)})
    scene.traverse(o=>{if(o.isLight&&o.visible)h+=o.intensity*3.1+o.matrixWorld.elements[12]*2.3+o.matrixWorld.elements[13]*4.7+o.matrixWorld.elements[14]*8.9+o.color.r*1.7+o.color.b*2.9})
    h+=(scene.environmentIntensity??1)*13.7+scene.environmentRotation.y*17.3+(scene.environment?.id??0)*.37+u.skinDial.value.x*3+u.skinTone.value.z*5+u.skinTone.value.w*6+u.skinMouth.value.x*4+u.skinMouth.value.y*3+u.skinPalm.value.y*2+u.skinMore.value.y*7+u.skinMore.value.z*9+u.skinPale.value[0]+u.skinPale.value[1]+(stage.others?.living?.stir??0)
    const moved=Math.abs(h-last)>5e-4
    last=h
    return moved
  }

  // ---- pressing drives the blood out; let go, and it comes back in about a second, first a little redder than before
  // A lamp that is somewhere else from one picture to the next, as for a single picture out of a film, starts the light over. Or two lamps would be mixed, with an edge at every seam.
  let lamp0=null
  function swung(){
    let key=null
    scene.traverseVisible(o=>{if(!key&&o.isDirectionalLight&&o.intensity>0)key=o})
    if(!key)return false
    P.setFromMatrixPosition(key.matrixWorld).sub(Q.setFromMatrixPosition(key.target.matrixWorld)).normalize()
    const was=lamp0;lamp0=[P.x,P.y,P.z,key.intensity]
    return !!was&&(was[0]*P.x+was[1]*P.y+was[2]*P.z<.9945||Math.abs(Math.log(key.intensity/was[3]))>.4) // six degrees, or half as bright again
  }
  const marks=[0,1].map(()=>({pale:0,rush:0}))
  function press(dt){
    if(stage.others?.living){u.skinPress.value[0].w=u.skinPress.value[1].w=u.skinPale.value[0]=u.skinPale.value[1]=0;return} // living skin does it, better
    marks.forEach((m,i)=>{
      const h=stage.hands?.[i],rest=stage.touch?.uniforms?.handRest?.value[i],on=h?.on&&h.kind==='press'&&h.topic==='body'&&rest?.w>0
      if(on){u.skinPress.value[i].set(rest.x,rest.y,rest.z,Math.max(.007,h.radius*1.5));m.pale+=(1-m.pale)*(1-Math.exp(-dt*9));m.rush=Math.min(1,m.rush+dt*.5)}
      else{m.pale*=Math.exp(-dt/.38);m.rush*=Math.exp(-dt/3.2);if(m.pale<.004&&m.rush<.004)u.skinPress.value[i].w=0}
      u.skinPale.value[i]=on?m.pale:m.pale-.42*m.rush*(1-m.pale)
    })
  }

  // ---- somebody else's skin: their amounts of melanin and blood on this person's own pattern of them
  let half=myTable
  const [lo,hi]=person.melanin_log_range,[from,to]=person.blood_log_range
  function light(x,y){ // how light skin with this much melanin and blood is, both 0..1 on the table's scale
    const i=Math.min(62,Math.max(0,x*63)),j=Math.round(Math.min(1,Math.max(0,y))*47),a=Math.floor(i),t=i-a,at=n=>{const o=4*(64*j+n);return .2126*T.DataUtils.fromHalfFloat(half[o])+.7152*T.DataUtils.fromHalfFloat(half[o+1])+.0722*T.DataUtils.fromHalfFloat(half[o+2])}
    return Math.log(at(a)*(1-t)+at(a+1)*t+.028)
  }
  function tone(who){ // a name in tones.json, {melanin_pct, blood_pct}, or nothing for their own
    const wanted=who?plainTable:myTable
    if(wanted!==half){colours(half=wanted);thin.needsUpdate=true}
    const t=typeof who==='string'?tones[who.toLowerCase()]:who,x=v=>(Math.log(v/100)-lo)/(hi-lo),y=v=>(Math.log(v/100)-from)/(to-from),own=x(person.melanin_pct)
    // The same relative change shows far more on dark skin than on light skin, so patterns are kept as visible as they were.
    const steep=(m,b)=>(light(m-.04,b)-light(m+.04,b))/.08,X=x((t??person).melanin_pct),Y=y((t??person).blood_pct),here=steep(X,Y)
    u.skinDial.value.y=Math.min(1,Math.max(.12,steep(x(1.3),y(1.6))/here))
    u.skinTone.value.set(own,t?Math.min(1.4,Math.max(.12,steep(own,y(person.blood_pct))/here)):1,X-own,Y-y(person.blood_pct))
    const [much,power]=shared.fields.palm_melanin,pale=m=>(Math.log(much)+(power-1)*Math.log(m))/(hi-lo),mine=pale(person.melanin_pct)
    u.skinPalm.value.set(mine,pale((t??person).melanin_pct)-mine)
    // Lips differ from the skin around them by an amount of their own, and so does how deep a person's pores and lines are.
    const lip=t?.lip_melanin_pct&&person.lip_melanin_pct,kept=u.skinTone.value.y
    const red=[y(person.blood_pct),y(person.lip_blood_pct??5)]
    lip?u.skinMouth.value.set(x(t.lip_melanin_pct)-(X+(x(person.lip_melanin_pct)-own)*kept),y(t.lip_blood_pct)-(red[1]+u.skinTone.value.w),red[0],1/Math.max(.05,red[1]-red[0])):u.skinMouth.value.set(0,0,0,0)
    u.skinLip.value.set(...((t?.lip_melanin_pct?t:person).lip_tint??[0,0,0]))
    u.skinRough.value=(t??person).relief??1
    u.skinOwn.value.set(...((t??person).own_colour??[1,1,1]))
    if(freckled)u.skinMore.value.y=kept // freckles stand out from another skin as far as the rest of the pattern does
    // Grain that shows more has to be drawn finely from further away. On ordinary light skin its contrast is one and a half in a hundred.
    const grain=u.skinRough.value*(.0059+.1071*.028/Math.exp(light(X,Y)));u.skinLook.value=CLOSE*Math.min(2.2,Math.max(1,grain/.0155))
    // What one part of the body hides from another is not dark but skin, lit about two thirds as well as open skin. Without it the
    // hollow under a chin turns grey, and a hand held close looks like wax.
    const back=n=>{const i=Math.min(62,Math.max(0,X*63)),j=Math.round(Math.min(1,Math.max(0,Y))*47);return T.DataUtils.fromHalfFloat(half[4*(64*j+Math.round(i))+n])}
    // Light that skin throws on skin has skin's colour, but the camera's curve already makes every shade warmer, by as much as it was measured on photographs: told twice, armpits glow.
    maps.bounce.setScalar((.2126*back(0)+.7152*back(1)+.0722*back(2))*.65)
    if(person.from==='character sheet'&&new URLSearchParams(location.search).get('round')!=='0')maps.round.set(1,.8/(.65*.7)) // .8: how well lit at most the skin is that hides a place. What hides part of that in turn, .65 above, was counted by the rays already, and so was the .7 of lampsAround
    again()
    return t??null
  }
  tone(null)

  // ---- one frame
  const api={awake:false,rate:4,turns:null,shadowTriangles:few.length/3,points:maps.points,focus:()=>focus?.name,cost:{passes:0},person,maps,redo(){list=rays();maps.directions(list,4*Math.PI/DIRECTIONS,enough());again();focus=null}}
  // Hair and clothes throw shadows too, and move when the body does not. Then the lamps are never done.
  let company=false,asked=0
  function others(){
    if(asked++%20)return company
    let top=body;while(top.parent&&top.parent!==scene)top=top.parent
    const mine=new Set();top.traverse(o=>mine.add(o))
    company=false;scene.traverseVisible(o=>{if(o.isMesh&&o.castShadow&&!mine.has(o))company=true})
    return company
  }
  // Do the lips touch? Two points in the middle of the mouth know.
  const [upper,lower]=person.lips_meet??[],rest0=upper===undefined?0:P.fromBufferAttribute(G.position,upper).distanceTo(Q.fromBufferAttribute(G.position,lower))
  function lips(){
    if(upper===undefined)return
    stage.posed(upper,P);stage.posed(lower,Q)
    const gap=(P.distanceTo(Q)-rest0)*1000,x=Math.min(1,Math.max(0,(gap-.8)/3))
    u.skinShut.value=1-x*x*(3-2*x)
  }
  let near=false,turn=0
  function step(dt){
    press(dt);lips()
    scene.updateMatrixWorld()
    folds.step()
    bends.step()
    u.skinBehind.value=stage.others.hair?.long?.uniforms?HAIR_BEHIND:1
    const next=look(),jumped=swung(),fresh=next!==focus||jumped,whole=focus?.name==='all'&&fine.rounds>0&&!jumped
    if(fresh){focus=next;u.skinWindow.value.fromArray(next.window);maps.frame(next.window);fine.at=fine.rounds=0}
    const both=focus.window[2]<1
    const moved=motion()||fresh
    still=moved?0:still+1
    api.cost.passes=0
    camera.updateMatrixWorld()
    // How much skin a pixel shows decides how fine the map must be.
    const px=Math.max(.02,place(focus).distanceTo(camera.position)-focus.radius*.7)*2000*Math.tan(camera.fov*Math.PI/360)/renderer.domElement.height,was=near
    near=tier!=='phone'&&(stage.effort??1)>.75&&px<(near?1.15:1)*CLOSE
    api.mmPerPixel=px;api.near=near
    const rest=still>(both?7:3)*list.length/api.rate&&!api.awake&&near===was
    if(rest&&!others())return // everything has settled
    body.updateMatrixWorld()
    shadows();breadth()
    const all=fresh||near!==was||(api.turns??!near)===false,light=all||turn%2===0,soft=!rest&&(all||turn%2===1)
    turn++
    if(rest&&!light)return
    maps.guarded(()=>{
      if(!rest)maps.bend()
      if(soft&&api.rate>0){
        // Another light: start over, and quickly. Also when what is looked at changes with it, as from one photograph to the next: else the rest of the body stays in the old light, and where the
        // finer map ends a straight line runs across chest, arm or thigh.
        const other=maps.surroundings(stage.dome??scene.environment,scene.environmentIntensity,stage.dome?0:scene.environmentRotation.y)||jumped
        if(other)again()
        else if(fresh&&whole&&fine.ready){maps.settle(fine.full,sky,1,true);wide.at=0;wide.rounds=1;wide.ready=false} // the last picture of the whole body goes on being that
        maps.lampsAround(scene)
        if(both&&!wide.rounds)trace(ways(wide),wide)
        both&&fine.rounds&&softs++%3===2?trace(api.rate,wide):trace(fresh?list.length:fine.rounds?api.rate:16,fine)
        if(!fresh)for(const g of both?[fine,wide]:[fine])if(g.ready)maps.settle(g.full,sky,all?.18:.33,!!g.all)
      }
      if(light){
        const to=glow(near?FINE:BROAD)
        maps.lamps(to,scene)
        u.skinGlow.value=to.textures[0];u.skinSeen.value=to.textures[1];u.skinSize.value=to.userData.side
      }
      u.skinReady.value=1
      api.cost.passes=1+(soft?5*Math.ceil(api.rate/4)+1:0)+(light?1:0)
    })
  }

  const range=(name,min,max,value,set,extra)=>({name,kind:'range',min,max,step:.01,value,set(v){this.value=v;set(v)},...extra})
  const title=n=>n[0].toUpperCase()+n.slice(1)
  const controls=[
    ...(Object.keys(tones).length?[{name:'Skin of',kind:'choice',options:[title(stage.name??id),...Object.keys(tones).filter(n=>n!==id).map(title)],value:title(stage.name??id),set(v){this.value=v;tone(v===title(stage.name??id)?null:v)},main:true,hint:"Another person's melanin and blood on this body"}]:[]),
    range('Blush',0,1,0,v=>{u.skinMore.value.z=v},{main:true,hint:'Blood rises in cheeks, ears and neck'}),
    range('Tan',-1,1,0,v=>{u.skinDial.value.x=v*.25},{main:true,hint:'Less or more melanin than this person has'}),
    range('Shine',0,2.5,1,v=>{u.skinDial.value.w=v*(person.shine??1)},{hint:'1 is what this person\'s pictures show, or what was measured on faces'}),
    range('Fine relief',0,2,1,v=>{u.skinDial.value.z=v},{hint:'Pores and the lines between them'}),
    range('Reach of light',.3,2.5,1,v=>{u.skinMore.value.x=v},{hint:'How far light spreads inside the skin; 1 is what was measured'}),
    range('Down',0,2.5,1,v=>{u.skinMore.value.w=v},{hint:'The fine hairs that light up at the edge of a cheek'}),
    ...freckled?[]:[{name:'Painted brows',kind:'switch',value:painted>.5,set(v){this.value=v;u.skinMore.value.y=+v},hint:'Off once real brow hairs are drawn'}]
  ]
  return Object.assign(api,{step,controls,replaces:['skin'],uniforms:u,material:skin,old,
    // For others: a blush from 0 to 1, and painted brows that can fade as hairs take over.
    blush(v){u.skinMore.value.z=v},brows(v){if(!freckled)u.skinMore.value.y=v},tone,tones,
    dispose(){
      unpatch();stage.wear(body,old);skin.dispose()
      for(const t of trash)t.dispose?.()
    }})
}
