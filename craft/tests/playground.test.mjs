// The parts of web/lab/playground.html that can be wrong without anybody seeing it.
import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync,readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import * as T from 'three'
import {Cost} from '../web/lab/cost.js'
import {Shaders} from '../web/lab/shaders.js'
import {covers,hems,wrap} from '../web/lab/suit.js'
import {Surface} from '../web/lab/surface.js'
import {Twins,nearest as closest} from '../web/lab/twins.js'
import {inflate,openShared,unpack} from '../web/lab/unpack.js'

const random=seed=>()=>{seed=seed*16807%2147483647;return seed/2147483647}

// A tube with two bones, bent in the middle, with its texture seam cut open like a character's.
function tube(rings=60,round=48){
  const position=[],normal=[],uv=[],index=[],skinIndex=[],skinWeight=[]
  for(let i=0;i<=rings;i++)for(let k=0;k<=round;k++){
    const a=2*Math.PI*(k%round)/round,y=i/rings,r=.1+.02*Math.sin(9*y),w=Math.min(1,Math.max(0,(y-.35)/.3))
    position.push(r*Math.cos(a),y,r*Math.sin(a));normal.push(Math.cos(a),0,Math.sin(a));uv.push(k/round,y);skinIndex.push(0,1,0,0);skinWeight.push(1-w,w,0,0)
  }
  for(let i=0;i<rings;i++)for(let k=0;k<round;k++){const a=i*(round+1)+k,b=a+1,c=a+round+1,d=c+1;index.push(a,c,b,b,c,d)}
  const s=new Surface({position:new Float32Array(position),normal:new Float32Array(normal),uv:new Float32Array(uv),index:new Uint32Array(index),skinIndex:new Uint8Array(skinIndex),skinWeight:new Float32Array(skinWeight)})
  s.shapes=[]
  return s
}
const bend=angle=>{ // the second bone turns about (0, .5, 0)
  const c=Math.cos(angle),s=Math.sin(angle),B=new Float32Array(32)
  B.set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);B.set([c,s,0,0,-s,c,0,0,0,0,1,0,.5*s,.5-.5*c,0,1],16)
  return B
}
const skinned=s=>{s.moved();for(let v=0;v<s.count;v++)s.pose(v);return s.p.slice()}
function nearest(s,P,o,d){ // every triangle, the slow way
  let best=null
  for(let t=0;t<s.index.length/3;t++){
    const [a,b,c]=[0,1,2].map(k=>3*s.index[3*t+k]),e=[0,1,2].map(k=>P[b+k]-P[a+k]),f=[0,1,2].map(k=>P[c+k]-P[a+k])
    const h=[d[1]*f[2]-d[2]*f[1],d[2]*f[0]-d[0]*f[2],d[0]*f[1]-d[1]*f[0]],det=e[0]*h[0]+e[1]*h[1]+e[2]*h[2]
    if(det<1e-14)continue
    const q=[0,1,2].map(k=>o[k]-P[a+k]),u=q[0]*h[0]+q[1]*h[1]+q[2]*h[2]
    if(u<0||u>det)continue
    const g=[q[1]*e[2]-q[2]*e[1],q[2]*e[0]-q[0]*e[2],q[0]*e[1]-q[1]*e[0]],v=d[0]*g[0]+d[1]*g[1]+d[2]*g[2]
    if(v<0||u+v>det)continue
    const t1=(f[0]*g[0]+f[1]*g[1]+f[2]*g[2])/det
    if(t1>=0&&(best===null||t1<best))best=t1
  }
  return best
}

test('a ray meets the same skin as when every triangle is tried, straight and bent',()=>{
  const r=random(7)
  for(const angle of [0,.9,-1.6]){
    const s=tube()
    s.bones=bend(angle);s.build()
    const P=skinned(s)
    let hits=0
    for(let k=0;k<200;k++){
      const d=[r()-.5,(r()-.5)*.6,r()-.5],l=Math.hypot(...d);d.forEach((v,i)=>{d[i]=v/l})
      const o=[(r()-.5)*.5-2*d[0],r()*1.1-2*d[1],(r()-.5)*.3-2*d[2]],want=nearest(s,P,o,d)
      // Exactly, and the quick way on the bare skin, whatever room is asked for on top of it.
      s.loose=k%2?.02:0
      if(k%2)s.moved()
      for(const quick of [false,true]){
        const got=s.cast(...o,...d,9,quick)
        if(want===null)assert.equal(got,null)
        else{hits++;assert.ok(got,'missed the skin');assert.ok(Math.abs(got.t-want)<2e-5,`off by ${got.t-want}`)}
      }
    }
    assert.ok(hits>80)
  }
})

test('a drop walks along the skin, across the texture seam, and stays on it',()=>{
  const s=tube()
  s.bones=bend(0);s.build();s.moved()
  const h={...s.cast(1,.3,.004,-1,0,0,3)},turns=2*Math.PI*.1/.002
  let angle=0,last=Math.atan2(h.z,h.x)
  for(let k=0;k<Math.ceil(turns*1.1);k++){
    const a=Math.atan2(h.z,h.x)
    assert.ok(s.walk(h,-Math.sin(a)*.002,0,Math.cos(a)*.002),'walked off the edge')
    s.place(h)
    const b=Math.atan2(h.z,h.x),r=Math.hypot(h.x,h.z),skin=.1+.02*Math.sin(9*h.y)
    angle+=Math.atan2(Math.sin(b-last),Math.cos(b-last));last=b
    assert.ok(Math.abs(r-skin)<4e-4,`left the skin by ${r-skin}`)
  }
  assert.ok(angle>2*Math.PI,'did not get all the way round')
})

test('a shader change goes in, keeps its place, can be blamed and comes out again',()=>{
  const material={userData:{},version:0,set needsUpdate(v){this.version++},onBeforeCompile(){},customProgramCacheKey(){return 'plain'}},shaders=new Shaders()
  const add=word=>s=>{s.fragmentShader+=`\nfloat ${word}=1.;`},draw=()=>{const s={uniforms:{},vertexShader:'',fragmentShader:'void main(){}'};material.onBeforeCompile(s);return s.fragmentShader}
  const water=shaders.patch(material,'water',add('water')),skin=shaders.patch(material,'skin',add('skin'))
  assert.ok(draw().indexOf('skin')<draw().indexOf('water'),'skin has to come before water')
  assert.equal(shaders.whose('  float skin=1.;'),'skin')
  const key=material.customProgramCacheKey()
  shaders.patch(material,'hair',add('hair'))
  assert.notEqual(material.customProgramCacheKey(),key,'three.js would go on using the old program')
  shaders.drop('hair');water()
  assert.ok(!/hair|water/.test(draw()))
  // Several changes at once compile once.
  shaders.hold()
  const before=material.version
  shaders.patch(material,'eyes',add('eyes'));shaders.patch(material,'mouth',add('mouth'))
  assert.equal(material.version,before)
  shaders.release()
  assert.equal(material.version,before+1)
  // The ordinary way three.js offers works too.
  const old=material.onBeforeCompile
  material.onBeforeCompile=s=>{old.call(material,s);s.fragmentShader+='\nfloat plain=1.;'}
  assert.match(draw(),/plain/)
  assert.match(draw(),/skin/)
  skin()
  assert.ok(!/float skin/.test(draw()))
})

test('the picture loses pixels only when that helps, and does not keep changing',()=>{
  globalThis.document??={addEventListener(){}}
  // A minute on a 60 Hz screen. The graphics card takes `fixed` ms and `fill` ms more at full size, the script `script` ms and `work` ms more at
  // full effort; timer says whether the browser tells.
  const run=({fixed,fill,script,work=0,timer=true,seconds=60,wait=()=>0})=>{
    const renderer={getContext:()=>({getExtension:()=>null}),getPixelRatio:()=>2,setPixelRatio(){},setSize(){}},cost=new Cost({hidden:true},renderer,null),changes=[]
    cost.apply=()=>changes.push(cost.scale)
    let t=0,gap=0,n=0
    while(t<seconds*1000){
      const gpu=fixed+fill*cost.scale**2
      const js=script+work*cost.effort
      gap=Math.max(1000/60,gpu,js)
      cost.script=js;cost.gpu=timer?gpu:null
      n++;gap+=wait(n);cost.begin(gap);t+=gap
    }
    return {scale:cost.scale,effort:cost.effort,gap,changes:changes.length}
  }
  assert.deepEqual(run({fixed:3,fill:9,script:6}),{scale:1,effort:1,gap:1000/60,changes:0})
  const slow=run({fixed:4,fill:18,script:9})
  assert.ok(slow.gap<18.9&&slow.scale>.8&&slow.changes<=2,JSON.stringify(slow))
  const phone=run({fixed:6,fill:34,script:12})
  assert.ok(phone.gap<18.9&&phone.changes<=5,JSON.stringify(phone))
  // Too slow because of the script: a soft picture would not help.
  assert.equal(run({fixed:2,fill:3,script:30}).scale,1)
  // But the features are asked to do less, down to half, and no less than is needed.
  assert.equal(run({fixed:2,fill:3,script:30}).effort,.5)
  const busy=run({fixed:2,fill:3,script:10,work:14})
  assert.ok(busy.scale===1&&busy.gap<18.9&&busy.effort>=.5&&busy.effort<.7,JSON.stringify(busy))
  // A page in the background, whose clock stands still again and again, stays sharp. One that is really that slow does not.
  for(const timer of [true,false]){const away=run({fixed:3,fill:9,script:8,timer,wait:n=>n%12<3?290:0});assert.ok(away.scale===1&&away.effort===1,JSON.stringify(away))}
  assert.equal(run({fixed:40,fill:260,script:8}).scale,.5)
  // Without a timer it has to try, less and less often.
  const blind=run({fixed:4,fill:26,script:9,timer:false,seconds:180})
  assert.ok(blind.gap<19&&blind.changes<=14,JSON.stringify(blind))
})

// ---- the light copies on this machine, if there are any. They hold private characters and are not in the repository.
const PUBLIC=fileURLToPath(new URL('../web/public/',import.meta.url)),HOME=PUBLIC+'lab/playground/'
const read=f=>new Uint8Array(readFileSync(f)),json=f=>JSON.parse(readFileSync(f))
const people=existsSync(HOME)&&existsSync(PUBLIC+'actors/index.json')?json(PUBLIC+'actors/index.json').map(p=>p.id).filter(id=>existsSync(`${HOME}${id}/pack.json`)&&json(`${HOME}${id}/pack.json`).suit):[]
const KIND={5121:Uint8Array,5123:Uint16Array,5125:Uint32Array,5126:Float32Array},WIDE={SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16}
const open=buffer=>{const n=new DataView(buffer).getUint32(12,true),doc=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,20,n)));return {doc,get:i=>{const a=doc.accessors[i],v=doc.bufferViews[a.bufferView];return new KIND[a.componentType](buffer,28+n+(v.byteOffset??0)+(a.byteOffset??0),a.count*WIDE[a.type])}}}

test('a second mesh in the body\'s shader borrows what the body\'s vertices carry, also later',()=>{
  // The nearest, against trying them all.
  const spot=()=>Math.random()*.06,from=Float32Array.from({length:3*4000},spot),to=Float32Array.from({length:3*500},spot),got=closest(from,to)
  for(let i=0;i<500;i++){
    const d=v=>Math.hypot(from[3*v]-to[3*i],from[3*v+1]-to[3*i+1],from[3*v+2]-to[3*i+2])
    let best=1/0
    for(let v=0;v<4000;v++)best=Math.min(best,d(v))
    assert.equal(d(got[i]),best)
  }
  const group=new T.Group(),skin=new T.MeshBasicMaterial(),mesh=p=>{const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(p,3));return new T.SkinnedMesh(g,skin)},body=mesh(from),lids=mesh(to)
  group.add(body)
  new Twins(T,body)
  body.geometry.setAttribute('early',new T.BufferAttribute(Float32Array.from({length:4000},(_,i)=>i),1))
  lids.geometry.setAttribute('own',new T.BufferAttribute(new Float32Array(500).fill(7),1))
  group.add(lids)
  body.geometry.setAttribute('late',new T.BufferAttribute(Uint8Array.from({length:8000},(_,i)=>i%251),2,true))
  body.geometry.setAttribute('own',new T.BufferAttribute(new Float32Array(4000),1))
  const L=lids.geometry.attributes
  for(let i=0;i<500;i++){assert.equal(L.early.array[i],got[i]);assert.equal(L.late.array[2*i+1],(2*got[i]+1)%251);assert.equal(L.own.array[i],7)}
  assert.ok(L.late.normalized)
  body.geometry.deleteAttribute('late')
  assert.ok(!lids.geometry.attributes.late&&!body.geometry.attributes.late)
  group.remove(lids)
  body.geometry.setAttribute('gone',new T.BufferAttribute(new Float32Array(4000),1))
  assert.ok(!lids.geometry.attributes.gone)
})

test('a change belongs to the module that made it, whatever it is called, and the page keeps its own',()=>{
  const S=new Shaders(),m={userData:{},onBeforeCompile(){},customProgramCacheKey(){return 'plain'}}
  // As if this were called from inside web/lab/eyes.js while it attaches.
  const inside=new Function('S','m',`S.patch(m,'lids',s=>{s.fragmentShader+='\\nfloat lidLine=1.;'});S.patch(m,'deform',s=>{s.fragmentShader+='\\nfloat bendLine=1.;'})\n//# sourceURL=http://127.0.0.1/lab/eyes.js`)
  inside(S,m)
  const s={vertexShader:'',fragmentShader:''}
  m.onBeforeCompile(s)
  assert.equal(S.whose('float lidLine=1.;'),'eyes')
  assert.equal(S.whose('float bendLine=1.;'),'deform')
  S.drop('eyes')
  assert.deepEqual(S.of(m).edits.map(e=>e.topic),['deform'])
  // However deep in somebody else's code the question is asked. Without a module in the stack there is nobody to name.
  const deep=(n,f)=>n?deep(n-1,f):f(),far=new Function('deep','S','return deep(25,()=>S.by(null))\n//# sourceURL=http://127.0.0.1/lab/skin/micro.js')
  const most=Error.stackTraceLimit
  assert.equal(far(deep,S),'skin')
  assert.equal(S.by(null),null)
  assert.equal(Error.stackTraceLimit,most)
})

test('the light copy has the same vertices in the same order, and nobody in it is bare',{skip:!people.length&&'no light copies here'},async()=>{
  for(const id of people){
    const info=json(`${HOME}${id}/pack.json`),common=HOME+(info.shared??'shared'),shared=openShared(json(common+'.json'),await inflate(read(common+'.bin')))
    const extra={},light=open(unpack(info,await inflate(read(`${HOME}${id}/pack.bin`)),shared,extra)),file=read(`${PUBLIC}actors/${id}/character.glb`),full=open(file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength))
    const far=(i,most,what)=>{const a=full.get(i),b=light.get(i);assert.equal(a.length,b.length);let m=0;for(let k=0;k<a.length;k++)m=Math.max(m,Math.abs(a[k]-b[k]));assert.ok(m<=most,`${id} ${what} is off by ${m}`)}
    for(const m of full.doc.meshes){
      const p=m.primitives[0]
      far(p.indices,0,m.name+' faces');far(p.attributes.POSITION,6e-6,m.name+' positions')
      for(const t of p.targets??[])far(t.POSITION,4e-6,m.name+' expressions')
    }
    const p=light.doc.meshes.find(m=>m.name==='Body').primitives[0].attributes,skin=light.doc.skins[0],names=skin.joints.map(j=>light.doc.nodes[j].name),inverse=light.get(skin.inverseBindMatrices)
    const pivots=names.map((_,j)=>{const m=inverse.subarray(16*j,16*j+16);return [0,1,2].map(r=>-(m[4*r]*m[12]+m[4*r+1]*m[13]+m[4*r+2]*m[14]))})
    const body={position:light.get(p.POSITION),skinIndex:light.get(p.JOINTS_0),skinWeight:light.get(p.WEIGHTS_0)}
    if(p._BASEWEAR!==undefined){ // underwear of their own
      const inside=light.get(p._BASEWEAR),share=k=>names.map((n,j)=>n.includes(k)?j:-1).filter(j=>j>=0)
      const worn=inside.reduce((n,v)=>n+(v>0),0),hands=new Set([...share('Hand'),...share('Head')])
      assert.ok(worn>3000&&worn<20000,`${id} wears underwear on ${worn} points`)
      for(let v=0;v<inside.length;v++)if(inside[v]>0)assert.ok(!hands.has(body.skinIndex[4*v]))
      continue
    }
    assert.ok(covers(extra.suit.inside,body,names,pivots),`${id}'s suit leaves skin bare`)
    assert.ok(covers(wrap(body,names),body,names,pivots))
    // A suit cut wrong has to be refused, not worn.
    const open_=extra.suit.inside.map((v,i)=>body.position[3*i+2]>0?-.01:v)
    assert.ok(!covers(open_,body,names,pivots))
    assert.equal(hems(body,names,pivots).length,body.position.length/3)
  }
})
