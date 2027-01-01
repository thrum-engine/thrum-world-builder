import {ruler} from './measure.js'

// Does anything tear on the page when frames come late? In the console of /lab/playground.html?c=<id>, with &tier=phone for the light setting:
//   await (await import('/lab/clothing/pagecheck.js')).late()
// Frames run as fast as they will go, so the solver is always behind: standing, then walking, then in wind. What comes back is the most any
// loose thread was too long, as a multiple of its cut, and how much of the hems is turned up at the end.
const breath=()=>new Promise(r=>{const m=new MessageChannel();m.port1.onmessage=()=>{m.port1.close();r()};m.port2.postMessage(0)}),clothes=()=>play.stage.others.clothing
export async function late({frames=600,dt=1/60,pace=0}={}){
  const rest=async ms=>{const t=performance.now();while(performance.now()-t<ms)await breath()}
  for(let i=0;i<3000&&!(window.play?.stage?.others?.clothing);i++)await rest(5)
  if(!clothes())return {failed:'no clothing',lost:document.querySelector('#lost')?.textContent}
  const rule=ruler(clothes().head,clothes().arrays);let longest=0,over=0,looks=0
  const look=()=>{const l=rule.look(clothes().dresser.solver.at);looks++;longest=Math.max(longest,l.longest);over=Math.max(over,l.over);return l}
  play.hold(true)
  for(let f=0;f<frames;f++){
    if(f===120)play.stage.play('Walk');if(f===300)play.stage.wind.level=.6
    play.advance(typeof dt==='function'?dt(f):dt);pace?await rest(pace):await breath();if(f%3===0)look()
  }
  await rest(200);play.advance(1/60)
  return {id:play.who??play.stage.id,tier:play.stage.tier,frames,left_out:clothes().cost.late,looks,longest:+longest.toFixed(2),overlong:over,turned_up:look().turned.length,worker_ms:+clothes().cost.worker.toFixed(1),page_ms:+clothes().cost.page.toFixed(2),fault:clothes().say.fault??null}
}

// ---- What shows through what. Everything is painted in flat colours nothing else has, the body is drawn from all sides while it moves, and the points
// that should be hidden are counted, each about 1.2 by 1.2 mm. Both hold the page. The worst looks are kept as pictures, for `album`.
const SIZE=900,painted={value:1}
async function watch({film,seconds,every,sides,on,keep=6,real=false},paints,count,note){
  const {stage}=play,{T,renderer,scene}=stage,c=clothes(),to=new T.WebGLRenderTarget(SIZE,SIZE),eye=new T.PerspectiveCamera(20.2,1,.1,20),got=new Uint8Array(4*SIZE*SIZE),hips=stage.bone('Hips'),P=new T.Vector3()
  const off=paints.map(([what,edit])=>stage.patch(what,'water',edit)),mark=scene.background
  scene.background=null
  play.hold(true)
  if(on)c.controls.filter(k=>k.name==='Shirt'||k.name==='Shorts').forEach(k=>k.set(on.includes(k.name)))
  if(film)(stage.others.softbody?.play??stage.play)(film) // the soft body has movements of its own, and plays the others too
  const out={film:film??stage.clip,looks:0,most:0,at:null,mean:0,...note},shots=[],turn=async()=>{const w=c.cost.worker;play.advance(1/60);for(let t=performance.now();c.cost.worker===w&&performance.now()-t<400;)await breath()}
  const hair=[];scene.traverse(o=>{if(/hair/i.test(o.name)){hair.push([o,o.layers.mask]);o.layers.set(5)}}) // it hangs before the clothes, and has colours of its own
  await stage.renderer.compileAsync?.(scene,eye)
  for(let f=0;f<60*seconds;f++){
    await turn()
    if(f%every)continue
    hips.getWorldPosition(P)
    for(let s=0;s<sides;s++){
      const a=(s+(f/every%2)/2)*2*Math.PI/sides;eye.position.set(P.x+3*Math.sin(a),P.y+.12+(s%2?.5:-.25),P.z+3*Math.cos(a));eye.lookAt(P.x,P.y+.12,P.z);eye.updateMatrixWorld()
      const bg=renderer.getClearColor(new T.Color()),al=renderer.getClearAlpha()
      renderer.setRenderTarget(to);renderer.setClearColor(0,1);renderer.clear();renderer.render(scene,eye);renderer.readRenderTargetPixels(to,0,0,SIZE,SIZE,got);renderer.setRenderTarget(null);renderer.setClearColor(bg,al)
      const asSeen=()=>{painted.value=0;renderer.setRenderTarget(to);renderer.setClearColor(0,1);renderer.clear();renderer.render(scene,eye);const own=new Uint8Array(got.length);renderer.readRenderTargetPixels(to,0,0,SIZE,SIZE,own);renderer.setRenderTarget(null);renderer.setClearColor(bg,al);painted.value=1;return own}
      const seen=real?asSeen():null,[n,u,v]=count(got,seen)
      out.looks++;out.mean+=n
      if(n>12&&(shots.length<keep||n>shots.at(-1).n)){
        shots.push({n,second:+(f/60).toFixed(2),side:Math.round(a*180/Math.PI),u:u/n,v:v/n,own:seen??asSeen(),flat:got.slice()});shots.sort((a,b)=>b.n-a.n);shots.length=Math.min(shots.length,keep)
      }
      if(n>out.most){out.most=n;out.at={second:+(f/60).toFixed(2),side:Math.round(a*180/Math.PI),place:[+(u/n/SIZE).toFixed(2),+(v/n/SIZE).toFixed(2)]}}
    }
  }
  Object.defineProperty(out,'shots',{value:shots})
  out.mean=+(out.mean/out.looks).toFixed(1)
  off.forEach(f=>f());scene.background=mark;to.dispose();for(const [o,m] of hair)o.layers.mask=m
  return out
}
const flat=colour=>s=>{s.uniforms.painted=painted;s.fragmentShader=s.fragmentShader.replace('#include <common>','#include <common>\nuniform float painted;').replace('#include <dithering_fragment>',`#include <dithering_fragment>\nif(painted>.5)gl_FragColor=vec4(${colour},1.);`)}

// The worst looks over the page, as seen and as painted, `wide` points across. album(null) takes them away.
export function album(out,wide=260){
  document.querySelector('#album')?.remove()
  if(!out)return
  const div=Object.assign(document.createElement('div'),{id:'album'});div.style.cssText='position:fixed;inset:0;z-index:99;background:#222;display:flex;flex-wrap:wrap;gap:6px;padding:6px;font:12px sans-serif;color:#fff;overflow:hidden'
  for(const s of out.shots){
    const box=document.createElement('div');box.textContent=`${s.n} points, ${s.second} s, side ${s.side}`;box.append(document.createElement('br'))
    for(const from of [s.own,s.flat]){
      const c=Object.assign(document.createElement('canvas'),{width:wide,height:wide}),g=c.getContext('2d'),d=g.createImageData(wide,wide),x0=Math.round(Math.min(SIZE-wide,Math.max(0,s.u-wide/2))),y0=Math.round(Math.min(SIZE-wide,Math.max(0,s.v-wide/2)))
      for(let y=0;y<wide;y++)for(let x=0;x<wide;x++){const i=4*((y0+wide-1-y)*SIZE+x0+x),o=4*(y*wide+x);for(let k=0;k<3;k++)d.data[o+k]=from===s.own?255*Math.pow(from[i+k]/255,1/2.2):from[i+k];d.data[o+3]=255}
      c.style.cssText=`position:static;display:inline-block;width:${wide}px;height:${wide}px;margin-right:2px`;g.putImageData(d,0,0);box.append(c)
    }
    div.append(box)
  }
  document.body.append(div)
}

// Does the underwear painted on the body show past or through the sewn one? `sewn`: the same for the sewn underwear, to find where it comes through
// the clothes above it. `bare`: any skin more than 6 mm inside a hem of what lies on it, be that underwear, a bodice or a sports set.
//   await (await import('/lab/clothing/pagecheck.js')).shows({film:'Walk',seconds:4})
export function shows({film=null,seconds=2,every=8,sides=8,sewn=false,bare=false,on=null,keep=6}={}){
  return watch({film,seconds,every,sides,on,keep},[[sewn?clothes().base.mesh:play.stage.body,flat(sewn?'1.,0.,0.':bare?'vHem.z<-.006?1.:0.,0.,0.':'cloth>.5?1.:0.,0.,0.')]],got=>{
    let n=0,u=0,v=0
    for(let i=0;i<got.length;i+=4)if(got[i]>250&&got[i+1]<3&&got[i+2]<3){n++;u+=i/4%SIZE;v+=Math.floor(i/4/SIZE)}
    return [n,u,v]
  })
}

// One colour for each garment that hangs, told by its fabrics; `grey` says which.
const byGarment=grey=>{
  const c=clothes(),of=c.fabric.names.map(n=>Math.max(0,c.head.garments.findIndex(g=>g.parts.some(p=>p.fabric===n))))
  return of.slice(1).reduceRight((rest,k,i)=>`vPanel.z<${i+.5}?${grey(of[i])}:${rest}`,grey(of.at(-1)))
}

// Does one garment come through the one above it, are there holes in any, or slits where a tight fold runs through itself and shows its inside? Counted are
// points of the lower with the upper above and below them within 60 points, and points of the trunk or the inside of the cloth with the outside of
// the same garment within 25 on all four sides, which no neck, sleeve or leg opening has. For each kind the worst look, and the mean of all.
//   const r=await (await import('/lab/clothing/pagecheck.js')).through({film:'Walk',seconds:4})
export async function through({film=null,seconds=2,every=4,sides=6,keep=6,only=null}={}){
  const {body}=play.stage,c=clothes(),names=c.head.garments.map(g=>g.name),grey=v=>`vec3(${(v/255).toFixed(5)},0.,0.)`,TRUNK=240,INSIDE=30,of=k=>60*(k+1) // what each is painted, and what is added inside
  const cloth=more=>flat(`(${byGarment(k=>grey(of(k)+more))})`)
  const skin=s=>{ // arms and hands may pass before the clothes
    s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 vSeen;').replace('#include <begin_vertex>','#include <begin_vertex>\nvSeen=position;')
    s.fragmentShader=s.fragmentShader.replace('#include <common>','#include <common>\nvarying vec3 vSeen;')
    flat(`abs(vSeen.x)<.27?${grey(TRUNK)}:vec3(0.)`)(s)
  }
  const paints=[[body,skin],[c.made[0].mesh,cloth(0)],[c.made[0].mesh.children[0],cloth(INSIDE)]];if(c.base)paints.push([c.base.mesh,flat(grey(TRUNK))])
  // For each point, in which of the four directions that colour lies within `near` points of it.
  const kind=new Uint8Array(SIZE*SIZE),ways=new Uint8Array(SIZE*SIZE)
  const beside=(k,near)=>{
    ways.fill(0)
    for(let line=0;line<SIZE;line++)for(const [start,go,bit] of [[line*SIZE,1,1],[line*SIZE+SIZE-1,-1,2],[line,SIZE,4],[line+SIZE*(SIZE-1),-SIZE,8]])
      for(let i=0,p=start,last=1e9;i<SIZE;i++,p+=go){if(kind[p]===k)last=0;else if(++last<=near)ways[p]|=bit}
  }
  const kinds={}
  names.forEach((n,k)=>{for(const over of names.slice(k+1))kinds[`${n}_through_${over}`]=[0,0];kinds[`holes_in_${n}`]=[0,0];kinds[`slits_in_${n}`]=[0,0]})
  const out=await watch({film,seconds,every,sides,keep},paints,got=>{
    for(let i=0;i<kind.length;i++)kind[i]=Math.round(got[4*i]/10)*10
    let n=0,u=0,v=0;const add=(name,test)=>{let m=0;for(let i=0;i<kind.length;i++)if(test(i)){m++;if(!only||name.startsWith(only)){n++;u+=i%SIZE;v+=Math.floor(i/SIZE)}}kinds[name][0]=Math.max(kinds[name][0],m);kinds[name][1]+=m}
    names.forEach((name,k)=>{
      if(k){beside(of(k),60);for(let j=0;j<k;j++)add(`${names[j]}_through_${name}`,i=>(kind[i]===of(j)||kind[i]===of(j)+INSIDE)&&(ways[i]&12)===12)}
      beside(of(k),25);add(`holes_in_${name}`,i=>kind[i]===TRUNK&&ways[i]===15);add(`slits_in_${name}`,i=>kind[i]===of(k)+INSIDE&&ways[i]===15)
    })
    return [n,u,v]
  },kinds)
  for(const k in kinds)kinds[k][1]=+(kinds[k][1]/out.looks).toFixed(1)
  return out
}

// Black blots in a garment, which look like holes: points with less than `dark` of the light that the middle one of the same garment's points within
// 24 of it has. Folds are darker than what is beside them, but not by that much.
//   const r=await (await import('/lab/clothing/pagecheck.js')).blots({film:'Walk',seconds:4})
export function blots({film=null,seconds=2,every=4,sides=6,keep=6,dark=.22}={}){
  const c=clothes(),mesh=c.made[0].mesh,cloth=inside=>flat(byGarment(k=>`vec3(${(.25*(k+1)).toFixed(2)},0.,${inside})`)),body=flat('0.,0.,0.'),near=[]
  const paints=[[play.stage.body,body],[mesh,cloth('0.')],[mesh.children[0],cloth('.8')]]; // the inside is blue in the album
  if(c.base)paints.push([c.base.mesh,body])
  return watch({film,seconds,every,sides,keep,real:true},paints,(got,own)=>{
    const lum=p=>2*own[4*p]+5*own[4*p+1]+own[4*p+2]
    let n=0,u=0,v=0
    for(let y=24;y<SIZE-24;y+=2)for(let x=24;x<SIZE-24;x+=2){
      const p=y*SIZE+x,k=got[4*p]
      if(k<50)continue
      near.length=0
      for(let b=-24;b<=24;b+=8)for(let a=-24;a<=24;a+=8){const q=p+b*SIZE+a;if(got[4*q]===k)near.push(lum(q))}
      if(near.length<30)continue
      near.sort((a,b)=>a-b)
      if(lum(p)+1<dark*near[near.length>>1]){n+=4;u+=4*x;v+=4*y}
    }
    return [n,u,v]
  })
}

// Holds the page still for pictures: hides its controls and draws one picture point for each screen point, so that scaling adds no patterns.
//   const k=await (await import('/lab/clothing/pagecheck.js')).hold(); await k.turn(60); k.look({x:0,y:1.36,z:0},0,.62); k.state()
// A set with something else in it: another file that lies beside the published ones, or other looks. {id, file, under, looks, more}: `more` changes looks themselves.
export async function wear({id,more,...change}){
  const c=clothes(),set=c.sets.find(s=>s.id===id);Object.assign(set,change)
  if(more){const {LOOKS}=await import('./looks.js');for(const k in more)Object.assign(LOOKS[k]??={},more[k])}
  await c.wear(id)
  return id
}

export async function hold(ratio){
  for(let t=performance.now();performance.now()-t<120000&&!window.play?.stage?.others?.clothing;)await breath()
  const css=document.createElement('style');css.textContent='canvas{transition:none!important;opacity:1!important}#tools,#hint,#who,#corner,#caption,#lost{display:none!important}';document.head.append(css)
  play.hold(true)
  if(ratio)play.stage.renderer.setPixelRatio(ratio)
  const rule=clothes().dresser?ruler(clothes().head,clothes().arrays):null
  // A shader that reads too many textures fails to link without a word, and its mesh is gone. Vertex and fragment stage may read 16 each.
  const shaders=()=>{
    const gl=play.stage.renderer.getContext(),kinds=new Set(Object.getOwnPropertyNames(WebGL2RenderingContext).filter(k=>/SAMPLER_(2D|3D|CUBE)/.test(k)).map(k=>gl[k])),most=[0,0],lost=[]
    for(const {program:p} of play.stage.renderer.info.programs){
      if(!gl.isProgram(p))continue
      if(!gl.getProgramParameter(p,gl.LINK_STATUS)){lost.push(gl.getProgramInfoLog(p).slice(0,200));continue}
      const text=gl.getAttachedShaders(p).map(s=>[+(gl.getShaderParameter(s,gl.SHADER_TYPE)===gl.FRAGMENT_SHADER),gl.getShaderSource(s)]),n=[0,0]
      for(let i=gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i-->0;){const u=gl.getActiveUniform(p,i),name=new RegExp('\\b'+u.name.replace(/\[0\]$/,'')+'\\b','g');if(kinds.has(u.type))for(const [k,t] of text)if((t.match(name)??[]).length>1)n[k]+=u.size}
      for(const k of [0,1])most[k]=Math.max(most[k],n[k])
    }
    return {unlinked:lost,textures:most}
  }
  return window.keep={
    rule,whole(){const l=rule.look(clothes().dresser.solver.at);return {longest:+l.longest.toFixed(2),overlong:l.over,turned_up:l.turned.length,in:[...new Set(l.turned.map(h=>h.part))]}},
    async turn(n){for(let i=0;i<n;i++){const c=clothes(),w=c.cost.worker;play.advance(1/60);if(!c.dresser){for(let t=performance.now();performance.now()-t<9;)await breath();continue}for(let t=performance.now();c.cost.worker===w&&performance.now()-t<400;)await breath()}}, // without cloth to wait for, the flesh gets a moment
    look(at,degrees,height,up=.05){const a=degrees*Math.PI/180;play.rig.fit({at,from:[Math.sin(a),up,Math.cos(a)],height,width:height*.6});for(let i=0;i<90;i++)play.rig.step(1/30)},
    again(){play.features.draw(()=>play.stage.render())}, // the same moment once more, after looking elsewhere or changing a setting. Never with a tiny step: solvers divide by it
    state(){const c=clothes(),x=c.dresser.solver.at;let low=9,bad=0;for(let i=0;i<x.length;i+=4){if(!Number.isFinite(x[i]))bad++;low=Math.min(low,x[i+1])}
      return {on:[...c.on],drawn:c.made.map(m=>m.mesh.visible),bad,low:+low.toFixed(2),worker:+c.cost.worker.toFixed(1),page:+c.cost.page.toFixed(2),late:c.cost.late,fault:c.say.fault??null,...shaders(),with:Object.keys(play.stage.others),lost:document.querySelector('#lost')?.textContent||null}}
  }
}

// A strip of moments, the way a movement study looks at a stride: each row one side she is seen from, each column a moment. Laid over the page for a
// screenshot; `strip(null)` takes it away. `sides`: degrees round her, 0 from the front, 90 from her left. `each`: called with the row's number before each picture,
// to look at one moment in several ways.
export async function strip(o={}){
  document.getElementById('clothing-strip')?.remove()
  if(!o)return
  const {film='Walk',settle=192,moments=8,every=8,sides=[90,0],height=1.25,y=-.02,wide=innerWidth,tall=innerHeight,cut=.46,each}=o,stage=play.stage,box=document.createElement('canvas'),g=box.getContext('2d')
  box.id='clothing-strip';box.width=wide;box.height=tall;box.style.cssText=`position:fixed;inset:0;width:${wide}px;height:${tall}px;z-index:99999;background:#888`
  const softbody=stage.others.softbody;if(o.flesh&&softbody?.play)softbody.play(film);else stage.play(film)
  await keep.turn(settle)
  const w=wide/moments,h=tall/sides.length
  for(let m=0;m<moments;m++){
    if(m)await keep.turn(every)
    const p=stage.bone('Hips').getWorldPosition(new stage.T.Vector3())
    for(let r=0;r<sides.length;r++){
      each?.(r);keep.look({x:p.x,y:p.y+y,z:p.z},sides[r],height);keep.again();keep.again()
      const c=stage.renderer.domElement,H=c.height,W=H*w/h;g.drawImage(c,(c.width-W)/2,0,W,H,m*w,r*h,w,h)
    }
  }
  document.body.append(box)
  return {moments,every}
}

// Several looks at the same moment on one sheet, for a screenshot; sheet(null) takes it away. Each look: how high over the floor, from how many degrees round her,
// how many metres high the picture is, how far to the side, and how far up the eye stands.
//   pc.sheet([{y:1.2,deg:0,h:.5},{y:1.2,deg:180,h:.5}],{across:2})
export async function sheet(looks,{across=looks?.length}={}){
  document.getElementById('clothing-strip')?.remove()
  if(!looks)return
  const stage=play.stage,box=document.createElement('canvas'),g=box.getContext('2d'),wide=innerWidth,tall=innerHeight,w=wide/across,h=tall/Math.ceil(looks.length/across),p=stage.bone('Hips').getWorldPosition(new stage.T.Vector3())
  box.id='clothing-strip';box.width=wide;box.height=tall;box.style.cssText=`position:fixed;inset:0;width:${wide}px;height:${tall}px;z-index:99999;background:#888`
  looks.forEach(({y,deg=0,h:high=1,x=0,up=.05},k)=>{
    const a=deg*Math.PI/180
    keep.look({x:p.x+x*Math.cos(a),y,z:p.z-x*Math.sin(a)},deg,high,up);for(let i=0;i<7;i++)keep.again() // the lens looks for what to be sharp on every few frames
    const c=stage.renderer.domElement,H=c.height,W=Math.min(c.width,H*w/h),T=W*h/w;g.drawImage(c,(c.width-W)/2,(H-T)/2,W,T,k%across*w,Math.floor(k/across)*h,w-1,h-1)
  })
  document.body.append(box)
}
