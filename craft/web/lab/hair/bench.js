// For work on the hair only: pictures from /lab/beside.html and /lab/playground.html, sent to the receiver in workspace/studies/hair/tools/take.py.
//   Object.assign(window,await import('/lab/hair/bench.js')); await setup()

const sleep=t=>new Promise(r=>setTimeout(r,t))
const send=async(name,canvas)=>{const blob=await new Promise(r=>canvas.toBlob(r,'image/png'));await fetch(`http://127.0.0.1:6187/${name}.png`,{method:'POST',mode:'no-cors',body:blob});return `${name} ${canvas.width}x${canvas.height}`}
const features=o=>[...o.features.list.values()]
const states=o=>features(o).map(f=>[f.topic,f.state,f.note].filter(Boolean).join(' ')).join(', ')

// Beside the photograph.
export async function setup(){
  for(let i=0;i<90&&!(window.beside&&features(beside).every(f=>f.state!=='loading')&&/lens|failed|not/.test(document.getElementById('say').textContent));i++)await sleep(400)
  if(!window.beside)return 'not ready'
  beside.hold(true)
  window.H=beside.stage.others?.hair;window.U=H?.long?.uniforms
  return states(beside)
}
export async function both(name,{photo='head',high=1024,box,only,zoom=1,show=true,...o}={}){
  const b=beside
  if(show){await b.show(photo,o);await b.stage.light.ready;for(let i=0;i<8;i++)b.tick(1/60)}
  const q=b.pair(high),B=box??[0,0,q.w,q.high],c=document.createElement('canvas'),k=zoom
  c.width=only?B[2]*k:B[2]*2*k+8;c.height=B[3]*k
  const g=c.getContext('2d');g.imageSmoothingQuality='high'
  g.drawImage(q.ours,...B,0,0,B[2]*k,B[3]*k)
  if(!only)g.drawImage(q.photo,...B,B[2]*k+8,0,B[2]*k,B[3]*k)
  return send(name,c)
}
// The same picture with some uniforms of the hair set otherwise, which are then put back.
export async function tryit(name,set,o={high:1640,box:[1000,700,600,900],show:false}){
  const was={},put=(k,v)=>U[k].value?.copy?U[k].value.copy(v):U[k].value=v
  for(const k in set){was[k]=U[k].value?.clone?.()??U[k].value;put(k,set[k])}
  for(let i=0;i<4;i++)beside.tick(1/60)
  const r=await both(name,o)
  for(const k in was)put(k,was[k])
  return r
}

// In the playground. No picture without something worn.
export function covered(){
  const s=play.stage,u=s.uniforms
  if(!(u.suitKept?.value>=1||u.suit?.value>=1||s.others.clothing))throw new Error('Not covered, so no picture')
  return true
}
export async function ready(wait=1.5){
  for(let i=0;i<90&&!(window.play?.features&&play.stage?.others?.hair&&features(play).every(f=>f.state!=='loading'));i++)await sleep(400)
  if(!window.play?.stage?.others?.hair)return 'not ready'
  play.hold(true);play.stage.play('Still');play.advance(wait)
  window.H=play.stage.others.hair;window.U=H.long?.uniforms
  return states(play)
}
export async function snap(name,{at=[0,1.52,.02],w=.36,from=[0,0,1],run=.3,light,angle,height}={}){
  covered()
  // Head and shoulders only, checked before the picture is taken: `at` is a place on her as she stands at rest, and the frame goes with her head from there.
  const middle=(window.H??play.stage.others?.hair)?.long?.uniforms.skullMiddle.value.y??1.6
  if(!(at[1]-w*.375>middle-.34)||at[1]>middle+.2)throw new Error('This frame would reach below her shoulders: '+(at[1]-w*.375).toFixed(2)+' m, the middle of her head is at '+middle.toFixed(2))
  const s=play.stage,L=s.light
  if(light)L.use(light);if(angle!=null)L.angle=angle;if(height!=null)L.height=height
  if(light||angle!=null||height!=null)L.place()
  await L.ready
  play.rig.fit({at:s.follow('Head',at),width:w,height:w*.75,from},false)
  // In steps as a page takes them: one long step would show the shadow of hair that is still behind.
  for(let t=run;t>1e-6;t-=1/60)play.advance(Math.min(t,1/60));play.advance(1/60)
  return send(name,document.querySelector('canvas'))
}

// What light reaches the clumps inside a box of the picture (x, y, w, h in a picture `high` pixels tall): hairs passed and openness toward each lamp, the
// room as it arrives, and where these points are in the space of the head. Only the points nearest to the camera, which are the ones seen.
export async function probe(box,{high=1024,near=.35}={}){
  const {T}=beside,L=H.long,r=beside.renderer,cam=beside.stage.camera,read=async(t,i)=>{const a=t.textures[i].type===T.FloatType?new Float32Array(4*t.width*t.height):new Uint16Array(4*t.width*t.height);await r.readRenderTargetPixelsAsync(t,0,0,t.width,t.height,a,undefined,i);return a}
  const place=await read(L.shape,0),light=await read(L.lit,0),room=await read(L.lit,1),shine=await read(L.lit,2),half=T.DataUtils.fromHalfFloat
  const K=L.size.points,KL=L.lit.width/(L.shape.width/K),LIT=(K-1)/(KL-1),cols=L.shape.width/K,rows=L.shape.height,n=L.uniforms.clumps.value,w=high*cam.aspect,v=new T.Vector3(),back=L.uniforms.toHead.value,got=[]
  for(let c=0;c<n;c++)for(let k=1;k<KL;k++){
    const col=Math.floor(c/rows),row=c%rows,i=4*((col*K+k*LIT)+row*L.shape.width),j=4*((col*KL+k)+row*L.lit.width)
    v.set(place[i],place[i+1],place[i+2]);const far=v.distanceTo(cam.position),h=v.clone().applyMatrix4(back);v.project(cam)
    const x=(v.x+1)/2*w,y=(1-v.y)/2*high
    if(x<box[0]||y<box[1]||x>box[0]+box[2]||y>box[1]+box[3])continue
    got.push({far,at:[h.x,h.y,h.z],key:[half(light[j]),half(light[j+1])],rim:[half(light[j+2]),half(light[j+3])],room:[0,1,2,3].map(q=>half(room[j+q])),shine:[0,1,2,3].map(q=>half(shine[j+q]))})
  }
  got.sort((a,b)=>a.far-b.far);const some=got.slice(0,Math.max(8,Math.round(near*got.length))),mean=f=>{const a=some.map(f);return a[0].map((_,q)=>+(a.reduce((s,z)=>s+z[q],0)/a.length).toFixed(4))}
  return {points:got.length,at:mean(g=>g.at),key:mean(g=>g.key),rim:mean(g=>g.rim),room:mean(g=>g.room),shine:mean(g=>g.shine)}
}

// How far the hair is off the photograph in twelve places, as match.py in workspace/studies/hair/tools says it: mean, darkest and brightest tenth, hue.
const PLACES={
  head:{crownR:[330,165,130,60],crownL:[560,175,130,60],frontR:[350,235,80,45],frontL:[600,235,80,45],sideR:[205,330,60,110],sideL:[745,330,50,110],earR:[170,560,70,120],earL:[770,560,70,120],neckR:[290,700,55,130],neckL:[655,700,55,130],endR:[110,800,110,110],endL:[780,800,110,110]},
  hair_front:{crownR:[400,205,90,50],crownL:[570,205,90,50],frontR:[395,262,60,40],frontL:[600,262,70,40],sideR:[290,330,45,90],sideL:[715,330,40,90],earR:[255,520,60,100],earL:[735,520,60,100],neckR:[365,620,35,100],neckL:[650,640,35,100],endR:[200,740,110,90],endL:[740,740,90,90]}}
// Skin that lies open to the light: what it is off by is the light's fault, not the hair's.
const BARE={head:[[430,330,150,60],[370,560,60,60],[610,560,50,60],[480,730,70,40]],hair_front:[[440,320,130,50],[400,530,40,40],[620,530,40,40],[480,650,70,40]]}
const LIN=Float64Array.from({length:256},(_,i)=>{const s=i/255,l=s<=.04045?s/12.92:((s+.055)/1.055)**2.4;return .18*(Math.max(l,1e-5)/.18)**(1/1.2)})
function stats(g,[x,y,w,h],wall){
  const d=g.getImageData(x,y,w,h).data,c=[]
  for(let i=0;i<d.length;i+=4){const r=LIN[d[i]],a=LIN[d[i+1]],b=LIN[d[i+2]],l=.2126*r+.7152*a+.0722*b;if(l<wall)c.push([l,r,a,b])}
  c.sort((p,q)=>p[0]-q[0])
  const n=c.length||1,m=[0,1,2,3].map(k=>c.reduce((s,p)=>s+p[k],0)/n),q=k=>c[Math.min(n-1,Math.floor(k*n))]?.[0]??1e-4
  return [m[0],q(.1),q(.9),m[2]/m[1],m[3]/m[1]]
}
// How far light and dark differ from place to place within a box, in fields of four millimetres: the bands of shine and shade along the waves.
function bands(g,[x,y,w,h],wall,cell=11){
  const d=g.getImageData(x,y,w,h).data,c=[]
  for(let j=0;j+cell<=h;j+=cell)for(let i=0;i+cell<=w;i+=cell){
    let s=0,n=0
    for(let b=0;b<cell;b++)for(let a=0;a<cell;a++){const k=4*((j+b)*w+i+a),l=.2126*LIN[d[k]]+.7152*LIN[d[k+1]]+.0722*LIN[d[k+2]];if(l<wall){s+=l;n++}}
    if(n>.7*cell*cell)c.push(Math.log(s/n))
  }
  const m=c.reduce((s,v)=>s+v,0)/c.length
  return Math.sqrt(c.reduce((s,v)=>s+(v-m)**2,0)/c.length)
}
export function score(photo='head',high=1024){
  const q=beside.pair(high),[a,b]=[q.ours,q.photo].map(im=>{const c=new OffscreenCanvas(q.w,high),g=c.getContext('2d',{willReadFrequently:true});g.drawImage(im,0,0,q.w,high);return g})
  const corner=b.getImageData(0,0,60,60).data,wall=.75*LIN[corner[1]],off={},all=[],lit=BARE[photo].reduce((s,k)=>s+Math.log(stats(a,k,9)[0]/stats(b,k,9)[0]),0)/BARE[photo].length
  for(const [k,box] of Object.entries(PLACES[photo])){const o=stats(a,box,wall),p=stats(b,box,wall),r=o.map((v,i)=>Math.log(v/p[i])-(i<3?lit:0));off[k]=r.map(v=>+Math.exp(v).toFixed(2));all.push(r)}
  const wave=Object.values(PLACES[photo]).map(k=>[bands(a,k,wall),bands(b,k,wall)]).filter(([o,p])=>o>0&&p>0),bent=wave.reduce((s,[o,p])=>s+Math.log(o/p),0)/wave.length,rough=Math.sqrt(wave.reduce((s,[o,p])=>s+Math.min(1,Math.abs(Math.log(o/p)))**2,0)/wave.length)
  const miss=[0,1,2,3,4].map(i=>Math.sqrt(all.reduce((s,r)=>s+Math.min(1.5,Math.abs(r[i]))**2,0)/all.length))
  // Light counts most, then how dark the depth and how bright the shine, then hue.
  return {off,lit:+Math.exp(lit).toFixed(3),miss:miss.map(v=>+v.toFixed(3)),bands:[+Math.exp(bent).toFixed(2),+rough.toFixed(3)],sum:Math.sqrt((3*miss[0]**2+miss[1]**2+1.5*miss[2]**2+4*miss[3]**2+1.5*miss[4]**2+2*rough**2)/13)}
}
// How far the bare scalp reaches from the middle of the skull in the picture, every three degrees round from the top (0), her left positive: what heights of hair
// are measured from (workspace/studies/hair/tools/halo.py). Pixels in a picture `high` pixels tall.
export function skull(high=1024){
  const {T}=beside,st=beside.stage,cam=st.camera,w=high*cam.aspect,near=st.body.geometry.getAttribute('scalp'),v=new T.Vector3(),on=[],m=H.long.uniforms.skullBall.value,to=p=>{p.project(cam);return [(p.x+1)/2*w,(1-p.y)/2*high]}
  const c=to(v.set(m.x,m.y,m.z)),up=to(v.set(m.x,m.y+.1,m.z)),mm=100/Math.hypot(up[0]-c[0],up[1]-c[1]),r=new Array(75).fill(0),pos=st.surface
  for(let i=0;i<near.count;i++)if(near.getX(i)>.6){const o=pos.pose(i),q=to(v.set(pos.p[o],pos.p[o+1],pos.p[o+2])),x=q[0]-c[0],y=c[1]-q[1],a=Math.atan2(x,y)*180/Math.PI/3+37,k=Math.round(a);if(k>=0&&k<75)r[k]=Math.max(r[k],Math.hypot(x,y))}
  return {c:c.map(x=>+x.toFixed(1)),mm:+mm.toFixed(4),r:r.map(x=>+x.toFixed(1))}
}
// Walks down on the sum of some photographs, one constant at a time. `knobs`: name -> [set, value, factor to try]
export async function fit(knobs,photos=['head','hair_front'],rounds=2,log=[]){
  const at=Object.fromEntries(Object.entries(knobs).map(([k,v])=>[k,v[1]])),apply=()=>{for(const k in knobs)knobs[k][0](at[k])}
  const cost=async()=>{apply();let s=0;for(const p of photos){await beside.show(p,{light:'Photograph'});for(let i=0;i<3;i++)beside.tick(1/60);s+=score(p).sum}return s/photos.length}
  let best=await cost();log.push(['start',+best.toFixed(4)])
  for(let r=0;r<rounds;r++)for(const k in knobs){
    const f=knobs[k][2]**(1/(r+1)),was=at[k]
    for(const t of [was*f,was/f]){at[k]=t;const c=await cost();if(c<best-1e-4){best=c;log.push([k,+t.toFixed(4),+c.toFixed(4)]);break}at[k]=was}
  }
  apply()
  return {best,at,log}
}

// A lamp worked out from a face knows nothing of what is behind it. This fills the back with the wall that the photograph itself shows there, and as much of it as `top` above.
// From now on beside.show uses such lamps in the light "Photograph"; wall(null) ends it.
let shown_=null
export const WALL={back:1,top:.4}
export async function wall(on=WALL){
  const {T}=beside,L=beside.stage.light,find=(o,n)=>{if(!o||typeof o!=='object')return;for(const k in o){if(k===n&&o[k]?.lamp)return o[k];const r=typeof o[k]==='object'?find(o[k],n):null;if(r)return r}}
  if(shown_)beside.show=shown_
  shown_=null
  if(!on)return
  const book=await fetch(`/actors/${beside.stage.id}/targets.json`).then(r=>r.json()),edge=.25
  const filled=lamp=>{
    const h=new Uint16Array(Uint8Array.from(atob(lamp.dome.half),c=>c.charCodeAt(0)).buffer),{width:w,height:H}=lamp.dome,b=lamp.backdrop,some=(v,a,c)=>Math.min(1,Math.max(0,(v-a)/(c-a)))
    for(let j=0;j<H;j++)for(let i=0;i<w;i++){
      const el=(j+.5)/H*Math.PI-Math.PI/2,az=(i+.5)/w*2*Math.PI-Math.PI,y=Math.sin(el),share=Math.max(on.back*some(-Math.cos(el)*Math.cos(az),-edge,edge)*some(y,-1,-.5),on.top*some(y,.2,.8))
      for(let c=0;c<3;c++){const k=3*(j*w+i)+c;h[k]=T.DataUtils.toHalfFloat(Math.max(T.DataUtils.fromHalfFloat(h[k]),share*b[c]))}
    }
    return {...lamp,dome:{...lamp.dome,half:btoa([...new Uint8Array(h.buffer)].map(x=>String.fromCharCode(x)).join(''))}}
  }
  shown_=beside.show
  beside.show=async(p,o)=>{const r=await shown_(p,o),lamp=find(book,p)?.lamp;if(o?.light==='Photograph'&&lamp?.backdrop){L.borrow(filled(lamp));await L.ready}return r}
}

// The usual pictures: large cut-outs, the whole at 2048, and the four photographs.
export const P1={photo:'head',light:'Photograph'},PF={photo:'hair_front',light:'Photograph'},PE={photo:'hair_front_east',light:'Photograph'},PW={photo:'hair_front_west',light:'Photograph'}
const sharp=async(ratio,f)=>{beside.renderer.setPixelRatio(ratio);for(let i=0;i<8;i++)beside.tick(1/60);const r=await f();beside.renderer.setPixelRatio(2);beside.tick(1/60);return r}
export const BIG=list=>sharp(4,async()=>{const r=[];for(const [n,box] of list)r.push(await both(n,{high:3280,box,show:false}));return r})
export const TWO=name=>sharp(2.5,()=>both(name,{high:2048,show:false}))
// Cut-outs of one photograph in some light; the boxes in a picture 1024 high.
export const NEAR=async(photo,light,list)=>{await beside.show(photo,{light});await beside.stage.light.ready;return BIG(list.map(([n,b])=>[n,b.map(v=>Math.round(v*3280/1024))]))}
export const say=s=>Object.entries(s.off).map(([k,v])=>k+' '+v.join(' ')).join(' | ')+' miss '+s.miss.join(' ')+' bands '+s.bands.join(' ')+' sum '+s.sum.toFixed(3)
// The same picture with some uniforms set otherwise, large, with its score.
export async function SETS(name,set){
  const was={},put=(k,v)=>U[k].value?.copy?U[k].value.copy(v):U[k].value=v
  for(const k in set){was[k]=U[k].value?.clone?.()??U[k].value;put(k,set[k])}
  for(let i=0;i<4;i++)beside.tick(1/60)
  const r=[await TWO(name),say(score('head'))]
  for(const k in was)put(k,was[k])
  return r
}
// Everything a new version is looked at with first.
export async function open_(){
  HTMLImageElement.prototype.decode=function(){return new Promise(r=>this.complete&&this.naturalWidth?r():this.addEventListener('load',()=>r(),{once:true}))}
  const s=await setup();window.V0=U?.passed.value.clone();window.A0=U?.absorbs.value.clone();return s
}

// Trials on one page. Means over crown, forehead, sides and the lower hair: brightness, darkest and brightest tenth, green and blue against red, as shares of the photograph.
export const short=s=>{const o=s.off,m=(ks,i)=>+Math.exp(ks.reduce((a,k)=>a+Math.log(o[k][i]),0)/ks.length).toFixed(2);return [['crownR','crownL'],['frontR','frontL'],['sideR','sideL'],['earR','earL','neckR','neckL','endR','endL']].map(k=>[0,1,2,3,4].map(i=>m(k,i)).join('/')).join(' | ')+' skin '+s.lit+' sum '+s.sum.toFixed(3)}
const with_=async(set,f)=>{const was={},put=(k,v)=>U[k].value?.copy?U[k].value.copy(v):U[k].value=v;for(const k in set){was[k]=U[k].value?.clone?.()??U[k].value;put(k,set[k])}try{return await f()}finally{for(const k in was)put(k,was[k])}}
export const LOOK=(tag,set={},two=true)=>with_(set,async()=>{const r=[];for(const p of ['hair_front','head']){await beside.show(p,{light:'Photograph'});await beside.stage.light.ready;for(let i=0;i<8;i++)beside.tick(1/60);r.push(`${tag} ${p} ${short(score(p))}`)}if(two)await TWO(tag);return r})
export const CUT=(name,set={},boxes=[[700,420,1000,620]])=>with_(set,async()=>{for(let i=0;i<4;i++)beside.tick(1/60);return (await BIG(boxes.map((b,i)=>[name+(i?'_'+i:''),b])))[0]})
export const V=(...a)=>new beside.T[`Vector${a.length}`](...a)
export async function prep(top=.45){const s=await open_();if(top)await wall({back:0,top});await beside.show('head',{light:'Photograph'});await beside.stage.light.ready;return s}

// Light, middle and shade of the hair apart, for the upper and lower half of it, in all four portraits that show hair, as tools/colour5.py says it: ours against the photograph.
export const PORTRAITS=['head','hair_front','hair_front_west','hair_front_east']
const FACE={head:[300,410,440,350],hair_front:[315,390,395,300],hair_front_west:[285,385,440,340],hair_front_east:[315,400,440,330]},GL=Float32Array.from({length:256},(_,i)=>{const s=i/255;return s<=.04045?s/12.92:((s+.055)/1.055)**2.4}),kept_={}
const F_=t=>t>.008856?Math.cbrt(t):7.787*t+16/116
// Where our own hair is, exactly: drawn once in flat green. Colour cannot tell it, since pale hair looks like skin. Kept for as long as only its light is changed.
const masks_={}
async function flat(f){const u=H.long.uniforms;u.show_.value=6;beside.tick(1/60);try{return await f()}finally{u.show_.value=0;beside.tick(1/60)}}
export async function maskOf(photo,high=1024,fresh=true){
  if(!fresh&&masks_[photo+high])return masks_[photo+high]
  return masks_[photo+high]=await flat(async()=>{
    const q=beside.pair(high),c=new OffscreenCanvas(q.w,high),g=c.getContext('2d',{willReadFrequently:true});g.drawImage(q.ours,0,0,q.w,high)
    const d=g.getImageData(0,0,q.w,high).data,m=new Uint8Array(q.w*high)
    for(let i=0;i<m.length;i++)m[i]=d[4*i+1]-Math.max(d[4*i],d[4*i+2])>190?1:0
    return m
  })
}
function hairIn(im,w,h,[x0,y0,bw,bh],mask){
  const c=new OffscreenCanvas(w,h),g=c.getContext('2d',{willReadFrequently:true});g.drawImage(im,0,0,w,h)
  const d=g.getImageData(0,0,w,h).data,out=[]
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    if(x>x0&&x<x0+bw&&y>y0&&y<y0+bh)continue
    const i=4*(y*w+x),R=GL[d[i]],G=GL[d[i+1]],B=GL[d[i+2]]
    if(mask){if(mask[y*w+x])out.push([y,.2126*R+.7152*G+.0722*B,R,G,B,x]);continue}
    if(G>.45)continue
    const X=F_((.4124*R+.3576*G+.1805*B)/.9505),Y=F_(.2126*R+.7152*G+.0722*B),Z=F_((.0193*R+.1192*G+.9505*B)/1.089),L=116*Y-16,a=500*(X-Y),b=200*(Y-Z),C=Math.hypot(a,b),t=Math.atan2(b,a)*180/Math.PI
    if((L<78&&C>14&&t>25&&t<82&&C>.62*L-2)||(L<22&&((t>5&&t<85)||C<3)))out.push([y,.2126*R+.7152*G+.0722*B,R,G,B,x])
  }
  if(mask)return out
  // Pale places in the middle of red hair are hair too.
  const N=new Uint32Array((w+1)*(h+1)),on=new Uint8Array(w*h);for(const q of out)on[q[0]*w+q[5]]=1
  for(let y=0;y<h;y++){let b=0;for(let x=0;x<w;x++){b+=on[y*w+x];N[(y+1)*(w+1)+x+1]=N[y*(w+1)+x+1]+b}}
  for(let y=5;y<h-6;y++)for(let x=5;x<w-6;x++){
    if(on[y*w+x]||(x>x0-12&&x<x0+bw+12&&y>y0-12&&y<y0+bh+12))continue
    if(N[(y+6)*(w+1)+x+6]-N[(y-5)*(w+1)+x+6]-N[(y+6)*(w+1)+x-5]+N[(y-5)*(w+1)+x-5]<75)continue
    const i=4*(y*w+x),R=GL[d[i]],G=GL[d[i+1]],B=GL[d[i+2]];if(G<.45)out.push([y,.2126*R+.7152*G+.0722*B,R,G,B,x])
  }
  return out
}
// How strongly light and dark differ in it, by size: half a millimetre, one, two, four, eight and sixteen; rows of [above `half`, below].
function grain(p,w,h,half){
  const sizes=[1,3,5,11,21,41,81],L=new Float64Array((w+1)*(h+1)),N=new Float64Array((w+1)*(h+1)),v=new Float32Array(w*h),on=new Uint8Array(w*h)
  for(const q of p){const i=q[0]*w+q[5];v[i]=Math.log(Math.max(1e-3,q[1]));on[i]=1}
  for(let y=0;y<h;y++){let a=0,b=0;for(let x=0;x<w;x++){const i=y*w+x;a+=on[i]?v[i]:0;b+=on[i];L[(y+1)*(w+1)+x+1]=L[y*(w+1)+x+1]+a;N[(y+1)*(w+1)+x+1]=N[y*(w+1)+x+1]+b}}
  const mean=(x,y,r)=>{const x0=Math.max(0,x-r),y0=Math.max(0,y-r),x1=Math.min(w,x+r+1),y1=Math.min(h,y+r+1),s=A=>A[y1*(w+1)+x1]-A[y0*(w+1)+x1]-A[y1*(w+1)+x0]+A[y0*(w+1)+x0];return s(L)/Math.max(1,s(N))}
  const sum=[[0,0,0,0,0,0],[0,0,0,0,0,0]],one=[[0,0,0,0,0,0],[0,0,0,0,0,0]],bent=[[0,0,0,0,0,0],[0,0,0,0,0,0]],n=[0,0]
  for(const q of p){const k=q[0]<half?0:1;let was=mean(q[5],q[0],0);n[k]++;for(let j=1;j<7;j++){const m=mean(q[5],q[0],sizes[j]>>1),t=was-m;one[k][j-1]+=t;sum[k][j-1]+=t*t;bent[k][j-1]+=t*t*t;was=m}}
  const rms=sum.map((r,k)=>r.map(t=>Math.sqrt(t/Math.max(1,n[k]))))
  // Lopsided: above nought single light things stand on a dark ground, below it dark gaps lie between broad light backs.
  rms.bent=bent.map((r,k)=>r.map((t,j)=>{const N_=Math.max(1,n[k]),a=one[k][j]/N_,b=sum[k][j]/N_;return (t/N_-3*a*b+2*a**3)/Math.max(1e-9,b-a*a)**1.5}))
  return rms
}
const BINS=[[0,.2],[.2,.45],[.45,.7],[.7,.9],[.9,1]]
function binned(p,half,low){
  const s=p.filter(v=>low?v[0]>=half:v[0]<half).sort((a,b)=>a[1]-b[1])
  return BINS.map(([a,b])=>{const q=s.slice(Math.floor(a*s.length),Math.max(1,Math.floor(b*s.length))),m=[2,3,4].map(k=>q.reduce((t,v)=>t+v[k],0)/q.length);return [m[1],m[0]/m[1],m[2]/m[1]]})
}
export async function tones(photo,high=1024,fresh=true){
  const mask=await maskOf(photo,high,fresh),q=beside.pair(high),ours=hairIn(q.ours,q.w,high,FACE[photo],mask),k=kept_[photo]??=(()=>{const p=hairIn(q.photo,q.w,high,FACE[photo]),ys=p.map(v=>v[0]).sort((a,b)=>a-b),half=ys[Math.floor(.45*ys.length)];return {half,rows:[binned(p,half,false),binned(p,half,true)],grain:grain(p,q.w,high,half)}})()
  const rows=[false,true].map((low,j)=>binned(ours,k.half,low).map((o,i)=>o.map((v,c)=>Math.log(v/k.rows[j][i][c]))))
  let s=0,n=0;const w=[.5,.8,1,1,.8]
  for(const r of rows)r.forEach((e,i)=>{s+=w[i]*(Math.min(1,Math.abs(e[0]))**2+2*Math.min(1,Math.abs(e[1]))**2+.3*Math.min(1,Math.abs(e[2]))**2);n+=3.3*w[i]})
  const grain_=grain(ours,q.w,high,k.half),rough=grain_.map((r,j)=>r.map((v,i)=>Math.log(v/k.grain[j][i]))),bent=grain_.bent.map((r,j)=>r.map((v,i)=>v-k.grain.bent[j][i]))
  return {bent:Math.sqrt(bent.flat().reduce((t,v)=>t+Math.min(1,Math.abs(v))**2,0)/12),bends:[grain_.bent,k.grain.bent].map(g=>g.map(r=>r.map(v=>+v.toFixed(2)))),sum:Math.sqrt(s/n),rough:Math.sqrt(rough.flat().reduce((t,v)=>t+Math.min(1,Math.abs(v))**2,0)/12),grain:rough.map(r=>r.map(v=>+Math.exp(v).toFixed(2))),rows:rows.map(r=>r.map(e=>e.map(v=>+Math.exp(v).toFixed(2))))}
}
// Walks down on all four at once, and on the places in the two from the front.
export async function fit4(knobs,rounds=2,log=[],stop={}){
  const at=Object.fromEntries(Object.entries(knobs).map(([k,v])=>[k,v[1]])),apply=()=>{for(const k in knobs)knobs[k][0](at[k])}
  let first=true
  const cost=async()=>{apply();let s=0,p_=0;for(const p of PORTRAITS){await beside.show(p,{light:'Photograph'});for(let i=0;i<3;i++)beside.tick(1/60);const t=await tones(p,1024,first);s+=t.sum+(stop.rough??.5)*t.rough+(stop.bent??0)*t.bent;if(PLACES[p])p_+=score(p).sum}first=false;return s/4+p_/2}
  let best=await cost();log.push('start '+best.toFixed(4))
  for(let r=0;r<rounds;r++)for(const k in knobs){
    const f=knobs[k][2]**(1/(r+1)),was=at[k]
    for(const t of [was*f,was/f]){if(stop.now)return {best,at};at[k]=t;const c=await cost();if(c<best-1e-4){best=c;log.push(k+' '+t.toFixed(4)+' '+c.toFixed(4));break}at[k]=was}
  }
  apply()
  return {best,at}
}

// All settings of the light at once: how each of them moves every number of the four portraits is tried out, and then the best common step is worked out, a few times over.
// knobs: {name:[set(value), start, step, true if it is a factor]}. What comes back in `log` is what is left after each round.
export async function solve4(knobs,rounds=3,log=[],o={}){
  const names=Object.keys(knobs),at=names.map(k=>knobs[k][1]),h=names.map(k=>knobs[k][2]),factor=names.map(k=>!!knobs[k][3]),w=[.5,.8,1,1,.8],grainy=o.grain??.35
  const put=(p,i,x)=>factor[i]?p*Math.exp(x):p+x;let first=o.fresh??true
  const rest=async p=>{names.forEach((k,i)=>knobs[k][0](p[i]));const r=[];for(const q of PORTRAITS){await beside.show(q,{light:o.light??'Photograph'});for(let i=0;i<3;i++)beside.tick(1/60);const t=await tones(q,1024,first);
    for(const row of t.rows)row.forEach((e,i)=>{r.push(w[i]*Math.log(e[0]),1.4*w[i]*Math.log(e[1]),.6*w[i]*Math.log(e[2]))});for(const row of t.grain)for(const v of row)r.push(grainy*Math.log(v))}first=false;return r.map(v=>Math.max(-1,Math.min(1,v)))}
  const size=r=>Math.sqrt(r.reduce((a,v)=>a+v*v,0)/r.length);let r=await rest(at),best=size(r);log.push('start '+best.toFixed(4))
  for(let n=0;n<rounds&&!o.now;n++){
    const J=[];for(let i=0;i<names.length&&!o.now;i++){const p=at.slice();p[i]=put(p[i],i,h[i]);const q=await rest(p);J.push(q.map((v,j)=>v-r[j]))} // in steps
    if(o.now)break
    let done=false
    for(const damp of [.15,.6,2.5]){
      const N=names.length,A=J.map((a,i)=>J.map((b,j)=>a.reduce((t,v,k)=>t+v*b[k],0)+(i===j?damp*r.length*.002:0))),y=J.map(a=>-a.reduce((t,v,k)=>t+v*r[k],0))
      for(let i=0;i<N;i++){let m=i;for(let j=i;j<N;j++)if(Math.abs(A[j][i])>Math.abs(A[m][i]))m=j;[A[i],A[m]]=[A[m],A[i]];[y[i],y[m]]=[y[m],y[i]];for(let j=i+1;j<N;j++){const f=A[j][i]/A[i][i];for(let k=i;k<N;k++)A[j][k]-=f*A[i][k];y[j]-=f*y[i]}}
      const x=Array(N).fill(0);for(let i=N-1;i>=0;i--){let t=y[i];for(let k=i+1;k<N;k++)t-=A[i][k]*x[k];x[i]=t/A[i][i]}
      const p=at.map((v,i)=>put(v,i,h[i]*Math.max(-3,Math.min(3,x[i])))),q=await rest(p),c=size(q)
      if(c<best){best=c;r=q;p.forEach((v,i)=>at[i]=v);log.push(best.toFixed(4)+' '+names.map((k,i)=>k+' '+at[i].toPrecision(3)).join(' '));done=true;break}
    }
    if(!done)break
  }
  names.forEach((k,i)=>knobs[k][0](at[i]));return {best,at:Object.fromEntries(names.map((k,i)=>[k,at[i]]))}
}

// One call after a load: the page set up, the hair at rest, and short names for the rest of a session. Comes back with what it found.
export async function start(light='Photograph'){
  HTMLImageElement.prototype.decode=function(){return new Promise(r=>this.complete&&this.naturalWidth?r():this.addEventListener('load',()=>r(),{once:true}))}
  const t0=performance.now();while(performance.now()-t0<30000&&!window.beside)await sleep(300)
  const out=[await setup()];await beside.show('head',{light});await beside.stage.light.ready
  out.push('broken '+beside.renderer.info.programs.filter(p=>p.diagnostics).length)
  window.REST=async(k=130)=>{for(let i=0;i<k;i++){beside.tick(1/60);if(H.long.busy)await H.long.busy}}
  await REST()
  window.WITH=async(set,f)=>{const was={},u=H.long.uniforms,put=(k,v)=>u[k].value?.copy?u[k].value.copy(v):u[k].value=v;for(const k in set){const q=u[k].value;was[k]=q?.clone?.()??q;put(k,set[k])}for(let i=0;i<4;i++)beside.tick(1/60);const r=await f();for(const k in was)put(k,was[k]);return r}
  window.FOUR=async(tag,set={},high=1024)=>WITH(set,async()=>{const r=[];for(const [p,n] of [['head','head'],['hair_front','front'],['hair_front_west','west'],['hair_front_east','east']]){await beside.show(p,{light});await beside.stage.light.ready;for(let i=0;i<8;i++)beside.tick(1/60);const t=await tones(p);await flat(()=>both(tag+'_'+n+'_m',{photo:p,show:false,high:1024,only:true}));r.push(await both(tag+'_'+n,{photo:p,show:false,high})+' '+t.sum.toFixed(3)+' '+t.rough.toFixed(3))}return r})
  window.TRY=async(tag,photo,box,sets,high=2048)=>{await beside.show(photo,{light});await beside.stage.light.ready;for(let i=0;i<8;i++)beside.tick(1/60);const b=box.map(v=>v*high/1024),r=[];let i=0;for(const s of [{},...sets]){r.push(await WITH(s,()=>both(tag+i,{photo,high,box:b,show:false,only:i>0})));i++}return r}
  Object.assign(window,{solve4,maskOf,tones,score,both,snap,ready,fit4,PORTRAITS})
  return [...out,H.long.lackedFore?.map(x=>+x.toFixed(1)),'brow '+H.long.lackedBrow?.toFixed(1),H.long.lacked?.map(x=>+x.toFixed(1)),H.long.cutAlone]
}

// After start(): the hair laid along the strokes of the pictures, and all of these pictures as places to look from, `beside.show('hair_back')` and so on. The photograph itself is
// put beside ours by around.py; the page shows the one from the front in its place.
export async function lay(steps,{measured=true}={}){
  const L=H.long,base=(L.base??'/lab/hair/ciara-v8-try/'),fresh='?'+Date.now(),J=await (await fetch(base+'lines.json'+fresh)).json()
  L.lines={lines:J.views,ears:J.ears,map:new Int8Array(await (await fetch(base+'lines.bin'+fresh)).arrayBuffer())}
  if(measured&&J.room)L.lines.room={...J.room,data:new Int8Array(await (await fetch(base+'room.bin'+fresh)).arrayBuffer())}
  if(L.lines.room){const R=L.lines.room,[A,B,C]=R.count;R.lowest=B;for(let c=0,i=0;c<C;c++)for(let b=0;b<B;b++)for(let a=0;a<A;a++,i++)if(R.data[i]>2&&b<R.lowest)R.lowest=b}
  const front=beside.book.hair_front
  for(const v of J.views){
    if(beside.book[v.name])continue
    const far=1/v.near,[x,y]=v.at_middle.map(p=>p/v.pixels_a_mm),W=2048/v.pixels_a_mm,S=Math.max(x,W-x,y,W-y)
    beside.book[v.name]={picture:front.picture,light:front.light,lamp:front.lamp,camera:{position:v.centre.map((c,i)=>c+v.toward[i]*far),right:v.right,up:v.up,back:v.toward,fov_y_deg:2*Math.atan(S/1e3/far)*180/Math.PI,aspect:1,window:[(S-x)/(2*S),(S-y)/(2*S),W/2/S,W/2/S],lens_mm:0,metres_away:far,face_mm:[0,0]}}
  }
  window.rest_=async(k=6)=>{for(let i=0;i<k;i++){beside.tick(1/60);if(L.busy)await L.busy}}
  return L.compose(rest_,steps)
}
export async function around(tag,names=['hair_west','hair_back_west','hair_back','hair_back_east','hair_east','hair_above'],high=1024){
  const r=[]
  for(const n of names){await beside.show(n,{light:'Photograph',wait:.2});await beside.stage.light.ready;for(let i=0;i<6;i++)beside.tick(1/60);r.push(await both(tag+'_'+n,{show:false,high,only:true}))}
  return r
}

// After lay(): sends what was worked out to the receiver, for hair_rest.py.
export async function keep(name='rest_c8'){
  const a=await H.long.found();await fetch(`http://127.0.0.1:6187/${name}.bin`,{method:'POST',mode:'no-cors',body:new Blob([a.buffer])});return [name,a.length,[...a.slice(0,3)]]
}

// How sharply the locks bend by height, degrees a centimetre, in 10 mm bands from 60 mm above the middle of the head down to 150 below it: a crease shows as a peak.
// By sides: right of her, left of her, behind.
export async function bends(L_=H.long){
  const L=await L_.laid(2),{place:p,load,count,points:J}=L,sum=[0,1,2].map(()=>new Float32Array(21)),n=[0,1,2].map(()=>new Float32Array(21))
  for(let c=0;c<count;c++)for(let j=2;j<J-2;j++){
    const q=c*J+j;if(!(load[q]>0))continue
    const i=3*q,a=[0,1,2].map(k=>p[i+k]-p[i-6+k]),b=[0,1,2].map(k=>p[i+6+k]-p[i+k]),l=Math.hypot(...a),m=Math.hypot(...b);if(l<1||m<1)continue
    const y=Math.floor((60-p[i+1])/10);if(y<0||y>20)continue
    const s=p[i]<-45?0:p[i]>45?1:2;if(s===2&&p[i+2]>-20)continue
    sum[s][y]+=load[q]*Math.acos(Math.max(-1,Math.min(1,(a[0]*b[0]+a[1]*b[1]+a[2]*b[2])/l/m)))*57.3/((l+m)/2)*10;n[s][y]+=load[q]
  }
  return sum.map((s,k)=>[...s].map((v,i)=>+(v/(n[k][i]||1)).toFixed(0)).join(' '))
}

// Everything lay.mjs needs to lay the hair without a page: where the guides alone put every lock at rest, and the body it hangs on, as it stands now.
export async function dump(name='hung_c8'){
  const L=H.long,u=L.uniforms,s=(window.beside??window.study).stage,r=L.stage.renderer,was=[u.moved.value,u.filled.value],target=r.getRenderTarget(),auto=r.autoClear
  u.moved.value=u.filled.value=0;r.autoClear=false
  try{L.render(L.sheet,L.bend,L.shape)}finally{r.setRenderTarget(target);r.autoClear=auto}
  const A=await L.laid(1);[u.moved.value,u.filled.value]=was
  const n=A.count,J=A.points,N=n*J,way=new Float32Array(3*N),side=new Float32Array(3*N),cut=new Float32Array(n),K=L.size.points,cols=L.shape.width/K,rows=L.shape.height,book=u.clumpBook.value.image.data
  for(let a=0;a<3;a++){const e=[+(a===0),+(a===1),+(a===2)];for(let q=0;q<N;q++){const w=A.ways(q,e);way[3*q+a]=w[0];side[3*q+a]=w[1]}}
  for(let c=0;c<n;c++)cut[c]=book[28*cols*(c%rows)+28*Math.floor(c/rows)+11]
  const {surface}=s,m=u.skullMiddle.value,e=u.toHead.value.elements,n3=[0,0,0],skin=[],up=[],scalp=[],own=s.body.geometry.attributes.scalp,suit=H.guides.suit
  for(let v=0;v<surface.count;v++){
    const R=surface.position;if(R[3*v+1]<m.y-.36||Math.abs(R[3*v])>.3)continue
    const o=surface.pose(v);surface.facing(v,n3);const h=suit.at[v]*suit.worn,[x,y,z]=[0,1,2].map(k=>surface.p[o+k]+h*n3[k])
    skin.push(1e3*(e[0]*x+e[4]*y+e[8]*z+e[12]-m.x),1e3*(e[1]*x+e[5]*y+e[9]*z+e[13]-m.y),1e3*(e[2]*x+e[6]*y+e[10]*z+e[14]-m.z))
    up.push(e[0]*n3[0]+e[4]*n3[1]+e[8]*n3[2],e[1]*n3[0]+e[5]*n3[1]+e[9]*n3[2],e[2]*n3[0]+e[6]*n3[1]+e[10]*n3[2]);scalp.push(own.getX(v))
  }
  const F=u.headField.value.image,at=v=>{const p=v.clone().applyMatrix4(u.toHead.value).sub(m).multiplyScalar(1e3);return p.toArray()},{Vector3}=L.uniforms.skullMiddle.value.constructor===Object?{}:{Vector3:u.skullMiddle.value.constructor},b0=u.barFrom.value[0]
  const arrays={place:A.place,way,side,load:A.load,along:A.along,cut,field:L.rawField,skin:Float32Array.from(skin),up:Float32Array.from(up),scalp:Float32Array.from(scalp)}
  const head={count:n,points:J,every:1,K,middle:m.toArray(),field:{count:[F.width,F.height,F.depth],low:u.fieldLow.value.toArray(),span:u.fieldSpan.value.toArray()},partNormal:u.partNormal.value.toArray(),partFirst:u.partFirst.value.toArray(),earSpan:u.earSpan.value.toArray(),
    neck:{from:at(new Vector3(b0.x,b0.y,b0.z)),to:at(u.barTo.value[0]),wide:1e3*b0.w},arrays:{}}
  let size=0;for(const [k,a] of Object.entries(arrays)){head.arrays[k]=[size,a.length];size+=a.length}
  const text=new TextEncoder().encode(JSON.stringify(head)),pad=(4-text.length%4)%4,all=new Uint8Array(4+text.length+pad+4*size)
  new Uint32Array(all.buffer,0,1)[0]=text.length+pad;all.set(text,4);all.fill(32,4+text.length,4+text.length+pad)
  for(const [k,a] of Object.entries(arrays))all.set(new Uint8Array(a.buffer,a.byteOffset,a.byteLength),4+text.length+pad+4*head.arrays[k][0])
  await fetch(`http://127.0.0.1:6187/${name}.bin`,{method:'POST',mode:'no-cors',body:new Blob([all])})
  return [name,all.length,n,J,skin.length/3]
}

// Every picture that her hair was read from becomes a view of the page, by the camera that was fitted to it. Once after each load, before `around`.
export async function views(folder='ciara-v8-try'){
  const J=await (await fetch(`/lab/hair/${folder}/lines.json`)).json(),front=beside.book.hair_front,made=[]
  for(const v of J.views){
    if(beside.book[v.name]?.camera)continue
    const far=1/v.near,[x,y]=v.at_middle.map(p=>p/v.pixels_a_mm),W=2048/v.pixels_a_mm,S=Math.max(x,W-x,y,W-y);made.push(v.name)
    beside.book[v.name]={picture:front.picture,light:front.light,lamp:front.lamp,camera:{position:v.centre.map((c,i)=>c+v.toward[i]*far),right:v.right,up:v.up,back:v.toward,fov_y_deg:2*Math.atan(S/1e3/far)*180/Math.PI,aspect:1,window:[(S-x)/(2*S),(S-y)/(2*S),W/2/S,W/2/S],lens_mm:0,metres_away:far,face_mm:[0,0]}}
  }
  return made
}

// Where every lock is drawn right now, for drift3.mjs. `laid` is only right once after each step of the page, so one step first.
export async function place(name){beside.tick(1/60);const p=(await H.long.laid(2)).place.slice();await fetch(`http://127.0.0.1:6187/${name}.bin`,{method:'POST',mode:'no-cors',body:new Blob([p])});return p.length}
