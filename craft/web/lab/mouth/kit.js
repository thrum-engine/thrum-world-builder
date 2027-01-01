// Study tool, not part of the character: pictures of the mouth in beside.html, near by, with the photograph and with any number of the shader shown as a colour. For the console:
//   const k=await (await import('/lab/mouth/kit.js')).kit(beside); await k.view('name','happy_s1_036'); await k.corner('name','face',{side:1})
import {send} from './close.js'

export async function ready(){ // the page and all the parts that the mouth builds on
  for(let i=0;i<1500&&!(window.beside?.stage?.others?.mouth?.lips&&window.beside.stage.others.expressions&&window.beside.stage.others.skin);i++){if(window.beside?.features?.said?.length)throw Error(window.beside.features.said.slice(0,3).join('\n').slice(0,2000));await new Promise(r=>setTimeout(r,300))}
  await new Promise(r=>setTimeout(r,2500))
  // Her portraits, and the views from the side that mouth_section.py laid out, beside whatever book the page has.
  const {stage,book}=window.beside;for(const more of ['targets','mouth_sides']){const own=await fetch(`/actors/${stage.id}/${more}.json`,{cache:'no-cache'}).then(r=>r.ok&&/json/.test(r.headers.get('content-type')??'')?r.json():{}).catch(()=>({}));for(const k in own)book[k]??={...own[k],bald:true}}
  return window.beside
}
export function kit(beside){
  const {stage,T}=beside,lost=[],CLAY='vec3 n_=normalize(nonPerturbedNormal);outgoingLight=vec3(.5)*(.15+.85*max(0.,dot(n_,normalize(vec3(.3,.6,.8)))));'
  // Red: what should be out of sight, behind the line or inside. Blue: within .6 mm of the line. Green: lining.
  const MARK='outgoingLight=vInk.r>.01?vec3(0.,.45,0.):vClear.x<-.0002&&vLip.w>.35?vec3(.6,0.,0.):vClear.x<.0006&&vLip.w>.35?vec3(.1,.1,.7):vec3(.35);'
  const M=()=>{const i=stage.skeleton.bones.findIndex(b=>b.name==='Head');return new T.Matrix4().multiplyMatrices(stage.skeleton.bones[i].matrixWorld,stage.skeleton.boneInverses[i])}
  const mouth=()=>stage.others.mouth.lips
  function patched(swap,look){
    if(!swap.length&&!look)return null
    const off=stage.patch(stage.body,'zlook',s=>{for(const [a,b] of swap){if(!s.fragmentShader.includes(a))lost.push(a.slice(0,60));s.fragmentShader=s.fragmentShader.replace(a,b)}if(look)s.fragmentShader=s.fragmentShader.replace('#include <opaque_fragment>',`{${look}}\n#include <opaque_fragment>`)})
    beside.settle(.05);return off
  }
  // Turns the camera about the mouth, for places to stand that no photograph has. Degrees to her left, and up.
  function round(yaw,up=0){
    if(!yaw&&!up)return
    const L=mouth(),c=L.now[0][16].clone().add(L.now[1][16]).multiplyScalar(.5).applyMatrix4(M()),cam=stage.camera,o=cam.position.clone().sub(c)
    o.applyAxisAngle(new T.Vector3(0,1,0),yaw*Math.PI/180);if(up)o.applyAxisAngle(new T.Vector3().crossVectors(new T.Vector3(0,1,0),o).normalize(),-up*Math.PI/180)
    cam.position.copy(c).add(o);cam.up.set(0,1,0);cam.lookAt(c);cam.updateMatrixWorld()
  }
  async function shoot(name,{swap=[],look='',high=1536,wait=.4,yaw=0,up=0,light}={}){ // light: a place of the page's own, such as Daylight, for the photograph's
    await beside.show(name,{wait:.05,light});beside.settle(wait);const off=patched(swap,look)
    round(yaw,up);const q=beside.pair(high);q.at=(m=>p=>{const v=p.clone().applyMatrix4(m).project(stage.camera);return [(v.x+1)/2,(1-v.y)/2]})(M());off?.();return q
  }
  const cut=(im,cx,cy,bw,bh,w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;const g=c.getContext('2d');g.imageSmoothingQuality='high';g.drawImage(im,(cx-bw/2)*im.width,(cy-bh/2)*im.height,bw*im.width,bh*im.height,0,0,w,h);return c}
  async function view(tag,name,{w=900,h=700,wide=1.3,photo='',...o}={}){ // the whole mouth
    const q=await shoot(name,o),{now}=mouth(),[a]=q.at(now[0][0]),[b]=q.at(now[0][32]),ys=[14,16,18].flatMap(k=>[q.at(now[0][k])[1],q.at(now[1][k])[1]]),cx=(a+b)/2,cy=ys.reduce((s,y)=>s+y,0)/6,bw=wide*Math.max(.04,Math.abs(b-a)),bh=bw*h/w*q.w/q.high
    await send(cut(q.ours,cx,cy,bw,bh,w,h),tag);if(photo)await send(cut(q.photo,cx,cy,bw,bh,w,h),photo)
  }
  async function corner(tag,name,{side=1,wide=16,w=800,h=620,photo='',high=3000,clay=false,mark=false,...o}={}){ // side: 1 her left corner, -1 her right one; wide: millimetres
    const q=await shoot(name,{high,...o,look:clay?CLAY:mark?MARK:o.look??''}),p=mouth().now[0][side>0?32:0].clone(),e=new T.Vector3().setFromMatrixColumn(stage.camera.matrixWorld,0).multiplyScalar(wide/2000),m=M(),v=x=>{const u=x.project(stage.camera);return [(u.x+1)/2,(1-u.y)/2]}
    const P=p.applyMatrix4(m),A=v(P.clone()),B=v(P.clone().add(e)),bw=Math.abs(B[0]-A[0]),bh=bw*h/w*q.w/q.high
    await send(cut(q.ours,A[0],A[1],bw,bh,w,h),tag);if(photo)await send(cut(q.photo,A[0],A[1],bw,bh,w,h),photo)
  }
  // Our lips drawn over the photograph: white the edges with every fourth place, green and blue the points of the skin where the page says the red ends, above and below.
  async function over(tag,name,{wide=1.3,w=1200,h=900,film=true}={}){
    const q=await shoot(name,{high:1024}),L=mouth(),part=stage.others.mouth,{data,face:{rest:R},shift:S,motion:{row,n},now}=L,past=part.red.bordered(),map=part.red.map,p=new T.Vector3()
    const [a]=q.at(now[0][0]),[b]=q.at(now[0][32]),ys=[14,16,18].flatMap(k=>[q.at(now[0][k])[1],q.at(now[1][k])[1]]),cx=(a+b)/2,cy=ys.reduce((s,y)=>s+y,0)/6,bw=wide*Math.max(.04,Math.abs(b-a)),bh=bw*h/w*q.w/q.high
    const c=cut(q.photo,cx,cy,bw,bh,w,h),g=c.getContext('2d'),to=p=>{const [x,y]=q.at(p);return [((x-cx)/bw+.5)*w,((y-cy)/bh+.5)*h]}
    g.lineWidth=1.2;g.strokeStyle='#fff';g.fillStyle='#fff';g.font='15px sans-serif';for(const l of [0,1]){g.beginPath();now[l].forEach((v,i)=>g[i?'lineTo':'moveTo'](...to(v)));g.stroke();now[l].forEach((v,i)=>{if(i%4===0){const [x,y]=to(v);g.fillRect(x-1.5,y-1.5,3,3);g.fillText(i,x-6,y+(l?18:-8))}})}
    const psi=L.psi.slice(row,row+n);data.vertex.forEach((v,i)=>{const m=map[4*v+3];if(data.ink[4*i]>0||m<.5||data.follow[4*i+3]<=-.5)return;const up=map[4*v+1]/m,e=past(R[4*v]+S[4*v],R[4*v+1]+S[4*v+1],up>.5?0:1);if(Math.abs(e)>.0006)return;const [x,y]=to(L.lies(v,psi,p));g.strokeStyle=up>.5?'#3f6':'#4df';g.beginPath();g.arc(x,y,3,0,7);g.stroke()})
    await send(c,tag);return q
  }
  const keep=(name,o)=>fetch('http://127.0.0.1:5291/'+name,{method:'POST',mode:'no-cors',body:new Blob([new Uint8Array([255,216]),JSON.stringify(o)])}) // numbers through the receiver of pictures, two bytes in front
  // How much of what belongs behind the line is in sight, in millimetres, for each place across the mouth, seen from the front and from both sides.
  async function slots(names,{yaws=[0,30,-30,45,-45],high=2048}={}){
    const out={}
    for(const name of names){
      out[name]={}
      for(const yaw of yaws){
        const q=await shoot(name,{high,yaw,look:MARK}),px=q.ours.getContext('2d').getImageData(0,0,q.w,q.high).data,{now}=mouth(),e=new T.Vector3().setFromMatrixColumn(stage.camera.matrixWorld,1).multiplyScalar(.005),m=M(),row=[]
        for(let i=0;i<33;i++){
          const p=now[0][i].clone().add(now[1][i]).multiplyScalar(.5),[x,y]=q.at(p),P=p.clone().applyMatrix4(m),A=P.clone().project(stage.camera).y,B=P.add(e).project(stage.camera).y,mm=Math.abs(B-A)/2*q.high/5
          let n=0;const X=Math.round(x*q.w),Y=Math.round(y*q.high),r=Math.round(6*mm);for(let j=-r;j<=r;j++){const o=4*((Y+j)*q.w+X);if((px[o]>110&&px[o+1]<60)||(px[o+1]>110&&px[o]<60))n++}
          row.push(+(n/mm).toFixed(2))
        }
        out[name][yaw]=row
      }
    }
    return out
  }
  return {view,over,corner,slots,keep,lost,shoot,CLAY,MARK,said:()=>beside.features.said.slice(0,3)}
}
