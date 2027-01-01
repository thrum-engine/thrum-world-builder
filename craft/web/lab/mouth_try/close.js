// Close pictures of the mouth out of any page that has a stage, framed like the crops of the photographs: for the study only.
//   const {close,sheet}=await import('/lab/mouth/close.js'); close(play.stage,{light:'Window'})
// The frame is measured in mouth widths and never reaches below the chin.
// at moves its middle: [-1,0] is the corner on the left of the picture.

// Programs the graphics card has refused. A page goes on without them: what they should have drawn is simply not there, and no picture of it is worth anything.
export function sound(renderer){
  const gl=renderer.getContext(),bad=renderer.info.programs.filter(p=>!gl.getProgramParameter(p.program,gl.LINK_STATUS)).map(p=>(gl.getAttachedShaders(p.program)??[]).map(s=>gl.getShaderInfoLog(s)).join(' ').trim()||gl.getProgramInfoLog(p.program))
  if(bad.length)throw Error(`${bad.length} shader program(s) do not compile: ${bad[0].slice(0,300)}`)
}

export function close(stage,{yaw=0,pitch=0,wide=1.75,tall=1.25,h=1000,away=1.1,at=[0,0],draw,dots}={}){
  const {T,camera,renderer,skeleton}=stage,lips=stage.others.mouth.lips,U=lips.now[0],L=lips.now[1]
  // Middle and width of the mouth at rest, carried along by the head.
  const pts=[...U,...L],lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9]
  for(const p of pts)[p.x,p.y,p.z].forEach((v,i)=>{lo[i]=Math.min(lo[i],v);hi[i]=Math.max(hi[i],v)})
  stage.scene.updateMatrixWorld(true)
  const i=skeleton.bones.findIndex(b=>b.name==='Head'),M=new T.Matrix4().multiplyMatrices(skeleton.bones[i].matrixWorld,skeleton.boneInverses[i])
  const c=new T.Vector3((lo[0]+hi[0])/2+at[0]*(hi[0]-lo[0])/2,(lo[1]+hi[1])/2+at[1]*(hi[0]-lo[0])/2,hi[2]).applyMatrix4(M),side=new T.Vector3().setFromMatrixColumn(M,0),up=new T.Vector3().setFromMatrixColumn(M,1),front=new T.Vector3().setFromMatrixColumn(M,2)
  const w=lips.wide??(hi[0]-lo[0]),W=wide*w,H=tall*w
  if(H>.09)throw Error('the mouth only')
  const old={p:camera.position.clone(),q:camera.quaternion.clone(),fov:camera.fov,near:camera.near,aspect:camera.aspect,view:camera.view&&{...camera.view}}
  const d=front.clone().applyAxisAngle(up,yaw*Math.PI/180).applyAxisAngle(side,-pitch*Math.PI/180)
  camera.clearViewOffset() // the page shifts its picture to make room for the panel
  camera.position.copy(c).addScaledVector(d,away);camera.up.copy(up);camera.lookAt(c)
  const size=renderer.getDrawingBufferSize(new T.Vector2())
  camera.aspect=size.x/size.y;const fit=Math.max(H,W/camera.aspect);camera.fov=2*Math.atan(fit/2/away)*180/Math.PI;camera.near=.05;camera.updateProjectionMatrix();camera.updateMatrixWorld()
  const {cave}=stage.others.mouth;cave.step(stage,skeleton.bones[i],skeleton.boneInverses[i]) // the light in the mouth is worked out for the camera that looks
  if(draw)draw();else stage.render()
  sound(renderer)
  const out=document.createElement('canvas');out.height=h;out.width=Math.round(h*W/H)
  const sh=size.y*H/fit,sw=sh*W/H;out.getContext('2d').drawImage(renderer.domElement,(size.x-sw)/2,(size.y-sh)/2,sw,sh,0,0,out.width,out.height)
  if(dots){ // where this code believes the lips' edges and the biting edges to be: red, blue, and green and yellow
    const g=out.getContext('2d'),q=new T.Vector3(),put=(p,colour)=>{q.copy(p).applyMatrix4(M).project(camera);g.fillStyle=colour;g.beginPath();g.arc(out.width/2+q.x*size.x/2*out.width/sw,out.height/2-q.y*size.y/2*out.height/sh,2.2,0,7);g.fill()}
    U.forEach(p=>put(p,'#f00'));L.forEach(p=>put(p,'#26f'));cave.rows[0].forEach(p=>put(p,'#0c0'));cave.moved.forEach(p=>put(p,'#fd0'))
  }
  camera.position.copy(old.p);camera.quaternion.copy(old.q);camera.up.set(0,1,0);Object.assign(camera,{fov:old.fov,near:old.near,aspect:old.aspect});if(old.view?.enabled){const v=old.view;camera.setViewOffset(v.fullWidth,v.fullHeight,v.offsetX,v.offsetY,v.width,v.height)}
  camera.updateProjectionMatrix();camera.updateMatrixWorld()
  return out
}

// Several of them side by side.
export function sheet(list,across=4){
  const w=Math.max(...list.map(c=>c.width)),h=Math.max(...list.map(c=>c.height)),s=document.createElement('canvas'),g=s.getContext('2d')
  s.width=Math.min(across,list.length)*(w+6)-6;s.height=Math.ceil(list.length/across)*(h+6)-6
  list.forEach((c,i)=>g.drawImage(c,(i%across)*(w+6),(i/across|0)*(h+6)))
  return s
}

export const send=(canvas,name,to='http://127.0.0.1:5291/')=>new Promise(ok=>canvas.toBlob(b=>fetch(to+name,{method:'POST',mode:'no-cors',body:b}).then(()=>ok(b.size)),'image/jpeg',.94))

// Helpers for the console: pictures of the mouth in any place to stand, and of any number in the skin's shader as a colour.
export function tools(play,to){
  const go=(name,o={})=>send(close(play.stage,o),name,to)
  const settle=(frames=24)=>{for(let i=0;i<frames;i++)play.advance(1/60)} // shadows and light maps are drawn a bit at a time, and only in frames that are shown
  const patched=async(edit,name,o)=>{const {stage}=play,off=stage.patch(stage.body,'zlook',edit);play.advance(.05);const r=await go(name,o);off();play.advance(.05);return r}
  return {
    snap:go,settle,
    under:async(name,light,o)=>{play.stage.light.use(light);await play.stage.light.ready;settle(6);await new Promise(r=>setTimeout(r,150));settle();return go(name,o)},
    look:(name,code,o)=>patched(s=>{s.fragmentShader=s.fragmentShader.replace('#include <opaque_fragment>',`{${code}}\n#include <opaque_fragment>`)},name,o),
    swap:(name,from,by,o)=>patched(s=>{if(!s.fragmentShader.includes(from))console.warn('not in the shader:',from.slice(0,50));s.fragmentShader=s.fragmentShader.replace(from,by)},name,o),
    face:async(name,weights,o,seconds=1.2)=>{const l=play.stage.layer('probe');for(const k in l)delete l[k];Object.assign(l,weights);play.advance(seconds);settle();return go(name,o)}
  }
}
