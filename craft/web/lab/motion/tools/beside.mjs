// Our character doing a clip, seen by the camera that took its film. Writes numbered pictures; beside.py puts the film next to them.
//   OUT=<folder> node beside.mjs <character> <clip> <camera.json> <seconds> <pictures a second> [only=skin,hair,…]
import {readFileSync} from 'node:fs'
import {open} from './look.mjs'
const [c,clip,cameraFile,seconds,fps,only='']=process.argv.slice(2),cam=JSON.parse(readFileSync(cameraFile)),h=+(process.env.HIGH??832),w=Math.round(h*cam.aspect)
const p=await open({c,light:process.env.LIGHT??'Window',only,w,h,extra:'&shot=Full&clip='+clip+(process.env.EXTRA??'')})
try{
  console.log(await p.state())
  await p.run(`{
    const css=document.createElement('style');css.textContent='canvas{transition:none!important;opacity:1!important}#tools,#hint,#who,#corner,#caption,#lost{display:none!important}';document.head.append(css)
    const s=play.stage,c=s.camera,cam=${JSON.stringify(cam)},T=play.T
    window.aimFilm=()=>{const m=new T.Matrix4().makeBasis(new T.Vector3(...cam.right),new T.Vector3(...cam.up),new T.Vector3(...cam.back));c.position.set(...cam.position);c.quaternion.setFromRotationMatrix(m);c.fov=cam.fov_y;c.aspect=cam.aspect;c.near=.05;c.clearViewOffset();c.updateProjectionMatrix();c.updateMatrixWorld()}
    const breathe=()=>new Promise(r=>{const m=new MessageChannel();m.port1.onmessage=()=>{m.port1.close();r()};m.port2.postMessage(0)})
    // One frame at a time, and the clothes' worker answers before the next: otherwise it is behind the body.
    window.goOn=async n=>{for(let i=0;i<n;i++){const k=s.others.clothing,was=k?.cost.worker;play.advance(1/60);if(k)for(let t=performance.now();k.cost.worker===was&&performance.now()-t<300;)await breathe();else await breathe()}}
    s.look.on=false;s.play(${JSON.stringify(clip)})
    const m=s.others.motion?.clips?.get(${JSON.stringify(clip)}),long=m?.clip.duration??1
    // Run in, and begin exactly where the clip does: nothing may jump, or the clothes fly.
    if(m?.row.loop){await goOn(30);await goOn(Math.round(60*(long*Math.ceil(3/long)-m.action.time%long)))}
    else if(m){s.play('Idle');await goOn(150);s.play(${JSON.stringify(clip)})}
    else await goOn(150)
    return m?m.action.time:-1}`)
  const times=[],n=Math.round(seconds*fps),steps=Math.max(1,Math.round(60/fps))
  for(let i=0;i<n;i++){
    await p.run(`{await goOn(${i?steps:1});aimFilm();play.features.draw(()=>play.stage.render());return play.stage.others.motion?.clips?.get(${JSON.stringify(clip)})?.action.time??-1}`).then(t=>times.push(+t.toFixed(3)))
    await p.shot(String(i).padStart(4,'0')+'.jpg',90)
  }
  p.save('times.json',JSON.stringify(times))
  console.log(n,'pictures, clip time in the first:',times.slice(0,4),await p.state(),p.errors.slice(0,4))
}finally{await p.close()}
