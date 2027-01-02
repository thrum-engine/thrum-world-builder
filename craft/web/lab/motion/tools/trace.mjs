// What a character's bones really do on the page, 60 times a second, everybody who moves them on: for thrum_pipeline/sculpt/joint/mocap/check.py.
//   OUT=<folder> node trace.mjs <id> <name> '[[0,"Idle"],[2,"Walk"],[6,"Idle"]]' <seconds> [extra address]
// Writes <name>.json (which clip, its time, what stands, how fast the ground runs) and <name>.f32 (pictures × bones × place and turn in the room).
import {armClearance} from './clearance.mjs'
import {contactProbe} from './contact.mjs'
import {open} from './look.mjs'
const [c,name='way',acts='[[0,"Idle"]]',long='6',extra='']=process.argv.slice(2),says=/"say:/.test(acts)
// A manual 60 Hz clock may run hundreds of poses in one event loop
// turn. Run the same WASM solver locally so each query sees the flesh
// belonging to this pose, even on a busy machine.
const p=await open({c,w:320,h:480,only:'motion,presence,clothing,softbody'+(says?',expressions,speech':''),extra:'&clip=Idle&seed=3&fine=1&softbody=here'+extra})
try{
  const long_=await p.run(`{
    const s=play.stage,T=play.T,bones=s.skeleton.bones,acts=${acts},rows=[],n=Math.round(${long}*60),out=new Float32Array(n*bones.length*7),x=new T.Vector3(),q=new T.Quaternion(),z=new T.Vector3()
    const requested=${JSON.stringify(c)}
    if(requested&&s.id!==requested){
      const {requireActor}=await import('/lab/cast.js')
      const people=await (await fetch('/actors/index.json',{cache:'no-store'})).json()
      if(requireActor(people,requested).id!==s.id)throw Error('Viewer substituted '+s.id+' for '+requested)
    }
    s.others.presence?.hands?.('hang') // where idle hands go is judged by whoever moves them
    // the lowest skin of each foot as it is drawn, soft body and all, in millimetres
    const Y=s.surface.position,low=[[],[]];for(let i=0;i<Y.length/3;i++)if(Y[3*i+1]<.03)low[Y[3*i]>0?0:1].push(i)
    const sole=()=>low.map(l=>{let y=9;for(const i of l){s.posed(i,x);y=Math.min(y,x.y)}return +(1000*y).toFixed(2)})
    const contact=[],clearance=[]
    const measure=${process.env.THRUM_ARM_CLEARANCE==='1'}?(${armClearance.toString()})(s,T):null
    if(measure&&!s.others.softbody?.solver)throw Error('Missing synchronous flesh for surface check')
    if(measure&&!s.others.clothing?.wears)throw Error('Missing clothing for surface check')
    let probe
    for(let i=0;i<90;i++)play.advance(1/60)
    for(let i=0;i<n;i++){
      while(acts.length&&acts[0][0]<=i/60){const a=acts.shift()[1];a.startsWith('say:')?s.others.speech.say(a.slice(4)).catch(e=>console.error(e)):s.play(a)}
      play.advance(1/60)
      const m=s.motion,me=s.others.motion?.mine
      if(measure)clearance.push(measure())
      if(me?.row.ball){
        probe??=(${contactProbe.toString()})(s,T)
        contact.push(probe(i,me,m?.prop))
      }
      rows.push([m?.clip??s.clip,me?+me.action.time.toFixed(4):0,m?+m.rest.toFixed(3):1,...(m?.plant??[1,1]),...(m?.ground??[0,-(m?.speed??0)]),m?.path?m.path[0]:0,m?.path?m.path[1]:0,s.others.presence?.now.plant[0]??.5,...sole(),...(m?.prop?.toArray()??[0,0,0])])
      bones.forEach((b,k)=>{b.matrixWorld.decompose(x,q,z);out.set([x.x,x.y,x.z,q.x,q.y,q.z,q.w],7*(i*bones.length+k))})
      if(i%30===0)await new Promise(r=>setTimeout(r,2))
    }
    const u=new Uint8Array(out.buffer);let t='';for(let i=0;i<u.length;i+=32768)t+=String.fromCharCode(...u.subarray(i,i+32768))
    const rest=bones.map(b=>{const k=s.skeleton.bones.indexOf(b),e=s.skeleton.boneInverses[k].clone().invert().elements;return [e[12],e[13],e[14]]})
    window.got=JSON.stringify({bones:bones.map(b=>b.name),rest,rows,contact,clearance:measure?clearance:undefined,data:btoa(t),clips:s.others.motion?.clips?[...s.others.motion.clips.values()].map(c=>({name:c.row.name,contacts:c.row.contacts,speed:c.row.speed,loop:c.row.loop,long:c.long})):[]});return got.length}`,300000)
  let got='';for(let i=0;i<long_;i+=1e6)got+=await p.run(`got.slice(${i},${i+1e6})`) // the line to the browser takes no more than a few megabytes at a time
  const {data,...rest}=JSON.parse(got);rest.acts=JSON.parse(acts)
  p.save(name+'.json',JSON.stringify(rest));p.save(name+'.f32',Buffer.from(data,'base64'))
  console.log(name,rest.rows.length,'moments',await p.state(),p.errors.slice(0,4).join('\n'))
}finally{await p.close()}
