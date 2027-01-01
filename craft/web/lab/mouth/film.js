// Our mouth in the pose of a frame from somebody's talking film, seen through that frame's own camera, and how far it is from what the frame shows.
// The frames were read by mouth_film.py. For the study, in beside.html:
//   const f=await (await import('/lab/mouth/film.js')).films(beside); await f.shot(3,'f_03'); f.table()
// The picture goes to catch.py; box() says which part of the frame it covers.

import {send,sound} from './close.js'

const FRAME=1024 // pixels a side of the films

export async function films(beside,to){
  const {stage,settle,renderer,features,T,hold}=beside,id=stage.id
  const rows=await fetch(`/lab/mouth/${id}/films.json?${Date.now()}`).then(r=>r.json())
  const ex=()=>stage.others.expressions,part=()=>stage.others.mouth,V=new T.Vector3()
  const head=()=>{const i=stage.skeleton.bones.findIndex(b=>b.name==='Head');return new T.Matrix4().multiplyMatrices(stage.skeleton.bones[i].matrixWorld,stage.skeleton.boneInverses[i])}
  hold(true);ex().life.level=0;stage.portrait=true;if(stage.lens)stage.lens.wide=.01 // the frames are sharp all over
  let now=-1

  function go(k,more){ // the film's numbers on our face. more: weights on top, by name
    const r=rows[k],raw=ex().raw('film');raw.set(ex().pick(r.psi))
    const l=stage.layer('probe');for(const n in l)delete l[n];Object.assign(l,{Talk:1},more??{}) // in speech the lower face is all the speaker's, without what her resting face adds
    now=k;settle(.5);return r
  }
  const rest=()=>{ex().raw('film').fill(0);now=-1;settle(.5)}

  // Whatever part of the frame shows the mouth, with some skin round it, in pixels: left, top, width, height.
  function box(k,{wide=2,tall=1.5}={}){
    const {upper:u,lower:l}=rows[k].lips??{},p=u?[...u.line,...l.line]:null
    if(!p){const {R,t,f}=rows[k].camera,c=[0,16,32].flatMap(i=>[0,1].map(s=>part().lips.rest[s][i])).map(q=>{const z=R[6]*q.x+R[7]*q.y+R[8]*q.z+t[2];return [f*(R[0]*q.x+R[1]*q.y+R[2]*q.z+t[0])/z+FRAME/2,f*(R[3]*q.x+R[4]*q.y+R[5]*q.z+t[1])/z+FRAME/2]});p2=c}
    const q=p??p2,X=q.map(a=>a[0]),Y=q.map(a=>a[1]),mm=rows[k].camera.f/(rows[k].camera.t[2]*1000),w=wide*46*mm,h=tall*46*mm // a mouth's width in millimetres, so that all moments are shown equally large
    return [(Math.min(...X)+Math.max(...X))/2-w/2,(Math.min(...Y)+Math.max(...Y))/2-h/2,w,h]
  }
  let p2=null

  function draw(k,o={}){ // o.look shows a number of the skin's shader as a colour, o.swap tries other code in it
    const off=o.look||o.swap?stage.patch(stage.body,'zlook',s=>{
      for(const [a,b] of o.swap??[]){if(!s.fragmentShader.includes(a))console.warn('not in the shader:',a.slice(0,50));s.fragmentShader=s.fragmentShader.split(a).join(b)}
      if(o.look)s.fragmentShader=s.fragmentShader.replace('#include <opaque_fragment>',`{${o.look}}\n#include <opaque_fragment>`)
    }):null;if(off)settle(.05)
    const {R,t,f}=rows[k].camera,c=stage.camera,[x,y,w,h]=o.box??box(k,o),size=renderer.getDrawingBufferSize(new T.Vector2()),s=new T.Vector3()
    const see=new T.Matrix4().set(R[0],R[1],R[2],t[0],-R[3],-R[4],-R[5],-t[1],-R[6],-R[7],-R[8],-t[2],0,0,0,1) // picture axes to the page's: up and towards the viewer
    const stand=()=>{c.clearViewOffset();see.clone().multiply(head().invert()).invert().decompose(c.position,c.quaternion,s);c.near=.05;c.fov=2*Math.atan(FRAME/2/f)*180/Math.PI;c.aspect=1;c.updateProjectionMatrix();c.updateMatrixWorld(true)}
    stand();settle(.6);stand() // the page focuses on what its camera sees, a step behind
    const W=size.x*FRAME/w,H=W,tall=h/w*size.x
    c.setViewOffset(W,H,x*W/FRAME,y*W/FRAME,size.x,size.y);c.updateProjectionMatrix()
    features.draw(()=>stage.render());sound(renderer)
    const out=document.createElement('canvas');out.width=o.w??700;out.height=Math.round(out.width*h/w)
    out.getContext('2d').drawImage(renderer.domElement,0,0,size.x,Math.min(size.y,tall),0,0,out.width,out.height*Math.min(1,size.y/tall))
    c.clearViewOffset();c.updateProjectionMatrix();off?.()
    return out
  }

  // How far each place of our lips is from the outline in the frame, in millimetres, plus being too far out; upper lip first. And the teeth in sight against the frame's.
  function off(k=now){
    const r=rows[k],{lips,jaw}=part(),row=lips.motion.row,numbers=ex().face.psi.subarray(row,row+lips.motion.n),[u,l]=lips.shows()
    const gap=[0,1].map(s=>r.lips?Array.from({length:33},(_,i)=>-1e3*lips.toOutline(r.lips,s,i,numbers)[2]):null)
    return {k,film:r.film,time:r.time,jaw:[jaw.open+(part().data.about.rest_open??2.2),r.open],upper:[1e3*u,r.upper],lower:[1e3*l,r.lower],apart:[1e3*lips.open,r.apart],lip:gap,sure:r.support,seen:r.lower_places}
  }
  const mean=a=>a.reduce((s,v)=>s+v,0)/a.length,rms=a=>Math.sqrt(mean(a.map(v=>v*v)))
  function table(some=rows.map((_,i)=>i)){
    const all=some.map(k=>{go(k);return off(k)}),f=v=>v==null?'   -':v.toFixed(1).padStart(5)
    const lines=all.map(o=>`${String(o.k).padStart(2)} ${o.film.replace(/^[^_]*_/,'').padEnd(9)} ${o.time.toFixed(2)}  jaw ${f(o.jaw[0])}/${f(o.jaw[1])}  upper teeth ${f(o.upper[0])}/${f(o.upper[1])}  lower ${f(o.lower[0])}/${f(o.lower[1])}  apart ${f(o.apart[0])}/${f(o.apart[1])}  ${o.lip[0]?`upper lip ${f(mean(o.lip[0].slice(8,25)))} (${f(rms(o.lip[0]))})  lower lip ${f(mean(o.lip[1].slice(8,25)))} (${f(rms(o.lip[1]))})`:'closed'}  ${o.sure} ${o.seen}`)
    const open=all.filter(o=>o.lip[0]),d=(n,q=open)=>{const e=q.map(o=>o[n][0]-o[n][1]);return `${mean(e).toFixed(2)} (${rms(e).toFixed(2)})`},teeth=open.filter(o=>o.sure<1.5&&o.seen>=40)
    lines.push(`${open.length} open: lips off by ${rms(open.flatMap(o=>[...o.lip[0],...o.lip[1]])).toFixed(2)} mm; ours minus film: upper teeth ${d('upper')}, lower ${d('lower')}, apart ${d('apart')}; jaw where the teeth are sure (${teeth.length}) ${teeth.length?d('jaw',teeth):'-'}`)
    return lines.join('\n')
  }
  const shot=async(k,name,o={})=>{go(k,o.weights);const c=draw(k,o);await send(c,name,to);return (o.box??box(k,o)).map(v=>+v.toFixed(1))}
 // How well it would do on moments it has not seen: every spoken moment is left out once, and what the others say about it is compared with what the frame shows.
  // Millimetres of one coordinate over all places, before, after, and left out; the same for the jaw in degrees.
  async function unseen(soft){
    const {ridge}=await import('./jaw.js'),out={}
    for(const [name,{rows:R,aims:A,sure}] of [['lips',part().lips.taught],['jaw',part().jaw.taught]]){
      const m=R.length,k0=m-rows.length,use=[...Array(m).keys()].slice(k0).filter(i=>sure[i]===1),cols=name==='jaw'?[0]:A[0].map((_,c)=>c)
      const say=(w,r)=>cols.map(c=>w[c].reduce((s,v,j)=>s+v*r[j],0)),e=[0,0,0],each=[]
      const all=ridge(R,A,sure,soft)
      for(const i of use){
        const w=ridge(R.filter((_,j)=>j!==i),A.filter((_,j)=>j!==i),sure.filter((_,j)=>j!==i),soft),q=say(w,R[i]),p=say(all,R[i]);let s=0
        cols.forEach((c,j)=>{e[0]+=A[i][c]**2;e[1]+=(A[i][c]-p[j])**2;e[2]+=(A[i][c]-q[j])**2;s+=(A[i][c]-q[j])**2});each.push(+Math.sqrt(s/cols.length).toFixed(2))
      }
      out[name]={of:use.length,before:Math.sqrt(e[0]/use.length/cols.length),after:Math.sqrt(e[1]/use.length/cols.length),unseen:Math.sqrt(e[2]/use.length/cols.length),each}
    }
    return out
  }
  return {rows,go,rest,box,draw,off,table,shot,unseen}
}
