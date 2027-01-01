// A single dressed calibration frame. Supply only this instant to the video
// model. Motion in subsequent pictures comes from the recording itself.
// node web/lab/motion/tools/sheet.mjs <actor> <output folder> [Walk|Idle] [sport] [2|3]
import {access,mkdir,writeFile} from 'node:fs/promises'
import {join} from 'node:path'
import {browse} from './look.mjs'
import {checkActor,inViewer} from './viewer.mjs'

async function photograph({actor,line,dim,wear,angles}){
 await showcase.ready
 const {stage,page,features,view,play,cost}=showcase
 if(stage.id!==actor||!stage.about?.wears)throw Error('A dressed actor is required')
 play.hold(true)
 cost.hold=true
 await page.wear(wear)
 await showcase.open('move','Idle')
 page.move('Idle')
 page.shoot('move',0)
 view.goal.yaw=0
 view.land()
 const tick=async draw=>{
   const c=page.part('clothing'),s=page.part('softbody')
   const w=c?.cost.worker,t=s?.cost.worker
   play.tick(1/60,draw)
   for(let start=performance.now();(c?.dresser&&c.cost.worker===w)||(s&&s.cost.worker===t);){
     if(performance.now()-start>5000)throw Error('Simulation did not reach the requested pose')
     await new Promise(resolve=>setTimeout(resolve,1))
   }
 }
 const warm=async seconds=>{
   for(let i=0;i<Math.round(seconds*60);i++)await tick(i%12===11)
 }
 const bands=true
 const {T,scene,skeleton,renderer,camera}=stage
 const bone=n=>skeleton.getBoneByName(n)
 const pos=n=>bone(n).getWorldPosition(new T.Vector3())
 if(!stage.about?.wears||stage.others.clothing.wears!==wear)throw Error('Missing clothing')
 const s=page.part('motion'),m=s?.clips.get(line)?.action

 if(!m)throw Error('Missing starting pose '+line)
 await warm(1.0)
 page.move(line)
 for(let k=0;k<120&&!m.isRunning();k++)await warm(.1)
 if(!m.isRunning())throw Error(line+' did not start')
 if(line!=='Idle'){
   await warm(m.getClip().duration)
   await warm(Math.max(0,m.getClip().duration-m.time+.1))
 }
 stage.actor.updateMatrixWorld(true)
 const height=pos('Head').y // joint height
 const src=renderer.domElement, h=dim, w=32*Math.round(h*5/7/32), frame=document.createElement('canvas')
 frame.width=angles.length*w;frame.height=h
 const g=frame.getContext('2d',{alpha:false})
 const extras=new T.Group(),bands3d={};scene.add(extras)
 const rect=(x,y,z,dx,dz,col)=>{
   const p=new T.Mesh(new T.PlaneGeometry(dx,dz),new T.MeshBasicMaterial({color:col}))
   p.position.set(x,y,z);p.rotation.x=-Math.PI/2;extras.add(p)
 }
 rect(0,.0001,0,1.08,4,0x44484c)
 for(let i=-6;i<=6;++i)rect(0,.0006,.25*i,1.08,.007,0x888a90)
 for(const x of [-.50,.50])rect(x,.0009,0,.009,4,0xa7aeb2)
 if(bands)for(const [side,colour] of [['Left',0x116bb9],['Right',0xee4416]]){
   for(const [bone,end,radius,length] of [['Leg','Foot',.039,.078],['ForeArm','Hand',.031,.066]]){
     const u=pos(side+bone),v=pos(side+end),d=u.sub(v).normalize()
     const geo=stage.body.geometry,attr=geo.attributes
     const Q=new T.Quaternion().setFromUnitVectors(new T.Vector3(0,1,0),d),inv=Q.clone().invert()
     const j=skeleton.bones.indexOf(skeleton.getBoneByName(side+bone))
     const points=[]
     for(let i=0;i<attr.position.count;i++){
       let w=0
       for(let k=0;k<4;k++)if(attr.skinIndex.getComponent(i,k)===j)w+=attr.skinWeight.getComponent(i,k)
       if(w<.04)continue
       const q=stage.body.getVertexPosition(i,new T.Vector3()).applyMatrix4(stage.body.matrixWorld).sub(v).applyQuaternion(inv)
       if(q.y>length*.08&&q.y<length*1.64&&Math.hypot(q.x,q.z)<radius*2.1)points.push(q)
     }
     function shell(y){
       const ring=points.filter(q=>Math.abs(q.y-y)<.014)
       if(ring.length<4)throw Error('Insufficient samples '+ring.length)
       const bounds=new T.Box3().setFromPoints(ring), c=bounds.getCenter(new T.Vector3())
       const rx=Math.max(.002,(bounds.max.x-bounds.min.x)*.5),rz=Math.max(.002,(bounds.max.z-bounds.min.z)*.5)
       const factor=Math.max(...ring.map(p=>Math.hypot((p.x-c.x)/rx,(p.z-c.z)/rz)))
       return {x:c.x,z:c.z,rx:rx*factor+.001,rz:rz*factor+.001}
     }
     const bands=[shell(.35*length),shell(.83*length),shell(1.35*length)]
     const geom=new T.CylinderGeometry(1,1,length,48,2,true)
     for(let i=0;i<geom.attributes.position.count;i++){
       const q=new T.Vector3().fromBufferAttribute(geom.attributes.position,i),r=bands[Math.round(1+2*q.y/length)]
       geom.attributes.position.setXYZ(i,r.x+r.rx*q.x,q.y,r.z+r.rz*q.z)
     }
     geom.computeVertexNormals()
     const p=new T.Mesh(geom,new T.MeshStandardMaterial({color:colour,roughness:.8,side:T.DoubleSide}))
     p.position.copy(v).addScaledVector(d,length*.85)
     p.quaternion.copy(Q);extras.add(p)
     bands3d[side+end]=new T.Vector3(bands[1].x,0,bands[1].z).applyQuaternion(Q).add(p.position).toArray()
   }
 }
 const cameras=[]
 const n=view.now, high=height*1.38
 for(const [i,yaw] of angles.entries()){ 
   n.at.set(0,high*.40,0)
   Object.assign(n,{yaw,pitch:.035,roll:0,high,tan:.215,x:0,y:0})
   view.place()
   features.draw(()=>stage.render())
   const wp=src.height*w/h
   g.drawImage(src,(src.width-wp)/2,0,wp,src.height,i*w,0,w,h)
   const f=h/(2*n.tan)
   const project=v=>{v.project(camera);return [w*.5+.5*h*view.w/view.h*v.x,h*(1-v.y)*.5]}
   cameras.push({yaw,focal:f,eye:camera.position.toArray(),quaternion:camera.quaternion.toArray(),width:w,height:h,
     joints:Object.fromEntries(skeleton.bones.map(b=>[b.name,project(pos(b.name))]))})
 }
 g.fillStyle='#414549';for(let i=1;i<angles.length;i++)g.fillRect(i*w-2,0,4,h)
 scene.remove(extras);extras.traverse(x=>{x.geometry?.dispose();x.material?.dispose()})
 return {png:frame.toDataURL('image/png'),size:[angles.length*w,h],id:stage.id,model:stage.about.sha256,
   format:'multiview-1',clip:line,clipTime:m.time,wear,height,cameras,bands3d,pose:Object.fromEntries(skeleton.bones.map(b=>[b.name,pos(b.name).toArray()]))}
}

const [actor,dest,line='Walk',wear='sport',count='2']=process.argv.slice(2)
if(!actor||!dest||!['Walk','Idle','Jog','Run'].includes(line))throw Error('Expected actor, folder, and initial stance (Idle, Walk, Jog or Run)')
if(!['2','3'].includes(count))throw Error('Use two or three cameras')
const angles=[0,Math.PI/2]
if(count==='3')angles.push(-2*Math.PI/3)
const about=await checkActor(actor)
await mkdir(dest,{recursive:true})
const paths=['png','json'].map(type=>join(dest,line+'.'+type))
for(const path of paths){
  const exists=await access(path).then(()=>true,e=>{if(e.code!=='ENOENT')throw e;return false})
  if(exists)throw Error('Keep each take in its own folder: '+path)
}
await inViewer(async base=>{
 const params=new URLSearchParams({c:actor,open:'close',wear,keep:1,seed:42})
 const p=await browse({url:base+'/showcase.html?'+params,ready:'!!window.showcase',w:1480,h:820})
 try{
   const args=JSON.stringify({actor,dim:angles.length===2?896:704,line,wear,angles})
   const {png,...info}=await p.run('('+photograph.toString()+')('+args+')',200000)
   if(info.model!==about.sha256||info.wear!==wear||p.errors.length)throw Error('Unexpected rehearsal state '+p.errors.join(', '))
   await writeFile(paths[0],Buffer.from(png.split(',')[1],'base64'),{flag:'wx'})
   await writeFile(paths[1],JSON.stringify(info,null,2)+'\n',{flag:'wx'})
   console.log(actor,wear,line,info.size,info.model)
 }finally{await p.close()}
})
