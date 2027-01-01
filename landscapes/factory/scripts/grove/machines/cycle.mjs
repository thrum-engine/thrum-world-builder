// Inspect the whole rotor sweep against its mount, including angles
// between fixed steps. A point on a revolute joint preserves both its
// axial coordinate and its distance to the axis. Two triangles whose
// intervals separate in either coordinate cannot touch at any angle.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import {Quaternion,Vector3} from 'three'
import {resolveKit} from '../kit-library.mjs'
import {local} from '../project.mjs'
import {save} from '../files.mjs'
import {defaultAssetsRoot} from '../thrum-assets.mjs'
import {decodeProp} from '../prop.mjs'
import {TAU,clamp} from '../math.mjs'
import {stepSeconds} from './travel.mjs'

function radialEdge([x,y],[a,b]){
  const u=a-x,v=b-y
  const t=clamp(-(x*u+y*v)/Math.max(1e-20,u*u+v*v))
  return Math.hypot(x+t*u,y+t*v)
}

function radialMinimum(a,b,c){
  const side=(u,v)=>u[0]*v[1]-v[0]*u[1]
  const m=side(a,b),n=side(b,c),p=side(c,a)
  if((m>0&&n>0&&p>0)||(m<0&&n<0&&p<0))return 0
  return Math.min(radialEdge(a,b),radialEdge(b,c),radialEdge(c,a))
}

async function intervals(bytes,axis,offset,rotation){
  const model=await decodeProp(bytes)
  assert.equal(model.warnings,0)
  const side=new Vector3(0,1,0)
  if(Math.abs(axis.y)>.9)side.set(1,0,0)
  const u=side.cross(axis).normalize(),v=axis.clone().cross(u).normalize()
  const origin=new Vector3(...model.pivot)
  const out=[]
  for(const {attributes:{POSITION:p},indices} of model.geometry){
    const points=[]
    for(let i=0;i<p.length;i+=3){
      const pos=new Vector3().fromArray(p,i).add(origin).applyQuaternion(rotation).sub(offset)
      const x=u.dot(pos),y=v.dot(pos)
      points.push([x,y,axis.dot(pos),Math.hypot(x,y)])
    }
    for(let i=0;i<indices.length;i+=3){
      const a=points[indices[i]],b=points[indices[i+1]],c=points[indices[i+2]]
      out.push({lo:Math.min(a[2],b[2],c[2]),hi:Math.max(a[2],b[2],c[2]),inner:radialMinimum(a,b,c),
        outer:Math.max(a[3],b[3],c[3])})
    }
  }
  return out
}

function clearance(frame,rotor){
  let minimum=Infinity,unresolved=0,witness
  frame.sort((a,b)=>a.lo-b.lo)
  for(const a of rotor)for(const b of frame){
    if(b.lo-a.hi>minimum)break
    const axial=Math.max(0,b.lo-a.hi,a.lo-b.hi)
    if(axial>minimum)continue
    const radial=Math.max(0,b.inner-a.outer,a.inner-b.outer)
    if(radial>minimum)continue
    const gap=Math.hypot(axial,radial)
    if(gap===0)unresolved++
    if(gap<minimum){
      minimum=gap
      witness={frame:b,rotor:a}
    }
  }
  return {minimum,unresolved,witness}
}

export async function inspectCycle(semantics,load,{turns=1}={}){
  assert(Number.isFinite(turns)&&turns!==0&&Math.abs(turns)<=10,'Use up to ten crank turns')
  const {parts,body,sockets,physics,joints}=semantics
  assert.equal(joints?.length,1,'Expected a single motor joint')
  const [joint]=joints
  const member=parts.find(p=>p.joint===joint.id)
  assert(member&&member.socket===joint.socket&&joint.type==='revolute'&&joint.limits===null,
    'Expected a continuous rotor with a matching mount socket')
  assert(Number.isFinite(joint.maxSpeed)&&joint.maxSpeed>=.1&&joint.maxSpeed<=100,'Expected radians per second')
  const axis=new Vector3(...joint.axis),pivot=new Vector3(...sockets[joint.socket])
  const handle=new Vector3(...joint.handle),mount=new Quaternion(...member.rotation)
  assert(Math.abs(axis.length()-1)<1e-6&&Math.abs(mount.length()-1)<1e-6)
  handle.applyQuaternion(mount)
  const frame=await intervals(load(body),axis,pivot,new Quaternion())
  const rotor=await intervals(load(member.model),axis,new Vector3(),mount)
  const sweep=clearance(frame,rotor),issues=[]
  if(sweep.unresolved)issues.push({code:'SWEEP_RISK',pairs:sweep.unresolved})
  const radius=handle.clone().cross(axis).length()
  if(Math.abs(radius-physics.crankRadius)>.001)issues.push({code:'CRANK_RADIUS',measured:radius})
  if(handle.clone().add(pivot).distanceTo(new Vector3(...sockets.handle))>.001)issues.push({code:'HANDLE_SOCKET'})
  const angle=TAU*turns,steps=Math.ceil(Math.abs(angle)/(joint.maxSpeed*stepSeconds))
  const path=[]
  let drift=0
  for(let i=0;i<=steps;i++){
    const theta=angle*i/steps
    const p=handle.clone().applyAxisAngle(axis,theta)
    drift=Math.max(drift,Math.abs(p.clone().cross(axis).length()-radius))
    if(i===steps||!(i%6))path.push([i*stepSeconds,theta,...p.add(pivot).toArray()])
  }
  if(drift>1e-5)issues.push({code:'CRANK_RUNOUT',drift})
  return {ok:!issues.length,stepSeconds,steps,turns,speed:angle/(steps*stepSeconds),seconds:steps*stepSeconds,
    travel:angle*physics.drumRadius/physics.gearRatio,radius,drift,sweep,issues,path}
}

export async function cycle(root,id,options={}){
  const {assetDir,manifest}=resolveKit(root,id,{kind:'mechanism'})
  const report=await inspectCycle(manifest.semantics,file=>{
    assert(Object.hasOwn(manifest.files,file),'Unknown mechanism member')
    return readFileSync(local(assetDir,file))
  },options)
  return {schema:1,id,fingerprint:manifest.fingerprint,...report}
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const string={type:'string'}
  const {values:{assets=defaultAssetsRoot(),kit,turns='1',out}}=parseArgs({
    options:{assets:string,kit:string,turns:string,out:string}
  })
  const report=await cycle(assets,kit,{turns:Number(turns)})
  if(out)save(resolve(out),report)
  console.log(JSON.stringify({...report,path:out??report.path},null,2))
  if(!report.ok)process.exitCode=1
}
