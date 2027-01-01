// Contact with the fitted surface. softbody/response.py publishes this
// material for one GLB. Lengths in metres, force in N, moduli in Pa.
// Assumptions and the distinction between shell and support are in
// docs/tissue-response.md.
import {inflate} from './unpack.js'
import {GRIP,GRAB} from './finger.js'

const fields=['outer','dermis','fat','muscle','fascia','organ','bone','tie','nose','tendon','route','m0','w0','m1','w1','lining']
const sat=x=>Math.min(1,Math.max(0,x))

export function decodeTissue(bytes,source,count){
  const at=bytes.indexOf(10)
  if(at<1||at>8192)throw Error('Missing tissue header')
  const h=JSON.parse(new TextDecoder().decode(bytes.subarray(0,at)))
  if(h.format!=='thrum-tissue-1'||h.source!==source||!source||h.vertices!==count||
    !Number.isInteger(count)||count<=0||bytes.length!==at+1+fields.length*count||
    h.columns?.join()!==fields.join())throw Error('Tissue belongs to a different body or generation')
  const valid=v=>v?.length===3&&v.every(Number.isFinite)
  if(!valid(h.center)||!valid(h.radii)||!h.radii.every(r=>r>0&&r<1)||
    !Array.isArray(h.muscles)||!Array.isArray(h.routes))throw Error('Invalid support geometry')
  const table={}
  fields.forEach((f,i)=>{table[f]=bytes.subarray(at+1+i*count,at+1+(i+1)*count)})
  if(table.route.some(k=>k>h.routes.length)||[table.m0,table.m1].some(a=>a.some(k=>k>=2*h.muscles.length))||
    table.dermis.some(k=>!k)||table.lining.every(k=>k))throw Error('Invalid material data')
  return {head:h,table}
}

export async function tissueFor(url,source,count,request=fetch){
  if(!source||!count)return null
  try{
    const r=await request(url,{cache:'no-cache'})
    if(!r.ok||/html/.test(r.headers.get('content-type')??''))return null
    return decodeTissue(await inflate(new Uint8Array(await r.arrayBuffer())),source,count)
  }catch(e){console.warn('Cannot fit contact material',e);return null}
}

export function modeAt(x,y,z,c,r){
  const a=sat((1-Math.hypot((x-c.x)/r.x,(y-c.y)/r.y,(z-c.z)/r.z))/.8)
  return a*a*(3-2*a)
}

// A press is shared by the shell of the nose, rather than a fingertip
// bending a patch of it. One displacement for both alae, the columella
// and the tip. End the mode at the bridge, septal base and cheek.
// The pressure work on a point is weighted by its mode there.
export function deflect(force,pad,span){
  // F=k u (1+(u/L)^2). Constrain small deflections and harden before
  // the framework could fold through its fixed attachments.
  const k=1.6/.0025/(1+(.0025/.005)**2)*pad/.020
  const L=span/4
  return 2*L/Math.sqrt(3)*Math.sinh(Math.asinh(1.5*Math.sqrt(3)*force/(k*L))/3)
}

export function atPoint(t,v,o={}){
  o.outer=.0006*t.outer[v]/255
  o.dermis=.004*t.dermis[v]/255
  o.fat=.130*(t.fat[v]/255)**2
  o.muscle=.130*(t.muscle[v]/255)**2
  o.fascia=.130*t.fascia[v]/255
  o.organ=.028*t.organ[v]/255
  o.bone=t.bone[v]/255;o.tie=t.tie[v]/255;o.tendon=t.tendon[v]/255;o.nose=t.nose[v]/255
  return o
}

// Shear through layers in series. A tether is a parallel path across
// the fat, and a tendon replaces the path through the belly of a muscle.
// Work is the same activation used by the inertial solver.
export function compliance(m,work=0,taut=0){
  const skin=m.outer/12000+m.dermis/50000,core=m.muscle/(4800*(1+5*work))
  const tendon=m.tendon*(1+taut)/2
  const loose=m.fat/1800+core*(1-tendon)+m.muscle*tendon/50000+m.organ/1500
  const thick=m.fat+m.muscle+m.organ
  const fixed=thick>0?50000*m.tie*Math.min(1,m.dermis/thick)/thick:0
  return skin+m.fascia/50000+loose/(1+fixed*loose)
}

export function travel(m){
  // A shear path of length H can move by H*sqrt(stretch^2-1)
  // before spending all its available elongation. Deep layers are
  // loaded over a wider radius than the skin. A shallow attachment
  // prevents the overlying sheet from reaching a soft layer below it.
  const path=m.fat+m.muscle+m.organ,free=path/(1+m.tie+m.tendon+m.bone)
  const top=m.outer+m.dermis
  const slide=free+top+m.fascia
  return Math.sqrt(1.7**2-1)*slide/Math.sqrt(1+(slide/.036)**2)
}

// Approximate local indentation. A finite layer over hard backing
// resists compression when the contact radius exceeds its depth.
export function press(m,force,radius,work=0,taut=0,strain=0){
  const H=m.fat+m.muscle+m.fascia+m.outer+m.dermis+m.organ
  const c=compliance(m,work,taut)
  const k=8*radius*(H/c)*(1+.5*(radius/H)**2)
  const wall=3*(m.outer*12000+m.dermis*50000)
  const pad=Math.hypot(radius,Math.min(H,radius))
  const room=.62*(m.fat+m.muscle+m.organ)+.15*(m.outer+m.dermis+m.fascia)
  const t=2*Math.PI*wall
  // The reticular layer stiffens as the sheet is already drawn taut.
  let lo=0,hi=Math.min(room,force/k)
  for(let i=0;i<13;i++){
    const d=(lo+hi)*.5
    const stretch=Math.hypot(1,d/pad)-1+strain
    if(d*(k+t*stretch)>force*(1-(d/room)**2))hi=d
    else lo=d
  }
  return (lo+hi)*.5
}

// The fingertip also yields. Limit tangential traction, then spend the
// remaining travel against the layer in strain hardening shear.
export function slide(m,distance,radius,limit,work=0,taut=0,strain=0){
  const k=Math.PI*radius**2/compliance(m,work,taut)+2*Math.PI*3*(m.outer*12000+m.dermis*50000)*strain
  let lo=0,hi=Math.min(distance,limit)
  if(hi<=0)return 0
  for(let i=0;i<13;i++){
    const d=(lo+hi)*.5
    if(k*d>Math.min(GRAB,GRIP*(distance-d))*(1-(d/limit)**2))hi=d
    else lo=d
  }
  return (lo+hi)*.5
}

export class Tissue{
  constructor(stage,{head,table}){
    this.stage=stage;this.head=head;this.table=table
    const V=stage.T.Vector3
    this.center=new V().fromArray(head.center)
    this.radii=new V().fromArray(head.radii)
    this.span=Math.min(...head.radii)
    this.nose=new V()
    this.force=new V()
    this.scratch=new V()
    this.vector=new V()
    const {surface}=stage
    this.limit=new Float32Array(surface.count)
    const m={}
    for(let i=0;i<surface.count;i++)if(!table.lining[i])this.limit[i]=travel(atPoint(table,i,m))
  }

  sample(hit){
    const t=this.table,{index:I}=this.stage.surface
    const anchors=[],m={},q={},b=[1-hit.b1-hit.b2,hit.b1,hit.b2]
    let w=0
    for(let k=0;k<3;k++){
      const v=I[3*hit.tri+k]
      if(t.lining[v]||b[k]<=0)continue
      anchors.push({v,w:b[k]});w+=b[k]
    }
    if(!w)return null
    for(const a of anchors){
      a.w/=w
      atPoint(t,a.v,q)
      for(const field in q)m[field]=(m[field]||0)+q[field]*a.w
    }
    m.anchors=anchors
    // Fundamental shear mode of a layer held on its deep side. The
    // skin travels as a sheet. The bulk below it moves progressively
    // less towards the bone. Critical damping on thin supported sites.
    const soft=m.fat+m.organ
    m.mass=1100*(m.outer+m.dermis)+.405*(930*soft+1060*(m.muscle+m.fascia))
    m.omega=Math.sqrt(1/(m.mass*compliance(m)))
    m.damp=Math.max(m.nose,m.bone,m.tie,1-.75*soft/(soft+m.dermis+m.muscle+m.fascia))
    return m
  }

  engage(m,rest){
    m.mode=modeAt(rest.x,rest.y,rest.z,this.center,this.radii)
  }

  // This layer can be pre-stretched by a pose or an expression, even
  // if the motion is keyframed and no muscle worker is running.
  state(m,h){
    const {surface:s,others}=this.stage,I=s.index,T=3*h.hit.tri,P=s.p,R=s.position
    let strain=0,work=0,taut=0
    for(let k=0;k<3;k++){
      const x=3*I[T+k],y=3*I[T+(k+1)%3]
      const a=R[x]-R[y],b=R[x+1]-R[y+1],c=R[x+2]-R[y+2],d=a*a+b*b+c*c
      if(d<1e-10)continue
      const u=P[x]-P[y],v=P[x+1]-P[y+1],w=P[x+2]-P[y+2]
      strain=Math.max(strain,Math.sqrt((u*u+v*v+w*w)/d)-1)
    }
    const t=this.table,solver=others?.softbody,W=solver?.work,C=solver?.cordTension
    for(const {v,w} of m.anchors){
      if(W)work+=w*(t.w0[v]*(W[t.m0[v]]||0)+t.w1[v]*(W[t.m1[v]]||0))/255
      if(C)taut+=w*(C[t.route[v]-1]||0)
    }
    m.strain=Math.min(.7,strain)
    m.work=sat(work);m.taut=sat(taut)
  }

  // Sum the forces of both hands on the same support. No independent
  // fingertip indentations of the cartilage. The superficial envelope
  // still compresses against the framework like skin against bone.
  load(m,A,want,force){
    if(m.mode<=0)return
    const v=this.scratch.set(A.x,A.y,A.z).multiplyScalar(force)
    const d=want.length()
    // Tangential grip grows from zero and is bounded by the contact
    // load. A change of gesture cannot pop the tip out of the finger.
    if(d>0)v.addScaledVector(want,Math.min(force/d,GRAB/d,GRIP))
    this.force.addScaledVector(v,m.mode)
  }

  advance(dt){
    const {force:f,span,radii:r,nose}=this
    if(!f.lengthSq()&&!nose.lengthSq())return
    const force=f.length(),max=.7*span/1.875
    const d=Math.min(max,deflect(force,r.x,span))
    // First-order, no oscillating mass behind the tip. Use a short
    // viscoelastic return. Ignore velocity left over from a drag.
    const goal=this.vector.copy(f).multiplyScalar(d/(force||1))
    nose.lerp(goal,-Math.expm1(-dt/.019))
    f.set(0,0,0)
    if(nose.lengthSq()<1e-14)nose.set(0,0,0)
  }

  move(v,p,o){
    if(this.nose.lengthSq()===0)return
    const R=this.stage.surface.position
    const s=modeAt(R[o],R[o+1],R[o+2],this.center,this.radii)
    p[o]+=s*this.nose.x;p[o+1]+=s*this.nose.y;p[o+2]+=s*this.nose.z
  }
}
