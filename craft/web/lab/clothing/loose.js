// Clothes that hang, swing and fold. The solver (clothing/cloth.rs) runs in a worker; this file joins it to the stage.

import {Dresser} from './outfit.js'
import {SINK,layOut,makeFabric,makeGarment} from './fabric.js'
import {AIR_SIZE,Play,packAir} from './play.js'
import {makeUnder} from './under.js'

const AHEAD=2,FAR_AHEAD=600 // frames the worker may owe: in the ordinary run of the page, and when a test runs the clock by hand
const LEAST=.004            // seconds a frame must last. A browser may draw two almost at once, and what cloth gives way by in no time would be a wild speed
const NONE=0xFFFFFFFF
// How far back in depth the inside of a garment is drawn, in metres. What goes round the legs folds deeper, at the groin and between them, than a sleeve or a hem
// does, and has nothing else of its own behind it so near.
const INSIDE={legs:.03,other:.012}

const NAMES={tee:'Shirt',shirt:'Shirt',tshirt:'Shirt',shorts:'Shorts',chinos:'Shorts'}

export async function wearLoose(stage,own,set){
  const {T,body,scene,squeeze,uniforms:shown,tier}=stage,G=body.geometry.attributes,{asked,shade,shaded}=own
  const file=await own.open(own.plain('outfit')??(tier==='phone'?set.light??set.file:set.file))
  if(!file)throw new Error(`These clothes have not been made for ${stage.name} yet.`)
  const {head,buffer,arrays:A}=file,n=head.points,ns=head.skin,wasm=await own.bytes(new URL(asked.get('solver')==='new'?'./cloth.new.wasm':'./cloth.wasm',import.meta.url))
  // What is worn below, if it has been sewn. The body has underwear painted on in any case. Or it is the other half of a dress: a bodice that lies on the skin, and
  // over the top of the skirt that hangs from it.
  const low=set.under===null?null:await own.open(own.plain('under')??set.under??'under').catch(e=>{console.warn('no sewn underwear',e);return null}),over=!!low?.head.over
  if(A.pin?.length&&!over)throw new Error('Half of this dress is missing.')

  // ---- where each simulated skin point is on the body as drawn
  const {amid,skinPoint}=A,row=new Int32Array(31750).fill(-1),first=new Uint32Array(31750)
  for(let i=0;i<ns;i++)row[skinPoint[i]]=i
  for(let v=0;v<G.position.count;v++)if(amid[4*v+1]===NONE)first[amid[4*v]]=v
  // Vertices cloth can hide or dent, and the simulated points each hangs on, four times one of them if it is one.
  let under=[]
  for(let v=0;v<G.position.count;v++){
    const on=[]
    for(let k=0;k<4;k++){const p=amid[4*v+k];if(p!==NONE)on.push(row[p])}
    if(on.every(r=>r>=0))under.push(v,on[0],on[1%on.length],on[2%on.length],on[3%on.length])
  }
  under=Uint32Array.from(under)
  const hang=G._flesh_node?{node:new Uint32Array(4*ns),weight:new Float32Array(4*ns)}:null
  if(hang)for(let i=0;i<ns;i++)for(let k=0,v=4*first[skinPoint[i]];k<4;k++){hang.node[4*i+k]=G._flesh_node.array[v+k];hang.weight[4*i+k]=G._flesh_weight.array[v+k]}

  // ---- the simulation
  let worker=null,here=null
  const waits=[]
  if(asked.get('cloth')!=='here')try{
    worker=new Worker(new URL('./worker.js',import.meta.url),{type:'module'})
    await new Promise((yes,no)=>{worker.onmessage=e=>e.data.kind==='open'?yes():no(new Error(e.data.text));worker.onerror=e=>no(new Error(e.message||'worker'));worker.postMessage({kind:'open',wasm,head,buffer,hang})})
  }catch(e){console.warn('clothes run on the page itself',e);worker?.terminate();worker=null}
  if(!worker)here=await Play.open({wasm,head,buffer,hang})
  const dresser=await Dresser.open(wasm,head,A)

  // ---- the picture
  const side=Math.ceil(Math.sqrt(n)),store=()=>{const t=new T.DataTexture(new Float32Array(4*side*side),side,side,T.RGBAFormat,T.FloatType);t.needsUpdate=true;return t}
  const at=store(),face=store(),crease=tier==='phone'?null:store(),fabric=makeFabric(T,{renderer:stage.renderer,side,tier,at,face,crease,looks:set.looks,names:[...new Set([...Object.keys(head.fabrics),...Object.keys(low?.head.fabrics??{})])]}),{material,depth,uniforms}=fabric
  const made=head.garments.map((g,k)=>{
    const m=makeGarment(T,A,g,g.parts,head.fabrics,fabric.names),mesh=new T.Mesh(m.geometry,material)
    layOut(m,{x:.40,y:Math.min(1.62,head.measures.neck_side_y+.12),z:0},k?1:-1)
    mesh.name='Cloth '+g.name;mesh.frustumCulled=false;mesh.castShadow=mesh.receiveShadow=true;mesh.customDepthMaterial=depth
    let low=9;for(let i=g.points[0];i<g.points[1];i++)low=Math.min(low,A.ownAt[4*i+1])
    const lining=new T.Mesh(m.geometry,fabric.within(low<head.measures.crotch_y+.02?INSIDE.legs:INSIDE.other));lining.name=mesh.name+' inside';lining.frustumCulled=false;lining.receiveShadow=true;mesh.add(lining)
    return {...m,mesh,name:g.name}
  })
  const base=low&&makeUnder(stage,fabric,low.head,low.arrays,first)
  if(base){base.mesh.visible=false;base.mesh.castShadow=over}
  uniforms.clothTurned.value=((head.garments[0].hem_mm??25)-1.5)/1000
  // Where a skirt begins, the band above it is drawn a hair further out and nearer to the eye, so that it always wins.
  const seam=over?new Float32Array(31750):null
  if(over)for(let r=0;r<A.pin.length;r+=8)for(let k=1;k<4;k++)seam[skinPoint[A.pin[r+k]]]=-.0015
  const tri=[A.tri,A.taut].flatMap((a,k)=>{const w=k?16:12,out=[];for(let r=0;r<a.length;r+=w)out.push(a[r],a[r+1],a[r+2]);return out}),faces=new Uint32Array(tri)

  const closed=head.garments.findIndex(g=>g.parts.some(p=>p.name==='neckband')) // the shirt, if there is one

  // ---- state
  const on=head.garments.map(()=>true),say={hits:[],soak:null,tight:1,view:0,laid:0,fresh:false},cost={page:0,worker:0,late:0}
  let owed=0,waiting=0,turned=true,back=null,flesh=null,told=null,readAt=0,fit=false,live=false,edges=null
  const pulse=new MessageChannel()
  pulse.port1.onmessage=()=>{turned=true}
  let dents=new Float32Array(ns),veil=new Uint8Array(ns)

  function hems(H){
    const D=shade.array
    for(let r=0;r<under.length;r+=5){
      const v=4*under[r],a=2*under[r+1],b=2*under[r+2],c=2*under[r+3],d=2*under[r+4],off=(H[a]+H[b]+H[c]+H[d]+2)>>2
      D[v]=255-off;D[v+1]=off<255?(H[a+1]+H[b+1]+H[c+1]+H[d+1]+2)>>2:0
    }
    shade.needsUpdate=true
  }

  // The skin steps back under cloth, and dents where the band sits. Underwear goes with it. Where the two cross all the same, as in the armpits, where an
  // arm is drawn up to 4 cm inside the chest and the cloth between cannot go along, the graphics card is told that the skin lies further back than that.
  const full=()=>on.every(Boolean)&&!say.laid&&!uniforms.laid.value,deep=new Float32Array(31750)
  function skin(){
    if(!live)return
    const D=squeeze.data,worn=!uniforms.laid.value&&!say.laid&&on.some(Boolean),sink=worn?SINK/255:0,dent=worn&&!flesh&&on[0]?1:0
    for(let i=0;i<ns;i++)deep[skinPoint[i]]=sink*veil[i]+dent*dents[i]
    if(base){D.set(base.sink);base.press(seam??deep)}else D.fill(0)
    for(let r=0;r<under.length;r+=5){
      const v=under[r],a=under[r+1],b=under[r+2],c=under[r+3],d=under[r+4]
      D[v]+=.25*(deep[skinPoint[a]]+deep[skinPoint[b]]+deep[skinPoint[c]]+deep[skinPoint[d]])
      shade.array[4*v+3]=worn?(veil[a]+veil[b]+veil[c]+veil[d]+2)>>2:0
    }
    squeeze.changed();shade.needsUpdate=true
  }
  function dress(){
    const covered=closed>=0&&on[closed]&&!say.laid&&!uniforms.laid.value&&!say.view
    shown.suit.value=full()&&!over?0:1
    stage.shoulders?.(covered||!!low?.head.bares)
    if(!over)base?.straps(!covered)
    shaded.value=uniforms.shaded.value=+!(say.laid||uniforms.laid.value||say.view) // hems shade what they lie on, so not from the table, nor where cloth is shown half see-through
    made.forEach((m,k)=>{m.mesh.visible=on[k]})
    skin()
  }

  function take(m){
    waiting=Math.max(0,waiting-1)
    cost.worker+=(m.ms-cost.worker)*.06
    dresser.solver.ownAt.set(m.at);dresser.solver.ownFaces.set(m.face)
    if(m.crease){crease.image.data.set(m.crease);crease.needsUpdate=true}
    back={at:m.at,face:m.face,load:m.load,crease:m.crease}
    if(m.moved)spare=m.moved
    if(m.load)lean(m.load)
    if(m.dents)dents=m.dents
    if(m.veil)veil=m.veil
    if(m.hems){edges=m.hems;if(live)hems(edges)}
    if(m.dents||m.veil)fit=true
  }
  // The cloth's weight and tension on the flesh, for the soft body study's solver. See CONTACT.md
  function lean(P){
    const s=flesh
    if(!s?.load?.length)return
    for(let i=0;i<ns;i++){const k=4*skinPoint[i],o=4*i;s.load[k]=P[o];s.load[k+1]=P[o+1];s.load[k+2]=P[o+2]}
  }
  let spare=null
  if(worker){
    worker.onmessage=({data:m})=>{
      if(m.kind==='frame')take(m)
      else if(m.kind==='tell')waits.splice(0).forEach(f=>f(m.told))
      else if(m.kind==='fault'){say.fault=m.text;waiting=0}
    }
    worker.onerror=e=>{say.fault=e.message||'the worker stopped'}
  }
  const tell=()=>here?Promise.resolve(here.tell()):new Promise(f=>{waits.push(f);worker.postMessage({kind:'tell'})})

  // Walks are played on the spot. What she would meet of the air comes to the clothes instead, from where she is going.
  // While she sets off or stops, that gets faster or slower, and everything loose is left behind a little: `push`.
  let went=[0,0]
  const push=[0,0],hurry=(now,dt)=>{for(const i of [0,1]){const a=((now?.[i]??0)-went[i])/Math.max(dt,1e-3);went[i]=now?.[i]??0;push[i]+=(Math.max(-6,Math.min(6,a))-push[i])*(1-Math.exp(-dt/.04))}return Math.hypot(...push)>.02?[...push]:null}
  const ahead=()=>{const v=stage.motion?.speed??0,e=stage.actor.matrixWorld.elements,l=Math.hypot(e[8],e[10])||1;return v>.01?[-v*e[8]/l,-v*e[10]/l]:null}

  function step(dt){
    const start=performance.now(),J=stage.joints
    base?.follow()
    if(say.fault)throw new Error(`The cloth stopped: ${say.fault}`)
    // Laying out and dressing again.
    const goal=say.laid,l=uniforms.laid
    if(l.value!==goal){const was=l.value;l.value=goal>was?Math.min(goal,was+dt/1.6):Math.max(goal,was-dt/1.6);if(!was||!l.value)dress()}
    // Flesh that takes a load may come and go.
    const s=stage.others.softbody,now=s?.load?.length&&s.point?.length===4*31750?s:null
    if(now!==flesh){if(flesh)lean(new Float32Array(4*ns));flesh=now;skin()}

    owed+=dt
    for(const h of stage.water?.hits??[]){if(say.hits.length>=320)break;say.hits.push(h.point.x,h.point.y,h.point.z,h.radius,h.ml)}
    // If the page has not drawn breath since the last frame, somebody is running the clock by hand: then nothing may be left out.
    const room=turned?AHEAD:FAR_AHEAD
    if(owed<LEAST){} // the next frame has this time as well
    else if(waiting<room){
      const meet=ahead(),seat=stage.motion?.seat
      const hand=stage.hands?.find(h=>h.on&&h.topic==='clothing')
      const m={kind:'frame',dt:Math.min(owed,.5),joints:J.slice(),on:[...on],tight:say.tight,view:say.view,soak:say.soak,hits:say.hits.length?Float32Array.from(say.hits):null,fresh:say.fresh,
        air:stage.wind.calm?null:packAir(stage.wind,new Float32Array(AIR_SIZE)),grab:hand?{from:hand.from.toArray(),to:hand.from.clone().add(hand.pull).toArray()}:null,load:!!flesh,fine:!!crease,meet,push:hurry(meet,owed),seat:seat?{high:seat.high,front:seat.front,x:seat.x,wide:Math.min(.44,seat.wide),deep:Math.min(.35,seat.deep),yaw:seat.yaw??0}:null,most:head.steps??(tier==='phone'?6:14)}
      const pass=[m.joints.buffer]
      if(flesh){
        const P=flesh.point,M=spare?.length===4*ns?spare:new Float32Array(4*ns)
        for(let i=0;i<ns;i++){const k=4*skinPoint[i],o=4*i;M[o]=P[k];M[o+1]=P[k+1];M[o+2]=P[k+2];M[o+3]=1}
        m.moved=M;spare=null
        pass.push(M.buffer)
      }else if(hang&&shown.fleshOn.value&&shown.fleshShift.value?.image?.data)m.shift=shown.fleshShift.value.image.data
      if(m.air)pass.push(m.air.buffer)
      say.hits.length=0;say.soak=null;say.fresh=false;owed=0
      waiting++
      if(here)take(here.frame(m,back??{}))
      else{
        if(back){m.back=back;pass.push(back.at.buffer,back.face.buffer);if(back.load)pass.push(back.load.buffer);if(back.crease)pass.push(back.crease.buffer);back=null}
        worker.postMessage(m,pass)
        turned=false;pulse.port2.postMessage(0)
      }
    }else cost.late++
    if(fit){fit=false;skin()}
    // Whatever arrived last goes on the body as it stands now.
    dresser.dress(J)
    at.image.data.set(dresser.solver.at);face.image.data.set(dresser.solver.faces)
    at.needsUpdate=face.needsUpdate=true
    if(readAt&&stage.time>readAt){readAt=0;tell().then(r=>{told=r;stage.caption(flesh?`The waistband presses with ${r.kPa.toFixed(1)} kilopascals.`:`The waistband presses with ${r.kPa.toFixed(1)} kilopascals and sinks in ${Math.round(r.mm)} millimetres.`,4)})}
    cost.page+=(performance.now()-start-cost.page)*.06
  }

  // Distance along the ray to the cloth, for the pointer.
  function touch({ray}){
    if(uniforms.laid.value)return null
    const X=dresser.solver.at,{origin:o,direction:d}=ray
    let best=Infinity
    for(let t=0;t<faces.length;t+=3){
      const a=4*faces[t],b=4*faces[t+1],c=4*faces[t+2]
      const ax=X[a]-o.x,ay=X[a+1]-o.y,az=X[a+2]-o.z,along=ax*d.x+ay*d.y+az*d.z
      if((ax*ax+ay*ay+az*az)-along*along>.0025)continue
      const ex=X[b]-X[a],ey=X[b+1]-X[a+1],ez=X[b+2]-X[a+2],fx=X[c]-X[a],fy=X[c+1]-X[a+1],fz=X[c+2]-X[a+2]
      const px=d.y*fz-d.z*fy,py=d.z*fx-d.x*fz,pz=d.x*fy-d.y*fx,det=ex*px+ey*py+ez*pz
      if(Math.abs(det)<1e-12)continue
      const u=-(ax*px+ay*py+az*pz)/det
      if(u<0||u>1)continue
      const qx=-(ay*ez-az*ey),qy=-(az*ex-ax*ez),qz=-(ax*ey-ay*ex),v=(d.x*qx+d.y*qy+d.z*qz)/det
      if(v<0||u+v>1)continue
      const s=(fx*qx+fy*qy+fz*qz)/det
      if(s>0&&s<best&&worn(faces[t]))best=s
    }
    return best<Infinity?best:null
  }
  const worn=i=>head.garments.some((g,k)=>on[k]&&i>=g.points[0]&&i<g.points[1])
  const wear=k=>v=>{on[k]=v;dress()}
  const view=v=>{say.view=+(v==='Pressure');uniforms.clothView.value=say.view;say.laid=+(v==='Laid flat');dress()}

  const taut=head.garments.findIndex(g=>g.parts.some(p=>p.fabric==='elastic'||p.fabric==='waistband'))
  const controls=[
    ...over?[]:head.garments.map((g,k)=>({name:NAMES[g.name]??g.title,kind:'switch',value:true,main:true,set:wear(k)})).reverse(),
    {name:'Show',kind:'choice',main:true,options:['Worn','Laid flat','Pressure'],value:'Worn',hint:'Laid flat: the pieces as they were cut, before sewing. Pressure: how hard the cloth presses on the skin, red at 4 kilopascals.',set:view},
    taut>=0&&{name:'Waistband',kind:'range',min:.85,max:1.25,step:.01,value:1,hint:'Cuts the waistband longer or shorter. 1 is as sewn.',set:v=>{say.tight=v;readAt=stage.time+.7}},
    {name:'Soak the clothes',kind:'button',press:()=>{say.soak=1}},
    {name:'Dry the clothes',kind:'button',press:()=>{say.soak=0}},
    {name:'Put on afresh',kind:'button',hint:'If the cloth has got into a tangle.',press:()=>{say.fresh=true}}
  ].filter(Boolean)

  // The first frame must have cloth in it.
  dresser.dress(stage.joints)
  at.image.data.set(dresser.solver.at);face.image.data.set(dresser.solver.faces)
  for(let i=0;i<ns;i++)dents[i]=A.near[i]*2.2-A.wide[i]*1.2
  await new Promise(done=>{ // and it must have settled on the body as it stands
    const m={kind:'frame',dt:1/60,joints:stage.joints.slice(),on:[...on],fresh:true,tight:1}
    waiting++
    if(here){take(here.frame(m));done()}
    else{const get=worker.onmessage;worker.onmessage=e=>{worker.onmessage=get;get(e);done()};worker.postMessage(m)}
  })
  return {
    step,controls,touch,
    show(){
      live=true
      const D=shade.array
      D.fill(0)
      if(base){base.mesh.visible=true;for(let v=0;v<base.beside.length;v++)D[4*v+2]=base.beside[v]} // the underwear's own hems, which stay where they are
      if(edges)hems(edges)
      for(const m of made)scene.add(m.mesh)
      dress()
    },
    // ---- for tests
    head,arrays:A,support:low?.arrays.support,cost,tell,made,uniforms,fabric,dresser,say,on,base,
    settled:async()=>{while(waiting>0&&!say.fault)await new Promise(r=>setTimeout(r,4))},
    dispose(){
      worker?.terminate()
      pulse.port1.close()
      if(flesh)lean(new Float32Array(4*ns))
      squeeze.data.fill(0);squeeze.changed()
      stage.shoulders?.(false)
      for(const m of made){m.mesh.removeFromParent();m.geometry.dispose()}
      base?.dispose()
      for(const x of [at,face,crease,fabric])x?.dispose()
    }
  }
}
