import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {line} from './route.mjs'
import {mix,ramp,clamp,random,noise} from './math.mjs'
import {stamp,sha} from './files.mjs'

// A place occupied by an authored structure is an exclusion, regardless of
// which side of a page boundary its nearest plant or support happens to be.
function index(){
  const stride=24,cells=new Map(),key=(i,j)=>i*1e6+j
  const to=x=>Math.floor(x/stride)
  const empty=[]
  return {add(item,l,t,r,b){
    for(let i=to(l);i<=to(r);i++)for(let j=to(t);j<=to(b);j++){
      const id=key(i,j)
      if(!cells.has(id))cells.set(id,[])
      cells.get(id).push(item)
    }
  },near:(x,z)=>cells.get(key(to(x),to(z)))||empty}
}
const wet=r=>r.run==='lake'||r.run==='marsh'||r.run==='falls'&&['flight','catch','outlet'].includes(r.phase)
function roadSections(track){
  const paths=[],roads=index(),margin=track.width/2+track.verge+2
  for(let i=1;i<track.rows.length;i++){
    const a=track.rows[i-1],b=track.rows[i],dx=b.x-a.x,dz=b.z-a.z
    const l=Math.min(a.x,b.x),r=Math.max(a.x,b.x),t=Math.min(a.z,b.z),d=Math.max(a.z,b.z)
    const shell=[a,b].some(r=>r.run==='cave')?4.8:[a,b].some(r=>r.run==='tunnel')?2.36:0
    const seg={a,b,dx,dz,den:1/(dx*dx+dz*dz),id:i-1,l,t,r,d,shell}
    paths.push(seg)
    for(const other of roads.near(a.x,a.z)){
      const ds=a.s-other.a.s
      if(Math.min(ds,track.length-ds)<Math.PI*margin)continue
      assert(distance2(other,a.x,a.z)>(2*margin)**2,'Crossing or overlapping road near '+a.id+' and '+other.a.id)
    }
    const pad=margin+64
    roads.add(seg,l-pad,t-pad,r+pad,d+pad)
  }
  return {roads,paths}
}
function distance2({a,dx,dz,den},x,z){
  const v=x-a.x,w=z-a.z,u=clamp((v*dx+w*dz)*den)
  return (v-dx*u)**2+(w-dz*u)**2
}
// Guard the entire intake, high-level channels, runner and plunge pool.
// The envelope is oriented by the jump tangent and follows any edit.
function nearSpill(track,x,z,r){
  for(const d of track.drops){
    const dx=x-d.x,dz=z-d.z
    const u=dx*d.tx+dz*d.tz,v=dz*d.tx-dx*d.tz
    if(Math.hypot(Math.max(-25-u,u-36,0),Math.max(Math.abs(v)-(track.width/2+26),0))<=r)return true
  }
  return false
}
function town(spec,grid,roads,ground,seed,margin,track){
  const plots=[],lots=index(),ids=new Set()
  const {origin:[x0,z0],width,length}=grid
  const occupied=(x,z,r)=>lots.near(x,z).some(p=>(p.x-x)**2+(p.z-z)**2<(p.radius+r)**2)
  function add(p,fixed){
    const {id,x,z,width:w,height,yaw=0,style='crown'}=p
    const radius=w*.78
    assert(!ids.has(id)&&[x,z,w,height,yaw].every(Number.isFinite)&&w>=4&&w<=64&&height>=8&&height<=512,'Invalid lot '+id)
    assert(['beacon','crown','spire','decks'].includes(style),'Unknown tower profile '+style)
    const within=x>x0+radius&&x<x0+width-radius&&z>z0+radius&&z<z0+length-radius
    if(!within||occupied(x,z,radius+1.5)||nearSpill(track,x,z,radius+1.5)||roads.near(x,z).some(q=>distance2(q,x,z)<(radius+margin+2)**2)){
      assert(!fixed,'Conflict with a locked landmark at '+id)
      return
    }
    let y=ground(x,z),high=y
    for(let i=0;i<16;i++){
      const a=i*Math.PI/8,h=ground(x+radius*Math.cos(a),z+radius*Math.sin(a))
      y=Math.min(y,h);high=Math.max(high,h)
    }
    if(!fixed&&(y<.8||high-y>height*.43))return
    const plot={id,x,z,y:y-1.6,width:w,height,yaw,style,radius,fixed}
    lots.add(plot,x-radius-64,z-radius-64,x+radius+64,z+radius+64)
    plots.push(plot)
    ids.add(id)
  }
  for(const fixed of spec.landmarks??[]){
    assert(/^[a-z][a-z0-9-]{0,62}$/.test(fixed.id),'Name the landmark')
    add(fixed,true)
  }
  const names=new Set()
  for(const d of spec.districts??[]){
    const {id,bounds:[l,t,r,b],spacing,density,height:[low,high]}=d
    assert(/^[a-z][a-z0-9-]{0,62}$/.test(id)&&!names.has(id),'Duplicate or invalid district '+id)
    names.add(id)
    assert([l,t,r,b,spacing,density,low,high].every(Number.isFinite)&&low>=8&&low<=high&&high<=512&&
      x0<=l&&l<r&&r<=x0+width&&z0<=t&&t<b&&b<=z0+length&&density>=0&&density<=1&&spacing>=12&&spacing<=76,'Invalid district '+id)
    for(let i=Math.floor(l/spacing);i*spacing<r;i++)for(let j=Math.floor(t/spacing);j*spacing<b;j++){
      const name=id+'/'+i+'/'+j
      const f=random(seed,name,'town')
      if(f()>density)continue
      const x=(i+f(.33,.67))*spacing,z=(j+f(.33,.67))*spacing
      if(x<l||x>=r||z<t||z>=b)continue
      add({id:name,x,z,width:spacing*f(.41,.69),height:f(low,high),yaw:d.yaw??0,
        style:['crown','spire','decks'][Math.floor(f()*3)]},false)
    }
  }
  assert(plots.length<=2048,'Break this town into smaller districts')
  return {plots,occupied}
}

// Cut or fill only the influence of the sweep. The imported survey is
// immutable. A waterfall needs an actual cliff under the lip rather than a
// painted ribbon against a slope. Open water keeps the deeper natural bed.
function excavate(track,grid,paths,base,margin,seed){
  const {origin:[x0,z0],width:w,length:l}=grid
  const nx=w+1,range=margin+52,nearest=new Float64Array(base.length).fill(Infinity)
  const h=base.slice(),cross=new Int32Array(base.length).fill(-1)
  let changed=0,cut=0,fill=0
  for(const seg of paths){
    const {a,b,dx,dz,den}=seg
    assert(a.x>=x0+margin&&a.x<=x0+w-margin&&a.z>=z0+margin&&a.z<=z0+l-margin,'Road leaves the terrain at '+a.id)
    const bottom=Math.min(l,Math.floor(seg.d+range-z0)),right=Math.min(w,Math.floor(seg.r+range-x0))
    for(let j=Math.max(0,Math.ceil(seg.t-range-z0));j<=bottom;j++){
      for(let i=Math.max(0,Math.ceil(seg.l-range-x0));i<=right;i++){
        const k=i+j*nx,x=x0+i,z=z0+j,d=distance2(seg,x,z)
        if(d>range*range||d>=nearest[k])continue
        nearest[k]=d
        cross[k]=seg.id
      }
    }
  }
  for(let k=0;k<cross.length;k++){
        if(cross[k]<0)continue
        const {a,b,dx,dz,den}=paths[cross[k]]
        const x=x0+k%nx,z=z0+Math.floor(k/nx),d=nearest[k]
        const u=clamp(((x-a.x)*dx+(z-a.z)*dz)*den)
        const grade=mix(a.y,b.y,u)
        let target=grade-.85
        if(wet(a))target=Math.min(base[k],a.level-(a.run==='marsh'?.57:2))
        if(a.run==='city'||a.run==='viaduct')target=Math.min(base[k],grade-1.85)
        if(a.run==='falls'&&!wet(a))target=Math.min(grade-.76,base[k]+12)
        if(a.run==='tunnel'||a.run==='cave')target=Math.max(.08,grade-.7)
        // A variable daylight line breaks the long parallel cut faces.
        // Leave the road and its shoulders clear, then interleave natural
        // ledges, wet shelves and original ground over the outer bank.
        const side=Math.sqrt(d)-margin
        const group=noise(x/22,z/22,seed+302),patch=noise(x/6.4,z/6.4,seed+33)
        const fleck=noise(x/2.3,z/2.3,seed+418)
        const varied=.59*group+.31*patch+.1*fleck
        const tail=Math.min(48,6+.67*Math.abs(base[k]-target)+varied*9)
        const reach=side+(varied-.5)*8*ramp(0,6,side)
        const blend=ramp(.12,tail,reach)
        const ledge=3.6*(varied-.5)+.46*(fleck-.5)
        const ridge=ledge*Math.min(4,Math.abs(base[k]-target)*.113)*blend*(1-blend)*4
        if(a.run==='marsh'){
          const bog=.07+2.7*(patch-.5)+1.55*(group-.5)+.56*(fleck-.5)
          target=mix(target,bog,ramp(-.4,3.8,side+2.8*(group-.5)))
        }
        h[k]=mix(target,base[k],blend)+ridge
  }
  for(const drop of track.drops){
    const {x,z,tx,tz,top,base:bed}=drop
    const size=margin+55
    for(let j=Math.max(0,Math.ceil(z-size-z0));j<=Math.min(l,z+size-z0);j++){
      for(let i=Math.max(0,Math.ceil(x-size-x0));i<=Math.min(w,x+size-x0);i++){
        const a=x0+i-x,b=z0+j-z,u=a*tx+b*tz,side=Math.abs(b*tx-a*tz)
        const gain=(1-ramp(margin+20,margin+29,side))*ramp(-29,-11,u)*(1-ramp(35,47,u))
        const k=i+j*nx
        const lip=mix(top-1.35,Math.min(h[k],bed-3.1),ramp(-2.2,-.3,u))
        h[k]=mix(h[k],lip,gain)
      }
    }
  }
  for(let k=0;k<h.length;k++){
    const delta=h[k]-base[k]
    if(delta===0)continue
    changed++
    if(delta<0)cut-=delta
    else fill+=delta
  }
  return {h,work:{changed,cut,fill}}
}
export function shape(spec,handling,grid,base,seed){
  assert(spec.schema===1&&Number.isSafeInteger(seed),'Missing course schema or world seed')
  assert(base instanceof Float32Array&&base.length===(grid.width+1)*(grid.length+1)&&grid.step===1)
  const track=line(spec,handling)
  const margin=track.width/2+track.verge
  const {paths,roads}=roadSections(track)
  const {h,work}=excavate(track,grid,paths,base,margin,seed)
  const {origin:[x0,z0],width:w}=grid
  const y=(x,z)=>h[Math.round(x-x0)+Math.round(z-z0)*(w+1)]
  const {plots,occupied}=town(spec,grid,roads,y,seed,margin,track)
  const blocked=(x,z,r=.1,spread=r)=>{
    if(nearSpill(track,x,z,spread)||occupied(x,z,spread))return true
    const threshold=(margin+r)**2
    for(const seg of spread<=57?roads.near(x,z):paths){
      const size=seg.shell?(margin+seg.shell+spread)**2:threshold
      if(distance2(seg,x,z)<size)return true
    }
    return false
  }
  const graded=Buffer.from(h.buffer,h.byteOffset,h.byteLength)
  // Hash all dependencies of the local placement pass. Unrelated road
  // changes do not force regeneration on the other side of the valley.
  function local(l,t,r,b){
    const valid=(x,z,v,u,k)=>v>=l-k&&x<=r+k&&u>=t-k&&z<=b+k
    const mask=[margin,track.drops.filter(p=>valid(p.x,p.z,p.x,p.z,margin+95)).map(p=>[p.x,p.z,p.tx,p.tz]),paths.filter(p=>valid(p.l,p.t,p.r,p.d,margin+48)).map(({a,b,shell})=>[a.x,a.z,b.x,b.z,shell]),
      plots.filter(p=>valid(p.x,p.z,p.x,p.z,p.radius+32)).map(p=>[p.x,p.z,p.radius])]
    const hash=createHash('sha256')
    hash.update(JSON.stringify(mask))
    for(let j=Math.max(0,Math.floor(t-z0)-24);j<=Math.min(grid.length,Math.ceil(b-z0)+24);j++){
      const p=j*(w+1)
      hash.update(graded.subarray(4*(p+Math.max(0,Math.floor(l-x0)-24)),4*(p+Math.min(w+1,Math.ceil(r-x0)+25))))
    }
    return hash.digest('hex')
  }
  const key=stamp([sha(graded),margin,track.drops.map(p=>[p.x,p.z,p.tx,p.tz]),paths.map(({a,b,shell})=>[a.x,a.z,b.x,b.z,shell]),plots.map(p=>[p.x,p.z,p.radius])])
  return {h,track,plots,work,blocked,local,key}
}
