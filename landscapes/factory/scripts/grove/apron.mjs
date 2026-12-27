// Adaptive triangles for the non-playable survey around a fixed Thrum window.
// Every decision belongs to an edge midpoint. Propagate it to both owners
// before emitting any triangles. Keep every metre along the two joins. The
// height function traverses the same triangles that are sent to the cooker.
import assert from 'node:assert/strict'
import {clamp} from './math.mjs'

const block=16
export function apron(world,inner,sample,options={}){
  const {origin:[x0,z0],width:w,length:l,step}=world.grid
  const [left,top,right,bottom]=inner,x1=x0+w,z1=z0+l
  if(step!==1||[w,l,left-x0,right-x0,top-z0,bottom-z0].some(n=>!Number.isSafeInteger(n)))return null
  assert(left>=x0&&top>=z0&&right<=x1&&bottom<=z1)
  const {slope=.0038,limit=1.28,edgeStep=1}=options
  const parts=1/edgeStep
  assert(Number.isSafeInteger(parts)&&parts>=1&&parts<=64,'Expected a whole number of terrain intervals per metre')
  assert(Number.isFinite(slope)&&slope>0&&Number.isFinite(limit)&&limit>0)
  const n=w+1,length=n*(l+1),levels=2*Math.log2(block)
  const X=i=>x0+i%n,Z=i=>z0+Math.floor(i/n)
  const key=(x,z)=>x-x0+(z-z0)*n
  const outside=(x,z)=>x<left||x>=right||z<top||z>=bottom
  const split=new Uint8Array(length),y=new Float32Array(length)
  const chains=Array.from({length:levels},()=>[])
  const rect=(x,z)=>Math.hypot(x-clamp(x,left,right),z-clamp(z,top,bottom))
  const candidates=[]
  for(let z=z0;z<=z1;z++)for(let x=x0;x<=x1;x++){
    if(x>left&&x<right&&z>top&&z<bottom)continue
    const k=key(x,z)
    y[k]=sample(x,z)
    const innerEdge=((x===left||x===right)&&z>=top&&z<=bottom)||((z===top||z===bottom)&&x>=left&&x<=right)
    if(innerEdge||x===x0||x===x1||z===z0||z===z1)split[k]=1
  }
  // Coordinates on each side of the diamond are integer. The end of the
  // tree is an ordinary 1 x 1 survey quad with a shared diagonal.
  function analyse(a,b,c,depth,parent){
    const mid=(a+b)>>1
    if(!split[mid]){
      const x=X(mid),z=Z(mid)
      const error=Math.abs(y[mid]-.5*(y[a]+y[b]))
      const d=rect(x,z)
      // Preserve the smaller channels where the visible water meets land.
      const river=world.river
      const datum=(river?.datum??0)-z*(river?.fall??0)
      const shore=river?.enabled!==false&&Math.abs(y[mid]-datum)<1.86
      const tolerance=Math.min(limit,.029+slope*d)*(shore?.34:1)
      if(error>tolerance)split[mid]=1
    }
    if(parent>=0)chains[depth].push(mid,parent)
    if(depth+1<levels){
      analyse(c,a,mid,depth+1,mid)
      analyse(b,c,mid,depth+1,mid)
    }
  }
  // Subdivide only the roots cut by either rectangle. A new small root's
  // corners also mark the shared edge of its larger neighbour. Use absolute
  // depths so that the usual parent propagation works across both trees.
  const inside=(x,z,r)=>x>=left&&z>=top&&x+r<=right&&z+r<=bottom
  const divided=(x,z,r)=>x+r>x1||z+r>z1||
    (x<right&&z<bottom&&x+r>left&&z+r>top&&!inside(x,z,r))
  function tile(x,z,r,depth){
    if(x>=x1||z>=z1||inside(x,z,r))return
    if(divided(x,z,r)){
      assert(r>1)
      const h=r/2
      tile(x,z,h,depth+2);tile(x+h,z,h,depth+2)
      tile(x,z+h,h,depth+2);tile(x+h,z+h,h,depth+2)
      return
    }
    const a=key(x,z),b=key(x+r,z+r),c=key(x,z+r),d=key(x+r,z)
    if(depth)split[a]=split[b]=split[c]=split[d]=1
    for(const t of [[a,b,c],[b,a,d]]){
      candidates.push([...t,depth])
      if(depth<levels)analyse(...t,depth,-1)
    }
  }
  for(let z=z0;z<z1;z+=block)for(let x=x0;x<x1;x+=block)tile(x,z,block,0)
  if(!candidates.length)return null
  for(let d=levels-1;d>0;d--){
    const table=chains[d]
    for(let i=0;i<table.length;i+=2)if(split[table[i]])split[table[i+1]]=1
  }
  const positions=[],indices=[],uv=[]
  const ids=new Uint32Array(length)
  const vertex=i=>{
    if(!ids[i]){
      ids[i]=positions.length/3+1
      positions.push(X(i),y[i],Z(i))
      uv.push(X(i)/3.8,Z(i)/3.8)
    }
    return ids[i]-1
  }
  // A mathematically collinear join can still leave a raster crack across
  // a long T-junction. Share every vertex of the fine terrain's boundary.
  let extra=0
  function stitch(a,b,c){
    const x=X(a),z=Z(a),dx=X(b)-x,dz=Z(b)-z
    if(!(dx===0&&(x===left||x===right)&&z>=top&&z<=bottom&&Z(b)>=top&&Z(b)<=bottom||
      dz===0&&(z===top||z===bottom)&&x>=left&&x<=right&&X(b)>=left&&X(b)<=right))return false
    assert(Math.abs(dx)+Math.abs(dz)===1,'An edge was not refined to the survey')
    let last=vertex(a)
    const tip=vertex(c)
    for(let i=1;i<parts;i++){
      const u=x+dx*i/parts,v=z+dz*i/parts,j=positions.length/3
      positions.push(u,Math.fround(sample(u,v)),v);uv.push(u/3.8,v/3.8)
      indices.push(last,j,tip)
      last=j;extra++
    }
    indices.push(last,vertex(b),tip)
    return true
  }
  function emit(a,b,c,depth){
    const m=(a+b)>>1
    if(depth<levels&&split[m]){
      emit(c,a,m,depth+1)
      emit(b,c,m,depth+1)
    }else{
      if(parts>1&&(stitch(a,c,b)||stitch(c,b,a)||stitch(b,a,c)))return
      indices.push(vertex(a),vertex(c),vertex(b))
    }
  }
  for(const t of candidates)emit(...t)
  function height(x,z){
    if(!outside(x,z)||x<x0||z<z0||x>x1||z>z1)return sample(x,z)
    let i=x0+block*Math.min(Math.ceil(w/block)-1,Math.floor((x-x0)/block))
    let j=z0+block*Math.min(Math.ceil(l/block)-1,Math.floor((z-z0)/block))
    let r=block,level=0
    while(divided(i,j,r)){
      r/=2;level+=2
      if(x>=i+r&&i+r<x1)i+=r
      if(z>=j+r&&j+r<z1)j+=r
    }
    if(!outside(i,j))return sample(x,z)
    const lower=z-j>x-i
    let a=key(i,j),b=key(i+r,j+r),c=key(lower?i:i+r,lower?j+r:j)
    if(!lower)[a,b]=[b,a]
    for(let d=level;d<=levels;d++){
      const m=(a+b)>>1
      const cx=X(c),cz=Z(c),ax=X(a)-cx,az=Z(a)-cz,bx=X(b)-cx,bz=Z(b)-cz
      const u=(x-cx)*ax+(z-cz)*az,v=(x-cx)*bx+(z-cz)*bz
      if(d===levels||!split[m]){
        return y[c]+((y[a]-y[c])*u+(y[b]-y[c])*v)/(ax*ax+az*az)
      }
      if(u>=v){b=a;a=c}else{a=b;b=c}
      c=m
    }
    throw Error('Invalid terrain refinement')
  }
  const stats={triangles:indices.length/3,regular:(w*l-(right-left)*(bottom-top))/2,edgeStep,extra,vertices:positions.length/3,slope,limit}
  return {positions,indices,uv,height,stats}
}
