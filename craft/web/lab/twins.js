// A second mesh drawn with the body's own shader, such as lids laid over the eyes, needs every value that the body's vertices carry. Where it has
// none the graphics card reads zeros, and soft flesh then carries the lids away with some other part of the body. So each of its vertices borrows
// from the body vertex nearest to it at rest, or from the one that mesh.userData.from names, also what a feature adds later. What the mesh brings
// itself is left alone.

export class Twins{
  constructor(T,body){
    Object.assign(this,{T,body,list:[]})
    const G=body.geometry,put=G.setAttribute,drop=G.deleteAttribute
    G.setAttribute=(k,a)=>{const r=put.call(G,k,a);for(const t of this.list)this.lend(t,k);return r}
    G.deleteAttribute=k=>{for(const t of this.list)if(t.lent.delete(k))t.mesh.geometry.deleteAttribute(k);return drop.call(G,k)}
    body.parent.addEventListener('childadded',e=>this.join(e.child))
  }

  join(mesh){
    const {body,list}=this
    if(!mesh.isSkinnedMesh||mesh===body||mesh.material!==body.material||list.some(t=>t.mesh===mesh))return
    const t={mesh,from:mesh.userData.from??nearest(body.geometry.attributes.position.array,mesh.geometry.attributes.position.array),lent:new Set()}
    list.push(t)
    for(const k in body.geometry.attributes)this.lend(t,k)
    mesh.addEventListener('removed',()=>{const i=list.indexOf(t);if(i>=0)list.splice(i,1)})
  }

  lend({mesh,from,lent},k){
    const {array,itemSize:s,normalized,offset=0,data}=this.body.geometry.attributes[k],all=array??data?.array,step=data?.stride??s
    if(!all||mesh.geometry.attributes[k]&&!lent.has(k))return
    const out=new all.constructor(from.length*s)
    for(let i=0;i<from.length;i++)for(let c=0;c<s;c++)out[i*s+c]=all[from[i]*step+offset+c]
    mesh.geometry.setAttribute(k,new this.T.BufferAttribute(out,s,normalized))
    lent.add(k)
  }
}

// For each point of `to`, the nearest of `from`. Only what lies around `to` is looked at, in cells that widen until nothing nearer can be left.
export function nearest(from,to,size=.004){
  const out=new Uint32Array(to.length/3),lo=[1/0,1/0,1/0],hi=[-1/0,-1/0,-1/0],cells=new Map(),key=(x,y,z)=>(x*4096+y)*4096+z
  for(let i=0;i<to.length;i++){const c=i%3;if(to[i]<lo[c])lo[c]=to[i];if(to[i]>hi[c])hi[c]=to[i]}
  const at=(v,c)=>Math.floor((v-lo[c])/size)+1024
  let some=0
  for(let near=.012;!some&&near<4;near*=3)for(let v=0;v<from.length/3;v++){
    const x=from[3*v],y=from[3*v+1],z=from[3*v+2]
    if(x<lo[0]-near||y<lo[1]-near||z<lo[2]-near||x>hi[0]+near||y>hi[1]+near||z>hi[2]+near)continue
    const k=key(at(x,0),at(y,1),at(z,2)),l=cells.get(k)
    l?l.push(v):cells.set(k,[v])
    some++
  }
  if(!some)return out
  for(let i=0;i<out.length;i++){
    const p=to[3*i],q=to[3*i+1],r=to[3*i+2],X=at(p,0),Y=at(q,1),Z=at(r,2)
    let best=1/0
    for(let w=0;w<1024&&best>((w-1)*size)**2;w++)for(let x=-w;x<=w;x++)for(let y=-w;y<=w;y++)for(let z=-w;z<=w;z+=Math.max(Math.abs(x),Math.abs(y))===w?1:2*w||1)
      for(const v of cells.get(key(X+x,Y+y,Z+z))??[]){
        const d=(from[3*v]-p)**2+(from[3*v+1]-q)**2+(from[3*v+2]-r)**2
        if(d<best){best=d;out[i]=v}
      }
  }
  return out
}
