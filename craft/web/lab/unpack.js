// Turns the small copy of a character, made by thrum_pipeline.sculpt.joint.playground, back into a file GLTFLoader reads.
// Same vertices in the same order as character.glb. Runs on the page, in a worker and in Node.

export async function inflate(bytes){
  if(bytes[0]!==0x1f||bytes[1]!==0x8b)return bytes // the server may have unzipped it already
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
}

// For every vertex, its neighbours with a lower number, one list after another.
function rings(faces,per,count){
  const from=new Uint32Array(count+1),E=faces.length
  const each=f=>{for(let i=0;i<E;i+=per)for(let k=0;k<per;k++){const a=faces[i+k],b=faces[i+(k+1)%per];a<b?f(a,b):f(b,a)}}
  each((a,b)=>{from[b+1]++})
  for(let i=0;i<count;i++)from[i+1]+=from[i]
  const at=from.slice(),list=new Uint32Array(from[count])
  each((a,b)=>{list[at[b]++]=a})
  return {from,list}
}

// Whole numbers, one column at a time: guess from the neighbours, or else from the one before, plus what the guess missed.
function columns(v,bytes,ring){
  const {count:n,wide,planes,at}=v,N=n*wide,out=[]
  for(let c=0;c<wide;c++){
    const q=new Int32Array(n),o=at+c*n
    let last=0
    for(let i=0;i<n;i++){
      let z=bytes[o+i]
      for(let p=1;p<planes;p++)z+=bytes[o+p*N+i]*(p===1?256:p===2?65536:16777216)
      let guess=last
      if(ring){
        const a=ring.from[i],b=ring.from[i+1]
        if(b>a){let s=0;for(let k=a;k<b;k++)s+=q[ring.list[k]];guess=Math.trunc(s/(b-a))}
      }
      q[i]=last=guess+(z&1?-(z+1)/2:z/2)
    }
    out.push(q)
  }
  return out
}

const KIND={f4:Float32Array,u4:Uint32Array,u2:Uint16Array,u1:Uint8Array}
function fill(v,bytes,ring,out){
  const cols=columns(v,bytes,ring),n=v.count
  if(v.out==='dir'){
    const wide=cols.length+1,[X,Y,W]=cols,top=v.top
    for(let i=0;i<n;i++){
      let x=X[i]/top,y=Y[i]/top
      const z=1-Math.abs(x)-Math.abs(y)
      if(z<0){const u=x;x=(1-Math.abs(y))*(x>=0?1:-1);y=(1-Math.abs(u))*(y>=0?1:-1)}
      const l=1/Math.hypot(x,y,z),o=i*wide
      out[o]=x*l;out[o+1]=y*l;out[o+2]=z*l
      if(W)out[o+3]=W[i]
    }
    return out
  }
  const wide=cols.length,step=v.step
  for(let c=0;c<wide;c++){const q=cols[c];for(let i=0,o=c;i<n;i++,o+=wide)out[o]=q[i]*step}
  return out
}
const make=(v,bytes,ring)=>fill(v,bytes,ring,new KIND[v.out==='dir'?'f4':v.out](v.count*(v.wide+(v.out==='dir'?1:0))))

export function openShared(info,bytes){
  const P=info.parts,faces=make(P.FACES,bytes),ring=rings(faces,4,info.vertices),out={faces,ring}
  for(const k in P)if(k!=='FACES')out[k]=make(P[k],bytes,ring)
  return out
}

function cut(faces,bits,pairs,out){
  const n=faces.length/4
  for(let i=0;i<n;i++){
    const [a,b,c,d]=[faces[4*i],faces[4*i+1],faces[4*i+2],faces[4*i+3]],one=bits[i>>3]>>(i&7)&1,s=pairs?6*i:3*i,t=pairs?s+3:3*n+s
    out[s]=a;out[s+1]=b;out[s+2]=one?c:d
    out[t]=one?a:b;out[t+1]=c;out[t+2]=d
  }
  return out
}

// Returns a .glb as an ArrayBuffer, and in `extra` what the page wants besides: the plain suit that was fitted to this body.
export function unpack(info,bytes,shared,extra={}){
  const doc=info.gltf,text=new TextEncoder().encode(JSON.stringify(doc)),head=20+Math.ceil(text.length/4)*4,size=doc.buffers[0].byteLength,file=new ArrayBuffer(head+8+size),D=new DataView(file)
  const u8=new Uint8Array(file)
  ;[0x46546c67,2,file.byteLength,head-20,0x4e4f534a].forEach((v,i)=>D.setUint32(4*i,v,true))
  u8.fill(32,20,head);u8.set(text,20)
  D.setUint32(head,size,true);D.setUint32(head+4,0x004e4942,true)
  const base=head+8,ROOM={5121:Uint8Array,5123:Uint16Array,5125:Uint32Array,5126:Float32Array},WIDE={SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16}
  const room=i=>{const a=doc.accessors[i];return new ROOM[a.componentType](file,base+doc.bufferViews[a.bufferView].byteOffset,a.count*WIDE[a.type])}
  const ring={}
  // Faces first: they say who is whose neighbour.
  for(const m of doc.meshes){
    const p=m.primitives[0],i=p.indices,v=info.accessors[i],count=doc.accessors[p.attributes.POSITION].count
    if(v.kind==='cut'){
      const own=v.faces==='shared'?shared:{faces:make(v.faces,bytes)}
      own.ring??=rings(own.faces,4,count)
      cut(own.faces,bytes.subarray(v.at,v.at+v.bytes),v.pairs,room(i))
      ring[i]=own.ring
    }else{fill(v,bytes,null,room(i));ring[i]=rings(room(i),3,count)}
  }
  info.accessors.forEach((v,i)=>{
    if(v.kind==='raw')u8.set(bytes.subarray(v.at,v.at+v.bytes),base+doc.bufferViews[doc.accessors[i].bufferView].byteOffset)
    else if(v.kind==='shared')room(i).set(shared[v.name])
    else if(v.kind==='ints'&&!(i in ring))fill(v,bytes,v.ring?ring[v.mesh]:null,room(i))
  })
  if(info.suit)extra.suit=Object.fromEntries(Object.entries(info.suit).map(([k,v])=>[k,make(v,bytes,ring[v.mesh])]))
  return file
}
