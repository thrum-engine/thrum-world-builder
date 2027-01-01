// What lies on the skin like a second one, as sewn by thrum_pipeline/sculpt/joint/clothing/under.py: base underwear, and the sports set of sport.py. It is
// stretched over the body and goes wherever the skin goes, so there is nothing to simulate: the card hangs every point on some skin points around it, which the soft body moves, or on the bones where there is none.

// first: for each of the body model's points, a vertex of the drawn body that lies on it.
export function makeUnder(stage,fabric,head,A,first){
  const {T,body}=stage,G=body.geometry.attributes,n=head.points,g=new T.BufferGeometry(),put=(k,a,wide,whole)=>g.setAttribute(k,new T.BufferAttribute(a,wide,whole))
  const real=(a,wide,lo,hi)=>Float32Array.from(a,(v,i)=>lo[i%wide]+(hi[i%wide]-lo[i%wide])*v/65535),same=(k,v)=>Array(k).fill(v)
  put('position',real(A.place,3,head.lo,head.hi),3);put('normal',real(A.way,3,same(3,-1),same(3,1)),3)
  put('wornUp',real(A.up,3,same(3,-1),same(3,1)),3) // away from the skin, also where an edge is rolled over and faces it
  put('skinIndex',A.bone,4);put('skinWeight',A.weight,4,true)
  // Which points of skin it hangs on and how much on each, two numbers in one because a vertex may bring only sixteen sets of four: 256 times the point, and the share in 255ths.
  const hung=(on,share)=>new Float32Array(on.length).map((_,i)=>256*on[i]+Math.round(share[i]/257)),wide=!!A.hang3
  put('wornOn',hung(A.hang,A.hold),4);if(wide){put('wornOver',hung(A.hang2,A.hold2),4);put('wornOver2',hung(A.hang3,A.hold3),4)}
  put('wornSlack',Int8Array.from({length:4*n},(_,i)=>(A.slack?.[i]??127)-127),4,true)
  const uv=real(A.piece,2,same(2,-1),same(2,1)),panel=new Float32Array(4*n)
  for(let i=0;i<n;i++){panel[4*i]=uv[2*i];panel[4*i+1]=uv[2*i+1];panel[4*i+2]=fabric.names.indexOf(head.parts[A.part[i]].fabric);panel[4*i+3]=A.part[i]}
  put('panel',panel,4);put('lines',real(A.seams,4,same(4,0),same(4,2.1)),4)
  if(G._flesh_node){ // the stage's own flesh, if the soft body is off
    const node=new Uint16Array(4*n),share=new Float32Array(4*n)
    for(let i=0;i<n;i++){
      const sum=new Map();let all=0,most=0
      for(let h=4*i;h<4*i+4;h++)if(A.hold[h])for(let k=0,v=4*first[A.hang[h]];k<4;k++){const w=G._flesh_weight.array[v+k]*A.hold[h]/65535,j=G._flesh_node.array[v+k];if(w){sum.set(j,(sum.get(j)??0)+w);all+=w}}
      const top=[...sum].sort((a,b)=>b[1]-a[1]).slice(0,4);for(const t of top)most+=t[1]
      top.forEach(([j,w],k)=>{node[4*i+k]=j;share[4*i+k]=w*all/most})
    }
    put('wornNode',node,4);put('wornSway',share,4)
  }
  const deep=new T.BufferAttribute(new Float32Array(n),1).setUsage(T.DynamicDrawUsage)
  g.setAttribute('wornIn',deep)
  g.setIndex(new T.BufferAttribute(A.faces,1))

  const own={softCarry:{value:null},softTurn:{value:null},softOn:{value:0},fleshShift:stage.uniforms.fleshShift,fleshWidth:stage.uniforms.fleshWidth,fleshOn:stage.uniforms.fleshOn}
  const material=fabric.worn(own,{hem:head.hem_mm[0]/1000,sway:!!G._flesh_node,wide}),mesh=new T.SkinnedMesh(g,material)
  mesh.name='Cloth under';mesh.frustumCulled=false;mesh.receiveShadow=true
  mesh.bind(body.skeleton,body.bindMatrix)
  body.parent.add(mesh)

  // How far the skin steps back under it and where its elastic presses, in metres, for every vertex of the body.
  const sink=Float32Array.from(A.sink,v=>v/5e4-.001)
  let short=null // the same without its straps
  return {
    mesh,sink,head,beside:A.beside,
    // Each frame: where the soft body has the skin now.
    follow(){
      const s=stage.others.softbody?.uniforms
      own.softOn.value=s?.softCarry?.value&&s.softTurn?.value?s.softOn.value:0
      if(s){own.softCarry.value=s.softCarry?.value??null;own.softTurn.value=s.softTurn?.value??null}
    },
    // It gives way with the skin where other clothes press, and steps back with it where they hide it: metres, for each of the model's points.
    press(by){
      const D=deep.array,H=A.hang,S=A.hold
      for(let i=0,k=0;i<n;i++,k+=4)D[i]=(by[H[k]]*S[k]+by[H[k+1]]*S[k+1]+by[H[k+2]]*S[k+2]+by[H[k+3]]*S[k+3])/65535
      deep.needsUpdate=true
    },
    // Under a shirt that closes at the neck the straps end where a bodice begins, as those of the painted underwear do (stage.shoulders), or they would show inside the collar.
    straps(there){
      if(!short){const y=g.attributes.position.array,keep=[];for(let t=0;t<A.faces.length;t+=3){const f=[A.faces[t],A.faces[t+1],A.faces[t+2]];if(f.some(i=>y[3*i+1]<stage.bodice))keep.push(...f)}short=new T.BufferAttribute(new A.faces.constructor(keep),1)}
      if((g.index===short)===there)g.setIndex(there?new T.BufferAttribute(A.faces,1):short)
    },
    dispose(){mesh.removeFromParent();g.dispose();material.dispose()}
  }
}
