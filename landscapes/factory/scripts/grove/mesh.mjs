import {clamp,scale,point,UP,plus,line,polar,white,still,mix,TAU} from './math.mjs'

const normalMapped=new Set(['basalt','riverstone','drift','bark','pnwbark','stone','windbreak','loam',
  'moss','gravel','stipe','fork','lamella','pileus','wax','heartwood'])
const channel=value=>Math.round(255*clamp(value))

// The same indexed UV gradients and Gram-Schmidt frame as
// BufferGeometry.computeTangents. Accumulate in double precision, once
// per face, then normalise each vertex once (including shared seams).
// Reuse flat storage instead of constructing two vectors per vertex.
function tangentFrames(p,n,uv,indices){
  const u=new Float64Array(p.length),v=new Float64Array(p.length)
  const out=new Float32Array(p.length/3*4)
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i],b=indices[i+1],c=indices[i+2]
    const du=uv[2*b]-uv[2*a],dv=uv[2*b+1]-uv[2*a+1]
    const eu=uv[2*c]-uv[2*a],ev=uv[2*c+1]-uv[2*a+1]
    const scale=1/(du*ev-eu*dv)
    if(!Number.isFinite(scale))continue
    for(let k=0;k<3;k++){
      const l=a*3+k,m=b*3+k,r=c*3+k
      const d=p[m]-p[l],e=p[r]-p[l]
      const s=(d*ev-e*dv)*scale,t=(e*du-d*eu)*scale
      u[l]+=s;u[m]+=s;u[r]+=s
      v[l]+=t;v[m]+=t;v[r]+=t
    }
  }
  const normal=point(),s=point(),t=point(),axis=point(),cross=point()
  for(let i=0,j=0;i<p.length;i+=3,j+=4){
    normal.fromArray(n,i)
    s.fromArray(u,i)
    axis.copy(s).addScaledVector(normal,-normal.dot(s)).normalize()
    if(axis.lengthSq()>.95*.95){
      out[j+3]=cross.crossVectors(normal,s).dot(t.fromArray(v,i))<0?-1:1
    }else{
      // Point samples and zero UV spans have no reliable tangent.
      axis.crossVectors(normal,Math.abs(normal.y)<.98?UP:axis.set(1,0,0)).normalize()
      out[j+3]=1
    }
    axis.toArray(out,j)
  }
  return out
}

// Geometry in metres. Colours are linear multipliers, UV origin at top left per glTF.
// Four wind bytes encode stem bend, branch bend, leaf flutter and a stable phase.
export class Surface {
  constructor(material){
    this.material=material;this.p=[];this.n=[];this.c=[];this.wind=[];this.uv=[];this.i=[]
  }
  get count(){return this.p.length/3}
  vertex(p,n,u,v,color=white,w=still){
    const i=this.count
    this.p.push(p.x,p.y,p.z)
    this.n.push(n.x,n.y,n.z)
    this.uv.push(u,v)
    this.c.push(channel(color[0]),channel(color[1]),channel(color[2]),255)
    this.wind.push(channel(w[0]),channel(w[1]),channel(w[2]),channel(w[3]))
    return i
  }
  quad(a,b,c,d){this.i.push(a,b,d,b,c,d)}
  buffers(){
    const P=new Float32Array(this.p),N=new Float32Array(this.n),UV=new Float32Array(this.uv)
    const I=this.count>65535?Uint32Array.from(this.i):Uint16Array.from(this.i)
    const result={POSITION:P,NORMAL:N,TEXCOORD_0:UV,COLOR_0:new Uint8Array(this.c),_WIND:new Uint8Array(this.wind)}
    if(normalMapped.has(this.material))result.TANGENT=tangentFrames(P,N,UV,I)
    return {material:this.material,attributes:result,indices:I}
  }
}
export class Model{
  constructor(name){this.name=name;this.surfaces={};this.tags={}}
  part(mat){return this.surfaces[mat]??=new Surface(mat)}
  parts(){return Object.values(this.surfaces).filter(s=>s.i.length)}
}

// Fit fluting and taper from the final triangles. Corner angles keep a
// long stem segment from dominating the short rings at its foot. A seam
// has two UVs and one shared direction. Split caps keep their own normals.
function contourNormals(m,start,firstIndex,seams){
  const normals=Array.from({length:m.count-start},()=>point())
  for(const [first,last] of seams)normals[last-start]=normals[first-start]
  const read=j=>point().fromArray(m.p,3*j)
  for(let f=firstIndex;f<m.i.length;f+=3){
    const a=m.i[f],b=m.i[f+1],c=m.i[f+2]
    const ab=read(b).sub(read(a)),ac=read(c).sub(read(a)),bc=read(c).sub(read(b))
    const n=point().crossVectors(ab,ac).normalize()
    normals[a-start].addScaledVector(n,ab.angleTo(ac))
    normals[b-start].addScaledVector(n,Math.PI-ab.angleTo(bc))
    normals[c-start].addScaledVector(n,ac.angleTo(bc))
  }
  for(const n of new Set(normals))if(n.lengthSq()>1e-14)n.normalize()
  for(const [i,n] of normals.entries())if(n.lengthSq()>.99)n.toArray(m.n,3*(start+i))
}

// Give the flared base more facets, then bridge back to the ordinary
// shaft. Each fine edge has one triangle facing its nearest coarse corner.
// One triangle spans the coarse edge. No T-junctions or extra draw.
function reduceRing(m,upper,sides,factor){
  const stride=sides*factor
  const lower=upper-stride-1
  const mid=Math.floor(factor/2)
  for(let i=0;i<sides;i++){
    const a=lower+i*factor,b=upper+i
    for(let k=0;k<factor;k++)m.i.push(a+k,a+k+1,k<mid?b:b+1)
    m.i.push(a+mid,b+1,b)
  }
}

// A circle approximated by a regular polygon deviates most at each edge
// midpoint. Budget that distance in metres. Clamp to the artist's limits,
// and carry a larger radius back through the joint to avoid a pinch.
export function sectionWidths(radii,error,lo,hi){
  if(!(error>0&&Number.isFinite(error)&&Number.isInteger(lo)&&Number.isInteger(hi)&&lo>=3&&hi>=lo))
    throw Error('Expected positive radial error and valid section limits')
  const result=new Array(radii.length)
  let sides=lo
  for(let i=radii.length-1;i>=0;i--){
    const r=radii[i]
    if(!(Number.isFinite(r)&&r>0))throw Error('Missing section radius')
    while(sides<hi&&r*(1-Math.cos(Math.PI/sides))>error)sides++
    result[i]=sides
  }
  return result
}

// Advance the ring with the next angular midpoint. This triangulates
// a strip with any two counts. Both seam vertices stay at 0 and 1 in U.
// Matching counts still use the original quads and index order.
function bridge(m,upper,bottom,top){
  const lower=upper-bottom-1
  let i=0,j=0
  while(i<bottom||j<top){
    const a=lower+i,b=upper+j
    if(i<bottom&&(j===top||(2*i+1)*top<=(2*j+1)*bottom)){
      m.i.push(a,a+1,b)
      i++
    }else{
      m.i.push(a,b+1,b)
      j++
    }
  }
}

// Parallel transport keeps a tube's seam from spinning when the centreline bends.
export function limb(m,path,radii,sides,opt={}){
  const start=m.count,segments=path.length-1
  const firstIndex=m.i.length,seams=opt.contour?[]:null
  const rings=opt.flare?.rings??0,factor=opt.flare?.factor??1
  if(opt.flare&&(!Number.isInteger(rings)||rings<1||rings>segments||!Number.isInteger(factor)||factor<2))
    throw Error('A flared tube needs whole base rings, an integer factor and a final shaft')
  if(opt.pointed&&(opt.cap||opt.flare||opt.contour||segments<1))throw Error('A pointed shoot terminates on its axis')
  const adaptive=opt.radialError!=null
  if(adaptive&&(opt.flare||opt.pointed||radii.length!==path.length))
    throw Error('Adaptive tubes need a radius at each ring')
  const widths=adaptive?sectionWidths(radii,opt.radialError,opt.minSides??3,sides):null
  let axis,run=0
  const repeats=opt.repeats??Math.max(1,Math.round(radii[0]*TAU/(opt.tile||1)))
  for(let i=0;i<=segments;i++){
    const p=path[i],t=i/segments
    const width=widths?widths[i]:i<rings?sides*factor:sides,first=m.count
    const resize=i>0&&widths&&widths[i-1]!==width
    if(seams)seams.push([first,first+width])
    if(i){
      const segment=p.distanceTo(path[i-1])
      if(opt.taperUV){
        // Keep the seam on a whole repeat. As a limb narrows, compress
        // the distance between vertical repeats to match its circumference.
        // Tapered bands share a geometric mean to balance both ends.
        const rim=adaptive?
          2*Math.sqrt(widths[i-1]*Math.sin(Math.PI/widths[i-1])*width*Math.sin(Math.PI/width)*radii[i]*radii[i-1]):
          2*sides*Math.sin(Math.PI/sides)*Math.sqrt(radii[i]*radii[i-1])
        const ideal=Math.hypot(segment,radii[i]-radii[i-1])*repeats/Math.max(1.e-7,rim)
        const tile=opt.tile||1
        run+=tile*clamp(segment/tile,ideal*.71,ideal*1.41)
      }else run+=segment
    }
    const before=Math.max(0,i-1),after=Math.min(segments,i+1)
    const tangent=path[after].clone().sub(path[before])
    const slope=(radii[before]-radii[after])/Math.max(.0001,tangent.length())
    tangent.normalize()
    if(!axis)axis=Math.abs(tangent.y)>.94?point(1,0,0):UP.clone()
    axis.addScaledVector(tangent,-axis.dot(tangent)).normalize()
    const other=point().crossVectors(tangent,axis)
    const color=typeof opt.color==='function'?opt.color(t,p,i):opt.color??white
    const wind=opt.wind?opt.wind(t,p,i):still
    if(opt.pointed&&i===segments){
      // A subpixel terminal ring can collapse to one vertex. Keep the
      // endpoint, weight and phase. Carry the last surviving ring's UV
      // density to the apex so the remaining bark still has physical scale.
      const last=first-width-1
      const rim=2*width*Math.sin(Math.PI/width)*radii[i-1]
      const extent=Math.hypot(path[i-1].distanceTo(p),radii[i-1])
      const v=m.uv[2*last+1]-extent*repeats/rim
      const tip=m.vertex(p,tangent,(opt.u||0)+.5*repeats,v,color,wind)
      for(let k=0;k<width;k++)m.i.push(last+k,last+k+1,tip)
      continue
    }
    for(let k=0;k<=width;k++){
      const a=(k%width)/width*TAU
      const dir=axis.clone().multiplyScalar(Math.cos(a)).addScaledVector(other,Math.sin(a))
      const q=plus(p,dir,radii[i]*(opt.flute?opt.flute(t,dir,a,i,width):1))
      if(opt.move)opt.move(q,i,k%width,a)
      const normal=plus(dir,tangent,slope).normalize()
      const local=opt.shade?scale(color,opt.shade(q,dir,t)):color
      m.vertex(q,normal,k/width*repeats+(opt.u||0),-run/(opt.tile||1)+(opt.v||0),local,wind)
      if(i&&k&&i!==rings&&!resize){
        const b=m.count-1
        m.quad(b-width-2,b-width-1,b,b-1)
      }
    }
    if(resize)bridge(m,first,widths[i-1],width)
    if(i&&i===rings)reduceRing(m,first,sides,factor)
  }
  if(seams)contourNormals(m,start,firstIndex,seams)
  if(opt.cap){
    // Cap UVs need area even when the last tube ring has constant V.
    // Split only normals and UVs. Copy the exact position and wind bytes.
    const endWidth=widths?.at(-1)??sides,last=m.count-endWidth-1
    function close(first,idx,toward,sides){
      const normal=path[idx].clone().sub(path[toward]).normalize()
      const base=m.count
      for(let j=0;j<sides;j++){
        const a=TAU*j/sides,k=first+j
        const color=[0,1,2].map(n=>m.c[k*4+n]/255),wind=[0,1,2,3].map(n=>m.wind[k*4+n]/255)
        m.vertex(point().fromArray(m.p,3*k),normal,.5+.483*Math.cos(a),.5+.483*Math.sin(a),color,wind)
      }
      if(opt.pith){
        // A fluted outline can be concave. Joining every rim edge to its
        // centre avoids reversed triangles across the indentations.
        const color=[0,1,2].map(n=>m.c[first*4+n]/255),wind=[0,1,2,3].map(n=>m.wind[first*4+n]/255)
        const p=m.vertex(path[idx],normal,.5,.5,color,wind)
        for(let j=0;j<sides;j++){
          const a=base+j,b=base+(j+1)%sides
          m.i.push(p,idx?a:b,idx?b:a)
        }
      }else for(let j=1;j<sides-1;j++)m.i.push(base,base+j+(idx?0:1),base+j+(idx?1:0))
    }
    close(last,segments,segments-1,endWidth)
    if(opt.cap==='both')close(start,0,1,widths?.[0]??sides*factor)
  }
}

// A bent sheet. Its origin lies at the visible branch base in the alpha image,
// not necessarily the centre of its bottom edge.
export function spray(m,atlas,base,along,across,normal,color,wind,options={}){
  const {arc=0,cup=0,turn=0,flip=1,rows=2,cols=2,tipLight=.22}=options
  const [u0,v0,u1,v1,anchor=.5,end=1]=atlas
  const d=along.clone().normalize(),a=across.clone().normalize()
  const width=across.length(),len=along.length()
  // The implicit anchor in a bent quad must still touch the parent. Subtract
  // the interpolated cross-fold height at the anchor, including coarse cards.
  const simple=options.simpleTip&&cols===2
  const lo=Math.floor(anchor*cols),f=anchor*cols-lo
  const rest=mix((lo/cols-anchor)**2,((lo+1)/cols-anchor)**2,f)
  for(let j=0;j<=rows;j++){
    const y=j/rows
    for(let i=0;i<=cols;i++){
      // A distant spray can lose the centre of its last row, while
      // preserving both corners and the pin on the parent twig.
      if(simple&&j===rows&&i===1)continue
      // Trim the transparent sides in both geometry and UV space. Keep
      // the folded midrib fixed and the two-corner base flat at its pin.
      const edges=options.edges?.[j]
      const u=edges&&i===0?edges[0]:edges&&i===cols?edges[1]:i/cols
      const x=(u-anchor)*flip
      const q=plus(base,along,y)
        .addScaledVector(across,x+turn*y*y)
        .addScaledVector(normal,arc*y*y+(edges&&cols===1?0:simple&&j===rows?cup:cup*(x*x-rest)*4))
      const n=plus(normal,d,-2*y*arc/len).addScaledVector(a,-x*cup*5/width).normalize()
      const shade=(1-tipLight*(1-y))*(.96+.04*(i%2))
      m.vertex(q,n,mix(u0,u1,u),mix(v0,v1,end*(1-y)),scale(color,shade),wind(y,x,q))
      if(i&&j){
        const b=m.count-1
        if(simple&&j===rows){
          const a=b-4
          if(flip>0)m.i.push(a,a+1,b-1, a+1,a+2,b, a+1,b,b-1)
          else m.i.push(a,b-1,a+1, a+1,b,a+2, a+1,b-1,b)
        }else if(flip>0)m.quad(b-cols-2,b-cols-1,b,b-1)
        else m.quad(b-cols-2,b-1,b,b-cols-1)
      }
    }
  }
}
