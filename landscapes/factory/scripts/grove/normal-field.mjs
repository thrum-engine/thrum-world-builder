// The same silhouette can be lit very differently. Resolve the closest
// surface at a subset of outline samples, then compare its interpolated
// normals, including the back of a two-sided leaf. Keep two depth buffers
// per build, independent of the number of views or prototypes.
const fraction=(count,total)=>total?Number((count/total).toFixed(5)):null
export function normalField(){
  const field={
    begin(size,[x,y,z]){
      const width=Math.ceil(size/2),n=width*width
      if(field.width!==width){
        field.width=width
        field.depth=new Float64Array(n)
        field.normal=new Float32Array(3*n)
      }
      field.depth.fill(-Infinity)
      field.x=x;field.y=y;field.z=z
    },
    hit(part,col,row,a,b,c,u,v,w,front){
      const i=(row>>1)*field.width+(col>>1)
      const {POSITION:p,NORMAL:n}=part.attributes
      const {x,y,z,depth,normal}=field
      a*=3;b*=3;c*=3
      const d=x*(p[a]*u+p[b]*v+p[c]*w)+y*(p[a+1]*u+p[b+1]*v+p[c+1]*w)+z*(p[a+2]*u+p[b+2]*v+p[c+2]*w)
      if(d<=depth[i])return
      depth[i]=d
      const nx=n[a]*u+n[b]*v+n[c]*w,ny=n[a+1]*u+n[b+1]*v+n[c+1]*w,nz=n[a+2]*u+n[b+2]*v+n[c+2]*w
      const scale=(front?1:-1)/(Math.sqrt(nx*nx+ny*ny+nz*nz)||1)
      normal[3*i]=nx*scale;normal[3*i+1]=ny*scale;normal[3*i+2]=nz*scale
    }
  }
  return field
}

export function inspectNormals(now,before){
  const {depth,normal:a,x,y,z}=now
  let visible=0,reversed=0,common=0,rotated=0
  for(let i=0,k=0;i<depth.length;i++,k+=3){
    if(depth[i]===-Infinity)continue
    visible++
    // A little tolerance around grazing incidence. This is a geometric
    // risk measure, independent of the chosen material or lighting.
    if(a[k]*x+a[k+1]*y+a[k+2]*z<-.05)reversed++
    if(!before||before.depth[i]===-Infinity)continue
    common++
    const b=before.normal
    if(a[k]*b[k]+a[k+1]*b[k+1]+a[k+2]*b[k+2]<.8660254037844386)rotated++
  }
  return {visible,reversed,common,rotated}
}

export function normalTotals(views){
  let visible=0,reversed=0,common=0,rotated=0,worst=null
  for(const {angle,normals:q} of views){
    if(!q)continue
    visible+=q.visible;reversed+=q.reversed;common+=q.common;rotated+=q.rotated
    if(!worst||q.reversed>worst.reversed)worst={angle,reversed:q.reversed,visible:q.visible}
  }
  if(!worst)return null
  return {visible,reversed,common,rotated,away:fraction(reversed,visible),jump:fraction(rotated,common),worst}
}

