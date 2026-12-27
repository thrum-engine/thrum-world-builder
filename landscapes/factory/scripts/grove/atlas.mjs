import sharp from 'sharp'
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import {Model} from './mesh.mjs'
import {point,scale,clamp,white,mix} from './math.mjs'
import {describe} from './gltf.mjs'
import {bleed,rawImage} from './materials.mjs'
import {coverage} from './leaves.mjs'
import {reduceLevel} from './mips.mjs'
import {maskQuad,taper} from './mask-quad.mjs'

// Work from the actual high-mesh mask. Row ends with a filter margin
// contain every visible texel in the chart. The outer two texels belong
// to the atlas gutter. Fit geometry and UVs together in that same frame.
export function maskRows(depth,w,h,pad=3){
  const rows=[]
  for(let y=0;y<h;y++){
    let left=w,right=-1
    for(let x=0;x<w;x++)if(Number.isFinite(depth[x+y*w])){
      left=Math.min(x,left);right=x
    }
    if(right<left)continue
    for(const v of [y-pad,y+1+pad])rows.push([clamp((h-v-2)/(h-4)),
      clamp((left-pad-2)/(w-4)),clamp((right+1+pad-2)/(w-4))])
  }
  return rows
}

// Each crown triangle has an independent normal, but all four meet
// at the hub. Move its corners towards the hub only along those rays.
// A supporting line enclosing every padded row cannot clip a blade.
// Its intersections with the two diagonals set the fractions to keep.
export function crownFit(rows,k){
  if(!rows.length)return [1,1]
  const points=[]
  for(const [z,l,r] of rows)for(const x of [l,r]){
    const i=2*x-1,j=2*z-1
    points.push(k===0?[-i,j]:k===1?[j,i]:k===2?[i,-j]:[-j,-i])
  }
  let best=[1,1],area=1
  for(let i=-40;i<=40;i++){
    const slope=i/48
    let d=.18
    for(const [radial,side] of points)d=Math.max(d,radial+slope*side)
    const a=(d+1e-6)/(1-slope),b=(d+1e-6)/(1+slope)
    if(a<=1&&b<=1&&a*b<area){area=a*b;best=[a,b]}
  }
  return best
}

// Orthogonal captures of the actual high mesh using a deterministic
// orthographic z-buffer. Store albedo and local variation, never sky or sun.
export async function vista(dir,trees,dim=2048,material='vista',level=3){
  const textures={}
  for(const tree of trees)for(const {material} of tree.parts()){
    const {base}=describe(material)
    if(base&&!textures[base]){
      textures[base]=await sharp(join(dir,base)).ensureAlpha().raw().toBuffer({resolveWithObject:true})
    }
  }
  const stride=dim,output=Buffer.alloc(dim*dim*4)
  const columns=material==='willowfall'||material==='maplefall'||material==='sward'?Math.min(4,trees.length*2):trees.length<4?2*trees.length:8,rows=Math.ceil(trees.length*2/columns),w=Math.floor(dim/columns),h=Math.floor(dim/rows)
  // Every growth habit has a footprint. Reuse the same sheet for a third
  // projection, including the crowns below a cliff or a flying camera.
  const grass=material==='sward'||material==='underleaf'
  const evergreen=material==='vista'&&trees.every(t=>t.name.startsWith('fir-'))
  const cap=grass?Math.floor(h*.38):Math.floor(Math.min(h*.365,w*1.4))
  const models=[]
  const toLinear=Array.from({length:256},(_,i)=>(i/255)**2.2)
  const gamma=f=>Math.round(clamp(f)**(1/2.2)*255)
  for(const [index,tree] of trees.entries()){
    const tier=Array.isArray(level)?level[index]:level
    const proxy=new Model(tree.name.replace(/-0$/,'-'+tier))
    const m=proxy.part(material)
    let height=0
    for(let view=0;view<(cap?3:2);view++){
      const above=view===2,frame=index*2+(above?0:view)
      const x0=frame%columns*w,y0=Math.floor(frame/columns)*h+(above?h-cap:0)
      const tw=above?2*w:w,th=above?cap:h-cap
      const zbuf=new Float32Array(tw*th).fill(-Infinity)
      const axis=view===1?2:0,vertical=above?2:1,depthAxis=above?1:2-axis
      let min=0,max=0,base=0,top=0
      for(const {p} of tree.parts())for(let i=0;i<p.length;i+=3){
        min=Math.min(min,p[i+axis]);max=Math.max(max,p[i+axis])
        base=Math.min(base,p[i+vertical]);top=Math.max(top,p[i+vertical])
      }
      if(!view)height=top
      const dx=(max-min)/(tw-12),dy=(top-base)/(th-12)
      for(const s of tree.parts()){
        const {p,n,c,uv}=s
        const {base:source,emission}=describe(s.material)
        const tex=textures[source],width=tex?.info.width,height=tex?.info.height
        const vertices=Array.from({length:s.count},(_,i)=>[(p[i*3+axis]-min)/dx+6,(top-p[i*3+vertical])/dy+6,p[3*i+depthAxis]])
        for(let i=0;i<s.i.length;i+=3){
          const ia=s.i[i],ib=s.i[i+1],ic=s.i[i+2]
          const [a,b,z]=vertices[ia],[bx,by,bz]=vertices[ib],[cx,cy,cz]=vertices[ic]
          const e=bx-a,f=by-b,g=cx-a,j=cy-b,d=e*j-f*g
          if(Math.abs(d)<.00001)continue
          const endX=Math.ceil(Math.max(a,bx,cx)),endY=Math.ceil(Math.max(b,by,cy))
          for(let y=Math.floor(Math.min(b,by,cy));y<endY;y++){
            for(let x=Math.floor(Math.min(a,bx,cx));x<endX;x++){
              const u=((x+.5-a)*j-(y+.5-b)*g)/d,v=((y+.5-b)*e-(x+.5-a)*f)/d,t=1-u-v
              if(u<0||v<0||t<0)continue
              const depth=z*t+bz*u+cz*v
              if(depth<zbuf[y*tw+x])continue
              let offset=0
              if(tex){
                const U=uv[ia*2]*t+uv[ib*2]*u+uv[ic*2]*v,V=uv[ia*2+1]*t+uv[ib*2+1]*u+uv[ic*2+1]*v
                offset=4*(Math.floor((U-Math.floor(U))*width)+Math.floor((V-Math.floor(V))*height)*width)
                if(tex.data[offset+3]<102)continue
              }
              zbuf[y*tw+x]=depth
              const px=((y+y0)*stride+x+x0)*4
              const shade=(.75+.27*Math.abs(n[ia*3+1]))*(above?(grass?.92:evergreen?.41:.75):.81+.16*(1-y/th))
              for(let k=0;k<3;k++){
                const pigment=(tex?toLinear[tex.data[offset+k]]:1)*c[ia*4+k]/255
                output[px+k]=gamma(pigment*shade+(emission?.[k]||0))
              }
              output[px+3]=255
            }
          }
        }
      }
      const support=evergreen?null:maskRows(zbuf,tw,th)
      if(above){
        // Fit a tilted mantle to the actual high mesh. A horizontal lid
        // creates a bright straight line at eye height. Four triangles let
        // slanting boughs follow their own crown and allow the edges to
        // receive light from the side like the vertical planes.
        const zones=[[],[],[],[],[]]
        for(let v=0;v<th;v++)for(let u=0;u<tw;u++){
          const depth=zbuf[u+v*tw]
          if(!Number.isFinite(depth))continue
          const x=(u+.5)/tw-.5,z=.5-(v+.5)/th
          if(x*x+z*z<.056)zones[4].push(depth/height)
          else zones[Number(x>0)+2*Number(z>0)].push(depth/height)
        }
        const mid=(values,otherwise)=>values.length?values.sort((a,b)=>a-b)[values.length>>1]:otherwise
        const rise=grass||evergreen?clamp(mid(zones[4],.75)*.72,.43,.69):clamp(mid(zones[4],.87)*.91,.54,.91)
        if(material==='sward'){
          // One inclined plane for a grass crown. A least squares plane
          // through the four quadrant heights preserves its overall lean.
          // Keep the hub up without duplicating a vertex per normal.
          const [a,b,c,d]=zones.slice(0,4).map(q=>clamp(mid(q,.36)*.76,.08,rise-.067))
          const xSlope=.265*(b+d-a-c),zSlope=.265*(c+d-a-b)
          const centre=.48*rise+.13*(a+b+c+d)
          const normal=point(-xSlope*height/((tw-4)*dx),1,-zSlope*height/((th-4)*dy)).normalize()
          const k=m.count
          for(const [u,v] of maskQuad(support)){
            const t=centre+xSlope*(u-.5)+zSlope*(v-.5)
            const p=point(min+((tw-4)*u-4)*dx,t*height,base+((th-4)*v-4)*dy)
            m.vertex(p,normal,(x0+2+(tw-4)*u)/dim,(y0+th-2-(th-4)*v)/dim,white,[t,0,0,.5])
          }
          m.quad(k,k+1,k+2,k+3)
          continue
        }
        if(!evergreen){
          // Keep the triangle and shading normal in the same hemisphere
          // from either side. Upright normals on vertical cards go dark
          // from the bank above, precisely where the crown is distinctive.
          const hub=point((min+max)*.5,rise*height,(base+top)*.5)
          const corners=[0,2,3,1].map(q=>{
            const i=q%2,j=q>>1,t=grass?clamp(mid(zones[q],.36)*.76,.08,rise-.067):clamp(mid(zones[q],rise)*.91,rise-.14,rise-.018)
            const p=point(i?max+4*dx:min-4*dx,height*t,j?top+4*dy:base-4*dy)
            return {p,t,u:x0+(i?tw-2:2),v:y0+(j?2:th-2)}
          })
          for(const [k,left] of corners.entries()){
            const right=corners[(k+1)%4]
            const normal=left.p.clone().sub(hub).cross(right.p.clone().sub(hub)).normalize()
            const c=m.vertex(hub,normal,(x0+tw*.5)/dim,(y0+th*.5)/dim,white,[rise,0,0,.5])
            const keep=crownFit(support,k)
            for(const [side,q] of [left,right].entries()){
              const f=keep[side]
              m.vertex(hub.clone().lerp(q.p,f),normal,mix(x0+tw*.5,q.u,f)/dim,
                mix(y0+th*.5,q.v,f)/dim,white,[mix(rise,q.t,f),0,0,.5])
            }
            m.i.push(c,c+1,c+2)
          }
          continue
        }
        const c=m.vertex(point((min+max)*.5,rise*height,(base+top)*.5),point(0,1,0),
          (x0+tw*.5)/dim,(y0+th*.5)/dim,white,[rise,0,0,.5])
        for(let q=0;q<4;q++){
          const i=q%2,j=q>>1
          const t=clamp(mid(zones[q],.36)*.79,.16,rise-.063)
          const p=point(i?max+4*dx:min-4*dx,height*t,j?top+4*dy:base-4*dy)
          const n=point(i?1:-1,.23,j?1:-1).normalize()
          m.vertex(p,n,(x0+(i?tw-2:2))/dim,(y0+(j?2:th-2))/dim,white,[t,0,0,.5])
        }
        const [l,r,z,w]=[1,2,3,4].map(t=>c+t)
        m.i.push(c,l,z,c,z,w,c,w,r,c,r,l)
        continue
      }
      const p=point()
      const trim=support?.length?taper(support,clamp((4*dx-min)/(max-min+8*dx),.03,.97)):null
      if(trim){
        const k=m.count
        const normal=point(view?-1:0,0,view?0:1)
        const pivot=clamp((4*dx-min)/((tw-4)*dx),.03,.97)
        for(const [u,v] of maskQuad([...support,[0,pivot-.025,pivot+.025]],trim)){
          const a=min+((tw-4)*u-4)*dx,b=base+((th-4)*v-4)*dy
          p.set(view?0:a,b,view?a:0)
          m.vertex(p,normal,(x0+2+(tw-4)*u)/dim,(y0+th-2-(th-4)*v)/dim,white,[v,0,0,.5])
        }
        m.quad(k,k+3,k+2,k+1)
        continue
      }
      for(let j=0;j<=1;j++){
        for(let i=0;i<=1;i++){
          const a=i?max+4*dx:min-4*dx
          const b=j?top+4*dy:base-4*dy
          p.set(view?0:a,b,view?a:0)
          // On two-sided cutouts an upward normal turns fully downward
          // when seen from behind. Keep evergreen crowns near horizontal
          // so a crossed pair receives similar skylight on both faces.
          const side=(i?1:-1)*(evergreen?1.26:.18),front=evergreen?1:.41
          const normal=!evergreen?point(view?-1:0,0,view?0:1):
            point(view?-front:side,evergreen?.22:.79,view?side:front).normalize()
          m.vertex(p,normal,(x0+2+(tw-4)*i)/dim,(y0+(j?2:th-2))/dim,white,[j,0,0,.5])
        }
      }
      const b=m.count-4
      m.quad(b,b+1,b+3,b+2)
    }
    // A baked cutout refers to the source by name. Its parent’s geometry
    // measurements would count a second, nonexistent set of branches.
    const {shells,inspect,junctions,bladeFit,posture,clearance,pruning,widthFit,...metadata}=tree.tags
    proxy.tags={...metadata,level:tier,source:tree.name,representation:cap?'crossed cutouts and crown':'crossed cutouts'}
    models.push(proxy)
  }
  await rawImage(bleed(output,dim,5),dim,4).png().toFile(join(dir,material+'.cutout.png'))
  return models
}

// Build the reviewer's mask mip levels once. Coverage correction is bounded
// to avoid turning the final texels of a distant bough into solid rectangles.
export async function maskMips(dir,file){
  const {data,info}=await sharp(join(dir,file)).ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const target=coverage(data),parts=[],levels=[]
  let mw=info.width,mh=info.height,buf=data
  while(mw>1||mh>1){
    const w=Math.max(1,mw>>1),h=Math.max(1,mh>>1)
    const next=reduceLevel(buf,mw,mh,'mask'),hist=new Uint32Array(256)
    for(let i=3;i<next.length;i+=4)hist[next[i]]++
    let count=0,threshold=255
    for(;threshold>0;threshold--){
      if(count+hist[threshold]>=target*w*h)break
      count+=hist[threshold]
    }
    const gain=clamp(128/Math.max(threshold,1),.87,1.67)
    const corrected=Buffer.from(next)
    for(let i=3;i<corrected.length;i+=4)corrected[i]=Math.min(255,Math.round(corrected[i]*gain))
    levels.push({w,h,gain,standard:coverage(next),adjusted:coverage(corrected)})
    parts.push(corrected)
    mw=w;mh=h;buf=next
  }
  writeFileSync(join(dir,file+'.mips'),Buffer.concat(parts))
  return {file,width:info.width,height:info.height,target,levels}
}

