// Bake world-space mineral grain across a smooth octahedral unwrap. The
// runtime shades one atlas in ordinary glTF tangent space. All LODs share it.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {stone,stoneLayout} from './stone.mjs'
import {stoneTiers} from './stone-tier.mjs'
import {basis} from './basis.mjs'
import {clamp,ramp} from './math.mjs'

const u8=x=>Math.round(clamp(x,0,255))
function filter(tex,size,x,y,out){
  x=(x-Math.floor(x))*size
  y=(y-Math.floor(y))*size
  const i=Math.floor(x),j=Math.floor(y),fx=x-i,fy=y-j
  const a=(i+j*size)*3,b=i+1===size?a-3*(size-1):a+3
  const offset=j+1===size?-3*(size-1)*size:3*size
  for(let l=0;l<3;l++)out[l]=(1-fy)*((1-fx)*tex[a+l]+fx*tex[b+l])+fy*((1-fx)*tex[a+l+offset]+fx*tex[b+l+offset])
}

// Preserve the actual edge colour under filtering and compression. The
// per-island apron is a deliberate part of the layout, not empty texels.
function fillEdge(maps,stride,x,y,side,pad){
  for(let j=0;j<side;j++)for(let i=0;i<side;i++){
    if(i>=pad&&i<side-pad&&j>=pad&&j<side-pad)continue
    const sx=x+clamp(i,pad,side-1-pad),sy=y+clamp(j,pad,side-1-pad)
    const p=(x+i+(j+y)*stride)*3,q=(sx+sy*stride)*3
    for(const bytes of maps)for(let k=0;k<3;k++)bytes[p+k]=bytes[q+k]
  }
}

async function sources(dir,id,res,source){
  function read(s,channel){
    const raw=source?sharp(source[channel],{raw:{width:source.size,height:source.size,channels:3}})
      :sharp(join(dir,id+s+'.jpg')).removeAlpha()
    return raw.resize(res,res).raw().toBuffer()
  }
  return {rgb:await read('','rgb'),normal:await read('.normal','normal'),orm:await read('.orm','orm'),res}
}

function paint(atlas,id,tile,texture,mesh){
  const {size,albedo,normal,orm}=atlas
  const [left,top,weight]=tile
  const m=mesh.parts()[0],data=m.buffers()
  if(m.bedding){
    assert.equal(m.bedding.length,m.count)
    data.attributes.bedding=Float32Array.from(m.bedding.flatMap(v=>[v.bed,v.crack,v.flake,v.band,v.turn]))
  }
  const part=basis(data),layer=part.attributes.bedding
  const {indices,attributes:{POSITION:p,NORMAL:n,TANGENT:t,TEXCOORD_0:uv}}=part
  const edge=size*weight,pad=Math.round(edge*.021)
  const hue=[[.97,.958,.93],[.932,.99,1.054],[.989,.94,.898],[.96,.914,.889],[1.014,.998,.977],[.884,.931,.952],
    [1.,1.,.98],[.973,.972,.923],[1.,1.,1.],[1.04,.986,.93]][id]
  const xz=new Float64Array(3),xy=new Float64Array(3),zy=new Float64Array(3)
  const f=id<6?.58:.78
  let covered=0
  for(let k=0;k<indices.length;k+=3){
    const a=indices[k],b=indices[k+1],c=indices[k+2]
    const x0=uv[2*a]*size,y0=uv[2*a+1]*size
    const x1=uv[2*b]*size,y1=uv[2*b+1]*size,x2=uv[2*c]*size,y2=uv[2*c+1]*size
    const du=x1-x0,dv=y1-y0,su=x2-x0,sv=y2-y0,det=du*sv-dv*su
    assert(Math.abs(det)>1.e-6)
    const xmax=Math.ceil(Math.max(x0,x1,x2)),ymax=Math.ceil(Math.max(y0,y1,y2))
    const xmin=Math.floor(Math.min(x0,x1,x2)),ymin=Math.floor(Math.min(y0,y1,y2))
    const hand=t[4*a+3]
    for(let j=ymin;j<ymax;j++)for(let i=xmin;i<xmax;i++){
      const u=((i+.5-x0)*sv-(j+.5-y0)*su)/det
      const v=((j+.5-y0)*du-(i+.5-x0)*dv)/det
      const w=1-u-v
      if(Math.min(u,v,w)<-1.e-6)continue
      const o=(i+j*size)*3
      if(orm[o]===0)covered++
      const x=w*p[3*a]+u*p[3*b]+v*p[3*c]
      const y=w*p[3*a+1]+u*p[3*b+1]+v*p[3*c+1]
      const z=w*p[3*a+2]+u*p[3*b+2]+v*p[3*c+2]
      let nx=w*n[3*a]+u*n[3*b]+v*n[3*c]
      let ny=w*n[3*a+1]+u*n[3*b+1]+v*n[3*c+1]
      let nz=w*n[3*a+2]+u*n[3*b+2]+v*n[3*c+2]
      const scale=1/Math.sqrt(nx*nx+ny*ny+nz*nz)
      nx*=scale;ny*=scale;nz*=scale
      let tx=w*t[4*a]+u*t[4*b]+v*t[4*c]
      let ty=w*t[4*a+1]+u*t[4*b+1]+v*t[4*c+1]
      let tz=w*t[4*a+2]+u*t[4*b+2]+v*t[4*c+2]
      const d=nx*tx+ny*ty+nz*tz
      tx-=d*nx;ty-=d*ny;tz-=d*nz
      const length=1/Math.max(1.e-8,Math.sqrt(tx*tx+ty*ty+tz*tz))
      tx*=length;ty*=length;tz*=length
      let wx=nx**4,wy=ny**4,wz=nz**4
      const sum=wx+wy+wz
      wx/=sum;wy/=sum;wz/=sum
      const ax=x*f+id*.239,ay=-y*f+id*.147,az=z*f+id*.767
      const grain=(source)=>{
        filter(source,texture.res,ax,az,xz)
        filter(source,texture.res,ax,ay,xy)
        filter(source,texture.res,az,ay,zy)
      }
      const stripe=y*.81+.23*z+.172*x+.074*Math.sin(x*5.2+z*2.7+id)
      const band=Math.sin(stripe*14.+id)+.42*Math.sin(stripe*31+id*.37)
      const high=.27*ramp(.2,.68,y)*ramp(.48,.97,ny)*ramp(.31,1,band)
      const vein=(1-ramp(.003,.019,Math.abs(stripe-.12*Math.sin(id))))*(.48+.38*Math.cos(x*7.4+id))
      grain(texture.rgb)
      // Rounded gravel darkens toward the contact ring. This survives
      // batching even when the target has no material function per rock.
      const deposit=id<6?.68+.32*ramp(-.06,.38,y+.028*band):.812+.188*ramp(-.236,.19,y+.016*band)
      // Inherit geology and erosion from the same analytic sample as the
      // vertex. No separate unwrapping or world-axis stripes on the rock.
      // Let the measured grain break up the edges of a vein or stain.
      const photo=wx*zy[1]+wy*xz[1]+wz*xy[1]
      const mottling=clamp((photo-(id<6?142:109))/54,-1,1)
      let wear=0,stain=0,fault=0,calcite=0
      if(layer){
        const at=k=>w*layer[5*a+k]+u*layer[5*b+k]+v*layer[5*c+k]
        const shear=at(0)+.012*mottling+.011*Math.sin(16*x+id*17+2*y+8*z)
        const crack=at(1),score=at(2),fold=at(3),bend=at(4)
        const salt=ramp(.21,.56,mottling+.28*fold)
        const cut=1-ramp(.004,.029,Math.abs(shear-.128))
        fault=clamp(.65*ramp(.36,.93,crack)+.81*cut*ramp(.04,.44,crack)+.48*ramp(-.08,-.32,bend))
        wear=.21*Math.tanh(4*(bend-.057))+.089*fold+.113*score
        stain=clamp(.68*score+.45*ramp(.15,.43,fold)+.43*ramp(-.19,-.46,bend))
        calcite=(1-ramp(.004,.024,Math.abs(shear+.194-.071*Math.sin(id*8))))*
          (.36+.46*salt)*ramp(-.33,.16,x+.22*z)
      }
      const tone=deposit*((id<6?1.061:1.047)+.041*band+.11*vein+wear-.413*fault+.38*calcite)
      for(let l=0;l<3;l++){
        const rgb=wx*zy[l]+wy*xz[l]+wz*xy[l]
        const moss=l===0?.97:l===1?1.07:.769
        const iron=l===0?.092:l===1?-.033:-.153
        const base=id<6?142:109
        const stone=base+(rgb-base)*(id<6?1.49:1.26)
        albedo[o+l]=u8(stone*hue[l]*tone*(1.+high*(moss-1.)+iron*stain))
      }
      grain(texture.normal)
      // A height gradient follows each projection into object space.
      // Reorient it into this texel's orthonormal Mikk tangent frame.
      const gx=((xy[0]-128)*wz+(xz[0]-128)*wy)*.00754
      const gy=-((xy[1]-128)*wz+(zy[1]-128)*wx)*.00754
      const gz=((xz[1]-128)*wy+(zy[0]-128)*wx)*.00754
      const du0=tx*gx+ty*gy+tz*gz
      const dv0=hand*((ny*tz-nz*ty)*gx+(nz*tx-nx*tz)*gy+(nx*ty-ny*tx)*gz)
      const strength=127/Math.sqrt(1+du0*du0+dv0*dv0)
      normal[o]=u8(128+strength*du0)
      normal[o+1]=u8(128+strength*dv0)
      normal[o+2]=u8(128+strength)
      grain(texture.orm)
      orm[o]=Math.max(1,u8((wx*zy[0]+wy*xz[0]+wz*xy[0])*(1-.38*fault)))
      orm[o+1]=u8(wx*zy[1]+wy*xz[1]+wz*xy[1]+6*band+27*fault-43*calcite-24*wear)
    }
  }
  assert.equal(covered,(edge-pad*2)**2,'Unpainted texel on rock-'+id)
  fillEdge([albedo,normal,orm],size,left*size,top*size,edge,pad)
  return covered
}

// Build the chart in memory so a library can write its lossless maps
// directly. The runtime cooker can still choose its own encoding.
export async function stoneCharts(dir,ids,{gneiss,riverstone}={}){
  const {tiles,side:size}=stoneLayout(ids)
  const create=()=>Buffer.alloc(size*size*3)
  const atlas={albedo:create(),normal:create(),orm:create(),size}
  let painted=0
  const cache={},shapes=new Map()
  for(const id of ids){
    const tile=tiles[id],res=Math.round(tile[2]*size*.62)
    const source=id<6?'gneiss':'riverstone',key=source+res
    if(!cache[key])cache[key]=await sources(dir,source,res,id<6?gneiss:riverstone)
    const specimen=stone(id,0,'riverstone',tile)
    shapes.set(id,stoneTiers(specimen))
    painted+=paint(atlas,id,tile,cache[key],specimen)
  }
  return {atlas,size,tiles,painted,make:(id,level)=>shapes.get(id)[level]}
}

export async function writeStoneMaps(dir,atlas){
  const {size}=atlas
  for(const [suffix,buf,dimension,quality] of [['',atlas.albedo,size,94],['.normal',atlas.normal,size,94],['.orm',atlas.orm,Math.min(512,size/2),90]]){
    await sharp(buf,{raw:{width:size,height:size,channels:3}})
      .resize(dimension,dimension).jpeg({quality,chromaSubsampling:'4:4:4'}).toFile(join(dir,'alluvium'+suffix+'.jpg'))
  }
}

export async function stoneAtlas(dir,ids,mineralSource,gneiss){
  const {atlas,...shapes}=await stoneCharts(dir,ids,{riverstone:mineralSource,gneiss})
  await writeStoneMaps(dir,atlas)
  return shapes
}

