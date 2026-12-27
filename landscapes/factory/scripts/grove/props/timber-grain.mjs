// The long faces share a continuous strip of weathered wood. Give both
// saw cuts the same cross section, so the pith and checks line up.
import {join} from 'node:path'
import {BufferGeometry,Float32BufferAttribute,Vector3} from 'three'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
import {TAU,clamp,noise,ramp} from '../math.mjs'
import {rawImage} from '../materials.mjs'

export async function endGrain(dir){
  const width=192,aa=3,n=width*aa
  const base=Buffer.alloc(3*n*n),normal=Buffer.alloc(base.length),height=new Float32Array(n*n)
  // Latewood is darker, denser and less recessed than the spring growth.
  // Vary the width of successive seasons across the entire ring.
  const checks=[[.61,.17,.42],[2.98,.04,.49],[4.07,.23,.55],[5.87,.31,.52]]
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const u=(x+.5)/n-.396,v=(y+.5)/n-.513
    const a=TAU+Math.atan2(v,u),r=Math.hypot(u,v*1.08)
    const warp=noise(u*8,v*8,150)-.5
    const radius=r*(1+.051*Math.sin(a*3)+.024*Math.sin(a*7))+.024*warp+.004*noise(x*.11,y*.11,71)
    const years=radius*57+noise(radius*23,0,9)*.85
    const ring=years-Math.floor(years)
    const dense=ramp(.43,.88,ring)*(1-ramp(.88,1,ring))
    const pore=noise(x/aa,y/aa,58)-.5
    const ray=Math.sin(a*114+4*warp)+.52*Math.cos(166*a+7*radius)
    let cut=0
    for(const [angle,lo,hi] of checks){
      const offset=angle-a+.062*warp+.012*Math.cos(radius*69)
      const width=r*Math.abs(Math.sin(offset))
      if(Math.cos(offset)>0)cut=Math.max(cut,(1-ramp(.0004,.005,width))*ramp(lo,lo+.064,r)*(1-ramp(hi-.09,hi,r)))
    }
    const i=x+y*n,light=1+.22*warp+.22*pore+.034*ray-(.23+.13*noise(years,0,15))*dense-.57*cut
    for(const [k,tone] of [166,150,133].entries())base[i*3+k]=Math.round(255*clamp(light*tone/255))
    height[i]=.14*dense+.11*pore+.037*ray-.64*cut
  }
  const at=(x,y)=>height[clamp(x,0,n-1)+clamp(y,0,n-1)*n]
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const v=new Vector3(at(x-aa,y)-at(x+aa,y),at(x,y-aa)-at(x,y+aa),1).normalize()
    v.toArray().forEach((a,k)=>{normal[3*(x+y*n)+k]=Math.round(127.5*(1+a))})
  }
  await rawImage(base,n).resize(width,width).png().toFile(join(dir,'cut.png'))
  await rawImage(normal,n).resize(width/2,width/2).png().toFile(join(dir,'cut.normal.png'))
}

// A square silhouette gets wider on the diagonal as detail drops. Keep
// the four flats and match the rounded corner's support at 45 degrees.
// The eight-sided extrusion has 16 side and 12 end triangles.
function chamfer(dim,length,a,b,bevel,emit){
  const u=dim[a]/2,v=dim[b]/2,z=dim[length]/2,d=bevel*(2-Math.SQRT2)
  const corners=[[u,d-v],[u,v-d],[u-d,v],[d-u,v],[-u,v-d],[-u,d-v],[d-u,-v],[u-d,-v]]
  const at=(s,t,h)=>{
    const p=[]
    p[a]=s;p[b]=t;p[length]=h
    return p
  }
  const rim=(i,h)=>at(...corners[i%8],h)
  let along=d-v
  for(let i=0;i<8;i++){
    const [x,y]=corners[i],[s,t]=corners[(i+1)%8]
    const width=Math.hypot(s-x,t-y)
    const normal=at((t-y)/width,(x-s)/width,0)
    for(const [j,h] of [[i,-z],[i+1,-z],[i+1,z],[i,-z],[i+1,z],[i,z]])
      emit(rim(j,h),normal,along+(j-i)*width)
    along+=width
  }
  for(const sign of [-1,1])for(let i=1;i<7;i++)
    for(const j of sign>0?[0,i,i+1]:[0,i+1,i])emit(rim(j,z*sign),at(0,0,sign))
}

// Distances along the four flats and the circular fillets give adjacent
// faces the same UV at every join. Use a whole number of repeats around
// the section. Long grain follows X on rails, Y on piles, Z on treads.
export function sawn(shop,tone,dimensions,center,bevel,segments){
  const {paint,doc,add,r}=shop
  const wood=doc.g.materials[doc.materials.get(tone)].pbrMetallicRoughness.baseColorFactor
  const finish=paint('cut','cut',wood.slice(0,3),.87)
  finish.normalTexture={...doc.texture('cut.normal.png'),scale:.8}
  const radius=bevel
  const length=dimensions.indexOf(Math.max(...dimensions)),a=(length+1)%3,b=(length+2)%3
  const w=dimensions[a]/2-radius,h=dimensions[b]/2-radius
  const circumference=segments?4*(w+h)+TAU*radius:
    2*(dimensions[a]+dimensions[b])-4*bevel*(2-Math.SQRT2)**2
  const turns=Math.max(1,Math.round(circumference/.42)),slant=(r()-.5)*.136
  const offset=r(),start=r(),cutS=.5+(r()-.5)*.136,cutT=.5+(r()-.5)*.136
  const part=()=>({position:[],normal:[],uv:[]})
  const side=part(),end=part()
  function emit(p,n,distance){
    const section=distance===undefined?end:side
    section.position.push(...p)
    section.normal.push(...n)
    if(section===end)end.uv.push(cutS+p[a]*2.48,cutT+p[b]*2.48)
    else side.uv.push(offset+turns*distance/circumference+slant*p[length],start+p[length]*1.85)
  }
  if(!segments)chamfer(dimensions,length,a,b,bevel,emit)
  else{
    const {position,normal}=new RoundedBoxGeometry(...dimensions,segments,bevel).attributes
    for(let i=0;i<position.count;i++){
      const face=Math.floor(i*6/position.count),axis=face>>1,positive=!(face&1)
      const p=position.array.subarray(i*3,i*3+3),n=normal.array.subarray(i*3,i*3+3)
      if(axis===length){
        emit(p,n)
        continue
      }
      let arc=Math.atan2(n[b],n[a])
      if(arc<0&&!(axis===a&&positive))arc+=TAU
      const x=clamp(p[a],-w,w),y=clamp(p[b],-h,h)
      const along=axis===a?(positive?y:w*2+h*2-y):(positive?h+w-x:h*3+w*3+x)
      emit(p,n,along+arc*radius)
    }
  }
  for(const [id,buffers] of [[tone,side],['cut',end]]){
    const geometry=new BufferGeometry()
    for(const [key,data] of Object.entries(buffers))
      geometry.setAttribute(key,new Float32BufferAttribute(data,key==='uv'?2:3))
    add(id,geometry,center)
  }
}
