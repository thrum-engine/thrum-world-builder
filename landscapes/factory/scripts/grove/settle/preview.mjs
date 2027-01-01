// One inspection sheet, using the shipped GLB materials and the same CPU
// camera as the asset inspector. The plan view exposes otherwise hidden feet.
import sharp from 'sharp'
import {Vector3} from 'three'
import {deckCorners} from '../../world/deck.mjs'
import {renderView} from '../macro-inspect.mjs'
import {axes} from '../macro-sheet.mjs'
import {studioPart} from '../prop-studio.mjs'
import {corners} from './site.mjs'

function backdrop(surface,frame){
  const p=[]
  for(const t of surface.bed(frame))for(const [x,z] of t.points){
    p.push(x,t.y+t.A*(x-t.x)+t.B*(z-t.z),z)
  }
  const count=p.length/3,indices=Array.from({length:count},(_,i)=>i)
  const shade=(buf,offset,eye,i,j,k,a,b,c)=>{
    const x=p[3*i]*a+p[3*j]*b+p[3*k]*c
    const z=p[3*i+2]*a+p[3*j+2]*b+p[3*k+2]*c
    const grid=Math.abs(Math.round(x)-x)<.004||Math.abs(Math.round(z)-z)<.004
    buf.set(grid?[139,159,165]:[184,198,200],offset)
  }
  return {paint:{},p,i:indices,count,shade}
}

async function perspective({bodies,surfaces},width,height){
  if(!bodies.length)return
  const parts=[],textures={}
  for(const {model,at,yaw} of [...bodies,...surfaces]){
    if(!model)continue
    for(const [name,map] of model.maps)if(!textures[name]){
      const {data,info}=await sharp(map.data).ensureAlpha().raw().toBuffer({resolveWithObject:true})
      textures[name]={data,w:info.width,h:info.height}
    }
    const a=yaw*Math.PI/180,c=Math.cos(a),s=Math.sin(a)
    const apply=(raw,[x,y,z],[dx,dy,dz])=>{
      const data=raw.slice()
      for(let i=0;i<raw.length;i+=3){
        const u=raw[i]+x,v=raw[i+2]+z
        data[i]=dx+c*u+s*v
        data[i+1]=dy+raw[i+1]+y
        data[i+2]=dz-s*u+c*v
      }
      return data
    }
    for(const part of model.geometry){
      const a=part.attributes
      const attributes={...a,POSITION:apply(a.POSITION,model.pivot,at),NORMAL:apply(a.NORMAL,[0,0,0],[0,0,0])}
      parts.push(studioPart({...part,attributes},model,textures))
    }
  }
  const points=bodies.flatMap(b=>corners(b.frame).flatMap(([x,z])=>
    [b.at[1],b.at[1]+b.model.size[1]].map(y=>new Vector3(x,y,z))))
  const mid=points.reduce((v,p)=>v.add(p),new Vector3()).divideScalar(points.length)
  for(const surface of surfaces)if(!surface.model){
    const extent=Math.max(2,...points.map(p=>p.distanceTo(mid)))+2
    parts.push(backdrop(surface,{x:mid.x,z:mid.z,c:1,s:0,w:extent,d:extent}))
  }
  const view=new Vector3(.49,.54,1).normalize()
  const {right,up}=axes(view.toArray(),[0,0,0])
  let distance=.1
  for(const p of points){
    const d=p.clone().sub(mid)
    distance=Math.max(distance,d.dot(view)+4.2*Math.max(Math.abs(d.dot(right))*height/width,Math.abs(d.dot(up))))
  }
  const eye=mid.clone().addScaledVector(view,distance)
  const frame=renderView({parts:()=>parts},textures,eye.toArray(),mid.toArray(),34,width*2,height*2,{bg:[225,229,224]})
  return sharp(frame,{raw:{width:width*2,height:height*2,channels:3}}).resize(width,height).png().toBuffer()
}

const ink='#193447',aqua='#057e72',red='#bc4438',muted='#587081'
const esc=value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const text=(x,y,label,size=16,fill=ink,weight=400)=>
  `<text x="${x}" y="${y}" font-size="${size}" fill="${fill}" font-weight="${weight}">${esc(label)}</text>`

function planView(plan,{surfaces,bodies,report}){
  const targets=report.errors.filter(e=>e.at)
  const points=bodies.flatMap(b=>corners(b.frame)).concat(targets.map(e=>e.at))
  if(!points.length)return text(650,274,'Resolve the support references first.',18,red,600)
  const range=index=>{
    const values=points.map(p=>p[index])
    return [Math.min(...values),Math.max(...values)]
  }
  const [x0,x1]=range(0),[z0,z1]=range(1)
  const scale=Math.min(506/(x1-x0+.62),333/(z1-z0+.92))
  const map=([x,z])=>[926+(x-(x0+x1)/2)*scale,294+(z-(z0+z1)/2)*scale]
  const pts=rows=>rows.map(p=>map(p).join(',')).join(' ')
  const rect=(points,color,fill)=>`<polygon points="${pts(points)}" fill="${fill}" stroke="${color}" stroke-width="1.7"/>`
  const svg=['<clipPath id="frame"><rect x="650" y="106" width="552" height="372"/></clipPath>',
    '<g clip-path="url(#frame)"><rect x="650" y="106" width="552" height="372" fill="#e0e8e8"/>']
  for(const s of surfaces){
    if(s.frame)svg.push(rect(corners(s.frame),muted,'#fff'))
    for(const r of s.survey?.runs??[])for(let i=0;i<r.count;i++)
      svg.push(rect(deckCorners(r,i/r.count,(i+1)/r.count),'#c3cdce','#fff'))
  }
  for(const lane of plan.lanes??[]){
    const line=pts(lane.points)
    svg.push(`<polyline points="${line}" stroke="#c6e8df" stroke-width="${lane.width_m*scale}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`,
      `<polyline points="${line}" stroke="${aqua}" stroke-width="2" fill="none" stroke-dasharray="6 6"/>`)
  }
  const labels=[]
  bodies.forEach(({frame,rim},i)=>{
    svg.push(rect(corners(frame),ink,'#f3d09e'),rect(rim,aqua,'#fff4db'))
    const [x,y]=map([frame.x,frame.z])
    const label=labels.find(l=>Math.hypot(l.x-x,l.y-y)<24)
    if(label)label.ids.push(i+1)
    else labels.push({x,y,ids:[i+1]})
  })
  for(const {x,y,ids} of labels){
    const label=ids.join('+')
    svg.push(`<rect x="${x-13}" y="${y-13}" width="${Math.max(26,label.length*10+12)}" height="26" rx="10" fill="${ink}"/>`,
      text(x-6,y+5,label,14,'white',600))
  }
  for(const {at} of targets){
    const [x,y]=map(at)
    svg.push(`<path d="M${x-12} ${y-12}l24 24m0 -24l-24 24" fill="none" stroke="${red}" stroke-width="4"/>`)
  }
  const unit=scale>170?.25:scale<36?2:1
  svg.push(`<path d="M670 451v9h${scale*unit}v-9" fill="none" stroke="${ink}" stroke-width="2"/>`,
    text(670,446,unit+' m',14,ink,600),'</g>')
  return svg.join('')
}

export async function sheet(plan,result){
  const {report:{ok,site,contacts,errors}}=result
  const rows=[...contacts,...errors]
  const height=608+28*rows.length
  const photo=await perspective(result,588,372)
  const svg=[
    `<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="${height}" font-family="Helvetica, sans-serif">`,
    '<rect width="100%" height="100%" fill="#f3f5f2"/>',
    text(38,51,'Load contacts',31,ink,700),
    text(655,48,site?.world??'Measured support',21,ink,600),
    text(1018,49,ok?'SUPPORTED':'CHECK LAYOUT',20,ok?aqua:red,700),
    text(38,87,'01    Rest pose',17,muted,600),text(650,87,'02    Bearing polygons and reserved paths',17,muted,600),
    planView(plan,result),text(38,520,'Load',16,muted,600),text(310,520,'Supported by',16,muted,600),
    text(540,520,'Elevation',16,muted,600),text(727,520,'Stable margin',16,muted,600),
    text(909,520,'Search offset',16,muted,600),text(1060,520,'Surge depth',16,muted,600)
  ]
  if(!photo)svg.push(text(38,244,'No supported poses',21,red,600),text(38,279,'Check the support and clearance diagnostics.',17,muted))
  rows.forEach((row,i)=>{
    const y=551+28*i
    svg.push(text(38,y,(row.code?'×':i+1)+'   '+row.id,16,row.code?red:ink,600),text(310,y,row.on))
    if(row.code)svg.push(text(540,y,row.code.replaceAll('_',' ').toLowerCase()+'   '+(row.other??row.stage??''),16,red,600))
    else svg.push(text(540,y,row.at[1].toFixed(4)+' m'),text(727,y,(row.margin_m*1000).toFixed(1)+' mm'),
      text(909,y,(row.move_m*1000).toFixed(1)+' mm'))
    const depth=row.depth_m??row.water_over_base_m?.surge
    svg.push(text(1060,y,depth===undefined?'—':depth.toFixed(3)+' m',16,depth?red:muted))
  })
  svg.push(text(38,height-23,'Local gravity 9.81 m/s²     •     Upright loads     •     +X right, +Z down in plan     •     Clearance checks include the full envelope',15,muted),'</svg>')
  const image=sharp(Buffer.from(svg.join('')))
  if(photo)image.composite([{input:photo,left:38,top:106}])
  return image.png().toBuffer()
}
