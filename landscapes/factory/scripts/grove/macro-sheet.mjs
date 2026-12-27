// A target-plane field width remains meaningful for both a tree and a
// centimetre-wide organ. All distances in the camera record are metres.
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {point} from './math.mjs'

export function axes(eye,target){
  const forward=point(...target).sub(point(...eye)).normalize()
  const right=point().crossVectors(forward,point(0,1,0))
  if(right.lengthSq()<1e-5)right.crossVectors(forward,point(1,0,0))
  right.normalize()
  const up=point().crossVectors(right,forward).normalize()
  return {forward,right,up}
}

// For each vertex, solve for the nearest eye that leaves a 6% margin
// on all four sides. The perspective depth matters for an overhanging limb.
function fit(model,center,dir,name){
  const normal=point(...dir).normalize(),mid=point(...center)
  const {right,up}=axes(normal.toArray(),[0,0,0])
  const fov=32,tan=Math.tan(fov*Math.PI/360)
  const delta=point()
  let distance=.02
  for(const {p} of model.parts())for(let i=0;i<p.length;i+=3){
    delta.fromArray(p,i).sub(mid)
    const offset=Math.max(Math.abs(delta.dot(right)),Math.abs(delta.dot(up)))
    distance=Math.max(distance,delta.dot(normal)+Math.max(.012,offset/(.88*tan)))
  }
  return {name,eye:mid.addScaledVector(normal,distance).toArray(),point:center,fov,width:distance*tan*2}
}
export function overviews(model,{center,hi,lo},front='+z'){
  const flat=hi[1]-lo[1]<.35*Math.max(hi[0]-lo[0],hi[2]-lo[2])
  const axis={'+z':[0,1],'-z':[0,-1],'+x':[1,0],'-x':[-1,0]}[front]
  assert(Array.isArray(axis),'Choose a front of +z, -z, +x or -x')
  const [s,c]=axis
  const view=(name,x,y,z)=>fit(model,center,[x*c+z*s,y,z*c-x*s],name)
  return [view('Front',.08,flat?.21:.045,1),view('High angle',.68,flat?1.8:.72,.61),
    view('Reverse',-.85,flat?.48:-.16,-.72)]
}

export function closeup(camera){
  const {point:p,width:w,name,bareWood}=camera
  const a=(camera.yaw??45)*Math.PI/180,b=(camera.pitch??8)*Math.PI/180
  const eye=camera.eye??point(...p).addScaledVector(
    point(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b)),w*1.85).toArray()
  const distance=point(...eye).distanceTo(point(...p))
  const fov=camera.fov??(w?Math.min(85,360/Math.PI*Math.atan(w/(2*distance))):36)
  assert(distance>.008&&Number.isFinite(distance)&&fov>0&&fov<150,'Invalid camera '+name)
  return {name,eye,point:p,fov,width:distance*2*Math.tan(fov*Math.PI/360),bareWood:!!bareWood}
}

// Select a visible surface from real depth samples. For irregular assets a
// bounding-box centre can be empty, especially between leaves and posts.
export function measure(depth,w,h,stats,cam){
  const {eye,point:target,width}=cam
  const {forward,right,up}=axes(eye,target)
  const scale=width/point(...eye).distanceTo(point(...target))/w
  let count=0,edge=0,best=Infinity,hit
  const [u,v]=stats.sample??[.5,.5]
  for(let i=0;i<depth.length;i++){
    if(!Number.isFinite(depth[i]))continue
    const x=i%w,y=Math.floor(i/w)
    count++
    if(!x||!y||x+1===w||y+1===h)edge++
    const score=(x-u*w)**2+(y-v*h)**2
    if(score>=best)continue
    best=score
    hit={x,y,d:depth[i]}
  }
  if(hit){
    const {x,y,d}=hit
    stats.hit=point(...eye).addScaledVector(forward,d)
      .addScaledVector(right,(x+.5-w*.5)*d*scale)
      .addScaledVector(up,(h*.5-y-.5)*d*scale).toArray()
  }
  stats.pixels=count
  stats.edge=edge
}

const xml=s=>String(s).replace(/[\x00-\x1f]/g,' ').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
// Reserve space for run-in measurements even at the smallest panel size.
function fitLabel(text,em){
  let out=''
  for(const c of String(text)){
    em-=/[ .,'ilI/|!t:]/.test(c)?.36:/[a-z0-9-]/.test(c)?.61:/[A-Z]/.test(c)&&!/[MW]/.test(c)?.8:1.04
    if(em<1)return out.trimEnd()+'…'
    out+=c
  }
  return out
}
const format=n=>String(Number(n.toPrecision(3)))
const units=n=>n>=1?format(n)+' m':n>=.1?format(n*100)+' cm':format(n*1000)+' mm'
const local=s=>String(s).replace(/[-_]+/g,' ').replace(/^./,m=>m.toUpperCase())

export async function sheet(panels,views,outFile,size,{title,subtitle,bounds,triangles,measurement}){
  const m=Math.max(7,Math.round(size*.044)),gap=Math.round(m*.58),foot=Math.round(m*2.48)
  const head=Math.round(m*4.4),W=3*size+2*gap+2*m,H=head+2*(size+foot)+gap+m
  const ink='#143432',muted='#4e6563',teal='#0b7169'
  const images=[]
  let svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" font-family="Helvetica,Arial,sans-serif">'
  function label(x,y,s,k,fill,weight=400,anchor='start',spacing=0){
    svg+='<text x="'+x+'" y="'+y+'" font-size="'+(k*m)+'" fill="'+fill+'" font-weight="'+weight+
      '" text-anchor="'+anchor+'" letter-spacing="'+spacing+'">'+xml(s)+'</text>'
  }
  label(m,m*1.35,'GROVE    /    ASSET REVIEW',.67,teal,700,'start',m*.11)
  label(m,m*3.13,fitLabel(title,(W/m-26)/1.32),1.32,ink,700)
  label(W-m,m*1.35,fitLabel(subtitle,(W/m-17)/.72),.72,muted,500,'end')
  const info=measurement??(bounds.hi.map((v,i)=>units(v-bounds.lo[i])).join('  ×  ')+
    '     ·     '+triangles.toLocaleString('en-US')+' triangles')
  label(W-m,m*3.05,info,.81,ink,600,'end')
  for(const [i,input] of panels.entries()){
    const left=m+i%3*(size+gap),top=head+Math.floor(i/3)*(size+foot+gap)
    images.push({input,raw:{width:size,height:size,channels:3},left,top})
    const {name,width,bareWood,caption}=views[i],bottom=top+size+m*1.37
    label(left,bottom,'0'+(i+1),.69,teal,700)
    label(left+1.6*m,bottom,fitLabel(local(name)+(bareWood?' · bare':''),(size/m-7.8)/.78),.78,ink,600)
    label(left+size,bottom,caption??(units(width)+' wide'),.67,muted,400,'end')
    svg+='<path d="M'+left+' '+(top+size+foot-.5)+'h'+size+'" stroke="#b6c4bd"/>'
  }
  images.push({input:Buffer.from(svg+'</svg>'),left:0,top:0})
  await sharp({create:{width:W,height:H,channels:3,background:'#f7f6f0'}})
    .composite(images).removeAlpha().png({compressionLevel:9}).toFile(outFile)
}
