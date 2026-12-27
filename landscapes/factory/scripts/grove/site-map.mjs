import {trailEdge} from './layout.mjs'
// Compact offline evidence for an agent or art review. The visualisation
// consumes the published placements and never seeds the solver.
import sharp from 'sharp'
import {join} from 'node:path'
import {json,fileHash,publish,tools,stamp} from './files.mjs'
import {section} from './survey.mjs'
import {clamp,mix} from './math.mjs'

const ink='#15282c',paper='#f7f4e8'
const colors=['#ffc865','#ef8669','#87d9cd','#bbb1ff','#eb99c9','#adcf68','#96c7ff']
const xml=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const words=s=>s.split('/').at(-1).replace(/[-_]/g,' ').replace(/^./,c=>c.toUpperCase())
const label=(s,n)=>s.length<=n?s:s.slice(0,n-1)+'…'
const m=v=>+v.toFixed(2)

async function atlas(env,index,sites,report,file){
  const [l,t,r,b]=index.bounds,a=r-l,c=b-t
  const side=760,W=1192,H=922,x0=34,z0=110,sx=x0+side+36
  const k=Math.min(side/a,side/c),w=Math.max(1,Math.round(a*k)),h=Math.max(1,Math.round(c*k))
  const left=x0+Math.floor((side-w)/2),top=z0+Math.floor((side-h)/2)
  const X=x=>m(left+(x-l)*k),Y=z=>m(top+(z-t)*k)
  const {world,height,habitat,land}=env
  const elev=new Float32Array(w*h),pixels=Buffer.alloc(w*h*3)
  for(let j=0;j<h;j++)for(let i=0;i<w;i++)elev[j*w+i]=height(l+(i+.5)*a/w,t+(j+.5)*c/h)
  const rise=Math.max(1,Math.round(Math.max(a,c)/64))
  for(let j=0;j<h;j++){
    const z=t+(j+.5)*c/h,row=section(world,z)
    for(let i=0;i<w;i++){
      const n=j*w+i,y=elev[n],x=l+(i+.5)*a/w
      const dx=(elev[n+(i+1<w?1:0)]-elev[n-(i?1:0)])*k*.5
      const dz=(elev[n+(j+1<h?w:0)]-elev[n-(j?w:0)])*k*.5
      const grade=Math.hypot(dx,dz)
      const contour=i&&j&&(Math.floor(elev[n-1]/rise)!==Math.floor(y/rise)||Math.floor(elev[n-w]/rise)!==Math.floor(y/rise))
      const [water,,shade]=habitat(x,z)
      const stone=land?.(x,z)?.bedrock??0
      const river=world.river.enabled!==false&&y<=row.stage
      const trail=trailEdge(world,row,x,z)<0
      const sun=clamp((.69+.38*dx+.39*dz)/Math.hypot(1,grade))
      const light=river?.9- .12*clamp(row.stage-y):(.55+.55*sun)*(contour?.75:1)
      const soil=[133-42*water,139+9*water,98+8*water]
      const tint=river?[48,116,143]:trail?[220,194,137]:soil.map((v,q)=>mix(mix(v,[32,65,58][q],shade),[156,138,122][q],stone))
      for(let q=0;q<3;q++)pixels[n*3+q]=Math.round(tint[q]*light)
    }
  }
  const elements=[]
  const text=(x,y,s,size=16,weight=400,color=ink,anchor='start')=>elements.push(
    '<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+weight+'" text-anchor="'+anchor+'" fill="'+color+'">'+xml(s)+'</text>')
  const circle=(x,y,d,fill,stroke=ink,thick=1.5)=>elements.push(
    '<circle cx="'+x+'" cy="'+y+'" r="'+d+'" stroke="'+stroke+'" stroke-width="'+thick+'" fill="'+fill+'"/>')
  const line=(x,y,x2,y2,stroke=ink,thick=1.5)=>elements.push(
    '<path d="M'+x+' '+y+' L'+x2+' '+y2+'" stroke="'+stroke+'" stroke-width="'+thick+'" />')
  const counts=Object.entries(report.assets).sort(([a],[b])=>a<b?-1:1)
  const palette=new Map(counts.map(([id],i)=>[id,colors[i%colors.length]]))
  const lookup=new Map(sites.map(s=>[s.id,s]))
  const links=sites.filter(s=>s.parent)
  const step=Math.max(1,Math.ceil(sites.length/10000))
  text(x0,37,'G R O V E     /     P L A C E M E N T     S U R V E Y',14,600,'#396265')
  text(x0,83,label(words(index.world)+'   /   '+words(index.id),55),33,700)
  text(W-34,80,m(a)+' × '+m(c)+' m     ·     X →      Z ↓',19,500,'#396265','end')
  elements.push('<defs><clipPath id="frame"><rect x="'+left+'" y="'+top+'" width="'+w+'" height="'+h+'"/></clipPath></defs><g clip-path="url(#frame)">')
  for(let i=0;i<links.length;i+=step){
    const s=links[i],parent=lookup.get(s.parent)
    if(parent)line(X(s.x),Y(s.z),X(parent.x),Y(parent.z),'#f8eab9',1.6)
  }
  for(let i=0;i<sites.length;i+=step){
    const s=sites[i],px=X(s.x),py=Y(s.z)
    const radius=m((s.radius??index.radius)*k)
    const d=Math.max(sites.length>400?2.3:5.2,radius)
    const angle=s.yaw*Math.PI/180
    circle(px,py,d,palette.get(s.asset??index.asset),ink,sites.length>400?.7:2)
    if(sites.length<320){
      const size=d+5
      line(px,py,m(px+size*Math.sin(angle)),m(py-size*Math.cos(angle)),ink,2)
      if(s.pinned)circle(px,py,d+3,'none',paper,2)
    }
  }
  elements.push('</g>')
  text(sx,138,sites.length+' sites',30,700)
  text(sx,168,links.length+' linked to a parent',17,400,'#396265')
  for(const [i,[asset,count]] of counts.slice(0,6).entries()){
    const top=216+33*i
    circle(sx+7,top-5,7,palette.get(asset))
    text(sx+26,top,label(words(asset),24),17,500)
    text(W-37,top,count,18,600,ink,'end')
  }
  if(counts.length>6)text(sx,410,'+ '+(counts.length-6)+' more assets')
  const totals=new Map()
  for(const group of index.layers?Object.values(report.rejected):[report.rejected])
    for(const [id,n] of Object.entries(group))totals.set(id,n+(totals.get(id)??0))
  line(sx,434,W-37,434,'#bbc7bd')
  text(sx,468,'Rejected candidates',21,600)
  const topCauses=[...totals].sort((a,b)=>b[1]-a[1])
  for(const [i,[reason,count]] of topCauses.slice(0,6).entries()){
    const y=506+i*31
    const terms={near:'Parent out of range',occupied:'Obstacle',pin:'Saved site',spacing:'Spacing',water:'Below water'}
    text(sx,y,terms[reason]??words(reason.replace(/[A-Z]/g,c=>' '+c.toLowerCase())),16,500)
    text(W-37,y,count,17,600,ink,'end')
  }
  line(sx,691,W-37,691,'#bbc7bd')
  text(sx,725,'Reading the survey',20,600)
  text(sx,758,'Green marks canopy cover.')
  text(sx,784,'Blue follows the waterline.')
  text(sx,810,'Contours every '+rise+' m. Short lines face')
  text(sx,834,'the selected direction. Pale lines link')
  text(sx,858,'sites to parents inside the map.')
  text(x0,899,'From ['+m(l)+', '+m(t)+'] to ['+m(r)+', '+m(b)+'] m'+(step>1?'   ·   One in '+step+' sites drawn':'')+'    /    Symbols enlarged for legibility',14,400,'#396265')
  text(W-37,899,'Authoring data   ·   No prefabs rendered',14,500,'#396265','end')
  const svg='<svg width="'+W+'" height="'+H+'" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,sans-serif">'+elements.join('')+'</svg>'
  await sharp({create:{width:W,height:H,channels:3,background:paper}})
    .composite([{input:pixels,raw:{width:w,height:h,channels:3},left,top},{input:Buffer.from(svg),left:0,top:0}]).png().toFile(file)
}

export async function siteMap(out,getEnv,report){
  const index=json(join(out,'index.json'))
  const key=stamp([report.key,fileHash(join(tools,'site-map.mjs')),sharp.versions,process.platform])
  const dir=join(out,'review',key)
  await publish(dir,async path=>{
    const sites=index.cells.flatMap(c=>json(join(out,c.file)))
    const file=join(path,'sites.png')
    await atlas(getEnv(),index,sites,report,file)
    return {key,files:{'sites.png':fileHash(file)}}
  })
  return join(dir,'sites.png')
}
