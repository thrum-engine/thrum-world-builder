// A field guide made from the same soil survey and packed trees as the game.
// No camera, authored trail or sampling station can affect the solver.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import sharp from 'sharp'
import {json,save} from './files.mjs'
import {clamp,mix,rounded} from './math.mjs'
import {section,sample} from './survey.mjs'
import {decode} from './stream.mjs'
import {openLand} from './land.mjs'
import {rooting} from './rooting.mjs'

const m=n=>rounded(n,2)
const xml=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const blend=(a,b,t)=>a.map((v,k)=>mix(v,b[k],clamp(t)))
function tint(bytes,k,colour,lum){
  for(let i=0;i<3;i++)bytes[3*k+i]=Math.round(clamp(colour[i]*lum,0,255))
}

export function evidenceAt(ground,probe){
  return (x,z)=>{
    const dx=ground(x+.5,z)-ground(x-.5,z),dz=ground(x,z+.5)-ground(x,z-.5)
    const grade=Math.hypot(dx,dz)
    const site=probe(x,z,grade)
    const light=clamp((1+.68*dx+.47*dz)/Math.hypot(1,dx,dz),-.65,1.35)
    return {site,light}
  }
}

function forest(area,names,registry,protectedIds,inside,test){
  const ids=json(join(area,'placement-ids.json')),data=readFileSync(join(area,'placements.bin'))
  const rows=decode(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength),names)
  const trees=[]
  for(const [i,p] of rows.entries()){
    if(!inside(p))continue
    const e=registry[p.asset]
    if(!e?.canopy)continue
    const {x,z,scale:[sx,sy]}=p,{site:s}=test(x,z)
    const height=e.height*Math.max(sx,sy),id=ids[i]
    trees.push({id,x:rounded(x,5),z:rounded(z,5),asset:p.asset,height:m(height),limit:m(s.limit),limitedBy:s.limiting,
      footprintM:m(s.radius),connectedM2:m(s.room.area),soilDepthM:m(s.centre.soilDepth),held:protectedIds.has(id),
      rock:s.rock?.id,gapM:s.rock&&m(s.rock.distance)})
  }
  return trees.sort((a,b)=>a.height-b.height||a.x-b.x||a.z-b.z)
}

// A bounded cost even on a world survey. Near a bank use a local crop to
// see sub-metre transitions, then query a point using the original survey.
export async function drawHistory(dir,area,kit,scene,bounds){
  const {name,world,ground:{land,formation},canopy,stream}=scene
  assert(formation&&land,'Build this world with a pre-growth soil survey first')
  const [l,t,r,b]=bounds,w=r-l,h=b-t,inside=({x,z})=>x>=l&&x<r&&z>=t&&z<b
  const rocks=json(join(area,land.footprints))
  const field=openLand(area,land,readFileSync(join(area,land.file)),rocks)
  const bytes=readFileSync(join(area,'heights.f32'))
  const {grid:{width,length,step}}=world
  const data={h:new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4),nx:width/step+1,nz:length/step+1}
  const ground=(x,z)=>sample(data,world,x,z)
  const test=evidenceAt(ground,rooting(field,canopy))
  const registry=json(join(kit,'registry.json'))
  const trees=forest(area,stream.names,registry,new Set(scene.protected),inside,test)
  const stones=rocks.filter(inside)
  const pitch=Math.max(.083,Math.max(w,h)/252)
  const nx=Math.ceil(w/pitch),nz=Math.ceil(h/pitch)
  const layers=Array.from({length:3},()=>Buffer.alloc(nx*nz*3))
  const max=canopy==='parasol'?34:43
  const summary={world:scene.id,area:scene.region,bounds,grid:[nx,nz],samplingM:[m(w/nx),m(h/nz)],
    footprints:stones.length,canopy,stems:trees.length,tallestM:trees.at(-1)?.height??0,limitedBy:{},
    method:'Estimated height ceiling before planting. Tree markers show packed main canopy heights, independent of the survey grid. Marker radius is symbolic. North is up.'}
  for(const p of trees)summary.limitedBy[p.limitedBy]=(summary.limitedBy[p.limitedBy]??0)+1
  for(let j=0;j<nz;j++){
    const z=t+(j+.5)*h/nz,stage=world.river.enabled===false?-Infinity:section(world,z).stage
    for(let i=0;i<nx;i++){
      const x=l+(i+.5)*w/nx,k=i+nx*j,y=ground(x,z)
      const {site:s,light}=test(x,z)
      const {bedrock,soilDepth}=s.centre
      const water=y<stage?blend([68,151,166],[27,73,104],(stage-y)*.77):null
      const stone=s.rock?.distance<=0
      const base=stone?[49,56,64]:blend([154,142,120],[232,218,190],1-bedrock)
      const elevation=Math.floor(y/3)!==Math.floor(ground(x-w/nx,z-h/nz)/3)
      const grow=s.survival?s.limit/max:0
      const capacity=blend([143,78,56],[224,192,117],grow*2)
      const soil=blend([56,65,57],[87,119,89],soilDepth*.73)
      const dim=stone?.89:1
      tint(layers[0],k,water??base,(.58+.47*light)*(elevation?.86:1))
      tint(layers[1],k,water??(stone?base:blend(capacity,[51,137,110],grow*2-1)),.86+.15*light)
      tint(layers[2],k,water??(stone?base:soil),(.72+.34*light)*dim)
    }
  }
  const image=join(dir,'history.png'),details=join(dir,'history.json')
  save(details,{...summary,trees})
  await compose(image,name,summary,layers,trees,stones,max)
  return {...summary,image,details}
}

async function compose(file,title,summary,layers,trees,stones,max){
  const {bounds:[l,t,r,b],grid:[nx,nz]}=summary
  const gap=26,margin=40,side=500,top=185
  const scale=Math.min(side/(r-l),594/(b-t))
  const w=Math.max(1,Math.round(scale*(r-l))),h=Math.max(1,Math.round(scale*(b-t)))
  const W=2*margin+3*side+2*gap,H=top+h+156,landmarks=[]
  const ink='#1c3531',ochre='#a85339',paper='#faf6eb'
  const maps=[]
  const text=(x,y,s,size=18,colour=ink,weight=450,align='start')=>landmarks.push('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+colour+'" font-weight="'+weight+'" text-anchor="'+align+'">'+xml(s)+'</text>')
  const line=(x,y,xx,yy,col=ink,stroke=1)=>landmarks.push('<path d="M'+x+' '+y+' L'+xx+' '+yy+'" stroke="'+col+'" stroke-width="'+stroke+'"/>')
  text(margin,43,'GROVE    /    LANDSCAPE STUDY',17,ochre,650)
  const titleLine=String(title||summary.world)
  text(margin,98,(titleLine.length>32?titleLine.slice(0,31)+'…':titleLine)+'    /    From stone to canopy',titleLine.length>17?32:40,ink,650)
  text(W-margin,45,m(r-l)+' × '+m(b-t)+' m     ·     North ↑',19,ink,600,'end')
  text(W-margin,90,'X   '+m(l)+' to '+m(r)+'     /     Z   '+m(t)+' to '+m(b),18,ink,450,'end')
  line(margin,119,W-margin,119,'#a4b4a8')
  const names=['Rock and relief','Room to grow','Established canopy']
  const notes=['Dark marks show older rock footprints.','Estimated ceiling before competition.','Larger circles mark taller trees.']
  for(let i=0;i<3;i++){
    const x=margin+i*(side+gap),left=x+Math.floor((side-w)/2)
    const map=await sharp(layers[i],{raw:{width:nx,height:nz,channels:3}})
      .resize(Math.max(1,w),h,{fit:'fill',kernel:'linear'}).png().toBuffer()
    maps.push({input:map,left,top})
    text(x,162,'0'+(i+1),22,ochre,700)
    text(x+45,162,names[i],24,ink,600)
    const baseline=top+h+31
    text(x,baseline,notes[i],18)
    const place=(p,rad,fill,alpha,stroke='none')=>{
      const dx=m((p.x-l)*scale),dz=m((p.z-t)*scale)
      landmarks.push('<circle cx="'+(left+dx)+'" cy="'+(top+dz)+'" r="'+m(rad)+'" fill="'+fill+'" fill-opacity="'+alpha+'" stroke="'+stroke+'" stroke-width="1"/>')
    }
    const clip='view'+i
    landmarks.push('<clipPath id="'+clip+'"><rect x="'+left+'" y="'+top+'" width="'+w+'" height="'+h+'"/></clipPath><g clip-path="url(#'+clip+')">')
    if(i===2)for(const p of trees){
      const size=clamp(scale*(.19+1.5*p.height/max),1.1,18)
      place(p,size,p.held?'#ffb74e':'#cfe493',.83,size>2?'#234131':'none')
      if(size>4)place(p,1.6,'#233d33',1)
    }
    if(i===0)for(const p of stones)place(p,Math.max(.5,scale*p.radius),'#333d43',.92)
    landmarks.push('</g>')
    if(i===0)text(x,baseline+30,summary.footprints.toLocaleString('en-US')+' footprints    /    Blue marks water',17,ink,600)
    if(i===1){
      for(const [j,label] of ['Bare',m(max*.5)+' m',max+' m'].entries()){
        const xx=x+j*141
        landmarks.push('<rect x="'+xx+'" y="'+(baseline+14)+'" width="21" height="16" fill="'+['#914e38','#e0c075','#33896e'][j]+'"/>')
        text(xx+29,baseline+29,label,17,ink,600)
      }
    }
    if(i===2)text(x,baseline+30,summary.stems+' '+summary.canopy+' stems    /    Tallest '+summary.tallestM+' m',17,ink,600)
  }
  line(margin,H-67,W-margin,H-67,'#a4b4a8')
  text(margin,H-28,'Authoring model   /   Same extent in all panels. Tree symbols show the primary canopy only.'+(trees.some(q=>q.held)?' Gold marks a saved tree.':''),17)
  text(W-margin,H-28,'Grove   ·   field --history',17,ochre,600,'end')
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" font-family="Helvetica Neue, sans-serif">'+landmarks.join('')+'</svg>'
  await sharp({create:{width:W,height:H,channels:3,background:paper}}).composite([...maps,{input:Buffer.from(svg),left:0,top:0}]).png().toFile(file)
}

