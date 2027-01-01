// The same physical scales, world extent and camera are used in each
// case. Colour saturation may clamp here. The .f32 products never do.
import sharp from 'sharp'
import {stages} from './flood-assess.mjs'

const ink='#193733',muted='#546e64',danger='#a53621',paper='#f7f6ec'
const font='Helvetica,Arial,sans-serif'
const clip=(s,n)=>s.length<=n?s:s.slice(0,n-1)+'…'
const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const list=rows=>[...new Set(rows.map(i=>i.id))].join(', ')||'none'
const fmt=n=>n.toFixed(2)
const rgb={
  cut:[172,54,24],fill:[17,118,98],wrack:[230,128,26],wet:[16,89,116],
  shallow:[111,191,194],deep:[14,57,79],neutral:[218,219,199],plain:[235,232,212]
}
const value=(n,scale=1)=>Math.sqrt(Math.min(1,Math.max(0,n/scale)))
const label=(x,y,s,size=16,bold=400,fill=ink,anchor='start')=>
  '<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+bold+'" fill="'+fill+
  '" text-anchor="'+anchor+'">'+escape(s)+'</text>'
const rule=(x,y,x2)=>'<path d="M'+x+' '+y+'H'+x2+'" stroke="#b5bfaa"/>'
const circle=(x,y,r,c)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="white" stroke-width="2"/>'
const pin=(x,y)=>'<path d="M'+(x-5)+' '+(y-5)+'l10 10m0 -10l-10 10" stroke="white" stroke-width="6"/>'+
  '<path d="M'+(x-5)+' '+(y-5)+'l10 10m0 -10l-10 10" stroke="'+danger+'" stroke-width="3"/>'

export {sheet,heading,label,rule,circle,pin,clip,fmt,ink,muted,danger}

export function painter(data,delta,season){
  const {h,nx,nz,rows,fields:f,hydrologyReport:{controls:c}}=data
  function panel(mode,side){
    const scale=side/Math.max(nx,nz)
    const w=Math.round(nx*scale),height=Math.round(nz*scale)
    const input=Buffer.alloc(3*w*height)
    for(let v=0,k=0;v<height;v++)for(let u=0;u<w;u++){
      const i=Math.floor((u+.5)*nx/w),j=Math.floor((v+.5)*nz/height),p=i+nx*j
      const dx=h[p+(i===nx-1?0:1)]-h[p-(i?1:0)],dz=h[p+(j===nz-1?0:nx)]-h[p-(j?nx:0)]
      const shade=Math.max(-48,Math.min(25,(dx+dz)*17))
      const base=c.kind==='river'?rows[j].stage:0
      let a=rgb.plain,b=rgb.neutral,t=0
      if(season){
        if(season.depth[p]<=0)t=.66
        else if(mode==='depth'){
          a=rgb.shallow;b=rgb.deep;t=value(season.depth[p],2)
        }else if(mode==='backwater'){
          a=[224,223,236];b=[90,45,129];t=value(season.backwater[p],1.5)
        }else{
          a=[191,221,185];b=[4,87,73];t=value(Math.hypot(season.flowX[p],season.flowZ[p]),2.5)
        }
      }else if(mode==='change'||mode==='banks'){
        const dy=mode==='change'?delta[p]:f.accretion[p]-f.scour[p]
        b=dy<0?rgb.cut:rgb.fill;t=value(Math.abs(dy),.20)
      }else if(mode==='scour'||mode==='accretion'){
        b=mode==='scour'?rgb.cut:rgb.fill;t=value(f[mode][p],.20)
      }else if(mode==='drift'){
        a=rgb.neutral;b=rgb.wrack;t=value(f.drift[p])
      }else if(mode==='wet'){
        b=rgb.wet;t=f.wet_fraction[p]
      }else{
        const level=base+c[mode]
        if(f.flood_threshold[p]<=level+1e-6&&h[p]<=level+1e-6){
          a=rgb.shallow;b=rgb.deep;t=value(level-h[p],2)
        }else t=.66
      }
      for(let n=0;n<3;n++)input[k++]=Math.max(0,Math.min(255,Math.round(a[n]+(b[n]-a[n])*t+shade*(1-t))))
    }
    return {input,raw:{width:w,height,channels:3}}
  }
  return panel
}

function sheet(width,height){
  const layers=[]
  let svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+width+'" height="'+height+'" font-family="'+font+'">'
  const text=(...lines)=>{svg+=lines.join('')}
  function map(image,x,y,side,{origin:[x0,z0],nx,nz,step=1},world,row,mode){
    const {raw:{width:w,height:h}}=image
    const left=x+Math.floor((side-w)/2),top=y+Math.floor((side-h)/2)
    layers.push({...image,left,top})
    const at=([u,v])=>[left+((u-x0)/step+.5)*w/nx,top+((v-z0)/step+.5)*h/nz]
    text('<rect x="'+(left-.5)+'" y="'+(top-.5)+'" width="'+(w+1)+'" height="'+(h+1)+'" fill="none" stroke="#bcc3b3"/>')
    for(const path of world.paths??[]){
      const points=path.points.map(at).map(([x,y])=>x.toFixed(1)+','+y.toFixed(1)).join(' ')
      text('<polyline points="'+points+'" stroke="white" stroke-width="2.8" fill="none" opacity=".8"/>',
        '<polyline points="'+points+'" stroke="#364a40" stroke-width="1.2" fill="none" opacity=".87"/>')
    }
    if(stages.includes(mode)){
      for(const rowSite of row.sites.filter(s=>s.kind==='berth')){
        const [x,y]=at(rowSite.at)
        text(circle(x,y,5,rowSite.berth.stranded.includes(mode)?danger:'#065c48'))
      }
      for(const issue of row.dryFailures)if(issue.stage===mode)text(pin(...at(issue.at)))
    }
    if(mode==='drift')for(const peak of row.changes.wrack)text(circle(...at(peak.at),3.7,'#6a350c'))
    return at
  }
  async function save(file){
    const input=Buffer.from(svg+'</svg>')
    await sharp({create:{width,height,channels:3,background:paper}})
      .composite([...layers,{input}]).png({compressionLevel:5}).toFile(file)
  }
  return {text,map,save}
}

function heading(s,report,width,title,subtitle){
  const {grid:{nx,nz,step}}=report
  s.text(label(36,41,title,25,700),label(36,68,subtitle,16,400,muted),
    label(width-36,41,report.id.toUpperCase(),18,700,ink,'end'),
    label(width-36,68,nx+' × '+nz+' at '+step+' m    /    +X east, north up',15,400,muted,'end'),rule(36,86,width-36))
}

export async function drawFlood(file,report,row,data,delta,world){
  const paint=painter(data,delta),width=1712,side=392
  const s=sheet(width,1154),water=row.hydrology,c=water.controls
  const origin=c.kind==='river'?'above local river datum':'relative to sea datum'
  heading(s,report,width,clip(row.name,56)+'    /    '+row.cumulative.events+' historical floods',
    'Stages in metres '+origin+'    ·    Surface depth from cyan to navy at 2 m    ·    Red × flooded access    ·    Red dot insufficient berth depth')
  const modes=[...stages,'scour','accretion','drift','wet']
  const names=['Low','Mean','High','Surge','Scour','Deposition','Debris stranding','Wet fraction']
  const legends=['Cumulative cut, rust at 0.20 m','Cumulative fill, green at 0.20 m','Gold at 1.0, dots at local peaks','Normal cycle, blue at 100%']
  for(const [i,mode] of modes.entries()){
    const x=36+416*(i%4),y=141+491*Math.floor(i/4)
    const legend=i<4?fmt(c[mode])+' m    /    '+Math.round(water[mode+'WetM2'])+' m² wet':legends[i-4]
    s.text(label(x,y-20,names[i],20,700),label(x,y+side+23,legend,16,400,muted))
    s.map(paint(mode,side),x,y,side,report.grid,world,row,mode)
  }
  s.text(rule(36,1071,width-36),label(36,1100,'Dry access lost    '+clip(list(row.dryFailures),57),17,700,row.dryFailures.length?danger:ink),
    label(36,1128,'Too deep to wade    '+clip(list(row.blocked),58),16,400,muted),
    label(868,1100,'Berths below clearance    '+clip(list(row.stranded),53),17,700,row.stranded.length?danger:ink),
    label(868,1128,'Peak scour '+fmt(row.changes.scour?.value??0)+' m    /    Peak deposition '+fmt(row.changes.accretion?.value??0)+' m',16,400,muted))
  await s.save(file)
  const maps=['change','banks','surge','drift'].map(mode=>({mode,image:paint(mode,302)}))
  return {maps,world:{paths:world.paths}}
}

export async function drawComparison(file,report,rows){
  const width=1728,h=348,side=302,last=154+rows.length*h
  const s=sheet(width,last+43)
  heading(s,report,width,'Water history    /    '+report.cases.length+' scenarios',
    'Rust for cut, green for fill    ·    Colour saturates at ±0.20 m    ·    Flood depth to 2 m    ·    Gold marks debris stranding')
  for(const [i,title] of ['Land vs baseline','Natural bank change','Surge extent','Debris potential'].entries()){
    s.text(label(36+326*i,125,title,19,700))
  }
  s.text(label(1340,125,'Cumulative effects',19,700))
  for(const [i,{maps,world}] of rows.entries()){
    const y=147+i*h,row=report.cases[i],c=row.cumulative,w=row.hydrology,x=1340
    for(const [j,{mode,image}] of maps.entries())s.map(image,36+326*j,y,side,report.grid,world,row,mode)
    const latest='Cut '+fmt(c.scourM3)+' m³    /    Fill '+fmt(c.accretionM3)+' m³'
    s.text(label(x,y+23,clip(row.name,25),22,700),label(x,y+49,clip(row.id,18)+'    /    '+(row.after?'after '+clip(row.after,16):'independent'),15,400,muted),
      label(x,y+87,c.events+' floods    /    '+fmt(c.exportedM3)+' m³ exported',17,700),label(x,y+113,latest,16),
      label(x,y+139,'Surge '+fmt(w.controls.surge)+' m    /    '+Math.round(w.surgeWetM2)+' m² wet',16),
      rule(x,y+160,width-36))
    for(const [k,[name,items]] of [['Wet access',row.dryFailures],['Wade limit',row.blocked],['Berths',row.stranded]].entries()){
      s.text(label(x,y+192+38*k,name,15,700,muted),label(x+110,y+192+38*k,clip(list(items),24),15,700,items.length?danger:ink))
    }
    s.text(rule(36,y+h-22,width-36))
  }
  s.text(label(36,last+10,'Baseline    '+report.baseline+'    /    Land includes human grading. Natural banks show net scour and deposition before construction.',16,400,muted))
  await s.save(file)
}
