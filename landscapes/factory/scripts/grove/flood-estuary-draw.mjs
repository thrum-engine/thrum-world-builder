// The comparison and case sheets share a constant scale for each field.
import {sheet,heading,label,rule,circle,pin,clip,fmt,ink,muted,danger,painter} from './flood-draw.mjs'

const modes=['depth','speed','backwater']
const names=['Water depth','Current speed','Rise from the sea']
const ids=a=>clip(a.map(i=>i.id).join(', ')||'none',34)
const unit=q=>fmt(q)+' m³/s'
const flowInfo=r=>unit(r.deliveredM3s)+' of '+unit(r.flowM3s)
const boundary=r=>r.openRows?r.openRows+' rows reach a side boundary':'Both banks enclosed'
const violet='#602b81',teal='#007165'
const marks=(s,at,r)=>{
  for(const p of r.sites)if(p.kind==='berth')s.text(circle(...at(p.at),5,p.clearanceM<0?danger:teal))
  for(const item of new Set([...r.dryFailures,...r.blocked]))s.text(pin(...at(item.at)))
}
function arrows(s,at,profile,{flowX,flowZ},{nx,origin:[x0],step}){
  const skip=Math.max(2,Math.ceil(profile.length/13))
  for(let j=Math.floor(skip/2);j<profile.length;j+=skip){
    const row=profile[j]
    if(row.speed<.015)continue
    const [x,y]=at([row.x,row.z]),k=j*nx+Math.round((row.x-x0)/step)
    const a=180*Math.atan2(-flowX[k],flowZ[k])/Math.PI
    s.text('<path d="M0 -7V6 M-4 2L0 6L4 2" transform="translate('+x+' '+y+') rotate('+a+')" fill="none" stroke="#fff" stroke-width="1.7"/>')
  }
}

// Longitudinal section in arc length, with water and bed in world Y.
function section(s,r,x,y,w,h){
  const p=r.profile,length=p[0].fromMouth
  const lo=Math.floor(p.reduce((a,t)=>Math.min(a,t.bed,t.reference),Infinity))
  const hi=Math.max(lo+1,Math.ceil(p.reduce((a,t)=>Math.max(a,t.level,t.bed),-Infinity)))
  const py=v=>y+h*(hi-v)/(hi-lo)
  for(const v of [hi,(hi+lo)/2,lo]){
    s.text(rule(x,py(v),x+w),label(x-9,py(v)+5,fmt(v),13,400,muted,'end'))
  }
  for(const [key,c] of [['bed','#795738'],['level',violet],['reference',teal]]){
    const points=p.map(t=>(x+w*(1-t.fromMouth/length)).toFixed(2)+','+py(t[key]).toFixed(2)).join(' ')
    const dash=key==='reference'?' stroke-dasharray="6 5"':''
    s.text('<polyline points="'+points+'" stroke="'+c+'" stroke-width="2.6" fill="none"'+dash+'/>')
  }
  s.text(label(x,y+h+24,'Upstream',14,400,muted),
    label(x+w*.5,y+h+24,fmt(length)+' m along surveyed centre',14,400,muted,'middle'),
    label(x+w,y+h+24,'Mouth',14,400,muted,'end'))
}

export async function drawEstuary(file,report,row,data,fields,world){
  const r=row.estuary,width=1536,side=472,s=sheet(width,982),paint=painter(data,null,fields)
  heading(s,report,width,clip(row.name,48)+'    /    Seasonal estuary',
    'Sea Y '+fmt(r.sea)+' m    ·    Inflow '+unit(r.flowM3s)+'    ·    Roughness '+r.roughness+
    '    ·    Steady study on the graded bed    ·    Red × flooded ground    ·    Dots mark berths')
  const legends=['Navy at 2 m    /    '+Math.round(r.wetM2)+' m² wet',
    'Peak '+fmt(r.peakMs)+' m/s    /    +Z component ≤ '+fmt(r.peakDownstreamMs)+' m/s',
    'Violet at 1.5 m    /    ≥2 cm over '+fmt(r.backwaterM)+' m']
  for(const [i,mode] of modes.entries()){
    const x=36+i*(side+24),y=144
    s.text(label(x,y-20,names[i],20,700),label(x,y+side+24,legends[i],16,400,muted))
    const at=s.map(paint(mode,side),x,y,side,report.grid,world,row,mode)
    if(i===0)marks(s,at,r)
    if(i===1)arrows(s,at,r.profile,fields,report.grid)
  }
  s.text(rule(36,665,width-36),label(36,701,'Section   /   Y in metres',19,700),
    label(323,701,'Bed',16,700,'#795738'),label(410,701,'Surface',16,700,violet),
    label(545,701,'Same flow at sea Y '+fmt(r.referenceSea)+' m',16,700,teal))
  section(s,r,91,738,902,172)
  const x=1028
  s.text(label(x,701,'Conserved current',19,700),label(x,731,flowInfo(r),17,700,r.limited?danger:teal),
    label(x,758,r.limited?unit(r.unassignedM3s)+' above section capacity':'All sections within '+r.maxErrorM3s.toExponential(1)+' m³/s',16,400,r.limited?danger:muted),
    label(x,785,boundary(r),16,400,r.openRows?danger:muted),rule(x,806,width-36))
  for(const [k,[name,value]] of [['Wet access',r.dryFailures],['Wade limit',r.blocked],['Berths',r.stranded]].entries()){
    s.text(label(x,838+k*31,name,16,700,muted),label(x+108,838+k*31,ids(value),16,700,value.length?danger:ink))
  }
  s.text(label(x,934,'Check piled decks separately with drywalk.',15,400,muted))
  await s.save(file)
  return {maps:modes.map(mode=>paint(mode,300)),world:{paths:world.paths},row}
}

export async function drawSeasons(file,report,rows){
  const width=1536,side=300,h=337,last=154+rows.length*h
  const s=sheet(width,last+38)
  heading(s,report,width,'Runoff and tide    /    '+rows.length+' seasonal scenarios',
    'Colours saturate at 2 m depth, 2.5 m/s speed and 1.5 m rise    ·    Red × flooded ground    ·    Red dot insufficient berth depth')
  for(const [i,v] of names.entries())s.text(label(36+324*i,125,v,19,700))
  s.text(label(1014,125,'Exposure and limits',19,700))
  for(const [i,{maps,world,row}] of rows.entries()){
    const y=147+i*h,r=row.estuary,x=1014
    for(const [j,image] of maps.entries()){
      const at=s.map(image,36+324*j,y,side,report.grid,world,row,modes[j])
      if(j===0)marks(s,at,r)
    }
    s.text(label(x,y+24,clip(row.name,37),22,700),
      label(x,y+58,'Sea Y '+fmt(r.sea)+' m    /    '+Math.round(r.wetM2)+' m² wet',16,700),
      label(x,y+84,fmt(r.backwaterM)+' m of reach raised by at least 2 cm',16),
      label(x,y+110,flowInfo(r)+' carried',16,700,r.limited?danger:teal),
      label(x,y+136,boundary(r),16,400,r.openRows?danger:muted),rule(x,y+156,width-36))
    for(const [k,[name,value]] of [['Wet access',r.dryFailures],['Wade limit',r.blocked],['Berths',r.stranded]].entries()){
      s.text(label(x,y+188+38*k,name,15,700,muted),label(x+110,y+188+38*k,ids(value),15,700,value.length?danger:ink))
    }
    s.text(rule(36,y+h-18,width-36))
  }
  s.text(label(36,last+10,'Steady study over the graded bed. Rise uses the same upstream flow at the lower sea datum. Read report.json for limits and coordinates.',16,400,muted))
  await s.save(file)
}
