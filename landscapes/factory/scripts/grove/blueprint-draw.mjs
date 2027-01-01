import sharp from 'sharp'
import {clamp,mix} from './math.mjs'
import {layoutFor} from './layout.mjs'
import {wallBodies} from './foundation.mjs'
import {deckCorners,deckPoint} from '../world/deck.mjs'
import {triangleStage} from './water-surface.mjs'

const ink='#193733',paper='#f6f3e8',quiet='#4c665f',orange='#f4a445',red='#bc3d29',teal='#076b70'
const xml=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const short=(s,n)=>s.length>n?s.slice(0,n-1)+'…':s
const fmt=x=>+x.toFixed(2)
const steps=n=>{
  const pow=10**Math.floor(Math.log10(n))
  return [1,2,5,10].find(v=>v*pow>=n)*pow
}
function frame(bounds,left,top,width,height){
  const [l,t,r,b]=bounds,scale=Math.min(width/(r-l),height/(b-t))
  const w=Math.max(1,Math.round(scale*(r-l))),h=Math.max(1,Math.round(scale*(b-t)))
  left+=Math.floor((width-w)/2);top+=Math.floor((height-h)/2)
  const X=x=>fmt(left+(x-l)*w/(r-l)),Y=z=>fmt(top+(z-t)*h/(b-t))
  return {left,top,w,h,scale,X,Y,bounds}
}

// Evaluate the same two triangles as the engine at each pixel. Contour
// softness is in screen pixels, independent of elevation range and zoom.
export function relief({data,summary},f,interval){
  const {h:height,nx,nz,rows}=data,{bounds:[ax,az],elevation:[lo,hi],water,hydrology}=summary
  const crest=data.fields?.flood_threshold
  const {w,h,bounds:[l,t,r,b],scale}=f
  const buf=Buffer.alloc(w*h*3)
  for(let j=0,k=0;j<h;j++){
    const z=t-az+(j+.5)*(b-t)/h,iz=clamp(Math.floor(z),0,nz-2),v=z-iz
    const channel=mix(rows[iz].stage,rows[iz+1].stage,v)
    const base=hydrology?.kind==='river'?channel:0
    const stage=hydrology?base+hydrology.mean:channel
    for(let i=0;i<w;i++){
      const x=l-ax+(i+.5)*(r-l)/w,ix=clamp(Math.floor(x),0,nx-2),u=x-ix
      const p=iz*nx+ix,y0=height[p],qx=height[p+1],qz=height[p+nx],end=height[p+nx+1]
      const dx=u>v?qx-y0:end-qz,dz=u>v?end-qx:qz-y0
      const y=y0+dx*u+dz*v
      const drop=hydrology?.kind==='river'?rows[iz].stage-rows[iz+1].stage:0
      const sill=hydrology?triangleStage(crest,p,nx,u>=v,y,drop,v):y
      if(water.enabled&&y<stage&&sill<=stage+1e-6){
        const depth=clamp((stage-y)/2.8)**.58
        buf[k++]=mix(hydrology?85:145,27,depth);buf[k++]=mix(hydrology?168:202,109,depth);buf[k++]=mix(hydrology?192:190,123,depth)
        continue
      }
      const band=clamp((y-lo)/Math.max(1,hi-lo))**.61
      const slope=Math.sqrt(dx*dx+dz*dz)
      const n=Math.round(y/interval),dist=Math.abs(y-n*interval)*scale/Math.max(.00001,slope)
      const line=slope<.003?0:clamp((n%5===0?1.48:1.04)-dist)*(n%5===0?.37:.25)
      const light=(.58+.47*clamp((.88+.56*dx+.46*dz)/Math.sqrt(1+slope*slope),0,1.22))*(1-line)
      if(hydrology&&sill<=base+hydrology.surge+1e-6){
        const high=sill<=base+hydrology.high+1e-6
        const d=Math.min(1.07,light)
        buf[k++]=(high?144:222)*d;buf[k++]=(high?197:162)*d;buf[k++]=(high?158:118)*d
        continue
      }
      const bank=water.enabled&&!hydrology?clamp((.86-y+stage)*1.45):0
      buf[k++]=clamp(mix(mix(139,246,band),230,bank)*light,0,255)
      buf[k++]=clamp(mix(mix(171,224,band),215,bank)*light,0,255)
      buf[k++]=clamp(mix(mix(139,184,band),171,bank)*light,0,255)
    }
  }
  return buf
}

export function chartProfile(profiles){
  const warning=profiles.find(v=>v.summary.issues.length)
  if(warning)return warning
  let longest
  for(const p of profiles)if(p.summary.kind!=='trail'&&(!longest||p.summary.length>longest.summary.length))longest=p
  return longest??profiles[0]
}

// Cluster neighbouring labels about their preferred heights. Subtract the
// row pitch before pooling, so one crowded cluster can move as a unit.
function leaders(f,group,right){
  group.sort((a,b)=>a.y-b.y)
  const gap=Math.min(41,Math.floor((f.h-34)/Math.max(1,group.length-1)))
  const pools=[]
  for(const [i,p] of group.entries()){
    const block={size:1,y:p.y-i*gap}
    while(pools.length&&pools.at(-1).y>block.y){
      const prev=pools.pop()
      block.y=(prev.size*prev.y+block.size*block.y)/(prev.size+block.size)
      block.size+=prev.size
    }
    pools.push(block)
  }
  const bottom=f.top+f.h-19-(group.length-1)*gap
  const rows=pools.flatMap(p=>Array(p.size).fill(clamp(p.y,f.top+15,bottom))).map((y,i)=>y+i*gap)
  // Two crossing segments always shorten if their ends are exchanged.
  // This also handles a near pin in front of a more distant one.
  const edge=right?f.left+f.w:f.left
  const length=(p,i)=>Math.hypot(p.x-edge,p.y-rows[i])
  let changed=true
  while(changed){
    changed=false
    for(let i=0;i<group.length;i++)for(let j=i+1;j<group.length;j++){
      const a=group[i],b=group[j]
      if(length(a,i)+length(b,j)>length(b,i)+length(a,j)+1e-8){
        group[i]=b;group[j]=a;changed=true
      }
    }
  }
  return group.map((p,i)=>({...p,row:rows[i],right}))
}

// When a small change of scale leaves room for a key, place every label
// outside the survey. Keep a wide or very dense map at its original scale.
export function detailFrame(bounds,marks){
  const [l,t,r,b]=bounds
  const inside=marks.filter(({point:[x,z]})=>x>=l&&x<=r&&z>=t&&z<=b)
  const full=frame(bounds,770,198,740,490)
  const inset=frame(bounds,894,198,492,490)
  const count=Math.ceil(inside.length/2)
  const keyed=count>0&&count<=11&&inset.scale>=full.scale*.8&&inset.h>=34+36*(count-1)
  const f=keyed?inset:full
  const visible=inside.map(({point:[x,z],...m})=>({...m,x:f.X(x),y:f.Y(z)}))
  // A zone has many truthful anchor points. Keep its label on the axis
  // while making space for fixed points like a camera or a pad centre.
  for(const mark of visible)if(mark.axis){
    const space=(x,y)=>Math.min(24,...visible.filter(p=>p!==mark).map(p=>Math.hypot(p.x-x,p.y-y)))
    let best=space(mark.x,mark.y)
    for(let i=1;i<mark.axis.length&&best<24;i++){
      const [x,z]=mark.axis[i-1],[a,b]=mark.axis[i]
      for(const u of [.5,.25,.75,0,1]){
        const q=f.X(mix(x,a,u)),v=f.Y(mix(z,b,u))
        if(q<f.left||q>f.left+f.w||v<f.top||v>f.top+f.h)continue
        const d=space(q,v)
        if(d>best){mark.x=q;mark.y=v;best=d}
      }
    }
  }
  const margin=[]
  if(keyed){
    const sorted=visible.toSorted((a,b)=>a.x-b.x)
    margin.push(...leaders(f,sorted.slice(0,count),false),...leaders(f,sorted.slice(count),true))
  }
  return {...f,visible,margin}
}

function detailMarks(chart){
  const s=chart.summary
  const marks=s.sightlines.map(v=>({point:v.from,name:v.name,kind:'view'}))
  const lots=new Set(s.settlement?.lots.map(f=>f.id))
  for(const p of s.paths)if(p.kind!=='trail')
    marks.unshift({point:p.points[Math.floor(p.points.length/2)],name:p.id,kind:p.kind})
  for(const f of s.features){
    if(lots.has(f.id)||f.kind==='route')continue
    if(f.kind==='pad'&&s.features.some(b=>b.kind==='building'&&b.center.every((v,i)=>v===f.center[i])))continue
    const point=f.kind==='deck'?f.points.at(-1):f.kind==='line'?s.lines.find(line=>line.id===f.id).posts[0].center:
      f.kind==='walkway'?layoutFor(chart.world).walkways.find(q=>q.id===f.id).points[0]:
        f.center??f.points[f.kind==='zone'?Math.floor(f.points.length/2):0]
    const kind=f.kind==='line'?(f.wall?'wall':f.rail?'rail':'posts'):f.kind==='embed'?'structure':f.kind
    marks.unshift({point,name:f.id,kind,axis:kind==='zone'?f.points:undefined})
  }
  return marks
}

export async function drawBlueprint(chart,file){
  const {summary:s,profiles,track}=chart,W=1560,H=1110
  const overview=frame(s.bounds,56,70,650,976)
  const detail=detailFrame(s.detail,detailMarks(chart))
  const layers=[]
  let svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" font-family="Helvetica,Arial,sans-serif">`
  function label(x,y,value,size=17,fill=ink,weight=400,anchor='start',space=0){
    svg+=`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}" letter-spacing="${space}">${xml(value)}</text>`
  }
  const line=(x,y,a,b,color=ink,width=1,extra='')=>{
    svg+=`<path d="M${x} ${y}L${a} ${b}" stroke="${color}" stroke-width="${width}" ${extra}/>`
  }
  const rect=(x,y,w,h,fill,stroke='none',extra='')=>{
    svg+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" ${extra}/>`
  }
  const circle=(x,y,r,fill,stroke='none',extra='')=>{
    svg+=`<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" ${extra}/>`
  }
  const poly=(d,color,width,extra='')=>{
    svg+=`<path d="${d}" stroke="${color}" stroke-width="${width}" fill="none" stroke-linecap="round" stroke-linejoin="round" ${extra}/>`
  }
  const zones=s.features.filter(f=>f.kind==='zone')
  const lots=new Map(s.settlement?.lots.map(f=>[f.id,f]))
  if(zones.length)svg+='<defs><pattern id="zone" width="12" height="12" patternUnits="userSpaceOnUse"><path d="M-1 1L1 -1M0 12L12 0M11 13L13 11" stroke="#52592b" stroke-width="1.3"/></pattern></defs>'
  const title=(x,y,s)=>label(x,y,s,15,teal,700,'start',2)
  title(56,44,'01   /   TERRAIN')
  label(706,44,'+X east     ·     −Z up',17,quiet,400,'end')
  title(770,45,'THRUM    /    WORLD BLUEPRINT')
  label(1510,45,s.id,16,quiet,400,'end')
  label(770,106,short(s.name,28),s.name.length>21?39:54,ink,700)
  const [l,t,r,b]=s.bounds
  label(770,139,`${r-l} × ${b-t} m     /     Elevation ${s.elevation[0]} to ${s.elevation[1]} m     /     ${s.contourInterval} m contours`,18,quiet)
  line(770,155,1510,155,'#9dac9a')
  title(770,182,'02   /   DETAIL')
  label(1510,182,s.detail.slice(0,2).join(', ')+'   to   '+s.detail.slice(2).join(', ')+' m',16,quiet,400,'end')
  for(const [index,f] of [overview,detail].entries()){
    const {w,h,left,top,scale,X,Y,bounds:[x0,z0,x1,z1]}=f
    const interval=index?Math.max(.5,s.contourInterval/4):s.contourInterval
    layers.push({input:relief(chart,f,interval),raw:{width:w,height:h,channels:3},left,top})
    svg+=`<defs><clipPath id="frame${index}"><rect x="${left}" y="${top}" width="${w}" height="${h}"/></clipPath></defs><g clip-path="url(#frame${index})">`
    const grid=steps(100/scale)
    for(let x=Math.ceil(x0/grid)*grid;x<x1;x+=grid)line(X(x),top,X(x),top+h,ink,1,'opacity=".15"')
    for(let z=Math.ceil(z0/grid)*grid;z<z1;z+=grid)line(left,Y(z),left+w,Y(z),ink,1,'opacity=".15"')
    const project=points=>'M'+points.map(([x,z])=>X(x)+' '+Y(z)).join('L')
    // Let banks, contours and blocked spans read through the zone. A
    // solid blue-green stroke can look like a broad branch of the river.
    for(const zone of zones){
      const stroke='#565f35',r=Math.max(2,scale*zone.radius)
      if(zone.center)circle(X(zone.center[0]),Y(zone.center[1]),r,'url(#zone)',stroke,
        'fill-opacity=".35" stroke-width="1.6" stroke-dasharray="6 4"')
      else{
        const d=project(zone.points)
        poly(d,'url(#zone)',r*2,'opacity=".35"')
        poly(d,stroke,1.8,'stroke-dasharray="7 5" opacity=".8"')
      }
    }
    if(track)poly(project(track.rows.map(q=>[q.x,q.z])),ink,track.width*scale)
    for(const lot of lots.values()){
      svg+='<path d="'+project(lot.polygon)+'Z" stroke="'+ink+'" stroke-width="1" fill="'+paper+'" fill-opacity=".51"/>'
    }
    for(const {samples,summary:p} of profiles)
      poly(project(samples.map(q=>[q.x,q.z])),'#6b4c29',Math.max(2.4,p.width*scale)+1.9)
    for(const {samples,summary:p} of profiles){
      const d=project(samples.map(q=>[q.x,q.z]))
      const width=Math.max(2.4,p.width*scale)
      poly(d,orange,width)
      for(let j=1;j<samples.length;j++)if(samples[j].blocked)
        line(X(samples[j-1].x),Y(samples[j-1].z),X(samples[j].x),Y(samples[j].z),red,width)
    }
    for(const feat of s.features){
      if(feat.kind==='zone'||feat.kind==='route')continue
      if(feat.kind==='building'){
        const [x,y]=[X(feat.center[0]),Y(feat.center[1])]
        const [w,h]=feat.size.map(v=>v*scale)
        rect(x-w/2,y-h/2,w,h,teal,ink,'stroke-width="1.5" transform="rotate('+(-feat.yaw)+' '+x+' '+y+')"')
        continue
      }
      if(feat.kind==='deck'){
        const d=project(feat.points),w=Math.max(2.4,feat.width*scale)
        poly(d,ink,w+1.9,'style="stroke-linecap:butt"')
        poly(d,'#d79862',w,'style="stroke-linecap:butt"')
        continue
      }
      if(lots.has(feat.id)){
        const {center,entry,approach,yaw,size,address}=lots.get(feat.id)
        const [x,y]=[X(center[0]),Y(center[1])],[a,b]=size.map(v=>v*scale)
        poly(project([entry,approach]),paper,Math.max(1.7,1.2*scale))
        rect(x-a/2,y-b/2,a,b,teal,ink,'stroke-width="1.1" transform="rotate('+yaw+' '+x+' '+y+')"')
        circle(X(entry[0]),Y(entry[1]),Math.max(1.8,.62*scale),orange,ink)
        if(Math.min(a,b)>30)label(x,y+4,address.split('/')[1],12,paper,600,'middle')
        continue
      }
      const style='stroke-width="2" fill-opacity=".29" stroke-dasharray="6 3"'
      if(feat.kind==='walkway'){
        const {runs,guards}=layoutFor(chart.world).walkways.find(f=>f.id===feat.id)
        for(const r of runs){
          svg+='<path d="'+project(deckCorners(r))+'Z" fill="'+(r.rise?orange:paper)+'" stroke="'+ink+'" stroke-width="1.8"/>'
          if(r.length*scale/r.count>2.5)for(let i=1;i<r.count;i++)
            poly(project([-r.half,r.half].map(s=>deckPoint(r,i/r.count,s))),ink,.85)
          if(r.rise&&r.length*scale>13){
            const tip=r.rise>0?.75:.25
            poly(project([deckPoint(r,1-tip,-r.half*.44),deckPoint(r,tip,0),deckPoint(r,1-tip,r.half*.44)]),ink,2.4)
          }
        }
        for(const p of guards?.bodies??[])line(X(p.x),Y(p.z),X(p.endX),Y(p.endZ),ink,1.9)
        for(const p of guards?.posts??[])circle(X(p.x),Y(p.z),Math.max(1.6,scale*feat.guard.radius),ink,paper)
        continue
      }
      if(feat.kind==='line'){
        const {posts,spans,radius}=s.lines.find(f=>f.id===feat.id)
        const blocked=p=>s.conflicts.some(c=>c.id===p)
        for(const [i,[a,b]] of spans.entries()){
          const [x,z]=posts[a].center,[u,v]=posts[b].center
          line(X(x),Y(z),X(u),Y(v),blocked((feat.wall?'panel/':'rail/')+feat.id+'/'+i)?red:ink,Math.max(1.7,scale*radius*2))
        }
        for(const [i,{center:[x,z]}] of posts.entries()){
          const color=blocked('post/'+feat.id+'/'+i)?red:ink
          circle(X(x),Y(z),Math.max(index?3.2:1.55,scale*radius),color,paper,'stroke-width=".9"')
        }
        continue
      }
      if(feat.kind==='embed'){
        const site=layoutFor(chart.world).embeds.find(f=>f.id===feat.id)
        const [body,apron]=site.rectangles
        for(const {corners,offset} of site.benches?.tiers??[]){
          const tone=offset>0?orange:teal
          svg+=`<path d="${project(corners)}Z" fill="${tone}" stroke="${tone}" ${style}/>`
        }
        svg+=`<path d="${project(body)}Z" fill="${paper}" fill-opacity=".9"/>`
        if(apron)svg+=`<path d="${project(apron)}Z" fill="${orange}" stroke="${ink}" ${style}/>`
        for(const wall of wallBodies(site))
          line(X(wall.x),Y(wall.z),X(wall.endX),Y(wall.endZ),ink,Math.max(2,scale*.18))
        continue
      }
      // The relief already carries the true shore and depth. Only mark
      // the design axis so small bars and shallow water remain visible.
      if(feat.kind==='stream'){
        poly(project(feat.points),paper,1.8,'stroke-dasharray="7 6" opacity=".85"')
        continue
      }
      if(feat.kind==='pond'){
        const x=X(feat.center[0]),y=Y(feat.center[1])
        if(feat.size){
          const [a,b]=feat.size.map(d=>fmt(d*scale/2))
          svg+=`<ellipse cx="${x}" cy="${y}" rx="${a}" ry="${b}" transform="rotate(${feat.yaw??0} ${x} ${y})" fill="none" stroke="${teal}" ${style}/>`
        }else circle(x,y,Math.max(3,scale*feat.radius),'none',teal,style)
        continue
      }
      if(feat.points){
        if(feat.kind==='ledge'){
          const face=feat.face==='right'?1:-1
          poly(project(feat.points),'#83624a',Math.max(2,scale*feat.width),'opacity=".26"')
          // Hachures run from the crest down the face. Keep their pitch
          // in screen space so the fall direction reads at either scale.
          for(let i=1;i<feat.points.length;i++){
            const [a,b]=feat.points[i-1],[u,v]=feat.points[i]
            const dx=u-a,dz=v-b,len=Math.hypot(dx,dz)
            const tx=-dz*face/len,tz=dx*face/len
            const start=(feat.width/2)*scale,n=Math.ceil(len*scale/10)
            line(X(a)+tx*start,Y(b)+tz*start,X(u)+tx*start,Y(v)+tz*start,'#64452c',1.8)
            for(let j=0;j<n;j++){
              const t=(j+.5)/n,h=j%2?7:12
              const x=X(a+dx*t)+tx*start,y=Y(b+dz*t)+tz*start
              line(x,y,x+tx*h,y+tz*h,'#64452c',1.5)
            }
          }
          continue
        }
        poly(project(feat.points),teal,Math.max(2,scale*(feat.width??2*feat.radius)),'opacity=".55"')
        continue
      }
      const x=X(feat.center[0]),y=Y(feat.center[1])
      if(feat.size){
        const [a,b]=feat.size.map(v=>v*scale)
        rect(x-a/2,y-b/2,a,b,paper,ink,style+' transform="rotate('+(feat.yaw??0)+' '+x+' '+y+')"')
      }else circle(x,y,Math.max(3,scale*(feat.radius??0)),paper,ink,style)
    }
    for(const feat of s.features)if(feat.kind==='route'){
      const point=feat.points[0]
      poly(project(feat.points),paper,2.4,'stroke-dasharray="4 5"')
      circle(X(point[0]),Y(point[1]),4,teal,paper)
    }
    const unit=steps(48/scale),bar=unit*scale
    const margin=f.margin??[]
    for(const v of s.sightlines){
      const x=X(v.from[0]),y=Y(v.from[1])
      if(!index)continue
      line(x,y,X(v.to[0]),Y(v.to[1]),ink,1.8,'stroke-dasharray="5 4"')
      circle(X(v.to[0]),Y(v.to[1]),3,paper,ink)
    }
    if(index){
      const labels=[],visible=f.visible
      const pins=[...visible,...s.sightlines.map(v=>({x:X(v.to[0]),y:Y(v.to[1])})),
        ...s.choices.filter(c=>c.center).map(c=>({x:X(c.center[0]),y:Y(c.center[1])}))]
      for(const {x,y,name} of margin.length?[]:visible){
        circle(x,y,4.6,ink,paper,'stroke-width="1.5"')
        const text=short(name,20),tw=text.length*8.6+20
        for(const [a,b] of [[x+9,y-14],[x-tw-9,y-14],[x+9,y+8],[x-tw-9,y-33],[x+9,y-38]]){
          if(a<left||a+tw>left+w||b<top||b+25>top+h||
             (a<left+bar+106&&b+25>top+h-50)||
             pins.some(p=>p.x>a-7&&p.x<a+tw+7&&p.y>b-7&&p.y<b+31)||
             labels.some(([u,v,r])=>a<r+4&&a+tw>u-4&&Math.abs(v-b)<29))continue
          rect(a,b,tw,24,ink,'none','rx="3" opacity=".92"')
          label(a+tw/2,b+17,text,14,paper,600,'middle')
          labels.push([a,b,a+tw]);break
        }
      }
    }
    for(const c of s.choices)if(c.center){
      const x=X(c.center[0]),y=Y(c.center[1])
      rect(x-5,y-5,10,10,'#b23956',paper,'stroke-width="2" transform="rotate(45 '+x+' '+y+')"')
    }
    for(const p of s.paths)for(const issue of p.issues){
      const [x,z]=issue.at
      circle(X(x),Y(z),5.5,red,paper,'stroke-width="2"')
    }
    for(const {at:[x,z]} of s.conflicts)circle(X(x),Y(z),10,'none',red,'stroke-width="3"')
    for(const {at:[x,z]} of s.settlement?.issues??[])circle(X(x),Y(z),10,'none',red,'stroke-width="3"')
    for(const {at:[x,z],wet} of s.erosion?.arms??[])if(!wet)circle(X(x),Y(z),10,'none',red,'stroke-width="3"')
    if(!index){
      const [a,b,c,d]=s.detail
      rect(X(a),Y(b),X(c)-X(a),Y(d)-Y(b),'none',ink,'stroke-width="4"')
      rect(X(a),Y(b),X(c)-X(a),Y(d)-Y(b),'none',paper,'stroke-width="2" stroke-dasharray="9 4"')
    }
    if(w>200&&h>80){
      const higher=margin.some(p=>!p.right&&Math.max(p.row,p.y)>top+h-65)&&
        margin.every(p=>p.right||Math.min(p.row,p.y)>top+65)
      const cy=higher?top+29:top+h-29
      rect(left+12,cy-17,bar+90,34,paper,'none','opacity=".92"')
      line(left+24,cy,left+24+bar,cy,ink,4)
      label(left+bar+34,cy+5,unit+' m',14,ink,700)
    }
    svg+='</g>'
    rect(left,top,w,h,'none',ink)
    for(const {x,y,row,right,name,kind} of margin){
      const edge=right?left+w:left,sign=right?1:-1,anchor=right?'start':'end'
      const a=edge+sign*16,n=Math.floor((left-770-20)/8.5)
      const d='M'+x+' '+y+' L'+edge+' '+row+' h'+sign*10
      poly(d,paper,3.8,'opacity=".84"')
      poly(d,ink,1.15)
      circle(x,y,4.4,ink,paper,'stroke-width="1.6"')
      label(a,row-4,kind.toUpperCase(),10.5,teal,600,anchor,1.2)
      label(a,row+13,short(name,n),15,ink,600,anchor)
    }
    if(!index){
      for(let z=Math.ceil(z0/grid)*grid;z<z1;z+=grid)label(left-8,Y(z)+5,z,13,quiet,400,'end')
      for(let x=Math.ceil(x0/grid)*grid;x<x1;x+=grid)label(X(x),top+h+22,x,13,quiet,400,'middle')
    }
  }
  const key=[['Water','#247e8c'],['Path',orange],['Over limit',red],['Sightline',ink],lots.size?['Lot',teal]:['Held tree','#b23956'],['Feature','#92ad89']]
  if(zones.length)key.push(['Zone','url(#zone)'])
  for(const [i,[name,color]] of key.entries()){
    const x=770+i*(zones.length?108:124)
    rect(x,710,15,15,color,name==='Zone'?'#565f35':'none');label(x+22,723,name,zones.length?15:16)
  }
  if(s.hydrology){
    const {highWetM2,surgeWetM2,isolatedM2}=s.hydrology
    rect(770,733,15,15,'#90c59e')
    label(792,746,'High water  '+Math.round(highWetM2)+' m²',15)
    rect(1002,733,15,15,'#dea276')
    label(1024,746,'Surge  '+Math.round(surgeWetM2)+' m²',15)
    label(1510,746,'Sheltered  '+Math.round(isolatedM2)+' m²',15,quiet,400,'end')
  }
  line(770,s.hydrology?759:753,1510,s.hydrology?759:753,'#9dac9a')
  const driving=profiles.filter(p=>p.summary.kind==='road')
  const profile=chartProfile(s.settlement&&driving.length&&!profiles.some(p=>p.summary.issues.length)?driving:profiles)
  if(profile){
    const {summary:p,samples}=profile
    title(770,790,'03   /   PATH PROFILE')
    label(1510,790,short(p.id,32)+'    ·    '+p.length+' m',18,ink,600,'end')
    let low=Infinity,high=-Infinity
    for(const {y} of samples){low=Math.min(low,y);high=Math.max(high,y)}
    const crests=[]
    if(s.hydrology){
      for(const [stage,color] of [['high','#247e8c'],['surge','#9d512d']]){
        const water=s.hydrology,river=chart.world.river
        const points=samples.map(q=>[q.s,water[stage]+(water.kind==='river'?(river.datum??0)-river.fall*q.z:0)])
        // Include nearby hydraulic levels without flattening a hill road
        // whose entire profile is already well above the water.
        if(points.every(([,y])=>y<low-1.6))continue
        for(const [,y] of points){low=Math.min(low,y);high=Math.max(high,y)}
        crests.push({color,points})
      }
    }
    const X=d=>fmt(844+d/p.length*654),Y=y=>fmt(945-(y-low)/Math.max(.01,high-low)*98)
    const d='M'+samples.map(q=>X(q.s)+' '+Y(q.y)).join('L')
    svg+='<path d="'+d+'L1498 952L844 952Z" fill="#d1dfcd"/>'
    for(let i=0;i<=4;i++){
      const x=X(p.length*i/4)
      line(x,829,x,952,'#829a89',1,'opacity=".5"')
      label(x,974,Math.round(p.length*i/4)+' m',14,quiet,400,i===0?'start':i===4?'end':'middle')
    }
    label(831,853,fmt(high)+' m',14,quiet,400,'end')
    if(high-low>.01)label(831,949,fmt(low)+' m',14,quiet,400,'end')
    for(const {points,color} of crests){
      const stroke='M'+points.map(([s,y])=>X(s)+' '+Y(y)).join('L')
      poly(stroke,color,1.8,'stroke-dasharray="6,5"')
    }
    poly(d,teal,2.6)
    for(let j=1;j<samples.length;j++)if(samples[j].blocked)
      line(X(samples[j-1].s),Y(samples[j-1].y),X(samples[j].s),Y(samples[j].y),red,4)
    label(770,822,`Rise ${p.ascent} m     /     Descent ${p.descent} m     /     Peak grade ${fmt(100*p.maxGrade)}%     /     Limit ${fmt(100*p.gradeLimit)}%`,17)
  }else if(s.erosion){
    const e=s.erosion
    title(770,790,'03   /   SEDIMENT BUDGET')
    label(1510,790,e.passes+' passes',18,ink,600,'end')
    for(const [i,[name,v]] of [['Eroded',e.erodedM3],['Deposited',e.depositedM3],['Suspended',e.suspendedM3],['Exported',e.exportedM3]].entries()){
      const y=837+i*39
      label(770,y,name,17)
      rect(916,y-15,457*v/Math.max(.001,e.erodedM3),16,i?teal:orange)
      label(1510,y,fmt(v)+' m³',17,ink,600,'end')
    }
  }else{
    title(770,790,'03   /   OPEN GROUND')
    label(770,844,'No walking paths in this survey.',23)
  }
  const issues=[...s.conflicts,...s.paths.flatMap(p=>p.issues),...s.settlement?.issues??[],
    ...(s.erosion?.arms??[]).filter(a=>!a.wet).map(a=>({suggestion:'Side channel dry at ['+a.at.map(fmt).join(', ')+']. Shift the channel or pad.'}))]
  line(770,1000,1510,1000,'#9dac9a')
  const count=(n,unit)=>n+' '+unit+(n===1?'':'s')
  label(770,1034,[count(s.paths.length,'path'),lots.size?count(lots.size,'lot'):count(s.features.length,'feature'),count(s.sightlines.length,'sightline'),
    count(issues.length,'warning')].join('     /     '),18,issues.length?red:ink,600)
  const first=issues[0]
  label(770,1066,first?.suggestion?short(first.suggestion,84):
    first?short(first.path,22)+'   /   '+first.code+' at ['+first.at.join(', ')+']    ·    '+fmt(first.actual)+' measured, '+first.limit+' limit':
    s.hydrology?`Floods     /     Scour ${fmt(s.hydrology.scourM3)} m³     /     Deposited ${fmt(s.hydrology.accretionM3)} m³     /     Exported ${fmt(s.hydrology.exportedM3)} m³`:
    s.earthwork?`Survey edit     /     ${fmt(s.earthwork.areaM2)} m²     /     Cut ${fmt(s.earthwork.cutM3)} m³     /     Fill ${fmt(s.earthwork.fillM3)} m³`:
    s.erosion?`Storm     /     Slump ${fmt(s.erosion.slumpedM3)} m³     /     Drift ${fmt(s.erosion.saltationM3)} m³     /     Surf ${fmt(s.erosion.abrasionM3)} m³`:
      'Survey heights only. Verify contacts and movement after population.',16,quiet)
  layers.push({input:Buffer.from(svg+'</svg>'),left:0,top:0})
  await sharp({create:{width:W,height:H,channels:3,background:paper}})
    .composite(layers).png({compressionLevel:4}).toFile(file)
}
