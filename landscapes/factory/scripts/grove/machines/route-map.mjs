// Reuse the blueprint relief and orientation. Colour traces identify
// playable runs. Obstacles and the narrowest passage stay visible.
import sharp from 'sharp'
import {clamp} from '../math.mjs'
import {relief} from '../blueprint-draw.mjs'
import {roadNetwork} from './navigation.mjs'

const ink='#193733',paper='#f7f4e9',red='#aa2d21',gold='#ffd76d'
const colors=['#7b2442','#183863','#ba5518','#6a3a87']
const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const fmt=v=>+v.toFixed(2)
const pair=([x,y,z])=>[x,z??y]

function frame({bounds:[a,b,u,v],data},routes){
  const c=[Infinity,Infinity,-Infinity,-Infinity]
  for(const path of routes)for(const p of [...path.points,...path.issues.map(i=>i.at)]){
    const [x,z]=pair(p)
    c[0]=Math.min(c[0],x);c[1]=Math.min(c[1],z)
    c[2]=Math.max(c[2],x);c[3]=Math.max(c[3],z)
  }
  const size=Math.max(c[2]-c[0],c[3]-c[1],12)*1.25+7
  const dx=Math.min(u-a,size),dz=Math.min(v-b,size)
  const l=clamp((c[2]+c[0]-dx)*.5,a,u-dx),t=clamp((c[3]+c[1]-dz)*.5,b,v-dz)
  const scale=848/Math.max(dx,dz),w=Math.round(dx*scale),h=Math.round(dz*scale)
  const left=34+Math.floor((848-w)/2),top=100+Math.floor((848-h)/2)
  let lo=Infinity,hi=-Infinity
  for(const y of data.h){lo=Math.min(lo,y);hi=Math.max(hi,y)}
  const xy=([x,z])=>[fmt(left+(x-l)*scale),fmt(top+(z-t)*scale)]
  return {w,h,top,left,xy,scale,bounds:[l,t,l+dx,t+dz],lo,hi}
}

export async function routeMap({routes,site},file){
  const width=1400,height=Math.max(1000,196+254*routes.length)
  const f=frame(site,routes),{xy,scale,left,top,w,h}=f
  const data=site.data
  const summary={bounds:site.bounds,elevation:[f.lo,f.hi],water:{enabled:site.wet}}
  const raw=relief({data,summary},f,Math.max(1,Math.floor((f.hi-f.lo)/20)))
  const layers=['<svg xmlns="http://www.w3.org/2000/svg" width="'+width+'" height="'+height+'" font-family="Helvetica, sans-serif">']
  function label(x,y,t,size=17,fill=ink,weight=400){
    layers.push('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+fill+'" font-weight="'+weight+'">'+esc(t)+'</text>')
  }
  function line(points,color,stroke,fill='none'){
    layers.push('<polyline points="'+points.map(p=>p.join(',')).join(' ')+'" fill="'+fill+'" stroke="'+color+
      '" stroke-width="'+stroke+'" stroke-linecap="round" stroke-linejoin="round"/>')
  }
  function circle([x,y],r,fill,stroke=paper,weight=2){
    layers.push('<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+weight+'"/>')
  }
  label(34,40,'GROVE    /    TRAVEL   •   60 Hz'+(site.tide?'    /    '+site.tide.toUpperCase()+' WATER':''),16,'#40615d',700)
  label(34,79,site.name??site.id,32,ink,700)
  label(920,51,site.heights==='survey'?'Survey preview':'SDK terrain and solid placements',23,ink,700)
  label(920,78,site.solids.length+' obstacles   /   Y up   /   north points to −Z',16)
  layers.push('<defs><clipPath id="frame"><rect x="'+left+'" y="'+top+'" width="'+w+'" height="'+h+'"/></clipPath></defs><g clip-path="url(#frame)">')
  for(const e of roadNetwork(site.settlement))line([xy(e.a),xy(e.b)],'#e4dbbd',scale*e.width)
  for(const p of site.solids){
    if(p.radius!==undefined){
      circle(xy([p.x,p.z]),Math.max(1,p.radius*scale),'#36604a','none')
      continue
    }
    const pts=[[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]].map(([u,v])=>
      xy([p.x+p.c*p.w*u+p.s*p.d*v,p.z-p.s*p.w*u+p.c*p.d*v]))
    line(pts,'#4e4c40',1,p.landing?'#c37837':'#947961')
  }
  const marks=[]
  for(const [i,r] of routes.entries()){
    const color=r.ok?colors[i%colors.length]:red
    if(r.points.length){
      const points=r.points.map(p=>xy(pair(p)))
      line(points,paper,8);line(points,color,4)
      const every=Math.max(9,Math.ceil(82/scale))
      for(let j=every;j<points.length-3;j+=every){
        const [x,y]=points[j],[a,b]=points[j-2],dir=Math.atan2(y-b,x-a)
        const wing=d=>[x-10*Math.cos(dir+d),y-10*Math.sin(dir+d)]
        line([wing(.7),[x,y],wing(-.7)],paper,7)
        line([wing(.7),[x,y],wing(-.7)],color,4)
      }
      circle(points.at(-1),8,paper,color,4)
      const nearest=r.closest[r.mode==='boat'?'solid':'road']
      if(nearest)circle(xy(pair(nearest.at)),5.5,gold,ink,1.3)
      marks.push({p:points[0],color,name:String(i+1)})
    }
    for(const problem of r.issues){
      const [x,y]=xy(pair(problem.at))
      circle([x,y],11,red)
      label(x-3,y+6,'!',17,paper,700)
    }
  }
  for(const {p,color,name} of marks){
    circle(p,14,color)
    label(p[0]-5*name.length,p[1]+6,name,17,paper,700)
  }
  layers.push('</g>')
  const span=[1,2,5,10,20,50,100].filter(n=>n*scale<140).at(-1)??1
  line([[34,973],[34+span*scale,973]],ink,4)
  label(44+span*scale,979,span+' m')
  circle([342,973],6,ink)
  label(356,979,'Start')
  circle([461,973],6,paper,ink)
  label(475,979,'Stop')
  circle([580,973],6,gold,ink,1.4)
  label(594,979,'Least side clearance')
  for(const [i,r] of routes.entries()){
    const color=r.ok?colors[i%colors.length]:red,y=137+i*254
    line([[918,y-28],[1362,y-28]],'#b4bdb2',1)
    circle([934,y],13,color)
    label(934-5*String(i+1).length,y+6,i+1,17,paper,700)
    label(958,y+7,r.name.slice(0,29),23,color,700)
    label(920,y+37,r.kit+'    /    '+(r.ok?'Clear':'Inspect'),17,ink,600)
    if(!r.ok){
      r.issues.slice(0,4).forEach(({code},j)=>label(920,y+72+28*j,code,17,red,600))
      continue
    }
    label(920,y+70,r.metres.toFixed(1)+' m   /   '+r.seconds.toFixed(1)+' s   /   peak '+r.maximum.speed.toFixed(1)+' m/s',18)
    const d=r.clearance
    if(r.mode==='boat'){
      label(920,y+99,'Keel +'+d.underKeel.toFixed(2)+' m'+(d.underProp!==undefined?'   •   Prop +'+d.underProp.toFixed(2)+' m':''),17)
      label(920,y+127,'Hull to obstacle ≥ '+d.solid.toFixed(2)+' m',17)
      if(r.dock)label(920,y+156,'Boarding gap '+r.dock.gap.toFixed(2)+' m   /   rise '+fmt(Math.abs(r.dock.step))+' m',17)
    }else{
      label(920,y+99,'Road edge +'+d.road.toFixed(2)+' m   •   chassis +'+d.chassis.toFixed(2)+' m')
      label(920,y+127,'Grade '+(100*r.maximum.grade).toFixed(1)+'%   /   steer '+(r.maximum.steer*180/Math.PI).toFixed(1)+'°')
      label(920,y+156,'Rise '+fmt(r.arrival.at[1]-r.start[1])+' m   /   '+r.streets.length+' streets')
    }
    const coords=p=>'('+pair(p).map(n=>n.toFixed(1)).join(', ')+')'
    label(920,y+193,coords(r.start)+'   →   '+coords(r.arrival.at),16,'#40615d')
  }
  label(920,height-34,'Envelope checks at every step   /   metres',15,'#40615d')
  layers.push('</svg>')
  await sharp({create:{width,height,channels:3,background:paper}})
    .composite([{input:raw,raw:{width:w,height:h,channels:3},left,top},{input:Buffer.from(layers.join(''))}])
    .png({compressionLevel:9}).toFile(file)
}
