// Structural kit. Coordinates stay in metres. UV0 gives metric panel space
// for the game shader. Vertex colour and ordinary PBR work in a GLB reader.
import {point,random,scale,TAU,mix,clamp} from './math.mjs'
import {Model} from './mesh.mjs'
export const finishes={
  deck:{rough:.63,metal:.14,solid:true},
  shell:{rough:.64,metal:.14,solid:true},
  alloy:{rough:.39,metal:.48},
  windows:{rough:.27,metal:.64,solid:true},
  basalt:{rough:.97,metal:0,solid:true},
  pearl:{rough:.51,metal:.31},
  saffron:{rough:.32,light:[1,.34,.055]},
  ice:{rough:.34,light:[.12,.8,.93]},
  chute:{rough:.25,water:true},
  foam:{rough:.52,water:true}
}
export const concrete=[.48,.5,.49],steel=[.099,.129,.15],bone=[.81,.76,.61],obsidian=[.033,.048,.062],orange=[.79,.154,.034]
const light=[1,1,1]
export function blocks(){
  const bank=new Map()
  function layer(p,fine=false){
    const id=(fine?'detail-':'works-')+Math.floor(p.x/74)+'-'+Math.floor(p.z/74)
    if(!bank.has(id)){
      const m=new Model(id)
      m.tags={detail:fine,cutoff:fine?154:null}
      bank.set(id,m)
    }
    return bank.get(id)
  }
  return {layer,models:()=>[...bank.values()].filter(m=>m.parts().length)}
}
// Move from the centreline to a cross section (right, up, forward).
export function at(p,x=0,y=0,z=0){
  return point(p.x-x*p.tz+z*p.tx,p.y+y,p.z+x*p.tx+z*p.tz)
}
export function quad(s,a,b,c,d,rgb=light,tex=null){
  const n=point().subVectors(b,a).cross(point().subVectors(d,a))
  if(n.lengthSq()<1e-14)return
  n.normalize()
  const u=tex?.[0]??0,v=tex?.[1]??0
  const w=tex?.[2]??a.distanceTo(b),l=tex?.[3]??a.distanceTo(d)
  const k=s.vertex(a,n,u,v,rgb)
  s.vertex(b,n,u+w,v,rgb)
  s.vertex(c,n,u+w,v+l,rgb)
  s.vertex(d,n,u,v+l,rgb)
  s.quad(k,k+1,k+2,k+3)
}
export function beam(layer,p,x,y,z,w,h,d,rgb,material='alloy'){
  const l=x-w*.5,r=x+w*.5,t=y+h,b=y,f=z+d*.5,e=z-d*.5
  const A=at(p,l,t,e),B=at(p,r,t,e),C=at(p,r,t,f),D=at(p,l,t,f)
  const E=at(p,l,b,e),F=at(p,r,b,e),G=at(p,r,b,f),H=at(p,l,b,f)
  const part=layer.part(material)
  quad(part,A,B,C,D,rgb)
  quad(part,F,E,H,G,rgb)
  for(const [a,b,c,d] of [[E,F,B,A],[F,G,C,B],[G,H,D,C],[H,E,A,D]])quad(part,a,b,c,d,rgb)
}
// Chamfered footprints allow thin shadow gaps, stepbacks and roof units
// without coplanar faces. Heights measured from the actual support plane.
function floor(p,w,d,y,k=.19,x=0,z=0){
  const r=w*.5,h=d*.5,u=k*Math.min(w,d)
  return [[-r+u,-h],[r-u,-h],[r,-h+u],[r,h-u],[r-u,h],[-r+u,h],[-r,h-u],[-r,-h+u]]
    .map(([a,b])=>at(p,x+a,y,z+b))
}
export function drum(layer,p,w,d,y,b,rgb,mat='shell',taper=1,k=.13,offset=0){
  const bottom=floor(p,w,d,y,k),top=floor(p,w*taper,d*taper,b,k,offset)
  const part=layer.part(mat)
  for(let i=0;i<8;i++){
    const j=(i+1)%8
    quad(part,bottom[i],bottom[j],top[j],top[i],rgb,[0,y])
  }
  for(const [ring,swap] of [[top,false],[bottom,true]]){
    const n=point(0,swap?-1:1,0),base=part.count
    for(const v of ring)part.vertex(v,n,v.x,v.z,rgb)
    for(let i=1;i<7;i++)part.i.push(base,base+i+Number(swap),base+i+Number(!swap))
  }
}

function building(tiles,lot,seed){
  const p={...lot,tx:Math.sin(lot.yaw),tz:-Math.cos(lot.yaw)}
  const m=tiles.layer(p),detail=tiles.layer(p,true)
  const f=random(seed,'architecture',p.id)
  const w=lot.width,d=w*f(.72,1.04),height=lot.height
  const tall=p.style==='spire'||p.style==='beacon',dock=p.style==='decks',hero=p.style==='beacon'
  const finish=f()<.45?steel:concrete
  const crown=hero?orange:f()<.26?bone:steel
  const glass=scale(f()<.53?[.095,.177,.218]:[.114,.135,.158],f(.63,1.24))
  const lamp=hero||f()<.27?'saffron':'ice'
  const podium=Math.min(height*.21,14)
  const roof=height*(tall?.84:.935)
  drum(m,p,w,d,0,podium,scale(finish,.87),'shell',.96)
  drum(m,p,w*.985,d*.986,podium-.35,podium+.3,bone,'alloy')
  const count=height>72?3:height>32?2:1,period=(roof-podium)/count
  const ratio=tall?.76:dock?.91:.86
  for(let k=0;k<count;k++){
    const start=podium+k*period,end=start+period
    const width=w*ratio*(1-k*(tall?.12:.033)),depth=d*ratio*(1-.05*k)
    const s=hero?.097:dock?.057:.156
    drum(m,p,width,depth,start+.12,end-.15,glass,'windows',tall?.914:1,s)
    drum(m,p,width*1.07,depth*1.07,end-.35,end+.24,crown,'alloy',.995,s)
    // Keep major fins in the skyline. Narrow louvers and lanterns drop
    // out with the nearby detail layer, leaving the inhabited volume.
    const nw=Math.max(.36,w*.072)
    for(const dir of [-1,1]){
      const dx=dir*(width*.5-nw*.16)
      beam(m,p,dx,start,0,nw,period,depth*.23,finish,'shell')
      beam(detail,p,dx,start+.5,depth*.124,nw*.45,period-1,.16,light,lamp)
    }
    for(let y=start+3.45;y<end-.68;y+=dock?2.36:4.7){
      const size=mix(1,tall?.914:1,(y-start)/period)
      drum(detail,p,width*size+.54,depth*size+.54,y,y+(dock?.41:.16),crown,'alloy',1,s)
    }
  }
  const cap=roof+(height-roof)*.7
  drum(m,p,w*.61,d*.61,roof,cap,crown,'shell',tall?.53:.91)
  drum(m,p,w*(tall?.34:.59),d*(tall?.34:.59),cap-.13,cap+.32,light,lamp)
  if(tall){
    beam(m,p,0,cap,0,w*.068,height-cap,w*.061,steel)
    beam(m,p,0,height-.41,0,w*.078,.47,w*.078,light,'saffron')
  }else{
    beam(m,p,w*.06,cap,0,w*.26,height-cap,d*.39,obsidian)
    for(let k=-1;k<=1;k++)beam(detail,p,-w*.16,cap,k*d*.12,w*.13,1.15,d*.096,finish)
  }
  for(let i=0;i<4;i++){
    const a=TAU*(i+.5)/4
    beam(detail,p,Math.sin(a)*w*.55,.2,Math.cos(a)*d*.55,w*.12,podium+.6,d*.12,steel)
  }
}
export function city(tiles,plots,seed){
  for(const lot of plots)building(tiles,lot,seed)
}


// Short footbridges connect occupied floors. Reject any span too low to
// cross a carriageway, or one that would go through another building.
export function concourse(tiles,plots,track,seed){
  const reach=64
  const edges=[]
  const distance=(v,w)=>Math.hypot(v.x-w.x,v.z-w.z)
  const degree=new Map()
  for(let i=0;i<plots.length;i++)for(let j=i+1;j<plots.length;j++){
    const a=plots[i],b=plots[j],length=distance(a,b)
    if(length>reach)continue
    const f=random(seed,'hall',a.id,b.id)
    if(f()>.47)continue
    edges.push({a,b,length,weight:length*f(.81,1.56),f})
  }
  edges.sort((a,b)=>a.weight-b.weight)
  const accepted=[]
  for(const {a,b,length,f} of edges){
    if((degree.get(a)??0)>=2||(degree.get(b)??0)>=2)continue
    const tx=(b.x-a.x)/length,tz=(b.z-a.z)/length
    function distanceTo(v){
      const u=clamp(tx*(v.x-a.x)+tz*(v.z-a.z),0,length)
      return Math.hypot(v.x-a.x-tx*u,v.z-a.z-tz*u)
    }
    const min=Math.max(a.y+10,b.y+10, ...track.rows.filter(r=>distanceTo(r)<track.width*.5+6).map(r=>r.y+10))
    const max=Math.min(a.y+a.height*.73,b.y+b.height*.73)-3
    if(min>=max||plots.some(p=>p!==a&&p!==b&&distanceTo(p)<p.radius+1))continue
    const p={x:(a.x+b.x)*.5,z:(a.z+b.z)*.5,y:f(min,max),tx,tz}
    if(accepted.some(v=>Math.abs(p.y-v.y)<6&&distanceTo(v)<12))continue
    const m=tiles.layer(p),detail=tiles.layer(p,true)
    const w=f(2.4,4.1)
    beam(m,p,0,0,0,w,.37,length,bone,'shell')
    beam(m,p,0,.369,0,w*.84,2.52,length-.46,[.124,.225,.286],'windows')
    beam(m,p,0,2.88,0,w,.4,length,steel,'shell')
    for(let d=-length/2+3.8;d<length/2-3;d+=3.8){
      beam(detail,p,0,.23,d,w*.93,2.8,.26,bone)
    }
    for(const dir of [-1,1])beam(m,p,w*dir*.51,.17,0,.12,.17,length,light,f()<.26?'saffron':'ice')
    for(const v of [a,b])degree.set(v,(degree.get(v)??0)+1)
    accepted.push(p)
  }
  return accepted.length
}
