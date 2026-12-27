// A clonal patch of Oxalis. Each petiole supports a single leaf divided
// into three folded, notched leaflets. Stalks and blooms sprout separately.
import sharp from 'sharp'
import {join} from 'node:path'
import {random,point,UP,arr,polar,plus,scale,blend,mix,clamp,TAU,ramp,noise} from './math.mjs'
import {Model,limb} from './mesh.mjs'

// A pigment plate with radial venation. The narrow petal strip is separate
// from the leaf pigment. The last 4% remains neutral for stalks and anthers.
export async function sorrelMap(dir){
  const n=512,bytes=Buffer.alloc(n*n*3)
  const {sqrt,abs,min,sin,cos,exp,atan2,pow}=Math
  for(let j=0,k=0;j<n;j++)for(let i=0;i<n;i++,k+=3){
    const u=(i+.5)/n,v=1-(j+.5)/n
    const dust=(noise(i*.39,j*.39,74)-.5)*.11
    let color
    if(u<.652){
      const x=(u-.326)/.475,y=clamp((v-.05)/.89)
      const a=atan2(abs(x),.094+y),r=sqrt(x*x+y*y)
      const waves=.059*sin(10*r+x*2.)+.018*cos(r*24-x)
      const spine=exp(-174*abs(x))*(1-ramp(.34,.79,r))
      const rails=pow(.5+.5*cos((a+.18*abs(x)+waves*.51)*39),18)
      const filaments=pow(.5+.5*cos(187*(r-.48*a+waves*.19)),5)
      const tissue=noise(i*.022,j*.027,363)+.49*noise(i*.081,j*.089,817)
      const chevron=exp(-160*(y-.52+.39*abs(x)+.046*tissue)**2)
      const pigment=.68+.22*tissue+.16*chevron+.11*rails-.055*filaments+.44*spine+dust
      const light=ramp(.015,.38,r)
      const c=blend([168,176,68],[115,153,51],light)
      color=c.map((a,q)=>a*pigment+(q===0?12*rails:0))
    }else if(u<.94){
      const x=abs((u-.795)/.125)
      const strand=exp(-550*x*x)+.7*exp(-690*(x-.37*pow(v,.64))**2)+.36*exp(-520*(x-.62*v)**2)
      color=blend([252,199,71],[253,238,247],ramp(.03,.4,v))
      color=blend(color,[168,39,77],.64*min(1,strand)*(1-ramp(.65,1,v)))
    }else color=[255,255,255]
    for(let b=0;b<3;b++)bytes[k+b]=clamp(Math.round(color[b]),0,255)
  }
  await sharp(bytes,{raw:{width:n,height:n,channels:3}}).png().toFile(join(dir,'oxalis.png'))
}
function stalk(m,p,q,l,phase,width,r){
  const mid=p.clone().lerp(q,.58).add(polar(r(0,TAU),r(.004,.012)))
  if(l>=1){
    // Keep the crossed outline for flowers and the middle tier. Once
    // petioles project below a pixel, alternate their heading across the
    // patch. Keep the original emergence, leaf junction and wind phase.
    const tip=[0,.13,0,phase],foot=[0,0,0,phase]
    const axis=Math.atan2(q.z,q.x)+phase*TAU
    const light=l>=2&&width<.0009
    for(const a of light?[axis+2.4]:[axis,axis+TAU/4]){
      const k=m.count,v=polar(a,light?.002448:l===2?.0017:.00166),normal=polar(a+TAU/4)
      m.vertex(plus(p,v,-1),normal,.959,.91,[.147,.084,.016],foot)
      m.vertex(plus(p,v),normal,.983,.91,[.147,.084,.016],foot)
      m.vertex(q,normal,.971,.26,[.281,.349,.075],tip)
      m.i.push(k,k+1,k+2)
    }
    return
  }
  const path=[p,mid,q],first=m.count
  limb(m,path,[width,width*.82,width*.74],5,{
    color:t=>blend([.127,.045,.009],[.288,.362,.078],t),
    wind:t=>[0,.13*t*t,0,phase],tile:.17,cap:'end',pith:true})
  for(let i=first;i<m.count;i++){
    m.uv[i*2]=.958+m.uv[i*2]*.028
    m.uv[i*2+1]=.9+.71*m.uv[i*2+1]
  }
}

const heart=[[0,0],[.17,.19],[.44,.45],[.65,.546],[.79,.537],[.9,.465],[.972,.359],[1,.263],[.963,.155],[.892,.079],[.764,0]]
// A flared shoulder keeps the notch open at the walking-distance tier.
const simple=[[0,0],[.58,.587],[1.04,.392],[.764,0]]
const petal=[[0,0],[.13,.089],[.29,.19],[.48,.312],[.654,.397],[.754,.423],[.831,.412],[.896,.356],[.949,.28],[.991,.18],[1,.104],[.992,.052],[.971,0]]
const rounded=[[0,0],[.7,.34],[1,0]]
// Triangulate each half around stations on the folded midrib. Additional
// concentric rings add little shape here. Keep the notch, petal outline,
// UVs, growth axis and the same lighting function on all new vertices.
function halves(m,edge,vertex,stops){
  const axis=[vertex(0,0),...stops.map(t=>vertex(t,0)),vertex(edge.at(-1)[0],0)]
  for(const sign of [-1,1]){
    let k=1,prev=axis[0]
    const emit=(a,b,c)=>sign===1?m.i.push(a,b,c):m.i.push(a,c,b)
    for(let i=1;i<edge.length;i++){
      const [t,s]=edge[i],v=i===edge.length-1?axis.at(-1):vertex(t,s*sign)
      const mid=.5*(edge[i-1][0]+t)
      while(k<axis.length-2&&mid>(stops[k-1]+stops[k])*.5){
        emit(axis[k],prev,axis[k+1]);k++
      }
      emit(axis[k],prev,v)
      prev=v
    }
  }
}
function leaflet(m,base,axis,side,normal,length,fold,tint,phase,level,bloom=false,junction){
  const wave=Math.sin((axis.x*5+axis.z*14)+phase)
  const flat=!bloom&&level===3&&fold<.66,steep=ramp(.36,.64,fold)
  function vertex(t,s){
    if(junction!=null&&t===0&&s===0)return junction
    const h=bloom?.88*t-.52*t*t+.36*s*s+wave*s*.18+.022*Math.sin(t*7):fold*Math.abs(s)*(flat?mix(.729,.565,steep):1)+(.17*t-.29*t*t)+.042*wave*s*t
    const p=base.clone().addScaledVector(axis,t*length).addScaledVector(side,s*length).addScaledVector(normal,h*length)
    const n=plus(normal,axis,bloom?1.04*t-.88:.58*t-.17).addScaledVector(side,bloom?-.72*s-wave*.18:-Math.sign(s)*fold).normalize()
    const rgb=scale(tint,(bloom?.84:.68)+.34*t-.047*Math.abs(s))
    return m.vertex(p,n,bloom?.795+s*.259:.326+s*.475,.95-t*.89,rgb,[0,.13,.076*t,phase])
  }
  if(level===0)return halves(m,bloom?petal:heart,vertex,bloom?[.22,.54,.79]:[.22,.484,.644])
  if(level===1){
    if(bloom)return halves(m,rounded,vertex,[.431])
    const root=vertex(0,0),notch=vertex(.764,0)
    for(const sign of [1,-1]){
      let v=root
      for(const [t,s] of simple.slice(1,-1)){
        const w=vertex(t,sign*s)
        if(sign>0)m.i.push(notch,v,w)
        else m.i.push(notch,w,v)
        v=w
      }
    }
    return
  }
  if(bloom){
    if(level===3){
      const k=vertex(0,0),a=vertex(.914,.367),b=vertex(.914,-.367)
      m.i.push(k,a,b)
      return
    }
    const l=vertex(0,0),r=vertex(1,0)
    const w=vertex(.7,.34),e=vertex(.7,-.34)
    m.i.push(l,w,r,l,r,e)
    return
  }
  if(flat){
    // Only collapse shallow creases. The far side of a folded heart
    // still shows up in silhouette from the height of the leaf.
    const t=mix(.929,.88,steep),w=.674
    const k=vertex(0,0),a=vertex(t,w),c=vertex(t,-w)
    m.i.push(k,a,c)
    return
  }
  // Hold the projected area as the central notch recedes below one pixel.
  const k=vertex(0,0),a=vertex(.741,.629),b=vertex(1.013,0),c=vertex(.741,-.629)
  m.i.push(k,a,b,k,b,c)
}

function head(m,q,n,spin,length,fold,tint,phase,level,bloom){
  const count=bloom?5:3
  // A distant petal can share its throat with its neighbours, leaving
  // room to keep the midrib of steeply folded leaves in the same budget.
  const joint=level&&(!bloom||level===3)?
    m.vertex(q,n,bloom?.795:.326,.95,scale(tint,bloom?.84:.68),[0,.13,0,phase]):null
  for(let j=0;j<count;j++){
    const a=spin+j*TAU/count
    const axis=polar(a)
    axis.addScaledVector(n,-axis.dot(n)).normalize()
    const side=point().crossVectors(axis,n).normalize()
    leaflet(m,q,axis,side,n,length*(1+.074*Math.sin(17*a)),fold,tint,phase,level,bloom,joint)
  }
  if(bloom&&level===0){
    // Under the flower five small sepals wrap the junction with the stalk.
    for(let j=0;j<5;j++){
      const d=polar(spin+(j+.5)*TAU/5),s=point().crossVectors(d,n).normalize()
      const a=plus(q,n,-.002),b=plus(q,d,.0026),end=plus(plus(q,d,.006),n,.0021)
      const w=[0,.13,0,phase],k=m.count
      const color=[.22,.34,.071]
      m.vertex(a,d,.967,.9,color,w)
      m.vertex(plus(b,s,.0014),d,.98,.62,color,w)
      m.vertex(end,plus(d,n,-.32).normalize(),.967,.23,color,w)
      m.vertex(plus(b,s,-.0014),d,.955,.62,color,w)
      m.quad(k,k+3,k+2,k+1)
    }
    for(let i=0;i<10;i++){
      const p=plus(q,polar(TAU*i/10,.00212)).addScaledVector(n,(i%2?.0063:.00437))
      const first=m.count
      limb(m,[q,p,p.clone().addScaledVector(n,.0009)],[.00025,.00051,.00026],3,
        {color:t=>blend([.93,.77,.21],[1,.48,.015],t),wind:()=>[0,.13,0,phase],tile:.016,cap:'end'})
      for(let k=first;k<m.count;k++){
        m.uv[k*2]=.956+.029*m.uv[k*2]
        m.uv[k*2+1]=.5+.32*m.uv[k*2+1]
      }
    }
  }
}

// Below the width of an individual heart, three blades can read as
// one disc. Conserve area with an equilateral facet in the plane of
// the leaves. Sink the centre half a millimetre over the petiole so
// its tip passes through the facet after quantisation. Keep the same
// wind phase and weights at the joint. Flowers retain their own petals.
function disc(m,q,n,spin,length,tint,phase){
  const first=m.count,ray=polar(spin)
  ray.addScaledVector(n,-ray.dot(n)).normalize()
  const across=point().crossVectors(ray,n).normalize()
  for(let i=0;i<3;i++){
    const t=TAU*i/3
    const axis=ray.clone().multiplyScalar(Math.cos(t)).addScaledVector(across,Math.sin(t))
    const p=plus(plus(q,n,-.00056),axis,1.23*length),normal=plus(n,axis,.25).normalize()
    m.vertex(p,normal,.326+.202*Math.sin(t),.51+.225*Math.cos(t),scale(tint,.87),[0,.13,0,phase])
  }
  m.i.push(first,first+2,first+1)
}

export function sorrel(id,level,collapse=[]){
  const model=new Model('sorrel-'+id+'-'+level)
  const m=model.part('sorrel')
  const count=[11,17,9,15][id],specimens=[],blooming=id===1||id===2
  const side=random('rhizome',id)(0,TAU)
  for(let i=0;i<count+(blooming?1:0);i++){
    const r=random('sorrel',id,i),bloom=i===count
    const angle=i*2.39996323+side+r(-.31,.31)
    const phase=r(),t=bloom?.24:Math.sqrt(i/count)
    const out=t*(id===1?.146:.119)
    const p=polar(angle,out*.69,-.039)
    const y=bloom?.152:r(.067,.12)*mix(1.11,.61,t*t)
    const q=polar(angle,out+r(-.008,.01),y)
    const n=polar(angle+r(-1.6,1.6),bloom?.286:r(.08,.51),1).normalize()
    const size=bloom?.015:r(.021,.036)*(i===0?1.07:1)
    const tilt=id===2?r(.36,.79):r(-.06,.39)
    const tint=bloom?[.99,.98,.98]:scale(blend([.67,.82,.59],[.98,.92,.57],r()*.81),r(.65,1.05)*mix(1.05,.72,t))
    stalk(m,p,q,level,phase,bloom?.00097:.00083,r)
    if(!bloom&&level===3&&collapse.includes(i))disc(m,q,n,angle+.27,size,tint,phase)
    else head(m,q,n,angle+.27,size,tilt,tint,phase,level,bloom)
    specimens.push({q:q.toArray(),size,bloom,tilt})
  }
  const visible=specimens.toSorted((a,b)=>b.q[1]-a.q[1])
  const leaf=visible.find(p=>!p.bloom)
  const inspect=[
    {name:'blade',point:leaf.q,width:leaf.size*2.69,yaw:25,pitch:72},
    {name:'petiole',point:leaf.q,width:.061,yaw:127,pitch:-47},
    {name:'rhizome',point:[.0,.015,0],width:.29,yaw:80,pitch:-14}]
  if(blooming){
    const point=visible.find(p=>p.bloom).q
    inspect.push({name:'flower',point,width:.043,yaw:124,pitch:45},{name:'calyx',point,width:.031,yaw:-61,pitch:-27})
  }
  model.tags={specimens,inspect,variant:id,level,collapse,growth:'creeping rhizome'}
  return model
}



// Preserve conspicuous tips and distinct folds. Compare small flat heads
// and sheltered inner growth. Neither prediction wins without a screen test.
export function* sorrelTrials(source){
  const {specimens,variant}=source.tags
  const leaves=specimens.map(({size,tilt,bloom},i)=>({i,bloom,weight:size*(1+Math.abs(tilt))})).filter(l=>!l.bloom)
  const light=leaves.toSorted((a,b)=>a.weight-b.weight)
  const seen=new Set()
  for(const fraction of [.45,.29,.2,.1])for(const order of [light,leaves]){
    const mask=order.slice(0,Math.max(1,Math.floor(leaves.length*fraction))).map(l=>l.i).sort((a,b)=>a-b)
    const key=mask.join('/')
    if(seen.has(key))continue
    seen.add(key)
    yield sorrel(variant,3,mask)
  }
}
