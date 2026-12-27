// A broken bole for the stock family. Every level follows the same
// centreline, grain, fractures, branch whorls and mats on the upper side.
import {limb,Model} from './mesh.mjs'
import {arr,mix,plus,point,ramp,random,scale,TAU,UP} from './math.mjs'
import {refitNormals} from './reduce.mjs'

const along=point(1,0,0)
const radial=a=>point(0,Math.cos(a),Math.sin(a))

// The cross cut borrows the exact end loop from the bark. The outer
// band draws back around the cambium, exposing the pale radial fracture.
function face(bark,cut,loop,sides,end,axis,sign,radius,ring){
  const n=axis.clone().multiplyScalar(sign),edge=[],inner=[]
  const vertex=(p,k,size,colour)=>cut.vertex(p,n,.5+size*Math.cos(k),.5+size*Math.sin(k),colour)
  const center=vertex(end,0,0,[.84,.71,.56])
  for(let i=0;i<sides;i++){
    const p=point().fromArray(bark.p,3*(loop+i)),a=TAU*i/sides
    edge.push(vertex(p,a,.487,[.37,.25,.17]))
    if(ring){
      const f=.905+.024*Math.sin(5*a+2)
      const w=end.clone().lerp(p,f).addScaledVector(n,-.027*radius)
      inner.push(vertex(w,a,.487*f,[.9,.75,.56]))
    }
  }
  const triangle=(a,b,c)=>cut.i.push(a,sign>0?b:c,sign>0?c:b)
  const rim=ring?inner:edge
  for(let i=0;i<sides;i++){
    const j=(i+1)%sides
    triangle(center,rim[i],rim[j])
    if(ring){
      triangle(inner[i],edge[i],edge[j])
      triangle(inner[i],edge[j],inner[j])
    }
  }
}

// Split along the grain in groups. The broad fibres survive at distance.
// Anchor each splinter inside the end so no change of tier can detach it.
function fracture(cut,id,level,c,n,radius,phase,sign){
  const groups=random(id,'split',sign)
  for(let i=0;i<5;i++){
    const angle=phase+TAU*(i+groups(-.15,.15))/5
    const size=groups(.56,.85),reach=groups(.32,.94),towards=radial(angle)
    for(let j=0;j<[4,2,1][level];j++){
      const r=random(id,'fibres',sign,i,j)
      const a=angle+(j?(-1)**j*r(.07,.22):0)
      const base=plus(c,radial(a),radius*(size-r(0,.15)))
      const w=radius*(j?r(.025,.069):r(.073,.124))
      const length=radius*reach*(j?r(.44,.95):1)
      const q=plus(base,n,length).addScaledVector(towards,r(-.15,.09)*radius)
      const root=plus(base,n,-.49*radius)
      const path=level?[root,q]:[root,plus(base,n,.11*radius),q]
      const radii=level?[w,.08*w]:[w,.84*w,.056*w]
      limb(cut,path,radii,[5,4,3][level],{cap:'both',tile:.31,
        color:t=>scale([.94,.76,.51],.47+.5*t),flute:(_t,_d,a)=>1+.19*Math.cos(a*2)})
    }
  }
}

function collars(bark,cut,id,level,at,width,whorls){
  const rng=random(id,'whorls')
  for(let i=0;i<whorls;i++){
    const center=(i+1+rng(-.22,.22))/(whorls+1)
    const orientation=rng(-.24,.24)
    for(const s of [-1,1]){
      const r=random(id,'collar',i,s)
      const t=center+s*r(.008,.04)
      const n=radial(orientation+s*r(.27,1.31)),w=width(t)
      const c=at(t),run=w*r(.34,1.22),side=w*r(.26,.64)
      const radius=w*r(.13,.25)
      const pos=u=>plus(c,n,w*.56+(w*.44+run)*u).addScaledVector(along,u*(.62+.38*u)*side)
      const times=level===0?[0,.2,.34,.49,.79,1]:level===1?[0,.36,.64,1]:[0,.43,1]
      const path=times.map(pos),sides=[9,6,4][level],first=bark.count
      limb(bark,path,times.map(q=>radius*(.94-.4*q+.86*(1-ramp(.02,.53,q)))),sides,
        {tile:.32,contour:true,flute:(t,n,a)=>1+.073*Math.cos(3*a+1.5*t),
          color:u=>scale([.73,.65,.53],.52+.48*ramp(.1,.6,u)),move:(p,j,k,a)=>{
            if(j===times.length-1)p.addScaledVector(n,radius*(.25*Math.cos(2*a)+.14*Math.sin(a+2)))
          }})
      const startAxis=path[1].clone().sub(path[0]).normalize()
      const endAxis=path.at(-1).clone().sub(path.at(-2)).normalize()
      face(bark,bark,first,sides,path[0],startAxis,-1,radius,false)
      face(bark,cut,first+(path.length-1)*(sides+1),sides,path.at(-1),endAxis,1,radius,!level)
    }
  }
}

function cushions(moss,id,level,at,width,lean){
  const groups=random(id,'carpet')
  for(let i=0;i<5;i++){
    const center=(i+groups(.48,.62))/5,side=lean+groups(-.47,.47)
    for(let j=0;j<(level===2?1:3);j++){
      const f=random(id,'mat',i,j)
      const t=center+f(-.03,.03),a=side+(j?(-1)**j*f(.23,.41):0)
      const length=j?f(.063,.155):f(.14,.245)
      const left=Math.max(.046,t-length*.5),right=Math.min(.954,t+length*.5)
      const strength=j?f(.18,.29):f(.28,.365)
      const colour=scale([.61,.71,.41],f(.73,1.13)),steps=[7,4,3][level]
      const path=[],sizes=[]
      for(let k=0;k<=steps;k++){
        const u=k/steps,q=mix(left,right,u),n=radial(a+.096*Math.sin(5*u+t*26))
        const weight=Math.sin(u*Math.PI)**.62
        const height=width(q)*(.67+.184*weight)
        path.push(plus(at(q),n,height))
        sizes.push(width(q)*strength*(.1+weight*(1+.11*Math.sin(15*u+side))))
      }
      limb(moss,path,sizes,[7,5,4][level],{tile:.36,cap:'both',contour:true,
        color:colour,shade:(_q,n)=>.56+.42*ramp(-.4,.7,n.y),flute:(t,n,a)=>1+.095*Math.sin(3*a+t*7)})
    }
  }
}

export function fallenBole(variant,{length,radius:R},level){
  const id='windthrow-'+variant,model=new Model(id+'-'+level)
  const bark=model.part('bark'),cut=model.part('heartwood'),moss=model.part('moss')
  const at=t=>point(length*(t-.5),-.1*R*t,R*.34*Math.sin(4*t))
  const width=t=>R*(1.12-.38*t+.048*Math.sin(t*24))
  const phases=random(id,'failure'),phase=phases(0,TAU)
  const sides=[28,16,12][level],steps=[21,11,7][level]
  const spine=arr(steps+1,j=>at(j/steps))
  limb(bark,spine,spine.map((_,j)=>width(j/steps)),sides,{tile:.83,contour:true,color:[.79,.72,.64],
    flute:(t,d,a)=>1+.043*Math.sin(4*a+2*t+phase)+.028*Math.cos(3*a-t)+.014*Math.sin(9*a+3*t),
    shade:(q,n)=>.57+.36*ramp(-.45,.54,n.y),
    move:(q,i,k,a)=>{
      const t=i/steps,x=a+phase
      const tear=.22*Math.sin(2*x)+.126*Math.cos(3*x+.6)+.055*Math.sin(7*x)
      q.x+=R*tear*(1-ramp(0,.13,t)-.81*ramp(.87,1,t))
    }})
  for(const sign of [-1,1]){
    const t=(sign+1)/2,c=at(t),end=t*steps
    const axis=spine[end].clone().sub(spine[end-sign]).multiplyScalar(sign).normalize()
    face(bark,cut,end*(sides+1),sides,c,axis,sign,width(t),level<2)
    fracture(cut,id,level,c,axis.multiplyScalar(sign),width(t),phase+sign,sign)
  }
  collars(bark,cut,id,level,at,width,Math.round(length*.87)+1)
  cushions(moss,id,level,at,width,mix(-.43,.43,phases()))
  const start=at(0),end=at(1)
  const inspect=[{name:'Fracture',point:start.toArray(),eye:plus(start,along,-6*R).addScaledVector(UP,R*.8).toArray(),width:4.7*R},
    {name:'Grain',point:end.toArray(),eye:plus(end,along,3.8*R).addScaledVector(radial(1.13),4*R).toArray(),width:4.2*R},
    {name:'Upper bark',point:at(.51).toArray(),eye:plus(at(.51),UP,6.41*R).toArray(),width:6.37*R}]
  model.tags={growth:'fallen trunk',closed:true,id,level,start:start.toArray(),end:end.toArray(),radius:R,inspect,
    shading:model.parts().map(m=>refitNormals(m))}
  return model
}
