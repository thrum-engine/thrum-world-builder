// A shed petiole keeps its curve as it gets smaller. Clock the three
// sections in opposite directions so the strip stays visible from the
// side. Bring its final centre exactly to the base of the blade.
import {UP,plus,point} from './math.mjs'
import {limb} from './mesh.mjs'
import {fitBlade} from './leaf-fit.mjs'
import {fitCrease} from './blade-transfer.mjs'

export function petiole(m,path,radii,color,level){
  const pitch=.006
  if(!level){
    limb(m,path,radii,3,{color,taperUV:true,tile:pitch})
    return
  }
  let run=0
  for(const [i,p] of path.entries()){
    if(i>0)run+=p.distanceTo(path[i-1])
    const dir=path[Math.min(2,i+1)].clone().sub(path[Math.max(0,i-1)]).normalize()
    const right=point().crossVectors(dir,UP).normalize()
    const up=point().crossVectors(right,dir).normalize()
    const r=radii[i]
    for(const k of [-1,1]){
      const half=k*r*(i===2?.84:1)
      const x=.96*half,y=(i===2?0:.19*r)+(i===1?-.82:.82)*half
      const position=plus(p,right,x).addScaledVector(up,y)
      m.vertex(position,plus(up,right,.66*k).normalize(),.5+x/pitch,1-run/pitch,color)
    }
    const a=m.count
    if(i)m.quad(a-4,a-3,a-1,a-2)
  }
}

// Wrap the reduced crease around the ink of this individual chart,
// without spending vertices on empty corners. The atlas and its full
// mesh can still be shared with a living canopy.
function hem(m,{data,info:{width:w,height:h}},centre,margin){
  const a=m.uv[1],b=m.uv.at(-1),u=m.uv.filter((_,k)=>!(k%2))
  const start=Math.floor(Math.min(...u)*w),last=Math.ceil(Math.max(...u)*w)
  const bands=[]
  for(let j=Math.floor(h*b);j<=Math.floor(h*a);j++){
    let l=start,r=last
    while(l<=last&&data[j*w+l]<32)l++
    if(l>last)continue
    while(r>l&&data[j*w+r]<32)r--
    bands.push([(j-margin)/h,(j+margin+1)/h,(l-margin)/w,(r+1+margin)/w])
  }
  const knots=m.uv.filter((_,k)=>k%6===1)
  const layout=fitBlade(bands,knots,{centre,left:start/w,right:last/w})
  for(let i=0;i<knots.length;i++){
    const j=i*3+1,c=m.uv[2*j]
    for(const k of [-1,1]){
      const v=j+k
      const u=c+k*Math.max(.012,k*(layout[i][k>0?2:1]-c))
      const ratio=(u-c)/(m.uv[2*v]-c)
      for(let q=0;q<3;q++){
        const t=m.p[3*j+q]
        m.p[3*v+q]=t+(m.p[3*v+q]-t)*ratio
      }
      m.uv[2*v]=u
    }
  }
}

export function fitFallen(models,material,alpha,charts){
  const source=models[0].surfaces[material],target=models[1].surfaces[material]
  const salal=material==='verge',pin=salal?1:4
  const centre=target.uv[2*pin]<.5?.25:.75
  hem(target,alpha,centre,salal?1.5:3)
  models[1].tags.transfer=fitCrease(source,target,alpha,charts,
    {columns:salal?3:5,rows:salal?7:4,pin,weight:.002,floor:salal})
}
