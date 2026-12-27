// A top-down diagnostic for packed stones. Compare only the high section
// above each rock's own fitted terrain. An overlap is a review candidate,
// not proof of a mesh intersection on vertically separated ledges.
const turn=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
const area=p=>Math.abs(p.reduce((v,a,i)=>v+turn(p[0],a,p[(i+1)%p.length]),0))*.5
function half(points){
  const ring=[]
  for(const p of points){
    while(ring.length>1&&turn(ring.at(-2),ring.at(-1),p)<=0)ring.pop()
    ring.push(p)
  }
  ring.pop()
  return ring
}
function hull(points){
  points.sort((a,b)=>a[0]-b[0]||a[1]-b[1])
  return half(points).concat(half(points.reverse()))
}
function clip(p,a,b){
  const q=[]
  let x=p.at(-1),d=turn(a,b,x)
  for(const y of p){
    const e=turn(a,b,y)
    if((d>=0)!==(e>=0)){
      const u=d/(d-e)
      q.push([x[0]+u*(y[0]-x[0]),x[1]+u*(y[1]-x[1])])
    }
    if(e>=0)q.push(y)
    x=y;d=e
  }
  return q
}
export function clusterAudit(){
  const stones=[]
  function add(points,root){
    if(points.length<3)return
    const ring=hull(points),m=area(ring)
    if(m<.01)return
    const z=ring.map(p=>p[1])
    stones.push({root,ring,m,l:ring[0][0],r:Math.max(...ring.map(p=>p[0])),t:Math.min(...z),b:Math.max(...z)})
  }
  function report(){
    let overlaps=0,severe=0,max=0,worst
    stones.sort((a,b)=>a.l-b.l)
    for(let i=0;i<stones.length;i++){
      const a=stones[i]
      for(let j=i+1;j<stones.length&&stones[j].l<a.r;j++){
        const b=stones[j]
        if(a.t>b.b||b.t>a.b)continue
        let p=a.ring
        for(let v=0;v<b.ring.length&&p.length>=3;v++)p=clip(p,b.ring[v],b.ring[(v+1)%b.ring.length])
        if(p.length<3)continue
        const share=area(p)/Math.min(a.m,b.m)
        if(share>.01)overlaps++
        if(share>.5)severe++
        if(share>max){max=share;worst=[a.root,b.root]}
      }
    }
    return {checked:stones.length,overlaps,severe,max,worst}
  }
  return {add,report}
}
