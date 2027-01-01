// A small set of parallel projections estimates how much additional cover
// a spray contributes. Protect the outer leaves before retiring overlaps.
const rays=[
  [.11,0],[.32,.22],[.32,-.22],[.55,.33],[.55,0],[.55,-.33],
  [.76,.22],[.76,-.22],[.91,0]
]
// Keep the plan local to a single plant. Removing an item at the middle
// tier also removes it in the distance. A stem, inspection subject or
// height-setting tip can be protected without changing the growth stream.
export function thinSprays(items,{perTip=0,protect,mid,far,folds}){
  if(items.length<16||items.length>65535)return
  const remain=new Map()
  let length=0
  for(const item of items){
    const pin=item.origin??item.root
    remain.set(pin,1+(remain.get(pin)??0))
    length+=item.along.length()
  }
  // About three bins along a typical shoot. At a coarser scale, two
  // separate leaves too easily look like a single patch of colour.
  const scale=3.45*items.length/length
  const side=128,area=side*side,N=7*area
  const count=new Uint16Array(N),last=new Uint16Array(N)
  const indices=new Int32Array(7*rays.length*items.length)
  let n=0,id=0,outside=false
  function mark(plane,u,v){
    const i=Math.round(u),j=Math.round(v)
    if(i< -64||i>=64||j< -64||j>=64){outside=true;return}
    const k=plane*area+(64+i)*side+64+j
    if(last[k]===id)return
    last[k]=id;count[k]++;indices[n++]=k
  }
  const order=[]
  for(const item of items){
    const {along:a,across:b,normal:d,options:o}=item
    const pin=item.origin??item.root,begin=n
    id++
    outside=false
    for(const [t,u]of rays){
      const offset=4*u*u*o.cup+o.arc*t*t
      const w=u+o.turn*t*t
      const x=(pin.x+t*a.x+b.x*w+d.x*offset)*scale
      const y=(pin.y+t*a.y+b.y*w+d.y*offset)*scale
      const z=(pin.z+t*a.z+b.z*w+d.z*offset)*scale
      mark(0,x,y);mark(1,z,y);mark(2,x,z)
      mark(3,.7071*(x+z),y);mark(4,.7071*(x-z),y)
      mark(5,x,.7071*(y-z));mark(6,z,.7071*(x+y))
    }
    if(!outside&&n>begin)order.push({item,pin,begin,end:n})
  }
  // A spray can be hidden from six directions and still span a bright
  // gap from the seventh. Give its most exposed view a say in the order.
  // Charge each bin once, even when a spray is seen edge on.
  const views=new Float64Array(7)
  function exposed(begin,end,alone){
    views.fill(0)
    let sum=0
    for(let i=begin;i<end;i++){
      const bin=indices[i],n=count[bin]
      if(alone&&n!==1)continue
      const cost=1/n
      sum+=cost
      views[Math.floor(bin/area)]+=cost
    }
    return sum
  }
  for(const r of order){
    const score=exposed(r.begin,r.end,false)
    const cover=(score/7+Math.max(...views))/(2*rays.length)
    r.score=.35*score/(r.end-r.begin)+.65*cover
  }
  order.sort((a,b)=>a.score-b.score)
  let retired=0
  for(const {item,pin,begin,end} of order){
    if(retired>=items.length*far)break
    if(item===protect||item.lock||remain.get(pin)<=perTip)continue
    // Recheck the live cover after every removal. Never lose a majority
    // of the samples in any one projection.
    const loss=exposed(begin,end,true)
    if(loss>(end-begin)*.34||2*Math.max(...views)>rays.length)continue
    for(let i=begin;i<end;i++)count[indices[i]]--
    remain.set(pin,remain.get(pin)-1)
    item.dropAt=retired<items.length*mid?1:2
    retired++
  }
  // Spend extra faces on the folds that can be seen. A fold can
  // flatten once on retreat and never has to open farther away.
  if(folds){
    const kept=order.filter(({item})=>!item.dropAt)
    for(const {item} of order)if(item.dropAt===2)item.flatAt=1
    for(const [i,{item}] of kept.entries()){
      const rank=(kept.length-i-1)/kept.length
      item.flatAt=rank<folds.far?3:rank<folds.mid?2:1
    }
  }
}
