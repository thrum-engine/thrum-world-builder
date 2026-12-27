// Partition already placed, non-instancable details into compact draws.
// Split where a plane can reject the most geometry. For an arbitrary
// direction the mean projected length of a box is proportional to the sum
// of its extents. A minimum work per draw and a hard count bound keep
// sparse ground cover from becoming hundreds of tiny submissions.
import assert from 'node:assert/strict'

const empty=()=>[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity,0]
const width=b=>b[3]-b[0]+b[4]-b[1]+b[5]-b[2]
function add(b,item){
  for(let k=0;k<3;k++){
    b[k]=Math.min(b[k],item.lo[k])
    b[k+3]=Math.max(b[k+3],item.hi[k])
  }
  b[6]+=item.cost
  return width(b)*b[6]
}
const centre=(q,k)=>q.hi[k]+q.lo[k]
function cut(items,minimum){
  const n=items.length
  if(n<2)return
  const side=new Float64Array(n),cost=new Float64Array(n)
  let gain=0,best
  for(let k=0;k<3;k++){
    const order=items.slice().sort((a,b)=>centre(a,k)-centre(b,k))
    const left=empty(),right=empty()
    for(let i=0;i<n;i++){
      side[i]=add(left,order[i])
      cost[i]=left[6]
    }
    const original=side[n-1]
    if(left[6]<2*minimum||original===0)break
    for(let i=n-1;i>0;i--){
      const after=side[i-1]+add(right,order[i])
      if(right[6]<minimum||cost[i-1]<minimum||centre(order[i-1],k)===centre(order[i],k))continue
      if(original-after>gain){
        gain=original-after
        best={gain,order,index:i}
      }
    }
  }
  return best
}
export function spatialBatches(input,maximum,minimum=1){
  assert(Number.isSafeInteger(maximum)&&maximum>0&&maximum<=1024&&Number.isFinite(minimum)&&minimum>0)
  if(!input.length)return []
  for(const q of input)assert(Number.isFinite(q.cost)&&q.cost>0&&q.lo.length===3&&q.hi.length===3&&
    q.lo.every((x,k)=>Number.isFinite(x)&&Number.isFinite(q.hi[k])&&q.hi[k]>=x))
  const batch=items=>({items,next:cut(items,minimum)})
  const batches=[batch(input)]
  while(batches.length<maximum){
    let target=-1,gain=0
    for(const [i,{next}] of batches.entries()){
      if(next&&next.gain>gain){target=i;gain=next.gain}
    }
    if(target===-1)break
    const {index,order}=batches[target].next
    batches.splice(target,1,batch(order.slice(0,index)),batch(order.slice(index)))
  }
  return batches.map(b=>b.items)
}

