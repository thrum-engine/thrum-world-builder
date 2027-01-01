// Match a handoff to the actual left-to-left interval of the outgoing take.
// The last stride may begin after the last stored contact and wrap to frame zero.
export function strideAt(c,t){
  const starts=c.row.landings??[0],n=starts.length
  let i=n-1
  for(let j=0;j<n;j++)if(starts[j]<=t)i=j
  const from=starts[i],to=i+1<n?starts[i+1]:starts[0]+c.long
  const span=to-from,elapsed=t<from?t+c.long-from:t-from
  return {i,phase:elapsed/span,span}
}

// A catalogue can contain several recordings of the same step. An older
// catalogue with one exit per gait is still playable.
export function exitAt(c,t,next,clips){
  const {i,phase,span}=strideAt(c,t)
  const first=clips.get(next.name),chosen=clips.get(first?.row.strides?.[i])??first
  const late=((phase-next.phase)%1+1)%1
  return {chosen,phase,late,seconds:late*span,span}
}
