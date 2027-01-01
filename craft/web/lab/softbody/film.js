// Reads a clip of the motion study: turns relative to the parent as whole numbers, then the path of the hips. Its Python writes them, web/lab/motion.js plays them in the playground.
// Here they feed the test page and check.mjs. No three.js and no fetch, so both can use it.

import {quat} from './moves.js'

/// row: the clip's entry in clips.json; data: its file. `at(i)` is the pose at a frame, or between two; `kick` is how hard the clip jolts the hips, in g.
export function film({name,samples:n,fps,loop,bones,contacts=[],notes={},seat},data,{names,parent}){
  const m=bones.length,q=new Int16Array(data,0,4*n*m),path=new Float32Array(data.slice(8*n*m)),where=new Map(bones.map((b,k)=>[names.indexOf(b),k]))
  const wrap=i=>loop?i%n:Math.min(i,n-1)
  const long=n/fps,stands=(side,s)=>+contacts.some(c=>c.part.startsWith(side)&&(s>=c.start&&s<c.end||loop&&c.end>=long-.02&&s<c.end-long))
  return {name,frames:n,fps,loop,seat,kick:notes.kick_g??0,at(t){
    const a=wrap(Math.floor(t)),b=wrap(a+1),f=t-Math.floor(t),turns=[]
    names.forEach((_,j)=>{
      let l=[0,0,0,1]
      if(where.has(j)){
        const o=4*(a*m+where.get(j)),p=4*(b*m+where.get(j)),same=q[o]*q[p]+q[o+1]*q[p+1]+q[o+2]*q[p+2]+q[o+3]*q[p+3]<0?-f:f
        l=[0,1,2,3].map(d=>q[o+d]*(1-f)+q[p+d]*same);const s=1/Math.hypot(...l);l=l.map(v=>v*s)
      }
      turns[j]=parent[j]<0?l:quat.times(turns[parent[j]],l)
    })
    return {hips:[0,1,2].map(d=>path[3*a+d]*(1-f)+path[3*b+d]*f),turns,plant:contacts.length?[stands('Left',(a+f)/fps),stands('Right',(a+f)/fps)]:undefined,seat}
  }}
}
