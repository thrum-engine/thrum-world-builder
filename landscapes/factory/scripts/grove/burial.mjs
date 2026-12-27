// A tile can discard a buried face only if the WHOLE triangle lies below
// the lowest possible terrain at every point. Test the overlay of the two
// piecewise planar surfaces. Vertex tests alone miss gullies and saddles.
import assert from 'node:assert/strict'
import {floorAt} from './reach.mjs'

export function terrainOcclusion(spec,heights,clearance){
  const [l,t]=spec.origin,[w,h]=spec.size,s=spec.step
  assert(w>1&&h>1&&s>0&&Number.isFinite(s)&&heights.length===w*h&&clearance>0&&Number.isFinite(clearance))
  const project=(x,y,z)=>[(x-l)/s,(z-t)/s,y]
  const under=(x,z,y)=>x>=0&&z>=0&&x<=w-1&&z<=h-1&&y+clearance<floorAt(spec,heights,l+x*s,t+z*s)
  function edge([x,z,y],[a,b,c]){
    // All crossings with integer U, V and U - V. Follow an edge through
    // either orientation, including edges running along a terrain seam.
    for(let n=0;n<3;n++){
      const lo=n===0?x:n===1?z:x-z,hi=n===0?a:n===1?b:a-b
      const end=Math.max(lo,hi)
      for(let d=Math.floor(Math.min(lo,hi))+1;d<end;d++){
        const f=(d-lo)/(hi-lo)
        if(!under(x+(a-x)*f,z+(b-z)*f,y+(c-y)*f))return false
      }
    }
    return true
  }
  // With the three edges covered, only interior grid nodes remain.
  function hidden(A,B,C){
    if(!under(...A)||!under(...B)||!under(...C))return false
    const [x,z,y]=A,[i,j,k]=B,[u,v,r]=C
    const l=Math.ceil(Math.min(x,i,u)),t=Math.ceil(Math.min(z,j,v))
    const b=Math.floor(Math.max(z,j,v)),right=Math.floor(Math.max(x,i,u))
    if((right-l+2)*(b-t+2)>65536)return false
    if(!edge(A,B)||!edge(B,C)||!edge(C,A))return false
    const det=(i-x)*(v-z)-(j-z)*(u-x)
    if(l<=right&&t<=b&&Math.abs(det)<1e-8)return false
    for(let q=t;q<=b;q++)for(let p=l;p<=right;p++){
      const m=((p-x)*(v-z)-(q-z)*(u-x))/det,n=((q-z)*(i-x)-(p-x)*(j-z))/det
      if(m< -1e-7||n< -1e-7||m+n>1.0000001)continue
      if(!(y+m*(k-y)+n*(r-y)+clearance<heights[q*w+p]))return false
    }
    return true
  }
  return (positions,indices)=>{
    const points=[]
    for(let i=0;i<positions.length;i+=3)points.push(project(Math.fround(positions[i]),Math.fround(positions[i+1]),Math.fround(positions[i+2])))
    const remaining=[]
    for(let j=0;j<indices.length;j+=3){
      const a=indices[j],b=indices[j+1],c=indices[j+2]
      if(!hidden(points[a],points[b],points[c]))remaining.push(a,b,c)
    }
    return remaining
  }
}


// Subtract each adjacent patch's maximum possible excursion from the shared
// ground vertices. Interpolation over the original triangles then gives a
// common lower bound for every allowed combination of terrain detail.
export function recessedFloor(spec,heights){
  const [l,t]=spec.origin,[w,h]=spec.size,s=spec.step
  assert(heights.length===w*h)
  const low=Float64Array.from(heights)
  function reserve(x,z,error){
    const u=(x-l)/s,v=(z-t)/s
    assert(Number.isInteger(u)&&Number.isInteger(v)&&u>=0&&v>=0&&u+2<w&&v+2<h,
      'The detail tier must share its lattice with the game')
    for(let i=0;i<3;i++)for(let j=0;j<3;j++){
      const k=(v+j)*w+u+i
      low[k]=Math.min(low[k],heights[k]-error)
    }
  }
  return {low,reserve}
}

