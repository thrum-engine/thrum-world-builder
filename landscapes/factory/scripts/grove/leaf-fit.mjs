import assert from 'node:assert/strict'

// Union the anatomy of every cultivar in a regular sheet. Each populated
// texel claims a small rectangle including the filter margin in tile space.
export function inkBands({info:{width,height,channels},data},nx=1,ny=1,pad=4){
  const w=width/nx,h=height/ny
  assert(channels===1&&Number.isInteger(w)&&Number.isInteger(h)&&pad>=0)
  const rows=[]
  for(let y=0;y<h;y++){
    let left=w,right=-1
    for(let b=0;b<ny;b++)for(let a=0;a<nx;a++){
      const origin=(y+b*h)*width+a*w
      for(let x=0;x<w;x++)if(data[origin+x]>16){
        left=Math.min(left,x)
        right=Math.max(right,x)
      }
    }
    if(right>=0)rows.push([(y-pad)/h,(y+1+pad)/h,(left-pad)/w,(right+1+pad)/w])
  }
  assert(rows.length,'No coverage in leaf sheet')
  return rows
}

// A blade has a crease at each knot along its midrib. With fixed heights,
// two half-widths determine a trapezoid. A segment must enclose each band
// at BOTH ends of the overlap, including a band crossing the knot itself.
// Minimise total area by dynamic programming over the row widths. This is
// solved once per silhouette and detail tier, independent of plant count.
export function fitBlade(rows,knots,{centre=.5,left=0,right=1,steps=96}={}){
  assert(knots.length>=2&&knots.every((x,i)=>Number.isFinite(x)&&x>=0&&x<=1&&(!i||x<knots[i-1])))
  assert(left<centre&&centre<right&&Number.isInteger(steps)&&steps>0)
  function half(direction){
    const limit=direction>0?right-centre:centre-left
    const scale=limit/steps,n=steps+1,history=[]
    let score=new Float64Array(n)
    for(let i=1;i<knots.length;i++){
      const high=knots[i-1],low=knots[i],span=high-low
      const points=[]
      for(const [a,b,l,r] of rows){
        if(a>high||b<low)continue
        const reach=Math.min(limit,direction<0?centre-l:r-centre)
        if(reach>0)for(const y of [Math.min(high,b),Math.max(low,a)])points.push([(high-y)/span,reach/scale])
      }
      const best=new Float64Array(n).fill(Infinity),prev=new Int32Array(n).fill(-1)
      for(let j=1;j<n;j++){
        if(!Number.isFinite(score[j]))continue
        let min=1
        for(const [t,value] of points){
          if(t<1e-10){
            if(j+1e-9<value){min=n;break}
          }else min=Math.max(min,Math.ceil((value-(1-t)*j)/t-1e-8))
          if(min>=n)break
        }
        for(let k=min;k<n;k++){
          const v=score[j]+span*(j+k)
          if(v<best[k]){best[k]=v;prev[k]=j}
        }
      }
      history.push(prev);score=best
    }
    const last=Math.min(...score)
    assert(Number.isFinite(last),'Blade envelope is infeasible')
    let j=score.indexOf(last)
    const result=[]
    for(let i=knots.length-1;i>=0;i--){
      result[i]=centre+direction*j*scale
      if(i)j=history[i-1][j]
    }
    return result
  }
  const lo=half(-1),hi=half(1)
  return knots.map((v,i)=>[v,lo[i],hi[i]])
}
