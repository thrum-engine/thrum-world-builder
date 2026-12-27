// Compare the previous and next GLBs from the same foot origin and view.
// Camera distance sets a pixel density, not a crop fitted to each level.
import {compare,fit,project,reviewAngles} from './outline.mjs'
import {sheet} from './macro-sheet.mjs'

const aa=4,units=aa*aa,height=720,fov=60,cap=640
const focal=height*.5/Math.tan(fov*Math.PI/360)
const blank=new Map()
function measure(parts){
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
  for(const {attributes:{POSITION:p},indices} of parts)for(const i of indices){
    for(let k=0;k<3;k++){
      lo[k]=Math.min(lo[k],p[i*3+k])
      hi[k]=Math.max(hi[k],p[i*3+k])
    }
  }
  return {bounds:[lo,hi]}
}

function changes(a,b){
  let added=0,lost=0,pixels=0
  for(let i=0;i<a.length;i++){
    const d=b[i]-a[i]
    if(d>0)added+=d
    if(d<0)lost-=d
    if(d!==0)pixels++
  }
  return {...compare(a,b),pixels,lost:lost/units,added:added/units}
}

// Small props seen exactly end on may cover no samples. Report those
// angles, leaving an empty pair unscored rather than calling it a match.
export function compareProps(previous,next,distance){
  const frame=fit([measure(previous),measure(next)])
  const dim=Math.max(16,Math.min(cap,Math.ceil(frame.span*focal/distance)))
  const capped=frame.span*focal/distance>cap
  if(!capped)frame.span=dim/focal*distance
  let worst,left,right,sum=0,scored=0
  const views=reviewAngles.map(angle=>{
    const a=project(previous,blank,frame,angle,dim,aa)
    const b=project(next,blank,frame,angle,dim,aa)
    const row={angle,...changes(a,b)}
    if(row.iou!==null){
      sum+=row.iou
      scored++
      if(!worst||row.iou<worst.iou){
        worst=row
        left=a
        right=b
      }
    }
    return row
  })
  const summary={distance,minimum:worst?.iou??null,mean:scored?+(sum/scored).toFixed(5):null,
    scored,angle:worst?.angle??null,capped}
  const reference={height,fov,aa,dim,frame}
  return {summary,views,reference,left,right,worst}
}

// Centre the lower row on the window containing the most change in
// coverage. Use the same pixel grid for both levels and the comparison.
function focus(a,b,n,width){
  const sums=new Uint32Array((n+1)**2)
  const stride=n+1
  let best=0,left=(n-width)>>1,top=left
  for(let y=1;y<=n;y++){
    let row=0
    for(let x=1;x<=n;x++){
      const i=(y-1)*n+x-1,k=y*stride+x
      row+=Math.abs(a[i]-b[i])
      sums[k]=sums[k-stride]+row
      if(y<width||x<width)continue
      const area=sums[k]-sums[k-width]-sums[k-width*stride]+sums[k-width*stride-width]
      if(area>best){best=area;left=x-width;top=y-width}
    }
  }
  return [left,top]
}

function plate(a,b,n,size,left,top,width,channel){
  const out=Buffer.alloc(size*size*3)
  const sky=[231,235,231],ink=[50,62,64],loss=[194,61,24],gain=[3,139,126]
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const i=left+Math.floor((x+.5)*width/size)+n*(top+Math.floor((y+.5)*width/size))
    const change=channel===2&&a[i]!==b[i]
    const paint=change?(a[i]>b[i]?loss:gain):ink
    const alpha=change?1:(channel===1?b[i]:a[i])/units
    for(let k=0;k<3;k++)out[(y*size+x)*3+k]=Math.round(sky[k]+alpha*(paint[k]-sky[k]))
  }
  return out
}

export async function transitionSheet(result,label,level,file,size){
  const {left:a,right:b,worst,summary,reference:{dim:n}}=result
  if(!worst)return false
  // Keep the entire pixel grid visible, including isolated changes.
  size=Math.max(size,n)
  const width=Math.min(32,Math.max(8,Math.floor(n/3)))
  const panels=[],views=[]
  for(const [x,y,w] of [[0,0,n],[...focus(a,b,n,width),width]]){
    for(const [channel,name] of ['LOD '+(level-1),'LOD '+level,'Change'].entries()){
      panels.push(plate(a,b,n,size,x,y,w,channel))
      views.push({name,caption:w+' px wide'})
    }
  }
  const [yaw,pitch]=worst.angle
  await sheet(panels,views,file,size,{title:label,
    subtitle:'Silhouette   /   Red loss, teal gain   /   '+yaw+'°, '+pitch+'°',
    measurement:summary.distance+' m'+(summary.capped?' (capped)':'')+'   ·   '+(100*worst.iou).toFixed(1)+'% overlap'})
  return true
}
