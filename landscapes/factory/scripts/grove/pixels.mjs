// Find suspicious contiguous voids in real submitted frames. A clipped
// pixel may be intentional. The connected region locates a place to inspect.
import sharp from 'sharp'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {json,save} from './files.mjs'
export async function voids(file,maxChannel=0){
  const {data,info:{width:w,height:h}}=await sharp(file).removeAlpha().raw().toBuffer({resolveWithObject:true})
  return {extent:[w,h],...darkRegions(data,w,h,maxChannel)}
}
export function darkRegions(data,w,h,maxChannel=0){
  const clipped=new Uint8Array(w*h),groups=[]
  let total=0
  for(let i=0;i<clipped.length;i++){
    if(data[i*3]<=maxChannel&&data[i*3+1]<=maxChannel&&data[i*3+2]<=maxChannel){
      clipped[i]=1;total++
    }
  }
  for(let i=0;i<clipped.length;i++){
    if(!clipped[i])continue
    clipped[i]=0
    const stack=[i]
    let x0=w,x1=0,y0=h,y1=0,count=0
    while(stack.length){
      const k=stack.pop()
      const x=k%w,y=Math.floor(k/w)
      x0=Math.min(x,x0);x1=Math.max(x,x1)
      y0=Math.min(y,y0);y1=Math.max(y,y1)
      count++
      for(let j=Math.max(y-1,0);j<=Math.min(h-1,y+1);j++)for(let u=Math.max(x-1,0);u<=Math.min(w-1,x+1);u++){
        const p=j*w+u
        if(clipped[p]){stack.push(p);clipped[p]=0}
      }
    }
    if(count>5)groups.push({count,box:[x0,y0,x1-x0+1,y1-y0+1]})
  }
  groups.sort((a,b)=>b.count-a.count)
  return {total,pixels:w*h,regions:groups.length,largest:groups.slice(0,5)}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  for(const dir of process.argv.slice(2)){
    const index=json(join(dir,'thrum.json')),rows=[]
    for(const photo of index.shots){
      const metrics=await voids(join(dir,photo.file))
      rows.push({file:photo.file,name:photo.name,...metrics})
    }
    save(join(dir,'voids.json'),rows)
    console.log(dir,rows.map(q=>q.name+' '+q.total+' / '+(q.largest[0]?.count??0)).join('  '))
  }
}
