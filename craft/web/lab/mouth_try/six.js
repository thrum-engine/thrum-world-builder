// Study tool, not part of the character: the same six moments of the talking films every time, the film on top and ours below, mouths at one size.
// In beside.html with &book=filmed:  const s=await (await import('/lab/mouth/six.js')).six(beside); await s('name')   The picture goes to catch.py.
import {send} from './close.js'

const SIX=['happy_s1_072','angry_s1_096','plain_s1_138','happy_s1_126','angry_s2_090','plain_s1_042'],LOW=24,UP=25

export async function six(beside,names=SIX,{w=700,h=440,lips=515,high=2048,cols=3}={}){
  const {stage,T}=beside,id=stage.id,from=src=>new Promise((ok,no)=>{const i=new Image();i.onload=()=>ok(i);i.onerror=no;i.src=src}),v=new T.Vector3(),films=[]
  for(const name of names){
    const film=await from(`/actors/${id}/filmed/${name}.jpg`),m=await from(`/lab/mouth/${id}/marks/${name}_film_parts.png`),c=document.createElement('canvas');c.width=m.width;c.height=m.height
    const g=c.getContext('2d',{willReadFrequently:true});g.drawImage(m,0,0);const d=g.getImageData(0,0,c.width,c.height).data;let x0=1e9,x1=0,y0=1e9,y1=0
    for(let y=0;y<c.height;y++)for(let x=0;x<c.width;x++){const k=d[4*(y*c.width+x)];if(k===LOW||k===UP){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}}
    const rows=[];for(let x=Math.round(x0+.38*(x1-x0));x<x1-.38*(x1-x0);x++){let t=-1,b=-1;for(let y=y0;y<=y1;y++){const k=d[4*(y*c.width+x)];if(k===UP)t=y;else if(k===LOW&&b<0&&t>=0)b=y};if(b>=t)rows.push((t+b)/2)}
    rows.sort((a,b)=>a-b) // the middle of the opening, which our own numbers know as well
    films.push({name,film,cx:(x0+x1)/2/c.width,cy:(y0+y1)/2/c.height,mid:rows[rows.length>>1]/c.height,wide:(x1-x0)/c.width})
  }
  const place=()=>{ // the middle of our mouth and its width, as shares of the picture
    const mouth=stage.others.mouth.lips,i=stage.skeleton.bones.findIndex(b=>b.name==='Head'),M=new T.Matrix4().multiplyMatrices(stage.skeleton.bones[i].matrixWorld,stage.skeleton.boneInverses[i])
    const at=p=>{v.copy(p).applyMatrix4(M).project(stage.camera);return [(v.x+1)/2,(1-v.y)/2]},[a]=at(mouth.now[0][0]),[b]=at(mouth.now[0][32]),y=[12,14,16,18,20].flatMap(k=>[at(mouth.now[0][k])[1],at(mouth.now[1][k])[1]])
    return {x:(a+b)/2,y:y.reduce((s,q)=>s+q,0)/y.length,w:Math.abs(b-a)}
  }
  return async(tag,{before,wait=.4,some=names,k=1,one}={})=>{
    const n=some.length,C=one?n:cols,R=Math.ceil(n/C),W=w*k,H=h*k,out=document.createElement('canvas');out.width=C*W;out.height=2*R*H;const g=out.getContext('2d');g.imageSmoothingQuality='high'
    let j=0
    for(const name of some){
      const f=films.find(q=>q.name===name);await beside.show(name,{wait:.05});before?.(name);beside.settle(wait);const q=beside.pair(high),p=place(),bw=f.wide*w/lips,bh=bw*h/w,x=(j%C)*W,y=2*Math.floor(j/C)*H
      const paint=(im,cx,cy,y)=>g.drawImage(im,(cx-bw/2)*im.width,(cy-bh/2)*im.height,bw*im.width,bh*im.height,x,y,W,H)
      paint(f.film,f.cx,f.cy,y);paint(q.ours,p.x,p.y+f.cy-f.mid,y+H);j++
    }
    await send(out,tag);return [out.width,out.height]
  }
}
