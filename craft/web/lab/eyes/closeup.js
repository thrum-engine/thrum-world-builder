// The same tight crop of a photograph and of our own picture, through the photograph's own camera and in its light. For /lab/beside.html:
//   const {closeup}=await import('/lab/eyes/closeup.js'); await closeup(beside,'head',{wide:112})   both eyes, 112 mm across
// Returns a canvas with the photograph on top and ours below. `at` is a point in millimetres from between the eyes, or 'left' or 'right' for one eye.

export const between=e=>e.forms[0].centre.map((v,i)=>(v+e.forms[1].centre[i])/2)

export async function closeup(beside,name,{wide=112,tall=58,at=[0,2,10],width=1120,light,steps=0,before,same=false,gap=6,match=true}={}){ // match: ours is made as coarse as the photograph is there
  const {stage,features,renderer,T}=beside,eyes=stage.others.eyes
  beside.hold(true)
  if(!same||beside.shown!==name){await beside.show(name,light?{light}:{});beside.shown=name}
  beside.hold(true)
  before?.(eyes,stage)
  for(let i=0;i<steps;i++)beside.tick(1/60,i>steps-3)
  beside.tick(1/60)
  const c=stage.camera,img=document.getElementById('real'),W=img.naturalWidth,H=img.naturalHeight,rest=typeof at==='string'?eyes.forms[at==='left'?0:1].centre.map((v,i)=>v+[0,.001,.012][i]):between(eyes).map((v,i)=>v+.001*at[i])
  const p=new T.Vector3(...rest).applyMatrix4(eyes.rest.matrixWorld),far=-p.clone().applyMatrix4(c.matrixWorldInverse).z
  const q=p.clone().project(c),per=H/(2*Math.tan(c.fov*Math.PI/360)*far)*.001 // pixels of the photograph to a millimetre
  const w=wide*per,h=tall*per,x=(q.x+1)/2*W-w/2,y=(1-q.y)/2*H-h/2,height=Math.round(width*tall/wide)
  const out=Object.assign(document.createElement('canvas'),{width,height:2*height+gap}),g=out.getContext('2d')
  g.imageSmoothingQuality='high';g.fillStyle='#fff';g.fillRect(0,0,width,2*height+gap)
  g.drawImage(img,x,y,w,h,0,0,width,height)
  const size=renderer.getSize(new T.Vector2()),ratio=renderer.getPixelRatio()
  renderer.setPixelRatio(1);renderer.setSize(width,height,false)
  // aim() of the page clears the crop at every tick, so it is set right before drawing.
  c.setViewOffset(W,H,x,y,w,h);c.updateProjectionMatrix()
  for(let i=0;i<2;i++)features.draw(()=>stage.render())
  if(match&&w<width)g.drawImage(coarser(renderer.domElement,Math.round(w),Math.round(h)),0,height+gap,width,height)
  else g.drawImage(renderer.domElement,0,height+gap)
  c.clearViewOffset();c.updateProjectionMatrix();renderer.setPixelRatio(ratio);renderer.setSize(size.x,size.y)
  out.perMm=per;out.half=height;out.box=[x/W,y/H,w/W,h/H] // where the crop lies in the photograph, as shares of it
  return out
}

// Every pixel the mean of all that fall in it, in linear light, as a lens would mix them. A canvas that is drawn smaller skips some, and thin hairs turn to dots.
function coarser(from,w,h){
  const W=from.width,H=from.height,c=(w,h)=>{const k=Object.assign(document.createElement('canvas'),{width:w,height:h});return [k,k.getContext('2d',{willReadFrequently:true})]}
  const [,a]=c(W,H);a.drawImage(from,0,0);const s=a.getImageData(0,0,W,H).data,sum=new Float64Array(3*w*h),much=new Float64Array(w*h)
  const share=(n,m)=>Array.from({length:n},(_,i)=>{const lo=i*m/n,hi=(i+1)*m/n,k=Math.min(m-1,Math.floor(lo)),q=Math.min(m-1,Math.max(k,Math.ceil(hi)-1));return k===q?[[k,hi-lo]]:[[k,k+1-lo],[q,hi-q]]}),X=share(W,w),Y=share(H,h)
  const line=Float64Array.from({length:256},(_,i)=>(i/=255)<=.04045?i/12.92:((i+.055)/1.055)**2.4)
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){const i=4*(y*W+x);for(const [v,b] of Y[y])for(const [u,a] of X[x]){const j=v*w+u,m=a*b;much[j]+=m;for(let k=0;k<3;k++)sum[3*j+k]+=m*line[s[i+k]]}}
  const [out,g]=c(w,h),d=g.createImageData(w,h)
  for(let j=0;j<w*h;j++){for(let k=0;k<3;k++){const v=sum[3*j+k]/much[j];d.data[4*j+k]=Math.round(255*(v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055))}d.data[4*j+3]=255}
  g.putImageData(d,0,0);return out
}

export async function send(canvas,name,to='http://127.0.0.1:5399/'){
  const b=await new Promise(r=>canvas.toBlob(r,'image/jpeg',.94));await fetch(to+name+'.jpg',{method:'POST',body:b});return name
}
