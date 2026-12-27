// An inspectable engineering drawing, independent of either renderer.
import sharp from 'sharp'
import {mix,ramp,clamp} from './math.mjs'
const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const inks={city:'#f6c880',falls:'#f49360',lake:'#6ff2ed',marsh:'#a3de99',cave:'#d8bded',tunnel:'#aeacf9',viaduct:'#f7e9ae'}
const amber='#ffbc74',white='#eaf3ed',muted='#a3babd'
export async function plan(world,works,file){
  const {h,track,plots}=works
  const {origin:[x0,z0],width:w,length:l}=world.grid,nx=w+1,nz=l+1
  const pixels=Buffer.alloc(nx*nz*3)
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const k=j*nx+i,y=h[k],dx=h[k-(i?1:0)]-h[k+(i<w?1:0)],dz=h[k-(j?nx:0)]-h[k+(j<l?nx:0)]
    const stage=world.river.enabled===false?-Infinity:(world.river.datum??0)-(z0+j)*world.river.fall
    const light=clamp((1.35-.8*dx-.67*dz)/Math.hypot(dx,dz,2),0,1)
    const high=ramp(2,51,y)
    const factor=(.38+.72*light)*(Math.abs(y/10-Math.round(y/10))<.021?.73:1)
    const rgb=y<stage?[13,51,67].map((c,k)=>c+[11,38,34][k]*ramp(6,.2,stage-y)):
      [52,97,77].map((c,k)=>mix(c,[147,137,121][k],high)*factor)
    for(let n=0;n<3;n++)pixels[3*k+n]=rgb[n]
  }
  const u=Math.min(662/w,772/l),left=(748-w*u)*.5,top=(852-l*u)*.5
  const X=x=>left+(x-x0)*u,Z=z=>top+(z-z0)*u
  const rows=track.rows,straight=track.runs.filter(r=>!r.id.includes('@'))
  const img=await sharp(pixels,{raw:{width:nx,height:nz,channels:3}}).png().toBuffer()
  const a=['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1280" height="852" viewBox="0 0 1280 852">',
    '<rect width="1280" height="852" fill="#101d22"/>',
    '<image x="'+left+'" y="'+top+'" width="'+w*u+'" height="'+l*u+'" preserveAspectRatio="none" xlink:href="data:image/png;base64,'+img.toString('base64')+'"/>']
  const text=(x,y,s,size=16,ink=white,bold=false,anchor='start')=>a.push('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+ink+'" font-weight="'+(bold?'bold':'normal')+'" text-anchor="'+anchor+'" font-family="Helvetica, sans-serif">'+escape(s)+'</text>')
  const draw=(pts,color,width=1,extra='')=>a.push('<polyline points="'+pts.map(([x,y])=>x.toFixed(2)+','+y.toFixed(2)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" stroke-linejoin="round" '+extra+'/>')
  const road=list=>list.map(r=>[X(r.x),Z(r.z)])
  for(const p of plots){
    const v=p.width*u
    a.push('<rect x="'+(-v/2)+'" y="'+(-v/2)+'" transform="translate('+X(p.x)+' '+Z(p.z)+') rotate('+(-p.yaw*180/Math.PI)+')" width="'+v+'" height="'+v+'" fill="'+(p.fixed?'#fffbd9':'#acb8b1')+'" stroke="#2a3d40" stroke-width="1.25"/>')
  }
  draw(road(rows),'#142428',track.width*u+3,'stroke-opacity=".8"')
  for(const section of track.runs){
    const {first,count,run}=section
    const pts=rows.slice(first,first+count+1)
    draw(road(pts),inks[run],5,run==='tunnel'||run==='cave'?'stroke-dasharray="11 4"':'')
  }
  for(const d of track.drops){
    const x=X(d.x),z=Z(d.z),pad=track.width*1.6*u
    draw([[x-pad*d.tz,z+pad*d.tx],[x+pad*d.tz,z-pad*d.tx]],'#effffd',4)
    draw([[x,z],[x+d.airborneM*d.tx*u,z+d.airborneM*d.tz*u]],'#17272b',8)
    draw([[x,z],[x+d.airborneM*d.tx*u,z+d.airborneM*d.tz*u]],amber,4,'stroke-dasharray="4 5"')
  }
  const pin=(x,y,n,col)=>{
    a.push('<circle cx="'+x+'" cy="'+y+'" r="13" fill="#15242a" stroke="'+col+'" stroke-width="2"/>')
    text(x,y+5,n,14,col,true,'middle')
  }
  const foot=(msg,number,i)=>{
    const x=765+159*i
    text(x,129,number,28,white,true)
    text(x,151,msg,14,muted)
  }
  text(765,60,String(world.name??'Route study').slice(0,29),29,white,true)
  text(765,85,'EARTHWORKS    /    DESIGN SPEEDS    /    METRES',13,muted,true)
  foot('distance',(track.length*.001).toFixed(2)+' km',0)
  foot('design lap',track.seconds.toFixed(2)+' s',1)
  foot('structures',String(plots.length),2)
  const n=Math.min(10,straight.length)
  for(let i=0;i<n;i++){
    const s=straight[i],c=inks[s.run],p=rows[s.first+Math.min(3,s.count-1)],y=193+33*i
    pin(X(p.x),Z(p.z),i+1,c)
    pin(780,y,i+1,c)
    text(810,y+5,s.id.replaceAll('-',' ').slice(0,18),17,white)
    text(1013,y+5,s.run,16,c)
    text(1224,y+5,s.len.toFixed(0)+' m',17,white,true,'end')
  }
  if(straight.length>n)text(765,193+n*33,'+ '+(straight.length-n)+' more straights',15,muted)
  draw([[765,555],[1224,555]],'#3a5054')
  const d=track.drops[0]
  if(d){
    text(765,595,'Launch at '+d.from.slice(0,21),22,white,true)
    text(765,625,d.speed.toFixed(1)+' m/s    •    '+d.airS.toFixed(2)+' s in flight    •    '+d.airborneM.toFixed(1)+' m across',17,muted)
    const cut=rows.slice(0,-1).filter(p=>p.id===d.from&&p.offset<=d.rest+.01)
    const px=x=>765+458*x/d.rest,py=y=>773-106*(y-d.landingY)/(d.apex-d.landingY)
    draw([[765,773],[1223,773]],'#567373')
    for(const [v,col] of [[d.offset,amber],[d.touch,inks.lake]]){
      draw([[px(v),655],[px(v),775]],col,1,'stroke-dasharray="4 4"')
    }
    const phase={approach:white,ramp:white,flight:amber,catch:inks.lake}
    for(let i=1;i<cut.length;i++)draw(cut.slice(i-1,i+1).map(r=>[px(r.offset),py(r.y)]),phase[cut[i-1].phase]??white,3)
    text(765,804,'Approach',15,white)
    text((px(d.offset)+px(d.touch))/2,804,'Ballistic arc',15,amber,false,'middle')
    text(1223,804,'Recovery',15,inks.lake,false,'end')
  }else{
    text(765,595,'Surface elevation',22,white,true)
    const min=Math.min(...rows.map(p=>p.y)),max=Math.max(...rows.map(p=>p.y))
    draw(rows.map(p=>[765+458*p.s/track.length,773-122*(p.y-min)/Math.max(max-min,.1)]),amber,3)
  }
  a.push('</svg>')
  await sharp(Buffer.from(a.join(''))).png().toFile(file)
}
