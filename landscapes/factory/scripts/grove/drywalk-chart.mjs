import sharp from 'sharp'

const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const clip=(s,n)=>s.length<=n?s:s.slice(0,n-1)+'…'
const m=(n,d=2)=>n.toFixed(d)+' m'
const ink='#193733',muted='#546e64',danger='#a53621',pass='#146b51'

export async function drawDryWalk(data){
  const {world,id,metres,profile,stage,minimum,maxStep,limits,nearest,ok,issues}=data
  const w=1480,h=755,l=88,r=w-50,top=157,base=489
  let low=Infinity,high=-Infinity
  for(const p of profile){
    low=Math.min(low,p.y,p.ground,p.water)
    high=Math.max(high,p.y,p.ground,p.water+limits.freeboard)
  }
  const span=Math.max(.5,high-low),bottom=low-.08*span,ceiling=high+.13*span
  const xy=(x,y)=>'x="'+x+'" y="'+y+'"'
  const X=s=>l+(r-l)*s/metres
  const Y=y=>base-(y-bottom)*(base-top)/(ceiling-bottom)
  let svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" font-family="Helvetica,Arial,sans-serif">'+
    '<rect width="100%" height="100%" fill="#f7f6ec"/>'
  function text(x,y,value,size=17,weight=400,color=ink,anchor='start'){
    svg+='<text '+xy(x,y)+' font-size="'+size+'" fill="'+color+'" font-weight="'+weight+'" text-anchor="'+anchor+'">'+escape(value)+'</text>'
  }
  function line(a,b,c,d,stroke,width=1,extra=''){
    svg+='<path d="M'+a+' '+b+'L'+c+' '+d+'" stroke="'+stroke+'" stroke-width="'+width+'" '+extra+'/>'
  }
  text(42,46,'Walking route    /    '+clip(id,43),26,700)
  text(42,78,clip(world,45)+'    ·    '+stage+' stage    ·    '+m(metres)+' travelled    ·    '+m(data.wetMetres)+' wet',17,400,muted)
  text(r,48,ok?'PASS':'REVIEW',23,700,ok?pass:danger,'end')
  text(r,77,'Height above datum in metres',15,400,muted,'end')
  line(42,100,r,100,'#b5bfaa')
  for(const [i,[name,color]] of [['Ground','#9b825a'],['Connected water','#378b9c'],['Deck','#25352d'],['Wet footing',danger],['Dry margin target',pass]].entries()){
    const x=89+250*i
    line(x,131,x+35,131,color,4,i===4?'stroke-dasharray="6 3"':'')
    text(x+45,136,name,16)
  }
  const tick=10**Math.floor(Math.log10((ceiling-bottom)*.4))
  const interval=(ceiling-bottom)/tick>9?2*tick:tick
  for(let y=Math.ceil(bottom/interval)*interval;y<ceiling;y+=interval){
    text(l-13,Y(y)+5,y.toFixed(interval<.1?2:1),15,400,muted,'end')
    line(l,Y(y),r,Y(y),'#dbe1d8')
  }
  for(let i=0;i<=10;i++){
    const x=l+i*(r-l)/10
    line(x,top,x,base,'#e1e4d7')
    text(x,base+27,m(i*metres/10,1),14,400,muted,'middle')
  }
  const paths=new Map()
  function segment(fill,stroke,d,width=1,extra=''){
    const key=[fill,stroke,width,extra].join('|')
    if(!paths.has(key))paths.set(key,[])
    paths.get(key).push(d)
  }
  const point=(p,y)=>X(p.s).toFixed(2)+' '+Y(y).toFixed(2)
  for(let i=1;i<profile.length;i++){
    const a=profile[i-1],b=profile[i]
    if(a.s===b.s)continue
    segment('#d6c6a9','none','M'+point(a,a.ground)+'L'+point(b,b.ground)+'V'+base+'H'+X(a.s)+'Z')
    if(!a.isolated&&!b.isolated&&(b.water>b.ground||a.water>a.ground)){
      segment('#a5d6d7','none','M'+point(a,Math.max(a.water,a.ground))+'L'+point(b,Math.max(b.water,b.ground))+
        'L'+point(b,b.ground)+'L'+point(a,a.ground)+'Z')
    }
    segment('none','#9b825a','M'+point(a,a.ground)+'L'+point(b,b.ground),2.5)
    if(a.deck||b.deck)segment('none','#25352d','M'+point(a,a.y)+'L'+point(b,b.y),4)
    if(!a.isolated&&!b.isolated&&(a.y<a.water||b.y<b.water))segment('none',danger,'M'+point(a,a.y)+'L'+point(b,b.y),5)
  }
  // Draw all failed spans over both the terrain and the boards.
  for(const [key,d] of [...paths].sort(([a],[b])=>Number(a.includes(danger))-Number(b.includes(danger)))){
    const [fill,stroke,width]=key.split('|')
    svg+='<path d="'+d.join('')+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+width+'" stroke-linecap="round"/>'
  }
  const first=profile[0],last=profile.at(-1)
  svg+='<path d="'+profile.map((p,i)=>(i?'L':'M')+point(p,p.water+limits.freeboard)).join('')+
    '" fill="none" stroke="'+pass+'" stroke-width="2" stroke-dasharray="6 5"/>'
  if(limits.freeboard>0)svg+='<path d="'+profile.map((p,i)=>(i?'L':'M')+point(p,p.water)).join('')+
    '" fill="none" stroke="#378b9c" stroke-width="1.5" stroke-dasharray="3 5"/>'
  for(const p of [first,last])svg+='<circle cx="'+X(p.s)+'" cy="'+Y(p.y)+'" r="6" fill="'+ink+'" stroke="white" stroke-width="2"/>'
  text(l,549,(data.points[0].id??'Start')+'   Y '+m(first.y),16,700)
  text(r,549,(data.points.at(-1).id??'End')+'   Y '+m(last.y),16,700,ink,'end')
  line(42,567,r,567,'#b5bfaa')
  const solid=nearest.find(q=>q.code==='SOLID')
  const actor=nearest.filter(q=>q.code==='ACTOR').sort((a,b)=>a.distance-b.distance)[0]
  for(const [i,[name,value]] of [
    ['Minimum freeboard',minimum?m(minimum.value,3):'Isolated'],
    ['Largest step',m(maxStep?.value??0,3)],
    ['Nearest solid',solid?m(solid.distance):'≥ 4 m'],
    ['Patrol distance',actor?m(actor.distance):'No patrol check']
  ].entries()){
    const x=l+340*i
    text(x,600,name,16,700,muted)
    text(x,638,value,25,700)
  }
  const summary=issues.slice(0,3).map(q=>q.code+' '+(q.id??'ground')+' at '+q.at[0].toFixed(1)+', '+q.at[2].toFixed(1)).join('    /    ')
  text(l,683,ok?'Continuous dry approach under the measured limits':clip(summary,126),17,700,ok?pass:danger)
  text(l,715,'Section through route centre. Limits include both player offsets (±'+m(limits.radius)+'). Steps up to '+m(limits.stepHeight)+' and dry margin ≥ '+m(limits.freeboard)+'.',16,400,muted)
  return sharp(Buffer.from(svg+'</svg>')).png({compressionLevel:5}).toBuffer()
}
