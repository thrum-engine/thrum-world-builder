// What only the finished page can say about somebody's lips, because it takes our picture beside their portrait to see it: how the line runs where the
// lips meet, how dark it still has to be made, and, if asked, their colour. Our picture is taken with the portrait's camera and in its light, so whatever
// the page knows about light, shade and shine is in it already, and only what is missing is written down. In beside.html, for mouth_portrait.py:
//   const t=await (await import('/lab/mouth/portrait.js')).read(beside,'face')

import {shoot} from './beside.js'
import {HOLLOW} from './red.js'
import {unfilm} from '../skin/film.js'

const BEND=.0025 // metres the line may be moved. More than that would be the sculpt's fault, not a detail
const REACH=2.6,STEP=.1 // millimetres on both sides of the line that are looked at for how dark it is
const ACROSS=9,DEEP=5 // places along the mouth, and from the line where the lips meet to the edge of the red
const FROM=.16 // share of the height next to the line that is left out: there it is dark because light does not get in, not by its colour
const FEW=.65,LEAST=.2 // of all the pixels of a place, ordered by lightness, those between these two count: no glints, no creases
const UNEVEN=.85,MOST=.4 // how much of what differs from place to place is believed, and how far a place may be from the whole lip: some of it is light the page has wrong

const lin=v=>v<=10.31475?v/3294.6:((v/255+.055)/1.055)**2.4,clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),N=33

async function ready(beside,photo){
  const {stage,settle,show,hold}=beside
  hold(true);stage.others.expressions.life.level=0
  await show(photo,{light:'Photograph'});settle(1)
}

// Where our own line lies in the picture from corner to corner, and each of its 33 places, in pixels; and how many pixels a millimetre has.
function ours(beside,w,s=shoot(beside,{w})){
  const {lips,red}=beside.stage.others.mouth,p=new beside.T.Vector3(),{rest,gone}=lips
  const at=(x,c,k)=>{const i=Math.min(N-2,Math.max(0,c|0)),t=c-i;return x[0][i][k]*(1-t)/2+x[0][i+1][k]*t/2+x[1][i][k]*(1-t)/2+x[1][i+1][k]*t/2},column=x=>{let i=0;while(i<N-2&&rest[0][i+1].x<x)i++;return i+clamp((x-rest[0][i].x)/(rest[0][i+1].x-rest[0][i].x),0,1)}
  const see=([x,y,z])=>{const c=column(x);p.set(x+at(gone,c,'x'),y+at(gone,c,'y'),z+at(gone,c,'z'));return s.place(p)}
  const mid=i=>see(['x','y','z'].map(k=>(rest[0][i][k]+rest[1][i][k])/2)),line=red.way.filter((_,i)=>i%2===0).map(see)
  const high=x=>{let i=1;while(i<line.length-1&&line[i][0]<x)i++;const q=line[i-1],r=line[i];return q[1]+(x-q[0])/(r[0]-q[0])*(r[1]-q[1])}
  return {s,line,high,places:rest[0].map((_,i)=>mid(i)[0]),mm:(mid(N-1)[0]-mid(0)[0])/(1e3*(rest[0][N-1].x-rest[0][0].x))}
}

// The line's shape in our picture against the portrait's, for each of the 33 places in metres, up being more. Only its shape: how high the mouth as a whole
// sits, and whether it hangs to one side, belongs to the sculpt and to how the camera was found. The last places at each end only follow: there the line is drawn straight
// to where the portrait has its end (red.js), whatever the lips do, and a place that nothing answers to would be moved further from round to round.
function bent(beside){
  const {lips,data}=beside.stage.others.mouth,want=data.about.lips.line,{s,places,high}=ours(beside,900),[xl,xr]=stretch(beside,s,places),wide=lips.rest[0][N-1].x-lips.rest[0][0].x
  const U=places.map(x=>(x-xl)/(xr-xl)),good=U.flatMap((u,i)=>u>.07&&u<.93&&i>1&&i<N-2?[i]:[]),n=good.length
  const theirs=u=>{const v=clamp(u,0,1)*(N-1),i=Math.min(N-2,v|0);return want[i]+(v-i)*(want[i+1]-want[i])},d=places.map((x,i)=>theirs(U[i])*(xr-xl)+high(x))
  const mu=good.reduce((t,i)=>t+U[i],0)/n,md=good.reduce((t,i)=>t+d[i],0)/n,k=good.reduce((t,i)=>t+(U[i]-mu)*(d[i]-md),0)/good.reduce((t,i)=>t+(U[i]-mu)**2,0)
  return Object.assign(places.map((_,i)=>{const j=clamp(i,good[0],good[n-1]);return (d[j]-md-k*(U[j]-mu))/(places.at(-1)-places[0])*wide}),{from:good[0],to:good[n-1]})
}
// Where the portrait's own line begins and ends, in the same pixels: between the folds of the corners, which is a little less than from corner to corner of the sculpt.
const stretch=(beside,s,places)=>beside.stage.others.mouth.data.about.lips.line_ends?.map(e=>(e[0]-s.box[0])/s.box[2]*s.w)??[places[0],places.at(-1)]

async function level(beside,rounds=3){
  const part=()=>beside.stage.others.mouth,off=d=>+(1e3*Math.sqrt(d.reduce((s,v)=>s+v*v,0)/d.length)).toFixed(3),log=[]
  let now=part().data.portrait?.level??Array(N).fill(0)
  for(let turn=0;turn<=rounds;turn++){
    const d=bent(beside);log.push(off(d));if(turn===rounds)break
    const next=now.map((v,i)=>clamp(v+(d[Math.max(0,i-1)]+2*d[i]+d[Math.min(N-1,i+1)])/4,-BEND,BEND));now=next.map((_,i)=>next[clamp(i,d.from,d.to)])
    part().wear({...part().data.portrait,level:now});beside.settle(1)
  }
  return {level:now.map(v=>+v.toFixed(6)),off:log}
}

// Where on the resting face the line in the portrait ends, on both sides: there it runs into the fold of the corner. That is a millimetre or two short of where the sculpt's lips
// part, so it is looked for through the portrait's camera, less what the mouth as a whole sits higher or lower in that picture.
function ends(beside){
  const {lips,data}=beside.stage.others.mouth,at=data.about.lips.line_ends,real=document.getElementById('real');if(!at)return null
  const {s,places,high}=ours(beside,1400),see=p=>{const [x,y]=s.place(p);return [s.box[0]+x/s.w*s.box[2],s.box[1]+y/s.h*s.box[3]]}
  const [xl,xr]=stretch(beside,s,places),want=data.about.lips.line,all=places.flatMap(x=>{ // how much lower than ours the portrait's line runs, all along
    const u=(x-xl)/(xr-xl),i=Math.min(N-2,clamp(u,0,1)*(N-1)|0),t=u*(N-1)-i;if(u<.05||u>.95)return []
    return [at[0][1]+u*(at[1][1]-at[0][1])-(want[i]+t*(want[i+1]-want[i]))*(at[1][0]-at[0][0])*real.naturalWidth/real.naturalHeight-s.box[1]-high(x)/s.h*s.box[3]]
  }),low=all.reduce((a,b)=>a+b,0)/all.length
  return [0,N-1].map((i,k)=>{
    const c=new beside.T.Vector3().addVectors(lips.rest[0][i],lips.rest[1][i]).multiplyScalar(.5),[u,v]=see(c),d=.001,X=see(c.clone().setX(c.x+d)),Y=see(c.clone().setY(c.y+d))
    const a=X[0]-u,b=Y[0]-u,e=X[1]-v,f=Y[1]-v,g=at[k][0]-u,h=at[k][1]-low-v,det=a*f-b*e
    return [c.x+clamp(d*(g*f-b*h)/det,-.005,.005),c.y+clamp(d*(a*h-e*g)/det,-.003,.003)].map(q=>+q.toFixed(6))
  })
}

// How light a picture is beside the line between the lips, as light and in each colour: at every place first up into the upper lip and then down into the lower one, one number
// every STEP millimetres. The line is looked for in each picture by itself, as its darkest row near where ours lies.
const fade=(c,w)=>Math.exp(-((c/w)**1.5)),FAR=Math.round(REACH/STEP)
function falls({s,high,places,mm},which,only=false){
  const w=s.w,h=s.h,px=s[which].getContext('2d',{willReadFrequently:true}).getImageData(0,0,w,h).data,G=(x,y)=>{const o=4*(clamp(Math.round(y),0,h-1)*w+clamp(Math.round(x),0,w-1));return px[o+1]+.5*px[o]+.5*px[o+2]}
  const from=Math.max(2,Math.round(places[0]-1.5*mm)),to=Math.min(w-3,Math.round(places.at(-1)+1.5*mm)),r=.12*mm
  const row=(x,y0,reach)=>{let best=1e9,at=y0;for(let y=y0-reach;y<=y0+reach;y++){let v=0;for(const [a,b] of [[0,0],[-r,0],[r,0],[0,-r],[0,r]])v+=G(x+a,y+b);if(v<best){best=v;at=y}}return at}
  const off=[];for(let x=Math.round(places[5]);x<places[27];x+=3)off.push(row(x,high(x),2.5*mm)-high(x));off.sort((a,b)=>a-b);const by=off[off.length>>1]
  if(only)return by
  const ys=new Float32Array(w);for(let x=from;x<=to;x++)ys[x]=row(x,high(x)+by,.7*mm)
  const even=new Float32Array(w),q=Math.round(.5*mm);for(let x=from;x<=to;x++){const a=[];for(let k=Math.max(from,x-q);k<=Math.min(to,x+q);k++)a.push(ys[k]);a.sort((c,d)=>c-d);even[x]=a[a.length>>1]}
  const at=(x,y,c)=>{const i=clamp(Math.round(x),0,w-1),j=clamp(y,0,h-2),k=j|0,t=j-k;return (1-t)*lin(px[4*(k*w+i)+c])+t*lin(px[4*((k+1)*w+i)+c])}
  return places.map(x=>[-1,1].map(side=>Array.from({length:FAR+1},(_,n)=>{
    const q=[[],[],[]];for(let k=-1*mm;k<=1*mm;k++){const X=clamp(Math.round(x+k),from,to);for(let c=0;c<3;c++)q[c].push(at(X,even[X]+side*n*STEP*mm,c))}
    return unfilm(q.map(a=>{a.sort((c,d)=>c-d);return a[a.length>>1]})).map(v=>Math.log(v+.002))
  })))
}

// How many pixels lower than where ours should lie the line runs in a picture, on the whole.
const rowOf=(view,which)=>falls(view,which,true)

// What has to be laid on where the lips meet so that the line looks as it does in the portrait: at every place how dark and how wide, into either lip, and how much of that each colour
// takes. Both pictures are read by the same eye, and every lip is compared from two millimetres out, because how light the lip itself is there is not the line's business. What
// was laid on is looked at and corrected: light that wanders in the skin and shine answer in their own way.
function crease(beside,rounds=4){
  const part=beside.stage.others.mouth,{red}=part,view=ours(beside,1400),[xl,xr]=stretch(beside,view.s,view.places),{places,mm}=view
  const on=places.map(x=>clamp(1-Math.max(xl-x,x-xr,0)/(1.2*mm),0,1)) // where the portrait's line has ended ours gets none
  const even=v=>[0,1,2].map(c=>{const q=v.slice(-5).reduce((s,a)=>s+a[c]/5,0);return v.map(a=>a[c]-q)}),aim=falls(view,'photo').map(q=>q.map(even))
  let add=(part.data.portrait?.seam_rgb?part.data.portrait.seam:null)?.map(q=>q.slice())??places.map(()=>[.4,.5,.4,.5]),rgb=(part.data.portrait?.seam_rgb??[.8,1,1]).slice()
  const wear=()=>{red.seams(add);red.uniforms.mouthSeamRgb.value.fromArray(rgb);beside.settle(.1);return falls(ours(beside,1400),'ours').map(q=>q.map(even))}
  const off=now=>+Math.sqrt(aim.reduce((s,q,i)=>s+on[i]*q.reduce((s,v,l)=>s+v.reduce((s,a,c)=>s+a.reduce((s,x,n)=>s+(n<13?(x-now[i][l][c][n])**2:0),0)/39,0)/2,0),0)/on.reduce((a,b)=>a+b,0)).toFixed(3)
  let now=wear();const log=[off(now)];let best=[log[0],add,rgb]
  for(let turn=0;turn<rounds;turn++){
    const sum=[0,0,0]
    const next=aim.map((sides,i)=>sides.flatMap((v,l)=>{
      const [k0,w0]=add[i].slice(2*l,2*l+2),need=[0,1,2].map(c=>v[c].map((a,n)=>rgb[c]*k0*fade(n*STEP,w0)+.8*(now[i][l][c][n]-a)));let fit=null
      for(let w=.15;w<=1.6;w+=.05){let p=0,q=0;for(let n=0;n<=FAR;n++){const e=fade(n*STEP,w);p+=e*(need[1][n]+need[2][n])/2;q+=e*e}const k=Math.max(0,p/q),miss=need[1].reduce((s,m,n)=>s+(k*fade(n*STEP,w)-(m+need[2][n])/2)**2,0);if(!fit||miss<fit[0])fit=[miss,k,w]}
      for(let n=0;n<8;n++)for(const c of [0,1,2])sum[c]+=on[i]*Math.max(0,need[c][n])
      return fit.slice(1)
    }))
    const mean=(sum[1]+sum[2])/2||1;rgb=sum.map((v,c)=>rgb[c]+.7*(clamp(v/mean,.2,1.6)-rgb[c]))
    add=next.map((q,i)=>q.map((v,k)=>(next[Math.max(0,i-1)][k]+2*v+next[Math.min(N-1,i+1)][k])/4*(k%2?1:on[i])))
    now=wear();log.push(off(now));if(log.at(-1)<best[0])best=[log.at(-1),add,rgb]
  }
  ;[,add,rgb]=best;wear()
  return {seam:add.map(q=>q.map(v=>+v.toFixed(3))),rgb:rgb.map(v=>+v.toFixed(3)),off:log}
}

// How the hollow of each corner looks. There the line runs out in a small soft shade, brown and a few millimetres long, that is made of how skin folds, and the sculpt folds in its own
// way. So both pictures are laid on each other round the line's end, and what ours has too little or too much of light is written down, cell by cell. Ours is laid as much
// lower or higher as the whole line differs, and a slow change of light or colour across the piece is not the hollow's.
function hollow(beside,rounds=4){
  const {T}=beside,part=beside.stage.others.mouth,{red}=part,{map,lips:{shift:S}}=red,R=part.face.rest,at=red.from.position,ends_=red.uniforms.mouthEnds.value.toArray(),{out,into,half,cell}=HOLLOW
  const wide=Math.round((out+into)/cell),high=Math.round(2*half/cell),near=[],w=1400
  for(let v=0;v<map.length/4;v++)if(map[4*v+3]>.02&&map[4*v+2]>=0)near.push([at.getX(v),at.getY(v),v])
  const cells=[0,1].map(k=>Array.from({length:wide*high},(_,m)=>{
    const dx=((m%wide)+.5)*cell-(k?into:out),dy=half-((m/wide|0)+.5)*cell,x=ends_[2*k]+1e-3*dx,y=ends_[2*k+1]+1e-3*dy,some=near.map(([a,b,v])=>[(a-x)**2+(b-y)**2,v]).sort((p,q)=>p[0]-q[0]).slice(0,5),move=[0,0,0];let t=0
    for(const [d,v] of some){const g=1/(d+1e-8);t+=g;move[0]+=g*(R[4*v]+S[4*v]-at.getX(v));move[1]+=g*(R[4*v+1]+S[4*v+1]-at.getY(v));move[2]+=g*(R[4*v+2]+S[4*v+2])}
    return {p:new T.Vector3(x+move[0]/t,y+move[1]/t,move[2]/t),dx:k?-dx:dx,dy,on:0}
  }))
  for(const c of cells.flat()){const r=Math.hypot(Math.max(0,Math.abs(c.dx-.6)-1.4),1.2*c.dy);c.on=clamp((3.1-r)/1.7,0,1);c.on*=c.on*(3-2*c.on)}
  const read=(which,view,off)=>{
    const c=view.s[which].getContext('2d',{willReadFrequently:true}),W=view.s.w,H=view.s.h,px=c.getImageData(0,0,W,H).data,r=Math.max(1,Math.round(.11*view.mm))
    return cells.map(all=>all.map(({p})=>{const [x,y]=view.s.place(p),q=[0,0,0];let n=0
      for(let j=-r;j<=r;j++)for(let i=-r;i<=r;i++){const o=4*(clamp(Math.round(y+off+j),0,H-1)*W+clamp(Math.round(x+i),0,W-1)),l=unfilm([lin(px[o]),lin(px[o+1]),lin(px[o+2])]);n++;for(const k of [0,1,2])q[k]+=l[k]}
      return q.map(v=>Math.log(v/n+.002))}))}
  let now=cells.map(all=>all.map(()=>[0,0,0])),log=[],best=null
  const wear=()=>{red.tone({...red.tones,hollow:{wide,high,shade:now.map(a=>a.flat().map(v=>Math.round(100*v)))}});beside.settle(.1)}
  wear()
  for(let turn=0;turn<=rounds;turn++){
    const view=ours(beside,w),off=rowOf(view,'photo')-rowOf(view,'ours'),hers=read('photo',view,off),mine=read('ours',view,0);let sum=0,n=0
    const step=cells.map((all,k)=>{
      const d=hers[k].map((q,m)=>q.map((v,c)=>v-mine[k][m][c])),A=Array.from({length:3},()=>[0,0,0]),B=[0,1,2].map(()=>[0,0,0])
      all.forEach((c,m)=>{const g=1-c.on,e=[1,c.dx,c.dy];for(const i of [0,1,2]){for(const j of [0,1,2])A[i][j]+=g*e[i]*e[j];for(const z of [0,1,2])B[z][i]+=g*e[i]*d[m][z]}})
      const M=new T.Matrix3().set(...A.flat()).invert(),plane=B.map(b=>new T.Vector3(...b).applyMatrix3(M))
      return d.map((q,m)=>{const c=all[m];return q.map((v,z)=>{const e=v-plane[z].x-plane[z].y*c.dx-plane[z].z*c.dy;sum+=c.on*e*e;n+=c.on;return c.on*e})})
    })
    log.push(+Math.sqrt(sum/n).toFixed(3));if(!best||log.at(-1)<best[0])best=[log.at(-1),now]
    if(turn===rounds)break
    now=now.map((all,k)=>all.map((q,m)=>q.map((v,z)=>{ // every cell asks its neighbours: hairs and pores are not the hollow's
      const i=m%wide,j=m/wide|0;let s=0,t=0;for(const [a,b,g] of [[0,0,4],[1,0,2],[-1,0,2],[0,1,2],[0,-1,2],[1,1,1],[-1,1,1],[1,-1,1],[-1,-1,1]])if(i+a>=0&&i+a<wide&&j+b>=0&&j+b<high){s+=g*step[k][m+a+b*wide][z];t+=g}
      return clamp(v+.8*s/t,-2.7,.8)*(cells[k][m].on>0?1:0)})))
    wear()
  }
  now=best[1];wear()
  return {hollow:{wide,high,shade:now.map(a=>a.flat().map(v=>Math.round(100*v)))},off:log}
}

// photos: all portraits that say something about the lips' colour.
export async function read(beside,photo='face',{photos=[],colour=false,say=()=>{}}={}){
  await ready(beside,photo)
  const part=()=>beside.stage.others.mouth
  if(!part().data.about.lips?.line)return null
  const line=await level(beside),end=ends(beside),wear=more=>{part().wear({...part().data.portrait,...more});beside.settle(1)};say(`line off by ${line.off} mm`)
  wear({level:line.level,ends:end,hollow:null}) // the line's dark is looked for before there is a hollow, and that is what is still missing then
  part().red.tone({...part().red.tones,hollow:{wide:2,high:2,shade:[0,1].map(()=>Array(12).fill(0))}})
  const dark=crease(beside);say(`crease ${JSON.stringify(dark.off)}`)
  wear({seam:dark.seam,seam_rgb:dark.rgb})
  const tint=colour?await tones(beside,photo,{say}):null;if(tint)wear(tint)
  const dent=hollow(beside);say(`hollows ${JSON.stringify(dent.off)}`)
  const own=photos.length?await hue(beside,photos,{say}):null
  return {photo,level:line.level,seam:dark.seam,seam_rgb:dark.rgb,ends:end,...(tint??{}),...(own??{}),hollow:dent.hollow,off:{line_mm:line.off,crease:dark.off,hollow:dent.off,...(tint?.off??{}),...(own?.off??{})}}
}

// Both pictures of the closed mouth from near by for mouth_edge.py, with the place of each of the 33 columns in them and how high our red stands there over the line, in metres.
export async function near(beside,photos,w=1000){
  const out={}
  for(const photo of photos){
    await ready(beside,photo);const s=shoot(beside,{wide:3.2,tall:3.4,w}),{places,mm}=ours(beside,w,s),as=c=>c.toDataURL('image/jpeg',.96)
    out[photo]={hers:as(s.photo),ours:as(s.ours),places:places.map(v=>+v.toFixed(2)),mm:+mm.toFixed(3),side:+beside.stage.camera.matrixWorld.elements[8].toFixed(3)}
  }
  const {red}=beside.stage.others.mouth
  return {photos:out,high:red.high?.map(l=>l.map(v=>+v.toFixed(6))),fade:red.uniforms.mouthFade.value.toArray()}
}

// Our lips and the portrait's through one lens: what light each of a lip's places gives back in both pictures.
function looker(beside){
  const {stage,T}=beside,{lips,red,face}=stage.others.mouth
  const {map,clear,lips:{shift:S}}=red,R=face.rest,x=red.from.position,[a,w]=red.uniforms.mouthLined.value.toArray(),pts=[],n=ACROSS*DEEP
  for(let v=0;v<map.length/4;v++){
    const k=map[4*v+3];if(k<.35||clear[4*v]<.0007)continue
    const d=map[4*v+2]/k,u=(x.getX(v)-a)*w,deep=d/Math.max(d-clear[4*v+1],.0008),p=new T.Vector3(R[4*v]+S[4*v],R[4*v+1]+S[4*v+1],R[4*v+2]+S[4*v+2])
    if(k<.5||d<0||u<.03||u>.97||deep<FROM||deep>1)continue
    pts.push([p,map[4*v+1]/k>.5?0:1,Math.min(ACROSS-1,u*ACROSS|0),Math.min(DEEP-1,deep*DEEP|0)])
  }
  return ()=>{ // both pictures: the colour of each place as light and without what only mirrors off it, as a natural logarithm, and how much does mirror there
    const s=shoot(beside,{w:900}),at=pts.map(p=>s.place(p[0])),pair=[s.photo,s.ours].map(c=>c.getContext('2d',{willReadFrequently:true}).getImageData(0,0,s.w,s.h).data)
    return pair.map(px=>{
      const cells=Array.from({length:2*n},()=>[]),bright=[[],[]]
      pts.forEach(([,l,i,j],m)=>{
        const [cx,cy]=at[m].map(Math.round);if(cx<3||cy<3||cx>s.w-4||cy>s.h-4)return
        for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++){const o=4*((cy+dy)*s.w+cx+dx),p=unfilm([lin(px[o]),lin(px[o+1]),lin(px[o+2])]);cells[l*n+j*ACROSS+i].push(p);bright[l].push(p)}
      })
      // Light that has been inside a lip has the lip's colour, light that mirrors off it the lamp's, near enough white. The lip's: that of its darker half.
      const own=bright.map(q=>{q.sort((p,r)=>p[1]-r[1]);const k=q.slice(q.length*.1|0,q.length*.45|0),c=[0,1,2].map(i=>k.reduce((s,p)=>s+p[i],0)),l=Math.hypot(...c)||1;return c.map(v=>v/l)}),e=1/Math.sqrt(3)
      return cells.map((q,m)=>{
        if(q.length<40)return null
        const c=own[m/n|0],b=(c[0]+c[1]+c[2])*e,det=1-b*b,out=q.map(p=>{const k=p[0]*c[0]+p[1]*c[1]+p[2]*c[2],g=(p[0]+p[1]+p[2])*e,mirror=Math.max(0,(g-b*k)/det);return [...p.map(v=>Math.max(1e-4,v-mirror*e)),mirror*e]})
        out.sort((p,r)=>p[1]+p[0]-r[1]-r[0]);const some=out.slice(out.length*LEAST|0,out.length*FEW|0)
        return [...[0,1,2].map(k=>Math.log(some.reduce((t,p)=>t+p[k],0)/some.length+.003)),out.reduce((t,p)=>t+p[3],0)/out.length]
      })
    })
  }
}

// How much of red, green and blue our lips have to keep more, or less, of the skin map's colour to look like hers in all portraits together: three numbers for each lip, as
// natural logarithms. The map's own colour was found without the shade that lips throw on each other, and every new skin brings it anew, so this runs after each.
async function hue(beside,photos,{rounds=3,say=()=>{}}={}){
  const {stage,show,settle}=beside,to=()=>stage.others.mouth.red.uniforms.mouthHue.value,mid=a=>{const s=a.slice().sort((p,q)=>p-q);return s.length?s[s.length>>1]:0},n=ACROSS*DEEP,log=[];let each={}
  for(let turn=0;turn<=rounds;turn++){
    each={}
    for(const photo of photos){
      await show(photo,{light:'Photograph'});settle(.8);const [real,ours]=looker(beside)()
      each[photo]=[0,1].map(l=>[0,1,2].map(k=>+mid(real.slice(l*n,(l+1)*n).flatMap((c,i)=>{const o=ours[l*n+i],x=i%ACROSS;return c&&o&&x>0&&x<ACROSS-1?[c[k]-o[k]]:[]})).toFixed(3)))
    }
    const step=[0,1].map(l=>[0,1,2].map(k=>photos.reduce((s,p)=>s+each[p][l][k],0)/photos.length));log.push(step.flat().map(v=>+v.toFixed(3)))
    if(turn<rounds)step.forEach((q,l)=>to()[l].set(...to()[l].toArray().map((v,k)=>clamp(v+.85*q[k],-.7,.7))))
  }
  say(`lips' colour off by ${JSON.stringify(log)}`)
  return {hue:to().map(v=>v.toArray().map(q=>+q.toFixed(4))),off:{hue:log,each}}
}

async function tones(beside,photo,{rounds=5,say=()=>{}}={}){
  const {stage,settle}=beside,{red}=stage.others.mouth,n=ACROSS*DEEP,look=looker(beside)
  const t=[0,1].map(()=>Array.from({length:n},()=>[0,0,0])),wear=q=>{red.tone({across:ACROSS,deep:DEEP,lips:q});settle(.6)}
  wear(t);let [real,ours]=look()
  const off=o=>{const d=real.flatMap((c,i)=>c&&o[i]?[[0,1,2].map(k=>o[i][k]-c[k])]:[]);return [0,1,2].map(k=>+Math.sqrt(d.reduce((s,e)=>s+e[k]**2,0)/d.length).toFixed(3))},log=[off(ours)]
  const mirrored=[real,ours].map(o=>[0,1].map(l=>o.slice(l*n,(l+1)*n).map(c=>c?+c[3].toFixed(4):null)))
  for(let turn=0;turn<rounds;turn++){
    const step=real.map((c,i)=>c&&ours[i]?[0,1,2].map(k=>clamp(.75*(c[k]-ours[i][k]),-.35,.35)):null) // the page's film makes any difference a third greater
    for(const l of [0,1]){
      const get=(i,j)=>i<0||j<0||i>=ACROSS||j>=DEEP?null:step[l*n+j*ACROSS+i],next=t[l].map((c,m)=>{
        const i=m%ACROSS,j=m/ACROSS|0;let s=[0,0,0],k=0 // each place asks its neighbours as well: colour changes slowly
        for(const [di,dj,g] of [[0,0,2],[1,0,1],[-1,0,1],[0,1,.7],[0,-1,.7]]){const q=get(i+di,j+dj);if(q){k+=g;s=s.map((v,z)=>v+g*q[z])}}
        return k?c.map((v,z)=>clamp(v+s[z]/k,-1.35,.35)):null
      })
      // Places nobody sees take the colour of the nearest one that is seen.
      t[l]=next.map((c,m)=>c??(()=>{const i=m%ACROSS,j=m/ACROSS|0;let best=null;next.forEach((q,r)=>{if(!q)return;const g=Math.hypot(r%ACROSS-i,1.4*((r/ACROSS|0)-j));if(!best||g<best[0])best=[g,q]});return [...(best?.[1]??[0,0,0])]})())
    }
    wear(t);ours=look()[1];log.push(off(ours));say(`${turn+1} of ${rounds}: off by ${log.at(-1)}`)
  }
  const even=t.map(l=>{const m=[0,1,2].map(k=>l.slice(ACROSS).reduce((s,c)=>s+c[k],0)/(n-ACROSS)) // of what differs from place to place, most of the lightness and half of the hue
    return l.map(c=>{const d=c.map((v,k)=>v-m[k]),g=(d[0]+d[1]+d[2])/3,h=MOST*Math.tanh(UNEVEN*g/MOST);return d.map((v,k)=>+(m[k]+h+.5*(v-g)).toFixed(4))})})
  wear(even)
  return {across:ACROSS,deep:DEEP,lips:even,mirrored,off:{colour:[...log,off(look()[1])]}}
}
