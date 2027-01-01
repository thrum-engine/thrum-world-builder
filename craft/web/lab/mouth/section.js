// Study tool, not part of the character: light and colour across both lips beside portraits and frames of the person's films, from a lip's outer edge to its inner one, against
// the skin round them, and what turn of the surface makes ours the same. Hers was read by mouth_section.py from the finder's marks (marks/section.json); ours comes from the same rule, with
// the lips told by the shader itself. In beside.html with &book=filmed:
//   const s=await (await import('/lab/mouth/section.js')).section(beside,names); await s.look(); await s.fit()
import {unfilm} from '../skin/film.js'
import {send} from './close.js'

const PLACES=8,KNOTS=[0,3.5,12],BANDS=[Array.from({length:41},(_,k)=>.28+.44*k/40),[.11,.75].flatMap(a=>Array.from({length:14},(_,k)=>a+.14*k/13))], // shares of the width of the mouth: its middle, its sides
  lin=Float32Array.from({length:256},(_,v)=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4}),K=[.2126,.7152,.0722]
const mid=a=>{if(!a.length)return NaN;const b=a.slice().sort((x,y)=>x-y);return b[b.length>>1]},clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),light=v=>v[0]*K[0]+v[1]*K[1]+v[2]*K[2]

export async function section(beside,names,{hers=null,high=1536}={}){
  const {stage,T,book}=beside,id=stage.id,frames=[],json=u=>fetch(u,{cache:'no-cache'}).then(r=>r.json()),still=await json(`/actors/${id}/targets.json`)
  hers??=await json(`/lab/mouth/${id}/marks/section.json`)
  for(const k in still)book[k]??={...still[k],bald:true}
  const sides=await fetch(`/actors/${id}/mouth_sides.json`,{cache:'no-cache'}).then(r=>r.ok&&/json/.test(r.headers.get('content-type')??'')?r.json():{}).catch(()=>({}));for(const k in sides)book[k]??=sides[k]
  const data=(im,smooth=true)=>{const c=document.createElement('canvas');c.width=c.height=high;const x=c.getContext('2d',{willReadFrequently:true});x.imageSmoothingEnabled=smooth;x.drawImage(im,0,0,high,high);return x.getImageData(0,0,high,high).data}
  function read(px,which,box){ // which(i): 1 upper lip, 2 lower lip, 0 neither
    let x0=high,x1=0;const [a,b,c,d]=box;for(let y=c;y<d;y++)for(let x=a;x<b;x++)if(which(y*high+x)){x0=Math.min(x0,x);x1=Math.max(x1,x)}
    const W=x1-x0,mm=W/50,r=Math.max(1,Math.round(.15*mm)),at=(x,y)=>{const q=[0,0,0];let n=0;for(let j=-r;j<=r;j++)for(let i=-r;i<=r;i++){const o=4*((Math.round(y)+j)*high+Math.round(x)+i);n++;for(const c of [0,1,2])q[c]+=lin[px[o+c]]}return unfilm(q.map(v=>v/n)).map(v=>Math.log(v+1e-3))}
    const beside_=[[],[],[]];for(let k=0;k<15;k++){const x=Math.round(x0+(.2+.6*k/14)*W);let p=-1,q=-1;for(let y=c;y<d;y++)if(which(y*high+x)){if(p<0)p=y;q=y}if(p>=0)for(const n of [4,6,8])for(const y of [p-n*mm,q+n*mm])at(x,clamp(y,r,high-1-r)).forEach((v,c)=>beside_[c].push(v))}
    const base=beside_.map(mid),rows=[],tall=[[],[]],gap=[]
    BANDS.forEach((band,b)=>{
      const out=[0,1].map(()=>Array.from({length:PLACES},()=>[[],[],[]]));let seen=0
      for(const u of band){
        const x=Math.round(x0+u*W),e=[-1,-1,-1,-1];for(let y=c;y<d;y++){const w=which(y*high+x);if(w===1){if(e[0]<0)e[0]=y;e[1]=y}else if(w===2){if(e[2]<0)e[2]=y;e[3]=y}}
        if(e[0]<0||e[2]<0||e[1]-e[0]<2*mm||e[3]-e[2]<2*mm)continue
        seen++;if(!b){gap.push((e[2]-e[1]-1)/mm);tall[0].push((e[1]-e[0])/mm);tall[1].push((e[3]-e[2])/mm)}
        ;[[e[0],e[1]],[e[3],e[2]]].forEach(([o,i],l)=>{for(let n=0;n<PLACES;n++)at(x,o+(i-o)*(.08+.84*n/(PLACES-1))).forEach((v,c)=>out[l][n][c].push(v-base[c]))})
      }
      rows.push(...(seen<8?[null,null]:out.map(l=>l.map(p=>p.map(mid)))))
    })
    return rows.includes(null)?null:{rows,tall:tall.map(mid),gap:mid(gap)} // rows: middle of the upper lip, of the lower one, then the sides of both
  }
  for(const name of names)if(hers[name]&&book[name])frames.push({name,film:{...hers[name],rows:hers[name].rows.flat()},still:name in still,side:!!hers[name].side})
  const first=!beside.zMark,mark=beside.zMark??={value:0},v=new T.Vector3()
  if(first)stage.patch(stage.body,'zsection',q=>{q.uniforms.zMark=mark;q.fragmentShader=q.fragmentShader.replace('#include <common>','#include <common>\nuniform float zMark;').replace('#include <opaque_fragment>','if(zMark>.5)outgoingLight=vClear.y<0.&&vLip.w>.5&&lined<.5&&lipAt().z>-.0045?(lipAt().y>.5?vec3(1.,0.,0.):vec3(0.,1.,0.)):vec3(0.,0.,1.);\n#include <opaque_fragment>')})
  if(first)for(const n of ['UpperTeethGums','LowerTeethGums','Tongue'])stage.patch(stage.meshes[n].material,'zsection',q=>{q.uniforms.zMark=mark;q.fragmentShader=q.fragmentShader.replace('#include <common>','#include <common>\nuniform float zMark;').replace('#include <opaque_fragment>','if(zMark>.5)outgoingLight=vec3(0.,0.,1.);\n#include <opaque_fragment>')})
  const box=()=>{const {lips}=stage.others.mouth,i=stage.skeleton.bones.findIndex(b=>b.name==='Head'),M=new T.Matrix4().multiplyMatrices(stage.skeleton.bones[i].matrixWorld,stage.skeleton.boneInverses[i]),q=[...lips.now[0],...lips.now[1]].map(p=>{v.copy(p).applyMatrix4(M).project(stage.camera);return [(v.x+1)/2*high,(1-v.y)/2*high]}),X=q.map(p=>p[0]),Y=q.map(p=>p[1]),x0=Math.min(...X),x1=Math.max(...X),W=x1-x0;return [x0-.06*W,x1+.06*W,Math.min(...Y)-.4*W,Math.max(...Y)+.45*W].map(t=>Math.round(clamp(t,0,high-1)))}
  async function ours(before){
    const out=[];mark.value=0
    for(const f of frames){
      await beside.show(f.name,{wait:.05});before?.(f);beside.settle(.3);const px=data(beside.pair(high).ours);mark.value=1;const m=data(beside.pair(high).ours,false);mark.value=0
      out.push(read(px,i=>m[4*i+2]>110?0:m[4*i]>110?1:m[4*i+1]>110?2:0,box()))
    }
    return out
  }
  const wide=f=>f.film.gap<1.2?'shut':f.film.gap<6?'open':'wide',kinds=[['portraits',f=>f.still],...[false,true].flatMap(s=>['shut','open','wide'].map(w=>[w+(s?', from the side':''),f=>!f.still&&f.side===s&&wide(f)===w]))]
  function told(all){
    const f=v=>(v<0?'':'+')+v.toFixed(2),say=[],mean=(q,g)=>q.reduce((s,i)=>s+g(i),0)/q.length,of={light,'red-green':v=>v[0]-v[1],'blue-green':v=>v[2]-v[1]};let miss=0,hue=0,n=0
    for(const [kind,on] of kinds){
      const q=frames.flatMap((r,i)=>on(r)&&all[i]?[i]:[]);if(!q.length)continue
      say.push(`== ${kind}: ${q.length}; gap ${mean(q,i=>frames[i].film.gap).toFixed(1)} / ${mean(q,i=>all[i].gap).toFixed(1)}; upper ${mean(q,i=>frames[i].film.tall[0]).toFixed(1)} / ${mean(q,i=>all[i].tall[0]).toFixed(1)}, lower ${mean(q,i=>frames[i].film.tall[1]).toFixed(1)} / ${mean(q,i=>all[i].tall[1]).toFixed(1)}`)
      for(const l of [0,1,2,3])for(const k in of){
        const a=Array.from({length:PLACES},(_,p)=>mean(q,i=>of[k](frames[i].film.rows[l][p]))),b=Array.from({length:PLACES},(_,p)=>mean(q,i=>of[k](all[i].rows[l][p])))
        say.push(`${['upper middle','lower middle','upper sides ','lower sides '][l]} ${k.padEnd(10)} hers ${a.map(f).join(' ')}  ours less hers ${b.map((v,p)=>f(v-a[p])).join(' ')}`);const off=b.reduce((s,v,p)=>s+Math.abs(v-a[p]),0);if(k==='light'){miss+=off;n+=PLACES}else hue+=off/2
      }
    }
    return {miss:miss/n,hue:hue/n,say:say.join('\n')}
  }
  // How far each place of a lip has to be turned up or down, in radians, and how much of each colour it keeps, for each of three widths of the opening. A lip's edge can face the
  // light too much or too little, so what a turn does to each place is measured first, in every picture, and the sum of all misses made small at once.
  function solve(A,b){const n=b.length;for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;[A[i],A[p]]=[A[p],A[i]];[b[i],b[p]]=[b[p],b[i]];for(let r=0;r<n;r++)if(r!==i){const f=A[r][i]/A[i][i];if(f){for(let c=i;c<n;c++)A[r][c]-=f*A[i][c];b[r]-=f*b[i]}}}return b.map((v,i)=>v/A[i][i])}
  // A colour that goes from one place to the next in a single bend: light wanders under the skin from place to place, and eight free colours answered that with stripes.
  const BASE=(()=>{const t=Array.from({length:PLACES},(_,p)=>2*p/(PLACES-1)-1),q=[t.map(()=>1),t,t.map(v=>v*v)],out=[];for(const v of q){let r=v.slice();for(const o of out){const d=r.reduce((s,x,i)=>s+x*o[i],0);r=r.map((x,i)=>x-d*o[i])}const n=Math.hypot(...r);out.push(r.map(x=>x/n))}return out})()
  // At the sides, where a lip runs out, its outer places are half skin in any picture, and one colour from the places further in has to do.
  function bend(a,from,l){if(l>1){let m=0;for(let p=2;p<7;p++)m+=a[from+3*p]/5;for(let p=0;p<PLACES;p++)a[from+3*p]=clamp(m,-.12,.12);return}const most=.2,v=Array.from({length:PLACES},(_,p)=>a[from+3*p]),w=v.map(()=>0);for(const o of BASE){const d=v.reduce((s,x,i)=>s+x*o[i],0);o.forEach((x,i)=>w[i]+=d*x)}w.forEach((x,p)=>a[from+3*p]=clamp(x,-most,most))}
  async function fit(rounds=4,{step=.14,most=.5,hold=.1,smooth=.06,gain=.85,only=''}={}){ // only: 'colour' leaves light as it is, which takes a third of the time
    const {red}=stage.others.mouth,copy=t=>t.map(q=>q.slice()),portrait=red.portrait??{},none=n=>KNOTS.map(()=>Array(n).fill(0))
    let turn=copy(red.sections??portrait.sections??none(4*PLACES)),hues=copy(red.hues??portrait.hues??none(12*PLACES)),best=null;for(const t of hues)for(let l=0;l<4;l++)for(const c of [0,1,2])bend(t,3*l*PLACES+c,l)
    const log=[]
    for(let r=0;r<=rounds;r++){
      red.sections=turn;red.hues=hues;const all=await ours(),t=told(all);log.push([t.miss,t.hue].map(v=>+v.toFixed(3)));if(!best||t.miss+t.hue<best[0])best=[t.miss+t.hue,turn,hues,t.say];if(r===rounds)break
      const more=[],still=only==='colour';if(still)more.push(all,all);else for(const s of [0,1]){red.sections=turn.map(q=>q.map((v,i)=>v+((i>=2*PLACES)===!!s?step:0)));more.push(await ours())}
      const K3=KNOTS.length,n=2*K3*PLACES,next=copy(turn),shades=copy(hues)
      const kind=f=>f.still?0:f.side?2:1,many=[0,1,2].map(k=>['shut','open','wide'].map(w=>frames.filter(f=>kind(f)===k&&wide(f)===w).length))
      const rows=frames.flatMap((f,i)=>{if(!all[i]||!more[0][i]||!more[1][i])return [];const g=clamp(all[i].gap,0,KNOTS.at(-1)-1e-3);let k=0;while(k<KNOTS.length-2&&g>KNOTS[k+1])k++;const u=(g-KNOTS[k])/(KNOTS[k+1]-KNOTS[k]);return [{f,a:all[i],b:[more[0][i],more[1][i]],w:8/many[kind(f)][['shut','open','wide'].indexOf(wide(f))],share:[[k,1-u],[k+1,u]]}]}) // portraits, films from the front and films from the side weigh the same, however many there are of each
      const sum=KNOTS.map((_,k)=>rows.reduce((s,q)=>s+q.w*(q.share.find(e=>e[0]===k)?.[1]??0),1e-6))
      // One lip at a time: the numbers of its middle and of its sides together, because seen from the side a picture's middle is no longer the mouth's.
      if(!still)for(const lip of [0,1]){
        const A=Array.from({length:n},()=>new Float64Array(n)),b=new Float64Array(n),at=(g,k,p)=>(g*K3+k)*PLACES+p
        for(const q of rows)for(const band of [0,1])for(let p=0;p<PLACES;p++){
          const l=lip+2*band,miss=light(q.f.film.rows[l][p])-light(q.a.rows[l][p]),each=[0,1].flatMap(g=>{const r=clamp((light(q.b[g].rows[l][p])-light(q.a.rows[l][p]))/step,-3,3);return q.share.map(([k,s])=>[at(g,k,p),s*r,s,k])})
          for(const [i,r,,k] of each){b[i]+=q.w*r*miss/sum[k];for(const [j,z] of each)A[i][j]+=q.w*r*z/sum[k]}
        }
        for(let i=0;i<n;i++)for(let j=0;j<i;j++)A[i][j]=A[j][i]=(A[i][j]+A[j][i])/2
        for(const g of [0,1])for(let k=0;k<K3;k++)for(let p=0;p<PLACES;p++){
          const o=at(g,k,p),l=lip+2*g;A[o][o]+=hold
          if(p>0&&p<PLACES-1){const e=[[o-1,1],[o,-2],[o+1,1]],now=turn[k][l*PLACES+p-1]-2*turn[k][l*PLACES+p]+turn[k][l*PLACES+p+1];for(const [i,v] of e){b[i]-=smooth*v*now;for(const [j,w] of e)A[i][j]+=smooth*v*w}} // no steps from one place to the next
        }
        const d=solve(A.map(q=>[...q]),[...b]);for(const g of [0,1])for(let k=0;k<K3;k++)for(let p=0;p<PLACES;p++){const l=lip+2*g,m=g?.6*most:most;next[k][l*PLACES+p]=clamp(turn[k][l*PLACES+p]+gain*clamp(d[at(g,k,p)],-.35,.35),-m,m)}
      }
      for(const l of [0,1,2,3]){
        for(let k=0;k<K3;k++)for(let p=0;p<PLACES;p++)for(const c of [0,1,2]){
          let d=0;for(const q of rows){const s=q.share.find(e=>e[0]===k)?.[1]??0;if(s){const m=[0,1,2].map(z=>q.f.film.rows[l][p][z]-q.a.rows[l][p][z]);d+=q.w*s*(m[c]-light(m))/sum[k]}}
          shades[k][3*(l*PLACES+p)+c]=hues[k][3*(l*PLACES+p)+c]+gain*d
        }
        for(let k=0;k<K3;k++)for(const c of [0,1,2])bend(shades[k],3*l*PLACES+c,l)
      }
      turn=next;hues=shades
    }
    red.sections=best[1];red.hues=best[2];const round=t=>t.map(q=>q.map(v=>+v.toFixed(3)));return {log,sections:round(best[1]),hues:round(best[2]),say:best[3]}
  }
  // How strongly the creases of each lip show: how far plain lightness falls below its middle along it, between half a millimetre and two wide, over the same places in the portrait and in ours. Only the dark side counts: hers has
  // glints beside the creases as well, and with those counted the creases came out half as deep again as hers. Never stronger than drawn from her picture: at 1.25 an "oo", which deepens them by itself, already looked like dry, cracked lips, whatever the number said.
  // The skin's own relief and shine have a share in that, so ours is seen without the creases, with them as they are, and once more with what comes out of the two.
  async function creased(name='face',size=3000){
    const strong=stage.others.mouth.red.uniforms.mouthStrong.value,name_=book[name]?name:frames.find(f=>f.still)?.name;if(!name_)return null
    await beside.show(name_,{wait:.05});beside.settle(.3);mark.value=1;const m=beside.pair(size);mark.value=0
    const W=m.w,px=(im,x,y,w,h)=>{const c=document.createElement('canvas');c.width=W;c.height=size;const g=c.getContext('2d',{willReadFrequently:true});g.drawImage(im,0,0,W,size);return g.getImageData(x,y,w,h).data}
    let q=px(m.ours,0,0,W,size),x0=W,x1=0,y0=size,y1=0;const lip=i=>q[4*i+2]>110?0:q[4*i]>110?1:q[4*i+1]>110?2:0
    for(let y=0;y<size;y++)for(let x=0;x<W;x++)if(lip(y*W+x)){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}
    const w=x1-x0+1,h=y1-y0+1,mm=w/50,on=[[],[]]
    for(let x=x0;x<=x1;x++){const u=(x-x0)/w;if(u<.16||u>.84||Math.abs(u-.5)<.02)continue;for(const l of [1,2]){let a=-1,b=-1;for(let y=y0;y<=y1;y++)if(lip(y*W+x)===l){if(a<0)a=y;b=y}const [t,e]=l===1?[a+1.5*mm,b-1.3*mm]:[a+1.3*mm,b-1.5*mm];if(a>=0)for(let y=Math.ceil(t);y<e;y++)on[l-1].push((y-y0)*w+x-x0)}}
    const soft=(a,s,step,n)=>{const r=Math.ceil(2.5*s),k=Array.from({length:2*r+1},(_,i)=>Math.exp(-(((i-r)/s)**2)/2)),out=new Float32Array(a.length);for(let i=0;i<a.length;i++){const c=step===1?i%w:i/w|0;let v=0,z=0;for(let j=-r;j<=r;j++)if(c+j>=0&&c+j<n){v+=k[j+r]*a[i+j*step];z+=k[j+r]}out[i]=v/z}return out}
    const rough=im=>{const p=px(im,x0,y0,w,h),L=new Float32Array(w*h);for(let i=0;i<L.length;i++)L[i]=116*Math.cbrt(lin[p[4*i]]*K[0]+lin[p[4*i+1]]*K[1]+lin[p[4*i+2]]*K[2])-16;const v=soft(L,.35*mm,w,h),a=soft(v,.2*mm,1,w),b=soft(v,.9*mm,1,w);return on.map(q=>{const d=q.map(i=>a[i]-b[i]),e=mid(d);return Math.sqrt(d.reduce((s,x)=>s+Math.min(0,x-e)**2,0)/d.length)})}
    const look=s=>{strong.set(...s);beside.settle(.1);return rough(beside.pair(size).ours)},was=strong.toArray(),hers=rough(m.photo),none=look([0,0]),now=look(was),k=now.map((v,l)=>Math.max(1e-3,(v*v-none[l]**2)/was[l]**2))
    let next=hers.map((v,l)=>clamp(Math.sqrt(Math.max(0,v*v-none[l]**2)/k[l]),.3,1)),got=look(next);next=next.map((v,l)=>clamp(v*Math.min(1.25,Math.max(.8,hers[l]/got[l])),.3,1));got=look(next)
    const f=a=>a.map(v=>+v.toFixed(2));return {lined:next.map(v=>+v.toFixed(3)),hers:f(hers),none:f(none),before:f(now),after:f(got)}
  }
  return {frames,ours,told,fit,creased,mark,send,look:async before=>{const t=told(await ours(before));return `off by ${t.miss.toFixed(3)} in light, ${t.hue.toFixed(3)} in colour\n${t.say}`}}
}
