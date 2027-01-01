// Study tool, not part of the character: how bright and how coloured the inside of our mouth is beside frames of the person's film, place by place, under the film's own
// marks (filmed.py parts). In beside.html with &book=filmed:
//   const t=await (await import('/lab/mouth/tune.js')).tuner(beside,names); await t.look()
const LOW=24,UP=25,LT=26,UT=27,lin=Float32Array.from({length:256},(_,v)=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4})
const mid=a=>{if(!a.length)return NaN;a.sort((x,y)=>x-y);return a[a.length>>1]}

export async function tuner(beside,names,high=1024){
  const {stage,person}=beside,id=stage.id,frames=[],from=src=>new Promise((ok,no)=>{const i=new Image();i.onload=()=>ok(i);i.onerror=no;i.src=src})
  const data=(im,w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;const x=c.getContext('2d',{willReadFrequently:true});x.drawImage(im,0,0,w,h);return x.getImageData(0,0,w,h).data}
  for(const name of names){
    const film=data(await from(`/actors/${id}/filmed/${name}.jpg`),high,high),m=data(await from(`/lab/mouth/${id}/marks/${name}_film_parts.png`),high,high),at=(x,y)=>m[4*(y*high+x)]
    let x0=high,x1=0,y1=0;for(let y=0;y<high;y++)for(let x=0;x<high;x++){const c=at(x,y);if(c===LOW||c===UP){x0=Math.min(x0,x);x1=Math.max(x1,x);y1=Math.max(y1,y)}}
    const w=x1-x0,mm=w/50,put={},rows=[],add=(k,x,y)=>(put[k]??=[]).push(y*high+x)
    for(let y=Math.round(y1+.10*w);y<y1+.35*w;y+=3)for(let x=Math.round(x0+.3*w);x<x1-.3*w;x+=3)add('skin',x,y)
    for(let x=x0;x<=x1;x++){
      let t=-1,b=-1;for(let y=0;y<high;y++){const c=at(x,y);if(c===UP)t=y;else if(c===LOW&&b<0&&y>t&&t>=0){b=y}}
      const u=Math.abs((x-(x0+x1)/2)/(w/2))
      for(let y=0;y<high;y++){const c=at(x,y);if(c===LOW&&u<.4)add('lower lip',x,y);if(c===UP&&u<.4)add('upper lip',x,y)}
      if(t>=0&&b>t&&u<.25)rows.push((t+b)/2)
      if(t<0||b<=t+1)continue
      for(let y=t+1;y<b;y++){
        const c=at(x,y),v=(y-t)/(b-t)
        if(c===UT||c===LT)add(`${c===UT?'upper':'lower'} teeth ${u<.28?'middle':u<.5?'side':'back'}`,x,y)
        else if(u<.45)add(`inside ${v<.34?'upper third':v<.67?'middle':'lower third'}`,x,y);else if(u>.6)add('inside at the sides',x,y)
      }
    }
    for(const k in put){if(put[k].length<(k==='skin'?20:5)*mm*mm)delete put[k];else if(put[k].length>500){const s=put[k].length/500;put[k]=Array.from({length:500},(_,i)=>put[k][i*s|0])}}
    const where=[(x0+x1)/2,mid(rows)] // the middle of the opening, so that ours may be read where ours lies: the film's mouth stands a millimetre or two higher under her nose
    const read=(px,go=0)=>{const out={};for(const k in put)out[k]=[0,1,2].map(c=>mid(put[k].map(i=>lin[px[4*(i+go)+c]])));const s=(out.skin[0]+out.skin[1]+out.skin[2])/3;for(const k in out)out[k]=out[k].map(v=>v/s);return out}
    const skin=()=>[.4,.4,.4] // as light as they are, not against the skin: hers is a little redder on the page than in the films, and then teeth come out green
    frames.push({name,read,where,film:read(film),m,px:()=>film,skin})
  }
  const v=new beside.T.Vector3()
  function lies(f){ // pixels from the middle of the film's opening to the middle of ours
    const {lips}=stage.others.mouth,i=stage.skeleton.bones.findIndex(b=>b.name==='Head'),M=new beside.T.Matrix4().multiplyMatrices(stage.skeleton.bones[i].matrixWorld,stage.skeleton.boneInverses[i])
    const at=p=>{v.copy(p).applyMatrix4(M).project(stage.camera);return [(v.x+1)/2*high,(1-v.y)/2*high]},m=[12,14,16,18,20].flatMap(k=>[at(lips.now[0][k])[1],at(lips.now[1][k])[1]]),[a]=at(lips.now[0][0]),[b]=at(lips.now[0][32])
    f.off=[Math.round((a+b)/2-f.where[0]),Math.round(m.reduce((s,y)=>s+y,0)/m.length-f.where[1])];return f.off[1]*high+f.off[0]
  }
  const ours=async(before,wait=.2)=>{const out=[];for(const f of frames){await beside.show(f.name,{wait:.05});before?.(f);beside.settle(wait);const q=beside.pair(high);out.push(f.read(data(q.ours,high,high),lies(f)))}return out}
  function told(all){
    const keys=[...new Set(frames.flatMap(f=>Object.keys(f.film)))].filter(k=>k!=='skin').sort(),g=v=>(v[0]+v[1]+v[2])/3,out={};let miss=0,n=0
    for(const k of keys){
      const rows=frames.map((f,i)=>[f.film[k],all[i][k]]).filter(([a,b])=>a&&b);if(!rows.length)continue
      const e=.012,off=rows.flatMap(([a,b])=>a.map((v,c)=>Math.log((b[c]+e)/(v+e))))
      out[k]={n:rows.length,film:mid(rows.map(r=>g(r[0]))),ours:mid(rows.map(r=>g(r[1]))),rgb:[0,1,2].map(c=>mid(rows.map(([a,b])=>Math.log((b[c]+e)/(a[c]+e)))))}
      if(!/lip/.test(k)){miss+=off.reduce((s,v)=>s+Math.min(2,Math.abs(v)),0)/off.length;n++}
    }
    return {miss:miss/n,say:Object.entries(out).map(([k,o])=>`${k.padEnd(22)} ${String(o.n).padStart(2)}  ${o.film.toFixed(3)} / ${o.ours.toFixed(3)}   ln ${o.rgb.map(v=>v.toFixed(2).padStart(6)).join(' ')}`).join('\n')}
  }
  // Gain and three lengths for each kind of surface at once, by small steps: what a step of each number does is measured, then all are set anew.
  const KIND=k=>/upper teeth/.test(k)?0:/lower teeth/.test(k)?1:/sides|upper third/.test(k)?3:/inside/.test(k)?2:-1,e=.012
  async function fit(rounds=3,wait){
    const L=stage.others.mouth.cave.uniforms.mouthLoss.value,said=[],rest=all=>frames.flatMap((f,i)=>Object.keys(f.film).flatMap(k=>{const n=KIND(k);return n<0||!all[i][k]?[]:[0,1,2].map(c=>({n,c,v:Math.log((all[i][k][c]+e)/(f.film[k][c]+e)),id:i+k+c}))}))
    for(let r=0;r<rounds;r++){
      const base=rest(await ours(null,wait)),was=L.map(v=>v.clone()),steps=[]
      L.forEach(v=>{v.w*=1.25});steps.push(rest(await ours(null,wait)));L.forEach((v,i)=>v.copy(was[i]))
      L.forEach(v=>{v.x*=.75;v.y*=.75;v.z*=.75});steps.push(rest(await ours(null,wait)));L.forEach((v,i)=>v.copy(was[i]))
      const by=steps.map(s=>new Map(s.map(o=>[o.id,o.v])))
      said.push(`round ${r}: `+[0,1,2,3].map(n=>{const q=base.filter(o=>o.n===n);return (q.reduce((s,o)=>s+Math.min(2,Math.abs(o.v)),0)/Math.max(1,q.length)).toFixed(2)}).join(' '))
      for(let n=0;n<4;n++){ // unknowns: ln gain, and ln length of each colour
        const A=Array.from({length:4},()=>new Array(5).fill(0)),q=base.filter(o=>o.n===n&&by.every(m=>m.has(o.id)));if(q.length<9)continue
        for(const o of q){
          const g=(by[0].get(o.id)-o.v)/Math.log(1.25),l=(by[1].get(o.id)-o.v)/Math.log(.75),row=[g,0,0,0];row[1+o.c]=l;const w=1/(.4+Math.abs(o.v))
          for(let i=0;i<4;i++){for(let j=0;j<4;j++)A[i][j]+=w*row[i]*row[j];A[i][4]-=w*row[i]*o.v}
        }
        for(let i=0;i<4;i++)A[i][i]+=.02*q.length*.1+1e-6
        for(let i=0;i<4;i++)for(let j=0;j<4;j++)if(j!==i){const f=A[j][i]/A[i][i];for(let k=i;k<5;k++)A[j][k]-=f*A[i][k]}
        const d=A.map((a,i)=>Math.max(-.6,Math.min(.6,a[4]/a[i])));L[n].w=Math.min(2,Math.max(.2,L[n].w*Math.exp(d[0])));[['x',1],['y',2],['z',3]].forEach(([k,i])=>{L[n][k]=Math.min(.08,Math.max(.003,L[n][k]*Math.exp(d[i])))})
      }
    }
    return said.join('\n')+'\n'+L.map(v=>v.toArray().map(x=>x.toFixed(4)).join(' ')).join('\n')
  }
  // The rows of teeth by themselves: how bright and what colour they are at 0-4, 4-8, ... mm from the middle, in the film and in ours, each under its own marks and at least
  // 1.3 mm away from lips, gums and shadow, because films smear the lips' red over what lies beside them. As shares of the skin under the lip, colour by colour.
  const EDGE=1.3,STEP=4,BINS=5
  async function rows_(){
    const mark={value:0},off=['UpperTeethGums','LowerTeethGums'].map((n,i)=>stage.patch(stage.meshes[n].material,'zmark',q=>{q.uniforms.zMark=mark;q.fragmentShader=q.fragmentShader.replace('#include <common>','#include <common>\nuniform float zMark;').replace('#include <opaque_fragment>',`outgoingLight=mix(outgoingLight,vTone.x>.5?vec3(${i?'0.,1.,0.':'0.,0.,1.'}):vec3(1.,0.,1.),zMark);\n#include <opaque_fragment>`)}))
    const inner=(is,r)=>{const S=new Int32Array((high+1)*(high+1)),W=high+1;for(let y=0;y<high;y++){let q=0;for(let x=0;x<high;x++){q+=is(y*high+x)?1:0;S[(y+1)*W+x+1]=S[y*W+x+1]+q}}const n=(2*r+1)**2,out=[];for(let y=r;y<high-r;y++)for(let x=r;x<high-r;x++){const a=(y-r)*W,b=(y+r+1)*W;if(S[b+x+r+1]-S[b+x-r]-S[a+x+r+1]+S[a+x-r]===n)out.push(y*high+x)}return out}
    const seen=f=>{ // pixels per millimetre, where our mouth lies, and the skin under it
      const c=stage.camera,o=lies(f),L=stage.others.mouth.lips,i=stage.skeleton.bones.findIndex(b=>b.name==='Head'),M=new beside.T.Matrix4().multiplyMatrices(stage.skeleton.bones[i].matrixWorld,stage.skeleton.boneInverses[i]);v.copy(L.now[0][16]).applyMatrix4(M).applyMatrix4(c.matrixWorldInverse)
      return {mm:high/2*c.projectionMatrix.elements[5]/(-v.z*1000),x:f.where[0]+f.off[0],o}}
    const bin=(px,ids,x,mm,skin)=>{const b=Array.from({length:BINS},()=>[]);for(const i of ids){const k=Math.abs((i%high)-x)/mm/STEP|0;if(k<BINS)b[k].push(i)};return b.map(q=>q.length<3*mm*mm?null:[0,1,2].map(c=>mid(q.map(i=>lin[px[4*i+c]]))/skin[c]))}
    return {free:()=>off.forEach(f=>f()),async read(){
      const out=[]
      for(const f of frames){
        await beside.show(f.name,{wait:.05});beside.settle(.2);const {mm,x,o}=seen(f),r=Math.round(EDGE*mm)
        if(!f.rows){const px=f.px();f.rows=[UT,LT].map(c=>bin(px,inner(i=>f.m[4*i]===c,r),f.where[0],mm,f.skin(px)))}
        const px=data(beside.pair(high).ours,high,high);mark.value=1;const m=data(beside.pair(high).ours,high,high);mark.value=0
        out.push([0,1].map(c=>bin(px,inner(i=>m[4*i+2-c]>m[4*i]+50&&m[4*i+2-c]>m[4*i+1+c]+50,r),x,mm,f.skin(px,o))))
      }
      return out
    }}
  }
  function toldRows(all){const say=[];for(let w=0;w<2;w++)for(let k=0;k<BINS;k++){const q=frames.map((f,i)=>[f.rows[w][k],all[i][w][k]]).filter(([a,b])=>a&&b);if(q.length)say.push(`${w?'lower':'upper'} ${k*STEP}-${k*STEP+STEP} mm ${String(q.length).padStart(3)}  film ${[0,1,2].map(c=>mid(q.map(p=>p[0][c])).toFixed(2)).join(' ')}  ours ${[0,1,2].map(c=>mid(q.map(p=>p[1][c])).toFixed(2)).join(' ')}`)}return say.join('\n')}
  // Enamel's three colours, three lengths and a gain for each row, all at once, on differences as the eye sees them.
  async function fitRows(R,rounds=3){
    const {look,cave}=stage.others.mouth,L=cave.uniforms.mouthLoss.value,E=look.enamel.value,G=v=>Math.max(0,v)**(1/2.2),said=[]
    const rest=all=>frames.flatMap((f,i)=>[0,1].flatMap(w=>f.rows[w].flatMap((q,k)=>q&&all[i][w][k]?[0,1,2].map(c=>({id:`${i} ${w} ${k} ${c}`,w,k,c,v:G(all[i][w][k][c])-G(q[c])})):[])))
    const set=p=>{E.set(p[0],p[1],p[2]);for(const w of [0,1]){L[w].set(p[3],p[4],p[5],p[6+w])}}
    let p=[E.x,E.y,E.z,L[0].x,L[0].y,L[0].z,L[0].w,L[1].w]
    for(let r=0;r<rounds;r++){
      set(p);const base=rest(await R.read());said.push(`round ${r}: ${Math.sqrt(base.reduce((s,o)=>s+o.v*o.v,0)/base.length).toFixed(4)}  ${p.map(v=>v.toFixed(4)).join(' ')}`)
      const by=[];for(const [on,f] of [[[0,1,2],1.12],[[3,4,5],.8],[[6],1.15],[[7],1.15]]){const q=p.slice();on.forEach(i=>q[i]*=f);set(q);by.push([on,Math.log(f),new Map(rest(await R.read()).map(o=>[o.id,o.v]))])}
      const n=8,A=Array.from({length:n},()=>new Array(n+1).fill(0));let used=0
      for(const o of base){
        const row=new Array(n).fill(0);let ok=true
        for(const [on,d,m] of by){const v=m.get(o.id);if(v==null){ok=false;break}const i=on.length===3?on[o.c]:on[0];if(on.length===3||(on[0]===6?0:1)===o.w)row[i]=(v-o.v)/d}
        if(!ok)continue;used++;const w=5
        for(let i=0;i<n;i++){for(let j=0;j<n;j++)A[i][j]+=w*row[i]*row[j];A[i][n]-=w*row[i]*o.v}
      }
      for(let i=0;i<n;i++)A[i][i]+=used*(i>5?.02:.004) // gains stay near where they are unless the pictures insist: brightness could be put into either
      for(let i=0;i<n;i++)for(let j=0;j<n;j++)if(j!==i){const f=A[j][i]/A[i][i];for(let k=i;k<=n;k++)A[j][k]-=f*A[i][k]}
      p=p.map((v,i)=>v*Math.exp(Math.max(-.5,Math.min(.5,A[i][n]/A[i][i]))));for(const i of [3,4,5])p[i]=Math.min(.08,Math.max(.002,p[i]))
    }
    set(p);const all=await R.read(),base=rest(all);said.push(`end: ${Math.sqrt(base.reduce((s,o)=>s+o.v*o.v,0)/base.length).toFixed(4)}  ${p.map(v=>v.toFixed(4)).join(' ')}`)
    return said.join('\n')+'\n'+toldRows(all)
  }
  return {frames,ours,told,fit,rows:rows_,toldRows,fitRows,look:async(before,wait)=>{const t=told(await ours(before,wait));return `off by ${t.miss.toFixed(3)}\n${t.say}`},miss:async(before,wait)=>told(await ours(before,wait)).miss}
}
