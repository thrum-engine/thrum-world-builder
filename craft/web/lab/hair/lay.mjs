// Lays hair the way it lies in the pictures, without a page.
//   node web/lab/hair/lay.mjs <hung.bin> <folder with lines.json, lines.bin and room.bin> <rest.bin> [steps as JSON] [second dump, of the hair as laid]
// hung.bin comes from the page (`dump` in bench.js): where the guides alone put every lock at rest, and the body it hangs on. rest.bin goes to hair_rest.py, which keeps it with the hair.

import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {fill,layer,follow,match,share,hangs} from './fill.js'

const ease=(a,b,x)=>{const t=Math.max(0,Math.min(1,(x-a)/(b-a)));return t*t*(3-2*t)}

// The numbers of the packed hair by name.
function unpacked(folder){
  const J=JSON.parse(readFileSync(folder+'/hair.json')),data=gunzipSync(readFileSync(folder+'/hair.bin'))
  return name=>{const v=J.arrays[name],wide=v.shape.length>1?v.shape.at(-1):1,N=v.shape.reduce((a,b)=>a*b,1),n=N/wide,o=new Float64Array(N);for(let c=0;c<wide;c++){let last=0;for(let i=0;i<n;i++){const q=v.at+c*n+i;let z=data[q];for(let p=1,f=256;p<v.planes;p++,f*=256)z+=data[q+p*N]*f;if(v.signed)z=z&1?-(z+1)/2:z/2;if(v.delta)last=z+=last;o[i*wide+c]=v.step?z*v.step:z}}return o}
}

export function open(hung,folder){
  const raw=readFileSync(hung),buf=raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length),size=new Uint32Array(buf,0,1)[0],head=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,4,size))),A={}
  for(const [k,[at,n]] of Object.entries(head.arrays))A[k]=new Float32Array(buf,4+size+4*at,n)
  const J=JSON.parse(readFileSync(folder+'/lines.json')),map=new Int8Array(readFileSync(folder+'/lines.bin')),m=head.middle
  // Where a lock goes is found with every other point of the page; `finer` takes them all.
  let whole=null
  if(head.every===1){
    whole={points:head.points,place:A.place,way:A.way,side:A.side};const P=head.points,Q=(P-1)/2+1
    for(const [k,w] of [['place',3],['way',3],['side',3],['load',1],['along',1]]){const a=new Float32Array(w*head.count*Q);for(let c=0;c<head.count;c++)for(let j=0;j<Q;j++)for(let e=0;e<w;e++)a[w*(c*Q+j)+e]=A[k][w*(c*P+2*j)+e];A[k]=a}
    head.points=Q;head.every=2
  }
  // The middle of the head is the origin everywhere below, millimetres the unit.
  const grid=(data,[X,Y,Z],low,cell,scale,beyond)=>(x,y,z)=>{
    const a=(x-low[0])/cell[0],b=(y-low[1])/cell[1],c=(z-low[2])/cell[2]
    if(!(a>=0&&b>=0&&c>=0&&a<X-1&&b<Y-1&&c<Z-1)){if(beyond!==null)return beyond;return grid_(data,X,Y,Math.max(0,Math.min(X-1.001,a)),Math.max(0,Math.min(Y-1.001,b)),Math.max(0,Math.min(Z-1.001,c)),scale)}
    return grid_(data,X,Y,a,b,c,scale)
  }
  const grid_=(d,X,Y,a,b,c,scale)=>{
    const p=Math.floor(a),q=Math.floor(b),r=Math.floor(c),f=a-p,g=b-q,h=c-r,o=(r*Y+q)*X+p,B=X*Y
    return scale*(((d[o]*(1-f)+d[o+1]*f)*(1-g)+(d[o+X]*(1-f)+d[o+X+1]*f)*g)*(1-h)+((d[o+B]*(1-f)+d[o+B+1]*f)*(1-g)+(d[o+B+X]*(1-f)+d[o+B+X+1]*f)*g)*h)
  }
  const F=head.field,cell=F.count.map((n,a)=>1e3*F.span[a]/n),headSkin=grid(A.field,F.count,F.low.map((v,a)=>1e3*(v-m[a])+.5*cell[a]),cell,1e3,null)
  // The rest of the body: how far each place is from it, by the nearest point of its skin.
  const C=6,low=[-230,-300,-190],size3=[78,56,62],body=new Float32Array(size3[0]*size3[1]*size3[2]).fill(60),near=new Float32Array(body.length).fill(1e9),reach=5
  for(let v=0;v<A.skin.length;v+=3){
    const [x,y,z]=A.skin.subarray(v,v+3),[X,Y,Z]=A.up.subarray(v,v+3),a=Math.round((x-low[0])/C),b=Math.round((y-low[1])/C),c=Math.round((z-low[2])/C)
    for(let k=Math.max(0,c-reach);k<=Math.min(size3[2]-1,c+reach);k++)for(let j=Math.max(0,b-reach);j<=Math.min(size3[1]-1,b+reach);j++)for(let i=Math.max(0,a-reach);i<=Math.min(size3[0]-1,a+reach);i++){
      const p=low[0]+i*C-x,q=low[1]+j*C-y,r=low[2]+k*C-z,d=p*p+q*q+r*r,o=(k*size3[1]+j)*size3[0]+i
      if(d<near[o]){near[o]=d;const s=p*X+q*Y+r*Z;body[o]=s<0?-Math.sqrt(d):Math.max(s,.5*Math.sqrt(d))}
    }
  }
  const bodySkin=grid(body,size3,low,[C,C,C],1,60)
  const skin=(x,y,z)=>{const h=headSkin(x,y,z);if(y>-70)return h;const b=bodySkin(x,y,z),t=ease(-70,-90,y);return Math.min(h+60*t*(h>25?1:0),b*t+h*(1-t))}
  // How far the skin beneath a place is scalp, from what its points say.
  const cells=new Map(),key=(x,y,z)=>((Math.round(x/6)+64)*128+Math.round(y/6)+64)*128+Math.round(z/6)+64
  for(let i=0;i<A.scalp.length;i++){
    const x=A.skin[3*i],y=A.skin[3*i+1],z=A.skin[3*i+2];if(Math.abs(x)>130||Math.abs(y)>160||Math.abs(z)>150)continue
    const k=key(x,y,z),c=cells.get(k)??[0,0];c[0]+=A.scalp[i];c[1]++;cells.set(k,c)
  }
  const out=(x,y,z,e=4)=>{const p=skin(x+e,y,z)-skin(x-e,y,z),q=skin(x,y+e,z)-skin(x,y-e,z),r=skin(x,y,z+e)-skin(x,y,z-e),l=Math.hypot(p,q,r)||1;return [p/l,q/l,r/l]}
  const hairy=(x,y,z)=>{
    const h=skin(x,y,z),n=out(x,y,z),a=x-n[0]*h,b=y-n[1]*h,c=z-n[2]*h
    let sum=0,all=0;for(let i=-1;i<2;i++)for(let j=-1;j<2;j++)for(let k=-1;k<2;k++){const g=cells.get(key(a+6*i,b+6*j,c+6*k));if(g){const w=i||j||k?.3:1;sum+=w*g[0]/g[1];all+=w}}
    return all?sum/all:0
  }
  // Seen from the side, nothing lies on the part of an ear that the pictures show bare.
  const E=J.ears,[wide,tall]=E?.count??[0,0],bare=(x,y,z)=>{
    const a=Math.max(0,Math.min(wide-1.001,(.001*z+m[2]-E.corner[0])/E.cell-.5)),b=Math.max(0,Math.min(tall-1.001,(.001*y+m[1]-E.corner[1])/E.cell-.5)),i=Math.floor(a),j=Math.floor(b),f=a-i,g=b-j,o=E.at+(x>0?0:wide*tall)+j*wide+i
    return (map[o]*(1-f)+map[o+1]*f)*(1-g)+(map[o+wide]*(1-f)+map[o+wide+1]*f)*g
  }
  const ear=E?(x,y,z)=>{
    const far=Math.abs(x);if(far<45)return null
    const d=bare(x,y,z);if(d>=1.5)return null
    const p=bare(x,y+2,z)-bare(x,y-2,z),q=bare(x,y,z+2)-bare(x,y,z-2),l=Math.hypot(p,q)||1,k=Math.min(6,1.5-d)*Math.min(1,(far-45)/10)/l
    return [0,p*k,q*k]
  }:()=>null
  // Nor in the body.
  const away=(x,y,z)=>{
    const e=ear(x,y,z),h=skin(x,y,z);if(h>=1.5)return e
    const n=out(x,y,z,3),k=Math.min(8,1.5-h);return e?[n[0]*k,e[1]+n[1]*k,e[2]+n[2]*k]:[n[0]*k,n[1]*k,n[2]*k]
  }
  const R=J.room,room=R&&new Int8Array(readFileSync(folder+'/room.bin'));let deep=null
  if(R){
    const [X,Y,Z]=R.count;R.lowest=Y;for(let c=0,i=0;c<Z;c++)for(let b=0;b<Y;b++)for(let a=0;a<X;a++,i++)if(room[i]>2&&b<R.lowest)R.lowest=b
    deep=grid(room,R.count,R.corner.map((v,a)=>1e3*(v-m[a])),[0,0,0].fill(1e3*R.cell),.5,-30)
  }
  // How much hair each lock has: as the build has it now, for the dump may be older. A lock without any is laid like the rest, since hairs may come to it with the next build.
  if(existsSync(folder+'/hair.json')){
    const own=new Float32Array(head.count);for(const c of unpacked(folder)('strand.clump'))own[c]++
    const usual=Float32Array.from(own).sort()[head.count>>1],P=head.points
    for(let c=0;c<head.count;c++)for(let j=0;j<P;j++)A.load[c*P+j]=.001*A.along[c*P+P-1]*Math.max(.02,Math.min(1,own[c]/(.8*usual)))*Math.min(1,Math.sqrt(Math.max(0,.96-j/(P-1))/.46))
  }
  const about={...head};delete about.arrays;const fields=about.field;delete about.field
  return {...about,whole,waves:J.waves??[[60,19.6,35],[20,13.2,46],[-20,25.9,30],[-60,20.3,39],[-100,12.6,36],[-140,21.3,28]],fields,...A,skin_:A.skin,raw:A.place.slice(),place:A.place.slice(),along:A.along.slice(),load:A.load.slice(),cut:A.cut.slice(),was:A.cut,lines:J.views,map,skin,out,hairy,away,bare,deep,floor:R?1e3*(R.corner[1]+R.cell*R.lowest-m[1])+12:-1e9,lobes:Math.min(head.earSpan[2],head.earSpan[3])}
}

// Three numbers a point, `J` points a lock, on a smooth line through them at `K` points.
const between=(p,n,J,K)=>{
  const out=new Float32Array(3*n*K)
  for(let c=0;c<n;c++)for(let k=0;k<K;k++){
    const x=k*(J-1)/(K-1),j=Math.min(J-2,Math.floor(x)),f=x-j,i=3*(c*J+j)
    for(let a=0;a<3;a++){const q=p[i+a],r=p[i+3+a],o=j>0?p[i-3+a]:2*q-r,s=j<J-2?p[i+6+a]:2*r-q;out[3*(c*K+k)+a]=q+.5*f*(r-o+f*(2*o-5*q+4*r-s+f*(3*(q-r)+s-o)))}
  }
  return out
}
// Steps that move whole pieces of hair do so by every other point; what lies between goes along.
const wide=step=>(L,o)=>{
  const {count:n,points:J,every}=L;if(every!==1)return step(L,o)
  const Q=(J-1)/2+1,half=(a,w)=>{const b=new Float32Array(w*n*Q);for(let c=0;c<n;c++)for(let j=0;j<Q;j++)for(let e=0;e<w;e++)b[w*(c*Q+j)+e]=a[w*(c*J+2*j)+e];return b}
  const H={...L,points:Q,every:2,place:half(L.place,3),along:half(L.along,1),load:half(L.load,1)},was=H.place.slice(),said=step(H,o),D=between(H.place.map((v,i)=>v-was[i]),n,Q,J)
  for(let i=0;i<D.length;i++)L.place[i]+=D[i]
  return said
}

const moved=(L,D)=>{let sum=0,most=0;for(let i=0;i<D.length;i+=3){L.place[i]+=D[i];L.place[i+1]+=D[i+1];L.place[i+2]+=D[i+2];const d=Math.hypot(D[i],D[i+1],D[i+2]);sum+=d;if(d>most)most=d}return {mean:+(3*sum/D.length).toFixed(2),most:+most.toFixed(1)}}

// How near the body comes to the camera of a picture, cell by cell.
const bodies=new Map()
export function bodyBefore(L,v){
  if(bodies.has(v.name))return bodies.get(v.name)
  const W=v.wide,H=v.high,body=new Float32Array(W*H).fill(-1e9),c=v.centre.map((q,a)=>1e3*(q-L.middle[a])),near=v.near/1e3,s=L.skin_
  for(let i=0;i<s.length;i+=3){
    const X=s[i]-c[0],Y=s[i+1]-c[1],Z=s[i+2]-c[2],d=X*v.toward[0]+Y*v.toward[1]+Z*v.toward[2],k=1/(1-near*d),A=Math.round(((X*v.right[0]+Y*v.right[1]+Z*v.right[2])*k-v.left)/v.cell),B=Math.round((v.top-(X*v.up[0]+Y*v.up[1]+Z*v.up[2])*k)/v.cell)
    for(let e=-2;e<3;e++)for(let g=-2;g<3;g++){const x=A+g,y=B+e;if(x<0||y<0||x>=W||y>=H||e*e+g*g>5)continue;const o=y*W+x;if(d>body[o])body[o]=d}
  }
  bodies.set(v.name,body);return body
}
// Whether a picture from the front shows hair lying on her body where a place is.
const onHer=(L,x,y,z)=>L.lines.some(v=>{
  if(!fromFront(v)||y>-100)return false
  const c=v.centre.map((q,a)=>1e3*(q-L.middle[a])),X=x-c[0],Y=y-c[1],Z=z-c[2],d=X*v.toward[0]+Y*v.toward[1]+Z*v.toward[2],k=1/(1-v.near/1e3*d),a=Math.round(((X*v.right[0]+Y*v.right[1]+Z*v.right[2])*k-v.left)/v.cell),b=Math.round((v.top-(X*v.up[0]+Y*v.up[1]+Z*v.up[2])*k)/v.cell)
  if(a<0||b<0||a>=v.wide||b>=v.high)return false
  const o=b*v.wide+a,body=bodyBefore(L,v)[o];return body>-1e8&&d>body-14&&L.map[v.at+3*o+2]>63
})
// Which picture counts for how much: what one looks at most first. From below and above the outlines are drawn out long, and the ones from behind disagree with those from the front.
const TRUST={head:1,hair_front:1,hair_front_west:1,hair_front_east:1,hair_west:.7,hair_east:.7,hair_back:.6,hair_back_west:.3,hair_back_east:.3,hair_above:.2,hair_below:.3}

// The hair in the pictures without its outermost millimetres, where the ground is behind it and not her body. From the ears down `loose` more: there whole tufts of curly hair stand off from the rest.
const smaller=new Map()
function inside(L,mm,loose=0){
  const key=mm+'/'+loose;if(smaller.has(key))return smaller.get(key)
  const map=L.map.slice()
  for(const v of L.lines){
    const W=v.wide,H=v.high,body=bodyBefore(L,v),k=Math.ceil((mm+loose)/v.cell),wall=o=>L.map[v.at+3*o+2]<=63&&body[o]<-1e8,high=1e3*(v.centre[1]-L.middle[1])+v.top
    for(let y=k;y<H-k;y++)for(let x=k,r=(mm+loose*(1-ease(-45,45,high-y*v.cell)))/v.cell;x<W-k;x++){
      const o=y*W+x;if(L.map[v.at+3*o+2]<=63)continue
      let near=false;for(let e=-k;e<=k&&!near;e++)for(let g=-k;g<=k;g++)if(e*e+g*g<=r*r&&wall(o+e*W+g)){near=true;break}
      if(near)map[v.at+3*o+2]=0
    }
  }
  smaller.set(key,map);return map
}

// Where hair meets the shoulders it lies behind them in the pictures from the front and from the side, and in front of them in those from behind. One head of hair cannot do both: there the ones from
// behind count this much of what they count above.
const fromFront=v=>v.toward[2]>.96
const BELOW={hair_back:.33,hair_back_west:.33,hair_back_east:.33},below=n=>BELOW[n]??1
// How much of what the pictures say speaks for hair at a place: 1 all that see it, 0 none, by trust; null where the body hides it from all. Whether a lock falls before a shoulder or behind it is
// drawn anew in every picture of a sheet, so the one from the front, which everybody looks at first, decides alone about what hangs before her body.
const masks=new Map()
export {roomOf}
export function votes(L,trust=TRUST){
  const all=L.lines.filter(v=>trust[v.name]>0).map(v=>({...v,c:v.centre.map((q,a)=>1e3*(q-L.middle[a])),n:v.near/1e3,body:bodyBefore(L,v),w:trust[v.name],less:below(v.name),front:fromFront(v)}))
  return (x,y,z)=>{
    let yes=0,sum=0,seen=0,says=0;const low=hangs(y)
    for(const v of all){
      const X=x-v.c[0],Y=y-v.c[1],Z=z-v.c[2],t=v.toward,r=v.right,u=v.up,d=X*t[0]+Y*t[1]+Z*t[2],k=1/(1-v.n*d),a=Math.round(((X*r[0]+Y*r[1]+Z*r[2])*k-v.left)/v.cell),b=Math.round((v.top-(X*u[0]+Y*u[1]+Z*u[2])*k)/v.cell)
      if(a<1||b<1||a>v.wide-2||b>v.high-2)continue
      const o=b*v.wide+a;if(d<v.body[o]-10)continue
      const w=v.w*(1+(v.less-1)*low),is=L.map[v.at+3*o+2]>63;sum+=w;if(is)yes+=w
      if(low>0&&v.front&&v.body[o]>-1e8){seen++;if(is)says++}
    }
    const all_=sum?yes/sum:null;return seen?(all_===null?says/seen:all_+(says/seen-all_)*low):all_
  }
}

// How far a way out of the head points up, or up and back: the crown, 0 to 1.
const atCrown=n=>ease(.1,.4,n[1])*ease(-.2,.05,-n[2])

// Whose strokes count: of the two from the front the portrait, but it ends at the chin.
const LINES={head:1,hair_front:.6,hair_front_west:1,hair_front_east:1,hair_west:1,hair_east:1,hair_back:.6,hair_back_west:.6,hair_back_east:.6,hair_above:.5,hair_below:.1}
// The neck, somewhat slimmer than the light takes it for, and all else that is skin.
// The room that hair fills, from the ears down: where most of what sees a place says that hair is there. How deep inside it a place lies, millimetres, less than 0 outside.
function roomOf(L,{cell=6,yes=.7}={}){
  const kept=L.rooms_??=new Map();if(kept.has(yes))return kept.get(yes)
  const low=[-186,-282,-210],size=[63,50,60],[X,Y,Z]=size,n=X*Y*Z,ask=votes(L),far=1e6,to=new Float32Array(n).fill(far),from=new Float32Array(n).fill(far)
  for(let c=0,i=0;c<Z;c++)for(let b=0;b<Y;b++)for(let a=0;a<X;a++,i++){const x=low[0]+a*cell,y=low[1]+b*cell,z=low[2]+c*cell;let is=false;if(L.skin(x,y,z)>1.5){const v=ask(x,y,z);is=v===null?y>-150:v>=yes}(is?from:to)[i]=0}
  // Distance to the nearest place of the other kind, by steps to the 26 around.
  const steps=[];for(let c=-1;c<2;c++)for(let b=-1;b<2;b++)for(let a=-1;a<2;a++)if(c<0||(c===0&&(b<0||(b===0&&a<0))))steps.push([a,b,c,cell*Math.hypot(a,b,c)])
  for(const f of [to,from])for(const s of [1,-1])for(let k=0;k<n;k++){
    const i=s>0?k:n-1-k,c=Math.floor(i/X/Y),b=Math.floor(i/X)%Y,a=i%X
    for(const [p,q,r,d] of steps){const e=a+s*p,g=b+s*q,h=c+s*r;if(e<0||g<0||h<0||e>=X||g>=Y||h>=Z)continue;const v=f[(h*Y+g)*X+e]+d;if(v<f[i])f[i]=v}
  }
  const deep=new Float32Array(n);for(let i=0;i<n;i++)deep[i]=to[i]>0?to[i]-.5*cell:-(from[i]-.5*cell)
  const room=(x,y,z)=>{
    const a=Math.max(0,Math.min(X-1.001,(x-low[0])/cell)),b=Math.max(0,Math.min(Y-1.001,(y-low[1])/cell)),c=Math.max(0,Math.min(Z-1.001,(z-low[2])/cell)),p=Math.floor(a),q=Math.floor(b),r=Math.floor(c),f=a-p,g=b-q,h=c-r,o=(r*Y+q)*X+p,B=X*Y,d=deep
    return ((d[o]*(1-f)+d[o+1]*f)*(1-g)+(d[o+X]*(1-f)+d[o+X+1]*f)*g)*(1-h)+((d[o+B]*(1-f)+d[o+B+1]*f)*(1-g)+(d[o+B+X]*(1-f)+d[o+B+X+1]*f)*g)*h
  }
  kept.set(yes,room);return room
}
// What the pictures show bare of each ear: its upper edge by depth, its rear edge by height; and the locks that grow before it.
function earsOf(L){
  if(L.ears_)return L.ears_
  const r=[],read=(m,least,most)=>v=>{const a=Math.max(least,Math.min(most,v)),k=Math.min(most-1,Math.floor(a)),near=q=>{for(let d=0;d<200;d++){if(m.has(q-d))return m.get(q-d);if(m.has(q+d))return m.get(q+d)}};return near(k)*(1-a+k)+near(k+1)*(a-k)}
  for(const side of [1,-1]){
    const top=new Map(),low=new Map(),back=new Map(),is=(y,z)=>L.bare(side*60,y,z)<=0
    for(let z=-45;z<=70;z++){let y=20;while(y>-75&&!is(y,z))y-=.5;if(y<=-75)continue;top.set(z,y);let e=-75;while(e<y&&!is(e,z))e+=.5;low.set(z,e)}
    if(!top.size)continue
    for(let y=-75;y<=20;y++){let z=-45;while(z<70&&!is(y,z))z+=.5;if(z<70)back.set(y,z)}
    const Z=[...top.keys()],Y=[...back.keys()],front=Math.max(...Z),rear=Math.min(...Z),high=Math.max(...top.values())
    r.push({side,front,rear,high,apex:Z.find(z=>top.get(z)===high),edge:read(top,rear,front),low:read(low,rear,front),behind:read(back,Math.min(...Y),Math.max(...Y))})
  }
  return L.ears_=r
}
function temples(L,above=14){
  if(L.temples_)return L.temples_
  const J=L.points,p=L.raw,own=new Map()
  for(const e of earsOf(L))for(let c=0;c<L.count;c++){const i=3*c*J;if(e.side*p[i]>35&&p[i+2]>e.front-4&&p[i+1]<e.high+above)own.set(c,e)}
  return L.temples_=own
}
function solidOf(L){
    const {from:a,to:b,wide}=L.neck,d=b.map((v,k)=>v-a[k]),l=d[0]**2+d[1]**2+d[2]**2,r=.95*wide
    return (x,y,z)=>{const q=[x-a[0],y-a[1],z-a[2]],t=Math.max(0,Math.min(1,(q[0]*d[0]+q[1]*d[1]+q[2]*d[2])/l));return Math.hypot(q[0]-t*d[0],q[1]-t*d[1],q[2]-t*d[2])<r||L.skin(x,y,z)<1}
}

// Which way hair is combed at a place of the head: a stroke in a picture gives a plane that holds the strand, and close to the skin the strand runs along the skin. A line without
// a sense: six numbers of its square and how sure it is.
function combed(L){
  const all=L.lines.filter(v=>TRUST[v.name]>0).map(v=>{const c=v.centre.map((q,a)=>1e3*(q-L.middle[a])),n=v.near/1e3;return {...v,c,n,w:TRUST[v.name],cam:c.map((q,a)=>q+v.toward[a]/n)}})
  return (x,y,z,o)=>{
    const S=[0,0,0,0,0,0,0]
    for(const v of all){
      const t=v.toward,square=o[0]*t[0]+o[1]*t[1]+o[2]*t[2];if(square<.25)continue
      const X=x-v.c[0],Y=y-v.c[1],Z=z-v.c[2],r=v.right,u=v.up,d=X*t[0]+Y*t[1]+Z*t[2],k=1/(1-v.n*d),a=((X*r[0]+Y*r[1]+Z*r[2])*k-v.left)/v.cell,b=(v.top-(X*u[0]+Y*u[1]+Z*u[2])*k)/v.cell,p=Math.floor(a),q=Math.floor(b)
      if(p<0||q<0||p>v.wide-2||q>v.high-2)continue
      const f=a-p,g=b-q,m=v.at+3*(q*v.wide+p),n=m+3*v.wide,e=i=>((L.map[m+i]*(1-f)+L.map[m+3+i]*f)*(1-g)+(L.map[n+i]*(1-f)+L.map[n+3+i]*f)*g)/127,C=e(0),D=e(1),sure=Math.hypot(C,D)
      if(sure<.08||e(2)<.5)continue
      const h=.5*Math.atan2(D,C),cs=Math.cos(h),sn=Math.sin(h),s=[0,1,2].map(i=>cs*r[i]+sn*u[i]),w=[v.cam[0]-x,v.cam[1]-y,v.cam[2]-z],N=[w[1]*s[2]-w[2]*s[1],w[2]*s[0]-w[0]*s[2],w[0]*s[1]-w[1]*s[0]],l=Math.hypot(...N)||1,W=[N[1]*o[2]-N[2]*o[1],N[2]*o[0]-N[0]*o[2],N[0]*o[1]-N[1]*o[0]].map(i=>i/l),big=Math.hypot(...W)
      if(big<.2)continue
      const j=v.w*square**4*Math.min(1,1.6*sure)/big/big;S[0]+=j*W[0]*W[0];S[1]+=j*W[1]*W[1];S[2]+=j*W[2]*W[2];S[3]+=j*W[0]*W[1];S[4]+=j*W[1]*W[2];S[5]+=j*W[0]*W[2];S[6]+=v.w*square**4*Math.min(1,1.6*sure)
    }
    return S
  }
}
// The strongest direction of such a sum, with the sense of `like`.
function strongest(S,like){
  let d=like.slice();for(let i=0;i<12;i++){const e=[S[0]*d[0]+S[3]*d[1]+S[5]*d[2],S[3]*d[0]+S[1]*d[1]+S[4]*d[2],S[5]*d[0]+S[4]*d[1]+S[2]*d[2]],l=Math.hypot(...e);if(l<1e-12)return like;d=e.map(v=>v/l)}
  return d[0]*like[0]+d[1]*like[1]+d[2]*like[2]<0?d.map(v=>-v):d
}

// What the strokes say at all roots, then the mean of those near by on the same side of the parting. On the parting itself a stroke is the mean of both sides, so there one asks a
// little further out.
function field(L,{near=9,beside=7}={}){
  const J=L.points,N_=L.partNormal,F=L.partFirst,G=[N_[1]*F[2]-N_[2]*F[1],N_[2]*F[0]-N_[0]*F[2],N_[0]*F[1]-N_[1]*F[0]],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],ask=combed(L)
  const side=q=>{if(!(F[3]>0))return 0;const t=Math.atan2(dot(q,G),dot(q,F));return t>-.3&&t<F[3]+.25?Math.sign(dot(q,N_)):0},own=[],cells=new Map(),key=q=>q.map(v=>Math.floor(v/near)).join()
  for(let c=0;c<L.count;c++){
    const q=[...L.raw.subarray(3*c*J,3*c*J+3)],o=L.out(...q),s=side(q),d=dot(q,N_),e=s&&Math.abs(d)<beside?q.map((v,a)=>v+s*(beside-Math.abs(d))*N_[a]):q,h=e===q?0:L.skin(...e)-L.skin(...q),on=e.map((v,a)=>v-o[a]*h)
    own.push({q,o,s,S:ask(...on,L.out(...on))});const k=key(q);cells.has(k)?cells.get(k).push(c):cells.set(k,[c])
  }
  const mean=(q,s)=>{const S=[0,0,0,0,0,0,0],b=q.map(v=>Math.floor(v/near));let all=0;for(let i=-1;i<2;i++)for(let j=-1;j<2;j++)for(let k=-1;k<2;k++)for(const c of cells.get([b[0]+i,b[1]+j,b[2]+k].join())??[]){const e=own[c];if(e.s*s<0)continue;const f=(e.q[0]-q[0])**2+(e.q[1]-q[1])**2+(e.q[2]-q[2])**2,w=Math.exp(-f/(.35*near*near));all+=w;for(let a=0;a<7;a++)S[a]+=w*e.S[a]}if(all>0)for(let a=0;a<7;a++)S[a]/=all;return S}
  return {own,mean,side}
}

// How much less hair swings behind than in front and at the sides, by height: from the strokes of the pictures alone, all measured the same way. Heights downward, millimetres, and the share.
function calmBehind(L,{band=40,top=100}={}){
  if(L.calm_)return L.calm_
  const sums=[0,1].map(()=>Array.from({length:8},()=>[0,0]))
  for(const v of L.lines){
    const kind=/back/.test(v.name)?1:/^head$|front/.test(v.name)?0:-1;if(kind<0)continue
    const W=v.wide,H=v.high,n=W*H,C=new Float32Array(n),S=new Float32Array(n),w=new Uint8Array(n);for(let o=0;o<n;o++){const a=L.map[v.at+3*o]/127,b=L.map[v.at+3*o+1]/127,l=Math.hypot(a,b);if(l>.15){C[o]=a;S[o]=b;w[o]=1}}
    const mean=f=>{const t=f.slice(),b=new Float32Array(n);for(let k=0;k<3;k++)for(const s of [1,W]){for(let y=5;y<H-5;y++)for(let x=5;x<W-5;x++){const o=y*W+x;let q=0;for(let e=-4;e<5;e++)q+=t[o+e*s];b[o]=q}t.set(b)}return t},mC=mean(C),mS=mean(S),high=1e3*(v.centre[1]-L.middle[1])*v.up[1]
    for(let y=5;y<H-5;y++)for(let x=5;x<W-5;x++){const o=y*W+x;if(!w[o])continue;const k=Math.floor((top-(v.top-y*v.cell+high))/band);if(k<0||k>7)continue;let d=Math.abs(.5*Math.atan2(S[o],C[o])-.5*Math.atan2(mS[o],mC[o]))%Math.PI;d=Math.min(d,Math.PI-d);sums[kind][k][0]+=d;sums[kind][k][1]++}
  }
  const r=[];for(let k=0;k<8;k++){const [f,b]=[0,1].map(i=>sums[i][k][1]>40?sums[i][k][0]/sums[i][k][1]:null);r.push([top-band*(k+.5),f&&b?Math.max(.35,Math.min(1.2,b/f)):null])}
  let last=1;for(const q of r)q[1]===null?q[1]=last:last=q[1]
  return L.calm_=r
}
const calm=(L,y)=>{const t=calmBehind(L);let i=0;while(i<t.length-2&&y<t[i+1][0])i++;const f=Math.max(0,Math.min(1,(t[i][0]-y)/(t[i][0]-t[i+1][0])));return t[i][1]+(t[i+1][1]-t[i][1])*f}

export const steps={
  // Hair starts out the way it is combed where it grows. From its root on every lock walks along the strokes one sees at that place, as high above the skin as it was, and goes over
  // into its own course from `own` to `far` millimetres; what follows comes along and is back in its place `back` millimetres further on.
  roots(L,{own=18,far=75,back=140,near=9,least=.15,beside=7,temple=null}={}){
    // Before the ears hair turns within a few centimetres, down and then up and over the ear, so there it may have to keep to the strokes for longer.
    const special=temple?temples(L):new Map(),usual_=[own,far,back]
    const {place:p,points:J,count:n,along,load}=L,unit=v=>{const l=Math.hypot(...v)||1;return v.map(q=>q/l)},dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],D=new Float32Array(3*n*J)
    const at=c=>[...L.raw.subarray(3*c*J,3*c*J+3)],{own:own_,mean}=L.field_??=field(L,{near,beside})
    let turned=0,some=0,deg=0
    for(let c=0;c<n;c++){
      const i=c*J,long=along[i+J-1];if(!(long>60)||!(load[i+1]>0))continue
      [own,far,back]=special.has(c)?temple:usual_
      const seg=long/(J-1),was=j=>[p[3*(i+j)],p[3*(i+j)+1],p[3*(i+j)+2]],s=own_[c].s;let x=at(c);const line=[x]
      const aim=unit(was(Math.min(J-1,Math.max(2,Math.round(45/seg)))).map((v,a)=>v-x[a]))
      for(let j=1;j<J;j++){
        const w=1-ease(own,far,(j-.5)*seg);if(w<=0)break
        const a=was(j-1),b=was(j),o=L.out(...x),step=b.map((v,k)=>v-a[k]),l=Math.hypot(...step)||1,rise=L.skin(...b)-L.skin(...a),flat=v=>{const k=dot(v,o);return unit(v.map((q,m)=>q-k*o[m]))}
        const S=mean(x,s),sure=Math.min(1,S[6]/least),mine=flat(step),like=flat(j<3?aim:step),to=sure>0?flat(strongest(S,like)):mine
        if(j===1){some++;const g=Math.acos(Math.max(-1,Math.min(1,dot(mine,to))))*57.3;deg+=g;if(g>30)turned++}
        const d=unit(mine.map((v,m)=>v*(1-w*sure)+to[m]*w*sure)),along_=Math.sqrt(Math.max(.05*l*l,l*l-rise*rise));let y=x.map((v,m)=>v+d[m]*along_+o[m]*rise)
        // No nearer to the skin and no further from it than it was.
        const want=Math.max(L.skin(...b),Math.min(1.5,.25*j)),now=L.skin(...y),q=L.out(...y);y=y.map((v,m)=>v+q[m]*(want-now));line.push(y);x=y
      }
      const off=line.at(-1).map((v,a)=>v-was(line.length-1)[a]),from=(line.length-1)*seg
      for(let j=0;j<J;j++){const t=j<line.length?null:1-ease(from,from+back,j*seg);for(let a=0;a<3;a++)D[3*(i+j)+a]=t===null?line[j][a]-p[3*(i+j)+a]:t*off[a]}
    }
    return {...moved(L,D),some,turned,mean_degrees:+(deg/some).toFixed(0)}
  },
  // Every lock is as long as its place asks for: it ends where the hair in the pictures ends, half of them within the last `thin`/4 millimetres, the others earlier, so that hair
  // grows thinner towards its ends and does not stop at a line. What hangs lower is cut, what ends too early grows on the way it went, `most` millimetres at a time.
  ends(L,{most=40,thin=60,least=.55,longest=1.5,yes=.4}={}){
    const {place:p,points:J,count:n,along,load,cut}=L,ask=votes(L);let grown=0,shorn=0,some=0
    // Where no picture looks it goes on, but not below the lowest hair that any of them shows.
    L.lowest??=Math.min(...L.lines.filter(v=>TRUST[v.name]>.5&&below(v.name)===1).map(v=>{let y=v.high-1;for(;y>0;y--){let k=0;for(let x=0;x<v.wide;x++)k+=L.map[v.at+3*(y*v.wide+x)+2]>63;if(k>3)break}return v.top-y*v.cell+1e3*v.centre.reduce((q,c,a)=>q+(c-L.middle[a])*v.up[a],0)}))
    // Behind, she stands a little straighter or rounder than our body does, so what lies on it is asked for up to 25 mm further in as well: there the pictures tell how far down hair goes, not how far back.
    const inside=(x,y,z)=>{if(!(y>L.lowest))return false;const v=ask(x,y,z);if(v===null||v>=yes)return true;return y<-110&&z<-50&&[12,25].some(d=>{const e=ask(x,y,z+d);return e!==null&&e>=yes})}
    L.uncut??=cut.slice()
    for(let c=0;c<n;c++){
      const q=c*J,long=along[q+J-1];if(!(long>90)||!(load[q+1]>0))continue
      const at=j=>[p[3*(q+j)],p[3*(q+j)+1],p[3*(q+j)+2]],seg=long/(J-1),tip=at(J-1),rnd=k=>{const s=Math.sin(c*12.9898+k*78.233)*43758.5453;return s-Math.floor(s)}
      if(tip[1]>-40)continue
      some++
      const stop=thin*rnd(1)**2
      let way=0 // how far it could go on, or has gone too far
      if(!inside(...tip)){let j=J-2;while(j>J/2&&!inside(...at(j)))j--;way=-(J-1-j-.5)*seg}
      const b=at(J-6),d=tip.map((v,a)=>v-b[a]),l=Math.hypot(...d)||1,g=d.map(v=>v/l)
      // It hangs, so the further it grows the more it points down, and it slides along the body.
      const more=[];if(way===0){let x=tip.slice(),w=g.slice();while(way<most+stop){w[1]-=.06;const m=Math.hypot(...w);w=w.map(v=>v/m);let e=x.map((v,a)=>v+3*w[a]);const h=L.skin(...e);if(h<2){const o=L.out(...e);e=e.map((v,a)=>v+o[a]*(2-h))}if(!inside(...e))break;x=e;more.push(e);way+=3}}
      let want=long+way-stop
      // Hair that may go on further than it can in one step has not reached the edge yet.
      if(way>=most+stop)want=long+most
      const whole=L.uncut[c]*long/cut[c];want=Math.max(least*whole,Math.min(longest*whole,want));const k=want/long;if(Math.abs(k-1)<.005)continue
      k>1?grown++:shorn++
      const line=[];for(let j=0;j<J;j++)line.push(at(j));for(const e of more)line.push(e)
      const run=[0];for(let j=1;j<line.length;j++)run.push(run[j-1]+Math.hypot(...line[j].map((v,a)=>v-line[j-1][a])))
      const all=Math.min(run.at(-1),run[J-1]*k)
      for(let j=1,i=0;j<J;j++){const s=all*j/(J-1);while(i<line.length-2&&run[i+1]<s)i++;const f=Math.min(1,(s-run[i])/Math.max(1e-6,run[i+1]-run[i]));for(let a=0;a<3;a++)p[3*(q+j)+a]=line[i][a]+(line[i+1][a]-line[i][a])*f}
      cut[c]*=k;for(let j=0;j<J;j++){along[q+j]*=k;load[q+j]*=k}
    }
    return {some,grown,shorn}
  },
  // What grows before an ear and is combed back goes round it on top: up along its front edge, over its upper rim and down behind it. The part of the ear that the pictures show bare gives the edge.
  // Who grows lowest lies next to the ear, who grows higher above that, up to `wide` millimetres.
  // No lock hangs in front of what the pictures show bare of an ear. What grows before it goes up along its front edge, over its upper rim and down behind it.
  round(L,{first=1.5,wide=8,above=14,settle=40,clear=2}={}){
    const {place:p,points:J,count:n,along,load}=L,D=new Float32Array(3*n*J),own=temples(L,above);let some=0
    const dice=(i,k)=>{const s=Math.sin(i*12.9898+k*78.233)*43758.5453;return s-Math.floor(s)}
    for(const e of earsOf(L))for(let c=0;c<n;c++){
      const i=c*J,h=along[i+J-1]/(J-1),at=(j,a)=>p[3*(i+j)+a];if(!(load[i+1]>0)||!(h*(J-1)>60)||own.has(c)&&own.get(c)!==e)continue
      const gap=own.has(c)?first+wide*Math.max(0,Math.min(1,(at(0,1)-e.high+18)/(18+above))):first+3*dice(c,71)
      const up=new Float32Array(J),back=new Float32Array(J);let end=0
      for(let j=1;j<J;j++){
        const y=at(j,1),z=at(j,2);if(e.side*at(j,0)<30||z<=e.rear-1||z>=e.front+1||y<e.low(z))continue
        const lift=e.edge(z)+gap-y,go=z-e.behind(y)+clear+.4*gap;if(!(lift>0)||!(go>0))continue
        if(lift<=go||own.has(c)&&z>e.apex&&lift<14)up[j]=Math.min(25,lift);else back[j]=Math.min(30,go);end=j
      }
      if(!end)continue
      some++
      for(const m of [up,back]){let last=0;for(let j=1;j<J;j++)if(m[j]>0)last=j;if(!last)continue
        const least=m.slice(),v=m[last];for(let j=last+1;j<J&&(j-last)*h<settle;j++)m[j]=v*(1-ease(0,settle,(j-last)*h))
        for(let r=0;r<4;r++){let was=0;for(let j=1;j<J;j++){const now=m[j],next=j<J-1?m[j+1]:now;m[j]=Math.max(least[j],.25*(was+next)+.5*now);was=now}}}
      for(let j=1;j<J;j++){if(!(up[j]>0)&&!(back[j]>0))continue;const q=[at(j,0),at(j,1),at(j,2)],x=[q[0],q[1]+up[j],q[2]-back[j]],k=Math.max(1.5,Math.min(6,L.skin(...q)))-L.skin(...x),o=L.out(...x),far=L.skin(...q)>12;for(let a=0;a<3;a++)D[3*(i+j)+a]=x[a]+(far?0:o[a]*Math.max(-8,Math.min(8,k)))-q[a]}
    }
    return {...moved(L,D),some}
  },
  // Beside the parting hair stands up out of the skin before it falls to its side, so the two sides meet in a shallow saddle over a thin line of skin and not in a trench. Within `near` millimetres of
  // the line a lock has its height after `soon` millimetres already, and goes aside that much later.
  rise(L,{near=16,soon=5,aside=.65}={}){
    const {place:p,points:J,count:n,along,load}=L,N=L.partNormal,F=L.partFirst,D=new Float32Array(3*n*J),G=[N[1]*F[2]-N[2]*F[1],N[2]*F[0]-N[0]*F[2],N[0]*F[1]-N[1]*F[0]];let some=0
    if(!(F[3]>0))return moved(L,D)
    const off=q=>q[0]*N[0]+q[1]*N[1]+q[2]*N[2],turn=q=>Math.atan2(q[0]*G[0]+q[1]*G[1]+q[2]*G[2],q[0]*F[0]+q[1]*F[1]+q[2]*F[2])
    for(let c=0;c<n;c++){
      const i=c*J,h=along[i+J-1]/(J-1),r=[p[3*i],p[3*i+1],p[3*i+2]],d=off(r);if(!(load[i+1]>0)||!(h*(J-1)>60)||Math.abs(d)>near)continue
      const a=turn(r),w=(1-(d/near)**2)*ease(-.25,-.05,a)*(1-ease(F[3]+.1,F[3]+.5,a));if(!(w>.01))continue
      const at=j=>[p[3*(i+j)],p[3*(i+j)+1],p[3*(i+j)+2]];let tall=0;for(let j=1;j<J&&j*h<30;j++)tall=Math.max(tall,L.skin(...at(j)))
      some++
      for(let j=1;j<J&&j*h<70;j++){
        const s_=j*h,q=at(j),back=w*aside*Math.exp(-((s_/14)**2)),x=q.map((v,e)=>v-N[e]*back*(off(q)-d)),o=L.out(...x),want=Math.max(L.skin(...q),tall*(1-Math.exp(-s_/soon))*w+L.skin(...q)*(1-w)),k=want-L.skin(...x)
        for(let e=0;e<3;e++)D[3*(i+j)+e]=x[e]+o[e]*k-q[e]
      }
    }
    return {...moved(L,D),some}
  },
  // Hair hangs. What was moved into the outline of ten pictures bends on its way to where they want it, and what grew on over a shoulder lies along it like a shelf. So a lock ends where it would lie
  // flatter than `steep` (the share of its way that leads down) on the body for more than `run` millimetres, unless it falls `past` millimetres further beyond, before a shoulder or behind it, or the picture from
  // the front shows hair on her body there. And below the ears it goes in one long line, even over `sigma` millimetres.
  hang(L,{steep=.5,run=16,near=22,past=22,sigma=28,from=[5,-45],stand=[2,14]}={}){
    const {place:p,points:J,count:n,along,load,cut}=L,D=new Float32Array(3*n*J),dice=(i,k)=>{const s=Math.sin(i*12.9898+k*78.233)*43758.5453;return s-Math.floor(s)};let shorn=0,gone=0
    for(let c=0;c<n;c++){
      const q=c*J,long=along[q+J-1];if(!(load[q+1]>0)||!(long>90))continue
      const at=(j,a)=>p[3*(q+j)+a];let h=long/(J-1),flat=0,first=-1
      for(let j=J>>2;j<J;j++){
        if(at(j,1)>-60)continue
        const x=at(j,0)-at(j-1,0),y=at(j-1,1)-at(j,1),z=at(j,2)-at(j-1,2),l=Math.hypot(x,y,z)||1
        if(y/l<steep&&L.skin(at(j,0),at(j,1),at(j,2))<near){if(first<0)first=j-1;flat+=h;if(flat>run)break}else{flat=0;first=-1}
      }
      if(flat>run&&first>0&&at(first,1)-at(J-1,1)<past&&!onHer(L,at(J-1,0),at(J-1,1),at(J-1,2))&&!onHer(L,at(first+1,0),at(first+1,1),at(first+1,2))){
        const k=Math.max(.4,Math.min(1,(first*h+stand[0]+(stand[1]-stand[0])*dice(c,41))/long));shorn++;gone+=(1-k)*long
        const line=p.slice(3*q,3*(q+J));for(let i=1;i<J;i++){const x=i*k,a=Math.min(J-2,Math.floor(x)),f=x-a;for(let e=0;e<3;e++)p[3*(q+i)+e]=line[3*a+e]+(line[3*a+3+e]-line[3*a+e])*f}
        cut[c]*=k;for(let i=0;i<J;i++){along[q+i]*=k;load[q+i]*=k}
        h*=k
      }
      if(!(sigma>0))continue
      const rounds=Math.round(2*(sigma/h)**2),even=line=>{let a=line,b=line.slice();for(let r=0;r<rounds;r++){for(let j=1;j<J-1;j++)for(let e=0;e<3;e++)b[3*j+e]=.25*(a[3*j-3+e]+a[3*j+3+e])+.5*a[3*j+e];[a,b]=[b,a]}return a}
      // What an even line lacks of the wide arc in which hair stands off from the head is made even as well and put back: only kinks go.
      const own=p.slice(3*q,3*(q+J)),line=even(own.slice()),left=even(own.map((v,i)=>v-line[i]))
      for(let j=1;j<J-1;j++){const w=ease(from[0],from[1],at(j,1));if(w>0)for(let e=0;e<3;e++)D[3*(q+j)+e]=w*(line[3*j+e]+left[3*j+e]-at(j,e))}
    }
    const said=moved(L,D);for(let k=0;k<3;k++)for(let i=0;i<n*J;i++)if(load[i]>0&&i%J){const e=L.away(p[3*i],p[3*i+1],p[3*i+2]);if(e)for(let a=0;a<3;a++)p[3*i+a]+=e[a]}
    return {...said,shorn,by_mm:+(gone/(shorn||1)).toFixed(0)}
  },
  // Hair that reaches the shoulders parts there. As much as the picture from the front shows lying on her body comes down before the shoulder: the foremost locks, `deep` of them behind one another for every
  // `across` millimetres. Each keeps its place in the width of the hair from height to height and ends where that picture shows the hair grow narrow, `past` millimetres beyond at most.
  front(L,{from=-82,across=4,deep=9,off=[4,18],past=18,sigma=16,least=8,seed=3}={}){
    const {place:p,points:J,count:n,along,load,cut}=L,v=L.lines.find(v=>v.name==='hair_front')??L.lines.find(fromFront);if(!v)return {}
    const c=v.centre.map((q,a)=>1e3*(q-L.middle[a])),near=v.near/1e3,W=v.wide,H=v.high,body=bodyBefore(L,v),dot=(X,u)=>X[0]*u[0]+X[1]*u[1]+X[2]*u[2],dice=(i,k)=>{const s=Math.sin(i*12.9898+(k+seed)*78.233)*43758.5453;return s-Math.floor(s)}
    const to=(x,y,z)=>{const X=[x-c[0],y-c[1],z-c[2]],d=dot(X,v.toward),k=1/(1-near*d);return [(dot(X,v.right)*k-v.left)/v.cell,(v.top-dot(X,v.up)*k)/v.cell,d]}
    const at=(a,b,d)=>{const k=1-near*d,r=(a*v.cell+v.left)*k,u=(v.top-b*v.cell)*k;return [0,1,2].map(i=>c[i]+r*v.right[i]+u*v.up[i]+d*v.toward[i])},hair=(a,b)=>L.map[v.at+3*(b*W+a)+2]>63
    const start=Math.round(to(0,from,40)[1]),mid=Math.round(to(0,from-30,40)[0]),said={}
    for(const side of [-1,1]){
      // The widest run of hair on this side, height by height, down to where it ends.
      const span=[];for(let b=start;b<H-1;b++){
        let best=null,run=null,gap=0;for(let a=mid;a>=0&&a<W;a+=side){if(hair(a,b)){run??=[a,a];run[1]=a;gap=0}else if(run&&++gap>2){if(!best||Math.abs(run[1]-run[0])>Math.abs(best[1]-best[0]))best=run;run=null}}
        if(run&&(!best||Math.abs(run[1]-run[0])>Math.abs(best[1]-best[0])))best=run
        if(!best||Math.abs(best[1]-best[0])*v.cell<4)break
        span.push(best)
      }
      // How much of it lies on a shoulder.
      let lies=0;for(let i=0;i<span.length;i++){const [lo,hi]=span[i],b=start+i;for(let a=Math.min(lo,hi);a<=Math.max(lo,hi);a++){const up=b-Math.ceil(least/v.cell);if(up>0&&body[b*W+a]>-1e8&&body[up*W+a]>-1e8&&Math.abs(a-mid)*v.cell>60)lies++}}
      said[side<0?'right':'left']=Math.round(lies*v.cell**2/100);if(lies*v.cell**2<300)continue
      const wide=span.map(s=>Math.abs(s[1]-s[0])+1),most=[];for(let i=wide.length-1,m=0;i>=0;i--)most[i]=m=Math.max(m,wide[i])
      const bins=Array.from({length:Math.ceil(wide[0]*v.cell/across)},()=>[])
      for(let q=0;q<n;q++){
        const o=q*J;if(!(along[o+J-1]>90)||!(load[o+1]>0))continue
        let j=J>>3;while(j<J&&p[3*(o+j)+1]>from)j++;if(j>=J-1)continue
        const [a,,d]=to(p[3*(o+j)],p[3*(o+j)+1],p[3*(o+j)+2]),f=(a-span[0][0])/((span[0][1]-span[0][0])||1);if((a-mid)*side<0||f<-.04||f>1.04)continue
        bins[Math.max(0,Math.min(bins.length-1,Math.floor(f*bins.length)))].push([d,q,j,Math.max(0,Math.min(1,f))])
      }
      let moved_=0
      for(const bin of bins){
        bin.sort((a,b)=>b[0]-a[0]);const some=bin.slice(0,deep)
        some.forEach(([d0,q,j,f],i)=>{
          const o=q*J,rank=1-i/Math.max(1,deep-1),u=dice(q,1)**1.4,line=[];for(let k=0;k<=j;k++)line.push([p[3*(o+k)],p[3*(o+k)+1],p[3*(o+k)+2]])
          let e=0;while(e<span.length-1&&most[e+1]>=u*most[0])e++
          const far=Math.min(H-1-start,e+past*dice(q,2)/v.cell),h=along[o+1]-along[o],each=Math.max(1,h/v.cell),want=[]
          for(let b=each;b<=far;b+=each){const i=Math.min(span.length-1,b),l=Math.floor(i),g=i-l,s=span[l],t=span[Math.min(span.length-1,l+1)],lo=s[0]+(t[0]-s[0])*g,hi=s[1]+(t[1]-s[1])*g,a=lo+f*(hi-lo),B=Math.round(start+b);let d=-1e9;for(let y=-1;y<2;y++)for(let x=-1;x<2;x++){const A=Math.round(a)+x,Y=B+y;if(A>=0&&A<W&&Y>=0&&Y<H)d=Math.max(d,body[Y*W+A])}want.push([a,start+b,d>-1e8?d+off[0]+(off[1]-off[0])*rank*(.6+.4*dice(q,4)):null])}
          if(want.length<3)return
          // Above the shoulder it comes forward in time.
          const deepest=to(...line.at(-1))[2];for(let i=0;i<want.length;i++)if(want[i][2]===null){let k=i;while(k<want.length&&want[k][2]===null)k++;const end=k<want.length?want[k][2]:deepest,begin=i?want[i-1][2]:deepest;for(let r=i;r<k;r++)want[r][2]=begin+(end-begin)*ease(0,1,(r-i+1)/(k-i+1));i=k}
          for(const w of want)line.push(at(...w))
          // In one long line, off the skin.
          const rounds=Math.round(2*(sigma/h)**2),fix=Math.max(1,j-Math.round(30/h));for(let r=0;r<rounds;r++){const old=line.map(x=>x.slice());for(let i=fix;i<line.length-1;i++)for(let a=0;a<3;a++)line[i][a]=.25*(old[i-1][a]+old[i+1][a])+.5*old[i][a]}
          for(let i=fix;i<line.length;i++){const s=L.skin(...line[i]);if(s<3){const w=L.out(...line[i]);for(let a=0;a<3;a++)line[i][a]+=w[a]*(3-s)}}
          const run=[0];for(let i=1;i<line.length;i++)run.push(run[i-1]+Math.hypot(...line[i].map((x,a)=>x-line[i-1][a])))
          const all=run.at(-1),k=all/along[o+J-1];if(!(k>.3))return
          for(let i=1,r=0;i<J;i++){const s=all*i/(J-1);while(r<line.length-2&&run[r+1]<s)r++;const g=Math.min(1,(s-run[r])/Math.max(1e-6,run[r+1]-run[r]));for(let a=0;a<3;a++)p[3*(o+i)+a]=line[r][a]+(line[r+1][a]-line[r][a])*g}
          cut[q]*=k;for(let i=0;i<J;i++){along[o+i]*=k;load[o+i]*=k}
          moved_++
        })
      }
      said[side<0?'right_locks':'left_locks']=moved_
    }
    return said
  },
  // Where a portrait shows her skin, no hair hangs before it. A lock that does goes outward in that picture, the way hair falls on its side of the head, until it is over hair, `clear` millimetres
  // inside its edge; what lies along the same lock within `spread` goes along. Only the portraits are asked: they are what one compares, and they show face, jaw and neck from near by. Where a picture
  // shows hair straight above the place, not more than `ends` millimetres up, the lock only ends lower than hers: that is for `ends` and `front` to say, and aside it would lie on the shoulder like a shawl.
  bare(L,{only=['head','hair_front','hair_front_west','hair_front_east'],rounds=10,step=.8,rooted=[8,45],spread=20,clear=3,most=70,over=2,ends=75,low=-95}={}){
    const {place:p,points:J,count:n,along,load}=L,was=p.slice(),report=[],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
    const views=L.lines.filter(v=>only.includes(v.name)).map(v=>{
      const W=v.wide,H=v.high,hair=(a,b)=>L.map[v.at+3*(b*W+a)+2]>63,body=bodyBefore(L,v),to=[-1,1].map(way=>{ // how many cells to the next hair, to the left and to the right
        const d=new Float32Array(W*H).fill(1e9);for(let b=0;b<H;b++)for(let k=0,last=-1e9;k<W;k++){const a=way>0?W-1-k:k;if(hair(a,b)&&hair(Math.max(0,Math.min(W-1,a+way)),b))last=a;d[b*W+a]=last<-1e8?1e9:Math.abs(last-a)}
        return d})
      const up=new Float32Array(W*H).fill(1e9);for(let a=0;a<W;a++)for(let b=0,last=-1e9;b<H;b++){if(hair(a,b))last=b;up[b*W+a]=last<-1e8?1e9:(b-last)*v.cell}
      return {...v,W,H,body,to,above:up,c:v.centre.map((q,a)=>1e3*(q-L.middle[a])),k:v.near/1e3}
    })
    for(let round=0;round<=rounds;round++){
      let wrong=0,all=0
      for(let c=0;c<n;c++){
        const o=c*J,h=along[o+J-1]/(J-1);if(!(load[o+1]>0)||!(h*(J-1)>60))continue
        let side=0;for(let j=J>>2;j<J;j++)side+=p[3*(o+j)];side=Math.sign(side)||1
        const V=new Float32Array(3*J),need=[];let any=false
        for(let j=1;j<J;j++){
          const i=3*(o+j),x=[p[i],p[i+1],p[i+2]];all++
          for(const v of views){
            const X=[x[0]-v.c[0],x[1]-v.c[1],x[2]-v.c[2]],d=dot(X,v.toward),k=1/(1-v.k*d),a=Math.round((dot(X,v.right)*k-v.left)/v.cell),b=Math.round((v.top-dot(X,v.up)*k)/v.cell)
            if(a<1||b<1||a>v.W-2||b>v.H-2)continue
            const q=b*v.W+a,way=Math.sign(side*v.right[0])||1,far=v.to[way>0?1:0][q]
            if(!(far>0)||v.body[q]<-1e8||d<v.body[q]-over||x[1]<low&&v.above[q]<ends)continue // over hair already, or the ground is behind it, or her body hides it
            const e=far*v.cell+clear;if(e>most)continue
            const w=ease(rooted[0],rooted[1],along[o+j])*e/k;if(!(w>0))continue
            need.push([j,v.right.map(r=>r*way),w]);any=true;wrong++
          }
        }
        if(!any||round===rounds)continue
        for(const [j,u,w] of need){const has=V[3*j]*u[0]+V[3*j+1]*u[1]+V[3*j+2]*u[2];if(has<w)for(let a=0;a<3;a++)V[3*j+a]+=(w-has)*u[a]}
        for(let r=0,times=Math.round(2*(spread/h)**2);r<times;r++){
          for(let a=0;a<3;a++){let before=0;for(let j=1;j<J;j++){const i=3*j+a,now=V[i],next=j<J-1?V[i+3]:now;V[i]=.25*(before+next)+.5*now;before=now}}
          for(const [j,u,w] of need){const has=V[3*j]*u[0]+V[3*j+1]*u[1]+V[3*j+2]*u[2];if(has<w)for(let a=0;a<3;a++)V[3*j+a]+=(w-has)*u[a]}
        }
        for(let j=1;j<J;j++)for(let a=0;a<3;a++)p[3*(o+j)+a]+=step*V[3*j+a]
        for(let j=1;j<J;j++){const i=3*(o+j),e=L.away(p[i],p[i+1],p[i+2]);if(e)for(let a=0;a<3;a++)p[i+a]+=e[a]}
      }
      report.push(+(100*wrong/all).toFixed(2))
    }
    const D=p.map((q,i)=>q-was[i]);p.set(was);return {...moved(L,D),over_skin:[report[0],report.at(-1)]}
  },
  // Toward their ends locks run together into tresses, and each of those comes to a point. Where every lock ends by itself the hair runs out into a thin net, and one sees through it what lies behind.
  // The lock that hangs lowest leads; those whose ends lie near it, less far down, close in on its line over their last `from` mm.
  tress(L,{wide=15,tall=55,from=75,much=.82,low=-60,seed=9}={}){
    const {place:p,points:J,count:n,along,load}=L,was=p.slice(),dice=k=>{const s=Math.sin(k*12.9898+seed*78.233)*43758.5453;return s-Math.floor(s)},tips=[]
    for(let c=0;c<n;c++){let j=J-1;while(j>0&&!(load[c*J+j]>0))j--;const i=3*(c*J+j);if(j>2&&p[i+1]<low)tips.push({c,j,x:p[i],y:p[i+1],z:p[i+2]})}
    tips.sort((a,b)=>a.y-b.y)
    const cells=new Map(),key=(a,b)=>(a+512)*1024+b+512,lead=[];let joined=0
    for(const t of tips){
      const A=Math.floor(t.x/wide),B=Math.floor(t.z/wide);let best=null,near=1
      for(let a=-2;a<3;a++)for(let b=-2;b<3;b++)for(const l of cells.get(key(A+a,B+b))??[]){const d=((t.x-l.x)**2+(t.z-l.z)**2)/l.wide**2+((t.y-l.y)/tall)**2;if(d<near){near=d;best=l}}
      if(!best){const l={...t,wide:wide*(.65+.7*dice(t.c)),all:1},k=key(A,B),r=cells.get(k);r?r.push(l):cells.set(k,[l]);lead.push(l);continue}
      best.all++;joined++
      const at=(y)=>{for(let j=best.j;j>0;j--){const i=3*(best.c*J+j),k=i-3;if(was[k+1]>=y||j===1){const f=Math.max(0,Math.min(1,(y-was[i+1])/((was[k+1]-was[i+1])||1)));return [was[i]+f*(was[k]-was[i]),was[i+2]+f*(was[k+2]-was[i+2])]}}return [best.x,best.z]}
      const end=along[t.c*J+t.j]
      for(let j=1;j<=t.j;j++){
        const i=3*(t.c*J+j),w=much*ease(from,4,end-along[t.c*J+j]);if(!(w>0))continue
        const [x,z]=at(p[i+1]),d=Math.hypot(x-p[i],z-p[i+2]),v=w*(1-ease(1.5*wide,3*wide,d)) // not across a shoulder
        p[i]+=v*(x-p[i]);p[i+2]+=v*(z-p[i+2])
      }
      for(let j=t.j+1;j<J;j++){const i=3*(t.c*J+j),k=3*(t.c*J+t.j);for(let a=0;a<3;a++)p[i+a]+=p[k+a]-was[k+a]}
      for(let j=1;j<J;j++){const i=3*(t.c*J+j),e=L.away(p[i],p[i+1],p[i+2]);if(e)for(let a=0;a<3;a++)p[i+a]+=e[a]}
    }
    const D=p.map((q,i)=>q-was[i]);p.set(was);return {...moved(L,D),tresses:lead.filter(l=>l.all>3).length,joined,alone:lead.filter(l=>l.all===1).length}
  },
  // On the head hair lies in sheets: what comes from further up lies on what grows lower down, and no lock dips through another. So at every place of the scalp the locks are put in the order of how far they
  // have come from their roots, the longest way on top, within the room they take there now. What sees the light then runs in long lines from the parting down, and what grows at the hairline starts out flat.
  layer(L,{near=9,from=[-40,0],most=.96,own=.12,lift=.6,soft=2}={}){
    const {place:p,points:J,count:n,along,load}=L,N_=L.partNormal,F=L.partFirst,dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],G=[N_[1]*F[2]-N_[2]*F[1],N_[2]*F[0]-N_[0]*F[2],N_[0]*F[1]-N_[1]*F[0]]
    const side=q=>{if(!(F[3]>0))return 0;const t=Math.atan2(dot(q,G),dot(q,F));return t>-.3&&t<F[3]+.1?Math.sign(dot(q,N_)):0},dice=(i,k)=>{const s=Math.sin(i*12.9898+k*78.233)*43758.5453;return s-Math.floor(s)}
    const at=new Float32Array(3*n*J),high=new Float32Array(n*J),flank=new Int8Array(n*J),cells=new Map(),key=(a,b,c)=>(a+64)*16384+(b+64)*128+c+64,on=[]
    for(let c=0;c<n;c++){
      const s=side([...L.raw.subarray(3*c*J,3*c*J+3)])
      for(let j=0;j<J;j++){
        const i=c*J+j;if(!(load[i]>0)||p[3*i+1]<from[0]-near)continue
        const x=[p[3*i],p[3*i+1],p[3*i+2]],h=L.skin(...x);if(h>45)continue
        const o=L.out(...x);for(let a=0;a<3;a++)at[3*i+a]=x[a]-o[a]*h
        high[i]=h;flank[i]=s;on.push(i);const k=key(Math.floor(at[3*i]/near),Math.floor(at[3*i+1]/near),Math.floor(at[3*i+2]/near)),r=cells.get(k);r?r.push(i):cells.set(k,[i])
      }
    }
    const want=new Float32Array(n*J).fill(-1);let sum=0
    for(const i of on){
      const c=Math.floor(i/J),j=i-c*J,x=at[3*i],y=at[3*i+1],z=at[3*i+2];if(!j||p[3*i+1]<from[0])continue
      const A=Math.floor(x/near),B=Math.floor(y/near),C=Math.floor(z/near),H=[];let under=0,all=0
      for(let a=-1;a<2;a++)for(let b=-1;b<2;b++)for(let e=-1;e<2;e++)for(const k of cells.get(key(A+a,B+b,C+e))??[]){
        if(flank[k]*flank[i]<0)continue
        const d=(at[3*k]-x)**2+(at[3*k+1]-y)**2+(at[3*k+2]-z)**2;if(d>near*near)continue
        const w=load[k]*(1-d/near/near);all+=w;H.push(high[k]);if(along[k]<along[i])under+=w;else if(along[k]===along[i])under+=.5*w
      }
      if(H.length<4)continue
      H.sort((a,b)=>a-b);const top=H[Math.min(H.length-1,Math.floor(most*H.length))],rank=Math.max(0,Math.min(1,under/all+own*(dice(c,3)-.5)))
      want[i]=Math.min(top*rank,lift*along[i]+.4)
    }
    // Even along each lock, and over into its own course where it leaves the head.
    const D=new Float32Array(3*n*J)
    for(let c=0;c<n;c++){
      const q=c*J;let a=[],m=0;for(let j=1;j<J&&want[q+j]>=0;j++)m=j;if(!m)continue
      for(let j=0;j<=m;j++)a.push(j?want[q+j]:high[q]);for(let r=0;r<soft;r++){const b=a.slice();for(let j=1;j<m;j++)a[j]=.25*(b[j-1]+b[j+1])+.5*b[j]}
      for(let j=1;j<=m;j++){const i=q+j,w=ease(from[0],from[1],p[3*i+1])*Math.min(1,(m-j+1)/3),g=w*(a[j]-high[i]),o=L.out(p[3*i],p[3*i+1],p[3*i+2]);sum+=Math.abs(g);for(let e=0;e<3;e++)D[3*i+e]=g*o[e]}
    }
    return {...moved(L,D),by:+(sum/on.length).toFixed(2)}
  },
  // From here on with every point the page has. A wave that turns every seventeen millimetres comes out as corners and half as high when its lock has a point every ten.
  finer(L){
    const F=L.whole,{count:n,points:J}=L;if(!F||J===F.points)return {points:J}
    const K=F.points,place=between(L.place,n,J,K),along=new Float32Array(n*K),load=new Float32Array(n*K)
    for(let c=0;c<n;c++)for(let k=0;k<K;k++){const x=k*(J-1)/(K-1),j=Math.min(J-2,Math.floor(x)),f=x-j,i=c*J+j;along[c*K+k]=L.along[i]*(1-f)+L.along[i+1]*f;load[c*K+k]=L.load[i]*(1-f)+L.load[i+1]*f}
    Object.assign(L,{points:K,every:1,place,along,load,raw:F.place,way:F.way,side:F.side})
    return {points:K}
  },
  // Waves and curls. What the strokes of the pictures leave of a wave is lower than the wave one sees, since many locks pass through each place: about its own course every lock swings again as far as
  // hair does at that height in the pictures (`L.waves`: height, degrees, half a wave in millimetres). Toward the ends locks gather into curls that stand apart, each round one of its
  // own: the last `from` millimetres of the others lean toward that one, at the very end by `much`.
  // No two locks curl alike: near the end one swings up to `vary` more or less than the next. And the last piece, `flick` millimetres long, bends away from the neck.
  // A real wave is even: to what the strokes leave, the wave of that height's length is fitted that explains most of it, and `even` of the lock's swing is that wave at full height. At the ends it opens.
  // Curly hair is not in step: every lock turns by itself, round and round like a corkscrew, in its own time. `own` is the share of a lock's swing that is such a turn.
  // A hair starts out straight: no swing begins before it is `soon` millimetres away from its root, and it is full at the second of them.
  // Yet it hangs in ribbons: those that lie side by side within `ribbon` millimetres turn together, and that is what makes it shine. Without them strands cross in all directions, like felt.
  curl(L,{wide=16,much=.8,from=150,sigma=14,most=3.5,raise=1.2,start=[0,-45],fine=.6,even=.65,open=[1.35,80],vary=0,flick=[0,45],together=0,own=0,ribbon=0,soon=null,strand={wide:6.5,much:.5,from:10,full:-70}}={}){
    const {place:p,points:J,count:n,along,load}=L,D=new Float32Array(3*n*J),far=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]),some=[],lines=new Map()
    // A line made smooth over so many millimetres: it keeps its beginning, its end is free.
    const smooth=(line,mm,h)=>{
      const m=line.length,rounds=Math.max(1,Math.round(2*(mm/h)**2)),k=line[0].length;let a=line.map(q=>q.slice()),b=line.map(q=>q.slice())
      for(let r=0;r<rounds;r++){
        for(let j=0;j<m;j++)for(let e=0;e<k;e++){const u=j?a[j-1][e]:2*a[0][e]-a[1][e],v=j<m-1?a[j+1][e]:a[j][e];b[j][e]=.25*(u+v)+.5*a[j][e]}
        [a,b]=[b,a]
      }
      return a
    }
    const table=L.waves,want=y=>{
      let i=0;while(i<table.length-2&&y<table[i+1][0])i++
      const [y0,a0,h0]=table[i],[y1,a1,h1]=table[i+1],t=Math.max(0,Math.min(1,(y0-y)/(y0-y1))),deg=a0+(a1-a0)*t,half=h0+(h1-h0)*t;return [Math.tan(deg/57.2958)*half/Math.PI*raise,half]
    }
    let explained=0,all_=0;const dice=(i,k)=>{const s=Math.sin(i*12.9898+k*78.233)*43758.5453;return s-Math.floor(s)}
    let before=0,after=0,seen=0;const first=[],BANDS=[-15,-50,-85,-120,-155,-190],phase=y=>{let t=0;const d=y<0?-1:1;for(let v=0;Math.abs(v)<Math.abs(y);v+=2*d)t-=d*2*Math.PI/want(v+d)[1];return t}
    for(let c=0;c<n;c++){
      if(!(load[c*J+1]>0)||!(along[c*J+J-1]>90))continue
      const h=along[c*J+J-1]/(J-1),line=[];for(let j=0;j<J;j++)line.push([p[3*(c*J+j)],p[3*(c*J+j)+1],p[3*(c*J+j)+2]])
      const near=smooth(line,4,h),course=smooth(near,sigma,h),off=[],size=[]
      for(let j=0;j<J;j++){
        const a=course[Math.max(0,j-1)],b=course[Math.min(J-1,j+1)],l=far(a,b)||1,t=[0,1,2].map(e=>(b[e]-a[e])/l),d=[0,1,2].map(e=>near[j][e]-course[j][e]),k=d[0]*t[0]+d[1]*t[1]+d[2]*t[2]
        off.push(d.map((v,e)=>v-k*t[e]));size.push([off[j][0]**2+off[j][1]**2+off[j][2]**2])
      }
      const usual=smooth(size,28,h);let best=null
      // The two directions across the lock, away from the neck and beside it, and the wave that fits.
      const across=course.map((q,j)=>{
        const a=course[Math.max(0,j-1)],b=course[Math.min(J-1,j+1)],l=far(a,b)||1,t=[0,1,2].map(e=>(b[e]-a[e])/l),o=[q[0],0,q[2]],k=o[0]*t[0]+o[2]*t[2],u=o.map((v,e)=>v-k*t[e]),m=Math.hypot(...u)||1;for(let e=0;e<3;e++)u[e]/=m
        return [u,[t[1]*u[2]-t[2]*u[1],t[2]*u[0]-t[0]*u[2],t[0]*u[1]-t[1]*u[0]]]
      }),on=course.map((q,j)=>ease(start[0],start[1],q[1])*(soon?ease(soon[0],soon[1],j*h):1))
      if(even>0&&together>0){
        const turn=[phase(course[0][1])],fit=BANDS.map(()=>null);for(let j=1;j<J;j++){const a=course[j-1],b=course[j],y=.5*(a[1]+b[1]),w=ease(-100,-130,y);turn.push(turn[j-1]+Math.PI*((1-w)*(a[1]-b[1])+w*far(a,b))/want(y)[1])}
        BANDS.forEach((at_,k)=>{
          let all=0;const spot=[0,0,0],f=[0,1].map(d=>{let cc=1e-6,ss=1e-6,cs=0,ec=0,es=0;for(let j=1;j<J;j++){const w=Math.exp(-(((course[j][1]-at_)/28)**2));if(w<.02)continue;const a=Math.cos(turn[j]),b=Math.sin(turn[j]),v=off[j][0]*across[j][d][0]+off[j][1]*across[j][d][1]+off[j][2]*across[j][d][2];cc+=w*a*a;ss+=w*b*b;cs+=w*a*b;ec+=w*v*a;es+=w*v*b;if(!d){all+=w;for(let e=0;e<3;e++)spot[e]+=w*course[j][e]}}const D_=cc*ss-cs*cs||1e-6;return [(ec*ss-es*cs)/D_,(es*cc-ec*cs)/D_]})
          if(all>1.2)fit[k]={f,spot:spot.map(v=>v/all)}
        })
        best={turn,bands:fit,got:0,ee:0}
      }else if(even>0)for(const pace of [.72,.8,.9,1,1.1,1.22,1.35]){
        const turn=[0];for(let j=1;j<J;j++)turn.push(turn[j-1]+Math.PI*h/(pace*want(course[j][1])[1]))
        const fit=[0,1].map(d=>{let cc=1e-6,ss=1e-6,cs=0,ec=0,es=0,ee=0;for(let j=0;j<J;j++){const w=on[j],a=Math.cos(turn[j]),b=Math.sin(turn[j]),v=(off[j][0]*across[j][d][0]+off[j][1]*across[j][d][1]+off[j][2]*across[j][d][2]);cc+=w*a*a;ss+=w*b*b;cs+=w*a*b;ec+=w*v*a;es+=w*v*b;ee+=w*v*v}const D_=cc*ss-cs*cs||1e-6,A=(ec*ss-es*cs)/D_,B=(es*cc-ec*cs)/D_;return {A,B,got:A*ec+B*es,ee}})
        const got=fit[0].got+fit[1].got;if(!best||got>best.got)best={got,fit,turn,ee:fit[0].ee+fit[1].ee}
      }
      if(best){explained+=best.got;all_+=best.ee}
      first.push({c,h,line,near,course,off,usual,across,on,best})
    }
    // Waves run through a head of hair side by side: over some centimetres neighbours turn at the same height, and that is what makes the bands of light. So every lock takes the mean of
    // its own waves and those within `together` millimetres, height by height.
    if(together>0)BANDS.forEach((at_,k)=>{
      const cells=new Map(),cell=2*together,key=q=>q.map(v=>Math.floor(v/cell)),mine=first.filter(l=>l.best.bands[k]);for(const l of mine){const i=key(l.best.bands[k].spot).join();cells.has(i)?cells.get(i).push(l):cells.set(i,[l])}
      for(const l of mine){const b=l.best.bands[k],i=key(b.spot),sum=[[0,0],[0,0]];for(let x=-1;x<2;x++)for(let y=-1;y<2;y++)for(let z=-1;z<2;z++)for(const m of cells.get([i[0]+x,i[1]+y,i[2]+z].join())??[]){const g=m.best.bands[k],w=load[m.c*J+1]*Math.exp(-(far(g.spot,b.spot)**2)/(2*together*together));for(let d=0;d<2;d++)for(let e=0;e<2;e++)sum[d][e]+=w*g.f[d][e]}b.mean=sum}
    })
    const of_=L.ribbons=Float32Array.from({length:n},(_,c)=>c)
    if(own>0&&ribbon>0){
      const heads=[];for(const l of first.slice().sort((a,b)=>b.h-a.h)){
        const s=(start[0]>30?[60,20,-30,-80,-130]:[0,-45,-90,-135]).map(y=>{let k=J-1;while(k>1&&l.course[k][1]<y)k--;return l.course[k]}),m=s.length;let d=ribbon,best=null
        for(const q of heads){let f=0;for(let i=0;i<m&&f<m*d;i++)f+=far(s[i],q.s[i]);if(f<m*d){d=f/m;best=q}}
        if(best)of_[l.c]=best.c;else heads.push({c:l.c,s})
      }
    }
    for(const {c,h,line,near,course,off,usual,across,on,best} of first){
      const b_=of_[c],out=[],swing=best?.bands?(d,y)=>{
        // Between the heights at which it was asked, one goes over into the next; below the last the last holds.
        let k=0;while(k<BANDS.length-2&&y<BANDS[k+1])k++;const u=Math.max(0,Math.min(1,(BANDS[k]-y)/(BANDS[k]-BANDS[k+1])));let a=best.bands[k]?.mean,b=best.bands[k+1]?.mean
        if(!a&&!b){let i=k;while(i>=0&&!best.bands[i])i--;if(i<0){i=k;while(i<BANDS.length&&!best.bands[i])i++}a=b=best.bands[i]?.mean;if(!a)return [0,0]}
        a??=b;b??=a;return [a[d][0]*(1-u)+b[d][0]*u,a[d][1]*(1-u)+b[d][1]*u]
      }:d=>[best.fit[d].A,best.fit[d].B]
      for(let j=0;j<J;j++){
        const y=course[j][1],behind=ease(.1,-.55,course[j][2]/(Math.hypot(course[j][0],course[j][2])||1)),aim=want(y)[0]*(1+behind*(calm(L,y)-1)),has=Math.sqrt(Math.max(0,usual[j][0]))/.6,g=1+on[j]*(Math.max(.5,Math.min(most,(aim/Math.max(.3,has)-.4)/.6))-1),e_=best?even*on[j]:0,left=(J-1-j)*h,wide_=aim*(1+((open[0]-1)+vary*(2*dice(b_,5)-1))*ease(open[1],0,left)),out_=flick[0]*(.25+1.5*dice(c,6))*Math.max(0,1-left/flick[1])**2
        if(on[j]>.5){before+=has;after+=aim;seen++}
        const add=[0,0,0]
        // The larger of its two swings takes the height asked for, the other keeps its share of it, at least a third.
        if(best){const w=[swing(0,y),swing(1,y)],s=w.map(f=>Math.hypot(...f)),m=Math.max(...s,1e-6);for(let d=0;d<2;d++){const f=w[d],k=Math.max(.34,s[d]/m)*wide_*1.3/(s[d]||1),v=k*(f[0]*Math.cos(best.turn[j])+f[1]*Math.sin(best.turn[j]));for(let e=0;e<3;e++)add[e]+=v*across[j][d][e]}
          if(own>0){const a=2*Math.PI*dice(b_,8)+(.8+.45*dice(b_,9))*best.turn[j]+(b_===c?0:.5*(dice(c,8)-.5)),r=wide_*(.7+.6*dice(b_,11))*(b_===c?1:.9+.2*dice(c,11)),x=[Math.cos(a),(dice(b_,10)<.5?-1:1)*.8*Math.sin(a)];for(let e=0;e<3;e++)add[e]=(1-own)*add[e]+own*r*(x[0]*across[j][0][e]+x[1]*across[j][1][e])}}
        out.push(near[j].map((v,e)=>v+(1-e_)*(g-1)*off[j][e]+e_*(add[e]-off[j][e])+(1-on[j]*(1-fine))*(line[j][e]-v)+on[j]*out_*across[j][0][e]))
      }
      lines.set(c,{line,course,out,h});some.push(c)
    }
    // Those that run side by side belong together, each group round one of them: the longest come first, so that a group is as long as the longest hair in it. `near` says how far two are
    // apart, `t` how much of its distance a member gives up at a point; it then swings the way its group does.
    const low=c=>lines.get(c).course[J-1][1],at=(l,y,to)=>{let k=J-1;while(k>to&&l[k][1]<y)k--;return k};some.sort((a,b)=>low(a)-low(b))
    const groups=(who,wide,near)=>{
      const heads=[],own=[]
      for(const c of who){
        const e=lines.get(c).course[J-1];let best=null,d=wide
        for(const h of heads){const f=near(c,h,d);if(f<d){d=f;best=h}}
        if(best===null)heads.push(c);else own.push([c,best])
      }
      return {heads,own}
    }
    const lean=(own,t_)=>{
      const next=[]
      for(const [c,h] of own){
        const A=lines.get(c),H=lines.get(h),course=A.course.map(q=>q.slice()),out=A.out.map(q=>q.slice())
        for(let j=1;j<J;j++){
          const q=A.course[j],t=t_(q[1],(J-1-j)*A.h);if(!(t>0))continue
          let best=1e9,k0=0,t0=0
          for(let k=J>>2;k<J-1;k++){const a=H.course[k],b=H.course[k+1],v=b.map((x,i)=>x-a[i]),t=Math.max(0,Math.min(1,(v[0]*(q[0]-a[0])+v[1]*(q[1]-a[1])+v[2]*(q[2]-a[2]))/(v[0]**2+v[1]**2+v[2]**2||1))),d=far(a.map((x,i)=>x+t*v[i]),q);if(d<best){best=d;k0=k;t0=t}}
          const m=(l,e)=>l[k0][e]+t0*(l[k0+1][e]-l[k0][e]),swing=Math.min(1,t/.35)
          for(let e=0;e<3;e++){const to=m(H.course,e),was=course[j][e];course[j][e]+=t*(to-was);out[j][e]+=swing*(m(H.out,e)-to-(out[j][e]-was))+t*(to-was)}
        }
        next.push([A,course,out])
      }
      for(const [A,course,out] of next){A.course=course;A.out=out}
    }
    // Locks first, a finger's nail wide, from the ears down; then the curls at the ends.
    const L1=groups(some,strand.wide,(c,h,d)=>{
      const C=lines.get(c).course,H=lines.get(h).course;let sum=0,n=0
      for(const y of [-20,-60,-100,-140,-180]){if(y<low(c))break;const a=C[at(C,y,J>>3)],b=H[at(H,y,J>>3)];if(Math.abs(a[0]-b[0])>4*d||Math.abs(a[2]-b[2])>4*d)return 1e9;sum+=far(a,b);n++}
      return n?sum/n:1e9
    })
    lean(L1.own,y=>strand.much*ease(strand.from,strand.full,y))
    // Where each lies in its lock: its number, how far to the side of its middle in half widths, half its width in metres.
    const locks=L.locks=new Float32Array(3*n),mates=new Map(L1.heads.map((h,i)=>[h,{i,all:[h]}]));for(const [c,h] of L1.own)mates.get(h).all.push(c)
    for(const {i,all} of mates.values()){
      const spot=all.map(c=>{const C=lines.get(c).course;return C[at(C,Math.max(-90,low(c)+5),J>>3)]}),mid=[0,1,2].map(a=>spot.reduce((s,q)=>s+q[a],0)/all.length),l=Math.hypot(mid[0],mid[2])||1,side=[mid[2]/l,0,-mid[0]/l],x=spot.map(q=>(q[0]-mid[0])*side[0]+(q[2]-mid[2])*side[2]),half=Math.max(1.5,...x.map(Math.abs))
      all.forEach((c,k)=>locks.set([i+1,x[k]/half,.001*half],3*c))
    }
    const L2=groups(some.filter(c=>low(c)<-60),wide,(c,h,d)=>{
      const C=lines.get(c).course,H=lines.get(h).course,e=C[J-1],z=H[J-1];if(Math.abs(z[0]-e[0])>5*wide||Math.abs(z[2]-e[2])>5*wide)return 1e9
      const u=C[Math.max(1,J-1-Math.round(50/lines.get(c).h))];return .6*far(e,H[at(H,e[1],J>>2)])+.4*far(u,H[at(H,u[1],J>>2)])
    })
    lean(L2.own,(y,left)=>left>from?0:much*ease(from,0,left))
    // Out of the body again, and softly: the points before and after give way too. Only the root stays in the skin, and by it a hair may still lie close.
    for(const [c,{line,out,h}] of lines){
      for(let r=0;r<4;r++){
        const push=out.map((q,j)=>{const a=j?L.away(...q):null,w=Math.min(1,j*h/8);return a?a.map(v=>v*w):[0,0,0]});if(!push.some(a=>a[0]||a[1]||a[2]))break
        const even_=smooth(push,8,h);for(let j=1;j<J;j++)for(let e=0;e<3;e++)out[j][e]+=Math.abs(push[j][e])>Math.abs(even_[j][e])?push[j][e]:even_[j][e]
      }
      for(let j=1;j<J;j++)for(let e=0;e<3;e++)D[3*(c*J+j)+e]=out[j][e]-line[j][e]
    }
    return {...moved(L,D),ribbons:new Set(of_).size,curls:L2.heads.length,locks:L1.heads.length,of:some.length,had:+(before/seen).toFixed(2),wanted:+(after/seen).toFixed(2),explained:+(explained/all_).toFixed(2)}
  },
  // Where the falls of hair before and behind a shoulder part, one would look into a dark hollow. What lies at its bottom comes out, toward whoever looks in, until it is level with the hair around it.
  level(L,{rounds=3,step=.8,most=30,soft=3,only=['hair_front_west','hair_front_east','hair_west','hair_east','hair_back_west','hair_back_east','hair_back'],...o}={}){
    const {place:p,points:J,count:n,load}=L,was=p.slice();let first=0,last=0
    for(let round=0;round<=rounds;round++){
      const V=new Float32Array(3*n*J),Q=new Float32Array(n*J);let sum=0,all=0
      for(const v of L.lines.filter(v=>only.includes(v.name))){
        const {W,H,seen,back,dent,spot}=dents(L,v,o);for(let i=0;i<back.length;i++)if(back[i]>=0){all++;if(dent[i]>8)sum++}
        if(round===rounds)continue
        const f=dent.slice();for(let k=0;k<soft;k++){const g=f.slice();for(let Y=1;Y<H-1;Y++)for(let X=1;X<W-1;X++){const q=Y*W+X;f[q]=.25*g[q]+.125*(g[q-1]+g[q+1]+g[q-W]+g[q+W])+.0625*(g[q-W-1]+g[q-W+1]+g[q+W-1]+g[q+W+1])}}
        for(let i=0;i<n*J;i++){
          if(!(load[i]>0)||p[3*i+1]>0)continue
          const [X,Y,d]=spot(p[3*i],p[3*i+1],p[3*i+2]);if(X<1||Y<1||X>=W-1||Y>=H-1)continue
          const q=Y*W+X;if(!(f[q]>.5)||seen[q]<-900)continue
          // Those one sees come out all the way, those behind them follow less and less.
          const w=Math.max(0,1-Math.max(0,seen[q]-d)/30)*(d>seen[q]+6?Math.max(0,1-(d-seen[q]-6)/12):1),m=Math.min(most,f[q])*w;if(!(m>0))continue
          for(let a=0;a<3;a++)V[3*i+a]+=m*m*v.toward[a];Q[i]+=m
        }
      }
      const share_=all?100*sum/all:0;if(!round)first=share_;last=share_;if(round===rounds)break
      for(let i=0;i<n*J;i++)if(Q[i]>0)for(let a=0;a<3;a++)V[3*i+a]*=step/Q[i]
      for(let k=0;k<6;k++)for(let c=0;c<n;c++)for(let a=0;a<3;a++){let before=0;for(let j=1;j<J;j++){const i=3*(c*J+j)+a,now=V[i],next=j<J-1?V[i+3]:now;V[i]=.25*(before+next)+.5*now;before=now}}
      for(let i=0;i<3*n*J;i++)p[i]+=V[i]
      for(let i=0;i<n*J;i++){if(!(load[i]>0)||i%J===0)continue;const e=L.away(p[3*i],p[3*i+1],p[3*i+2]);if(e)for(let a=0;a<3;a++)p[3*i+a]+=e[a]}
    }
    const D=p.map((q,i)=>q-was[i]);p.set(was);return {...moved(L,D),hollow:[+first.toFixed(1),+last.toFixed(1)]}
  },
  // Curly hair does not end like a cut-out. Beyond the mass hang single curls, fewer and fewer the further out, and one sees the ground between them. So some of the outermost locks leave the mass below the ears:
  // `some` for every 100 mm around it, thin ones first, by `far` millimetres on the average and never more than `most`, and there they curl `swing` times as wide.
  loosen(L,{some=0,far=7,most=20,from=25,full=-45,shell=8,swing=1.4,seed=5}={}){
    const {place:p,points:J,count:n,along,load}=L,D=new Float32Array(3*n*J);if(!(some>0))return moved(L,D)
    const deep=roomOf(L),two=L.every===1?2:1,dice=(i,k)=>{const s=Math.sin(i*12.9898+k*78.233+seed)*43758.5453;return s-Math.floor(s)},who=[]
    for(let c=0;c<n;c++){
      const i=c*J,h=along[i+J-1]/(J-1);if(!(load[i+1]>0)||!(h*(J-1)>90))continue
      let d=0,m=0,x=0,z=0;for(let j=J>>2;j<J;j++){const q=3*(i+j);if(p[q+1]>-15||p[q+1]<-125)continue;d+=deep(p[q],p[q+1],p[q+2]);x+=p[q];z+=p[q+2];m++}
      if(m*h<45||d/m>shell)continue
      // Not over the face.
      x/=m;z/=m;const turn=Math.atan2(x,z+15);if(Math.abs(turn)<.95)continue
      who.push({c,turn,thin:load[i+1]/along[i+J-1]})
    }
    // Evenly round the head, and in each place the thinnest.
    const cells=24,ring=[...Array(cells)].map(()=>[]);for(const w of who)ring[Math.min(cells-1,Math.floor((w.turn/Math.PI+1)/2*cells))].push(w)
    let left=0;const chosen=[];for(const r of ring){left+=some*2*Math.PI*115/100/cells;r.sort((a,b)=>a.thin-b.thin);const pool=r.slice(0,Math.max(4,r.length>>1));while(left>=1&&pool.length){chosen.push(pool.splice(Math.floor(dice(pool.length,left)*pool.length),1)[0].c);left--}}
    for(const c of chosen){
      const i=c*J,r=Math.min(most,2+(far-2)*-Math.log(1-.98*dice(c,31))),line=[];for(let j=0;j<J;j++)line.push([p[3*(i+j)],p[3*(i+j)+1],p[3*(i+j)+2]])
      const course=line.map((q,j)=>{let a=[0,0,0],w=0;for(let k=Math.max(0,j-4*two);k<=Math.min(J-1,j+4*two);k++){const g=1-Math.abs(k-j)/(5*two);w+=g;for(let e=0;e<3;e++)a[e]+=g*line[k][e]}return j&&j<J-1?a.map(v=>v/w):q})
      for(let j=1;j<J;j++){
        const [x,y,z]=course[j],t=ease(from,full,y);if(!(t>0))continue
        let a=deep(x-7,y,z)-deep(x+7,y,z),b=deep(x,y,z-7)-deep(x,y,z+7),l=Math.hypot(a,b);if(l<1){a=x;b=z+15;l=Math.hypot(a,b)||1}
        const go=t*(r+Math.max(0,deep(x,y,z)));D[3*(i+j)]=a/l*go+t*(swing-1)*(line[j][0]-x);D[3*(i+j)+2]=b/l*go+t*(swing-1)*(line[j][2]-z)
      }
      for(let k=0;k<5*two*two;k++)for(const e of [0,2]){let was=0;for(let j=1;j<J;j++){const o=3*(i+j)+e,now=D[o],next=j<J-1?D[o+3]:now;D[o]=.25*(was+next)+.5*now;was=now}}
    }
    return {...moved(L,D),loose:chosen.length,of:who.length}
  },
  // No lock hangs about by itself: it ends where there is no other hair beside it any more. Single hairs that fly are drawn by themselves.
  tidy(L,{cell=8,few=.10,far=8}={}){
    const {place:p,points:J,count:n,along,load,cut}=L,two=L.every===1?2:1,low=[-260,-300,-240],A=66,B=60,C=62,rho=new Float32Array(A*B*C),at=(x,y,z,f)=>{
      const a=(x-low[0])/cell,b=(y-low[1])/cell,c=(z-low[2])/cell,i=Math.floor(a),j=Math.floor(b),k=Math.floor(c);if(i<0||j<0||k<0||i>A-2||j>B-2||k>C-2)return
      for(let e=0;e<8;e++)f(i+(e&1)+A*(j+(e>>1&1)+B*(k+(e>>2))),((e&1)?a-i:1-a+i)*((e>>1&1)?b-j:1-b+j)*((e>>2)?c-k:1-c+k))
    }
    for(let q=0;q<n*J;q++)if(load[q]>0)at(p[3*q],p[3*q+1],p[3*q+2],(o,w)=>{rho[o]+=w*load[q]})
    const some=[];for(let q=0;q<n*J;q+=5)if(load[q]>0&&p[3*q+1]<-40){let r=0;at(p[3*q],p[3*q+1],p[3*q+2],(o,w)=>{r+=w*rho[o]});some.push(r)}
    const usual=some.sort((a,b)=>a-b)[some.length>>1];let shorn=0,gone=0
    for(let c=0;c<n;c++){
      const q=c*J;if(!(load[q+1]>0)||!(along[q+J-1]>60))continue
      const own=j=>{let r=0;const i=q+j,mine=new Map();for(let k=i-two;k<=i+two;k++)if(k>=q&&k<q+J)at(p[3*k],p[3*k+1],p[3*k+2],(o,w)=>mine.set(o,(mine.get(o)??0)+w*load[k]));at(p[3*i],p[3*i+1],p[3*i+2],(o,w)=>{r+=w*Math.max(0,rho[o]-(mine.get(o)??0))});return r}
      let j=J-1;while(j>J/3&&own(j)<few*usual)j--
      if(j===J-1)continue
      const seg=along[q+J-1]/(J-1),k=Math.max(.35,Math.min(1,(j*seg+far*((c*.618)%1))/((J-1)*seg)));shorn++;gone+=(1-k)*(J-1)*seg
      const line=[];for(let i=0;i<J;i++)line.push([p[3*(q+i)],p[3*(q+i)+1],p[3*(q+i)+2]])
      for(let i=1;i<J;i++){const x=i*k,a=Math.min(J-2,Math.floor(x)),f=x-a;for(let e=0;e<3;e++)p[3*(q+i)+e]=line[a][e]+(line[a+1][e]-line[a][e])*f}
      cut[c]*=k;for(let i=0;i<J;i++){along[q+i]*=k;load[q+i]*=k}
    }
    return {shorn,by_mm:+(gone/(shorn||1)).toFixed(0)}
  },
  // `coat`: so far inside the outline the packed body ends, millimetres; over it lie the hairs that stand off. `loose`: so much further inside from the ears down.
  // At the crown pictures disagree and a larger share of them has to object. Around the face its own marks tie every picture to the head, so there one that objects is right.
  match(L,{coat=0,loose=0,crown=0,ahead=.07,...o}={}){
    let bear=null;if(crown){const p=L.place;bear=new Float32Array(L.count*L.points);for(let i=0;i<bear.length;i++){const x=p[3*i],y=p[3*i+1],z=p[3*i+2];if(!(L.load[i]>0)||y<-30)continue;if(z<25&&y>0)bear[i]=crown*atCrown(L.out(x,y,z));bear[i]-=ahead*ease(25,50,z)*ease(-30,0,y)}}
    const {moved:D,report}=match({...L,map:coat||loose?inside(L,coat,loose):L.map,seen:v=>bodyBefore(L,v),trust:n=>TRUST[n]??0,below,bear,...o});return {...moved(L,D),report}
  },
  follow(L,o={}){const {moved:D,report}=follow({...L,trust:n=>LINES[n]??0,below,...o});return {...moved(L,D),report}},
  // `room`: fill the room that the pictures measure, by so large a share of them, and not only the notches in what hangs. With `core` hair goes from deep inside, where nobody looks, to where it is seen.
  fill(L,{room=0,...o}={}){
    const N_=L.partNormal,free=L.along.map((s,q)=>{
      const [x,y,z]=L.place.subarray(3*q,3*q+3),high=ease(-25,15,y),part=L.partFirst[3]>0&&y>0?1-Math.exp(-(((x*N_[0]+y*N_[1]+z*N_[2])/16)**2)):1
      return (1-high)*ease(35,90,s)+high*ease(10,45,s)*part*(1-ease(85,105,y))
    })
    const solid=solidOf(L)
    return moved(L,fill({...L,...room?{deep:roomOf(L,{yes:room})}:{},free,solid,below:L.lobes-4,...o}).moved)
  },
  // `sure`: how large a share of the pictures has to say that hair is there; more of them make a smaller room that no picture objects to.
  share(L,{sure=.7,...o}={}){return moved(L,share({...L,deep:roomOf(L,{yes:sure}),solid:solidOf(L),...o}))},
  // As high as the pictures show it: from the skin outward as long as most of what sees a place says that hair is there, less the `coat` where only single hairs are.
  comb(L,o={}){
    // At the back of the crown no picture looks along the outline of another, each sees its own edge of it: there it takes fewer of them (`crown`: how many, and the coat), and the outermost hairs make the outline.
    const ask=votes(L),{coat=3,yes=.6,tallest=42,crown=null}=o,high=(x,y,z,n,now)=>{const w=crown?atCrown(n):0,need=yes+w*((crown?.[0]??yes)-yes),less=coat+w*((crown?crown[1]*ease(.5,.85,n[1]):coat)-coat);let t=2;while(t<tallest){const v=ask(x+n[0]*t,y+n[1]*t,z+n[2]*t);if(v!==null&&v<need)break;t++}return Math.max(.7*now,Math.min(2.2*now+6+10*w,t-less))}
    const N_=L.partNormal,F=L.partFirst,G=[N_[1]*F[2]-N_[2]*F[1],N_[2]*F[0]-N_[0]*F[2],N_[0]*F[1]-N_[1]*F[0]],{deep=.7,wide=5,from=-18,to=14,...rest}=o,on=L.along.map((_,q)=>ease(from,to,L.place[3*q+1]))
    const bare=(x,y,z)=>{
      if(!(F[3]>0))return 1
      const turn=Math.atan2(x*G[0]+y*G[1]+z*G[2],x*F[0]+y*F[1]+z*F[2]);if(turn<-.3||turn>F[3]+.25)return 1
      return 1-deep*Math.exp(-Math.abs(x*N_[0]+y*N_[1]+z*N_[2])/wide)*ease(-.3,-.1,turn)*(1-ease(F[3]-.1,F[3]+.25,turn))
    }
    return moved(L,layer({...L,on,bare,high:o.shown===false?null:high,...rest}))
  }
}

// How sharply locks bend by height, degrees a centimetre, in 10 mm bands from 60 mm above the middle of the head down to 150 below it. Right of her, left of her, behind.
export function bends(L){
  const {place:p,load,count,points:J}=L,sum=[0,1,2].map(()=>new Float32Array(21)),n=[0,1,2].map(()=>new Float32Array(21))
  for(let c=0;c<count;c++)for(let j=2;j<J-2;j++){
    const q=c*J+j;if(!(load[q]>0))continue
    const i=3*q,a=[0,1,2].map(k=>p[i+k]-p[i-6+k]),b=[0,1,2].map(k=>p[i+6+k]-p[i+k]),l=Math.hypot(...a),m=Math.hypot(...b);if(l<1||m<1)continue
    const y=Math.floor((60-p[i+1])/10);if(y<0||y>20)continue
    const s=p[i]<-45?0:p[i]>45?1:2;if(s===2&&p[i+2]>-20)continue
    sum[s][y]+=load[q]*Math.acos(Math.max(-1,Math.min(1,(a[0]*b[0]+a[1]*b[1]+a[2]*b[2])/l/m)))*57.3/((l+m)/2)*10;n[s][y]+=load[q]
  }
  return sum.map((s,k)=>[...s].map((v,i)=>(v/(n[k][i]||1)).toFixed(0).padStart(2)).join(' '))
}

// Against every picture: where it shows hair and ours has none, and where ours lies over what it shows bare, in per cent of the hair it shows; by height as well, from the middle of the
// head in steps of 20 mm, 100 above to 220 below: what it lacks. And how far the strokes are off, degrees, and how much they swing about their course in ours and in the picture.
export function against(L,{least=.12,maps=null}={}){
  const {place:p,load,count,points:J,lines,map,middle:m}=L,out=[]
  for(const v of lines){
    const c=v.centre.map((q,a)=>1e3*(q-m[a])),near=v.near/1e3,W=v.wide,H=v.high,n=W*H,body=bodyBefore(L,v),rho=new Float32Array(n),deep=new Float32Array(n).fill(-1e9)
    const to=(x,y,z)=>{const X=x-c[0],Y=y-c[1],Z=z-c[2],d=X*v.toward[0]+Y*v.toward[1]+Z*v.toward[2],k=1/(1-near*d);return [((X*v.right[0]+Y*v.right[1]+Z*v.right[2])*k-v.left)/v.cell,(v.top-(X*v.up[0]+Y*v.up[1]+Z*v.up[2])*k)/v.cell,d]}
    const C=new Float32Array(n),S=new Float32Array(n)
    for(let q=0;q<count*J;q++){
      const w=load[q];if(!(w>0))continue
      const [a,b,d]=to(p[3*q],p[3*q+1],p[3*q+2]),x=Math.floor(a),y=Math.floor(b);if(x<0||y<0||x>W-2||y>H-2)continue
      const o=y*W+x;if(d<body[o]-12)continue
      const f=a-x,g=b-y;rho[o]+=w*(1-f)*(1-g);rho[o+1]+=w*f*(1-g);rho[o+W]+=w*(1-f)*g;rho[o+W+1]+=w*f*g
      if(d>deep[o])deep[o]=d
    }
    const blur=f=>{const t=f.slice();for(let y=1;y<H-1;y++)for(let x=1;x<W-1;x++){const o=y*W+x;f[o]=.25*t[o]+.125*(t[o-1]+t[o+1]+t[o-W]+t[o+W])+.0625*(t[o-W-1]+t[o-W+1]+t[o+W-1]+t[o+W+1])}}
    blur(rho)
    const all=[];for(let o=0;o<n;o++)if(map[v.at+3*o+2]>100&&rho[o]>0)all.push(rho[o]);all.sort((a,b)=>a-b);const usual=all[all.length>>1]||1
    let hair=0,lack=0,over=0;const by=new Float32Array(16),of=new Float32Array(16)
    for(let y=2;y<H-2;y++)for(let x=2;x<W-2;x++){
      const o=y*W+x,h=map[v.at+3*o+2]/127,d=rho[o]/usual,height=(v.top-y*v.cell)*1+c[1]*v.up[1],b=Math.floor((100-height)/20)
      // Below the picture's edge or behind the clothes nothing is known.
      if(h>.6){hair++;if(b>=0&&b<16)of[b]++;if(d<least){lack++;if(b>=0&&b<16)by[b]++}}
      if(h<.05&&d>2*least)over++
    }
    maps?.push({name:v.name,wide:W,high:H,ours:rho.map(r=>r/usual),hers:Float32Array.from({length:n},(_,o)=>map[v.at+3*o+2]/127)})
    out.push({name:v.name,lack:+(100*lack/hair).toFixed(1),over:+(100*over/hair).toFixed(1),by:[...by].map((k,i)=>of[i]>8?(100*k/of[i]).toFixed(0):'.').join(' ')})
  }
  return out
}

// How far the strokes one sees are off those in the picture, degrees, and how much each swings about its course, the mean over 24 mm around: ours, hers. By height as above, 40 mm a step.
export function strokes(L){
  const {place:p,load,count,points:J,lines,map,middle:m}=L,out=[]
  for(const v of lines){
    const c=v.centre.map((q,a)=>1e3*(q-m[a])),near=v.near/1e3,W=v.wide,H=v.high,n=W*H,body=bodyBefore(L,v),deep=new Float32Array(n).fill(-1e9),r=v.right,u=v.up,t=v.toward,N=count*J,A=new Float32Array(N),B=new Float32Array(N),D=new Float32Array(N)
    for(let q=0;q<N;q++){const X=p[3*q]-c[0],Y=p[3*q+1]-c[1],Z=p[3*q+2]-c[2],d=X*t[0]+Y*t[1]+Z*t[2],k=1/(1-near*d);A[q]=((X*r[0]+Y*r[1]+Z*r[2])*k-v.left)/v.cell;B[q]=(v.top-(X*u[0]+Y*u[1]+Z*u[2])*k)/v.cell;D[q]=d;const x=Math.round(A[q]),y=Math.round(B[q]);if(load[q]>0&&x>1&&y>1&&x<W-2&&y<H-2)for(let e=-1;e<2;e++)for(let g=-1;g<2;g++){const o=(y+e)*W+x+g;if(d>deep[o])deep[o]=d}}
    const C=new Float32Array(n),S=new Float32Array(n),w=new Float32Array(n)
    for(let c_=0;c_<count;c_++)for(let j=1;j<J-1;j++){
      const q=c_*J+j;if(!(load[q]>0))continue
      const x=Math.round(A[q]),y=Math.round(B[q]);if(x<2||y<2||x>W-3||y>H-3)continue
      const o=y*W+x;if(D[q]<deep[o]-4||D[q]<body[o]-10)continue
      const a=Math.atan2(-(B[q+1]-B[q-1]),A[q+1]-A[q-1]);C[o]+=load[q]*Math.cos(2*a);S[o]+=load[q]*Math.sin(2*a);w[o]+=load[q]
    }
    const hC=new Float32Array(n),hS=new Float32Array(n),hw=new Float32Array(n);for(let o=0;o<n;o++){const a=map[v.at+3*o]/127,b=map[v.at+3*o+1]/127,l=Math.hypot(a,b);if(l>.15&&w[o]>0){hC[o]=a;hS[o]=b;hw[o]=l;const g=Math.hypot(C[o],S[o])||1;C[o]*=l/g;S[o]*=l/g;w[o]=l}else C[o]=S[o]=w[o]=0}
    const mean=f=>{const t_=f.slice(),b=new Float32Array(n);for(let k=0;k<3;k++){for(const s of [1,W]){for(let y=5;y<H-5;y++)for(let x=5;x<W-5;x++){const o=y*W+x;let q=0;for(let e=-4;e<5;e++)q+=t_[o+e*s];b[o]=q}t_.set(b)}}return t_}
    const mC=mean(C),mS=mean(S),nC=mean(hC),nS=mean(hS);let off=0,all=0;const by=Array.from({length:7},()=>[0,0,0,0])
    for(let y=5;y<H-5;y++)for(let x=5;x<W-5;x++){
      const o=y*W+x;if(!(w[o]>0))continue
      const a=.5*Math.atan2(S[o],C[o]),h=.5*Math.atan2(hS[o],hC[o]),turn=q=>{q=Math.abs(q)%Math.PI;return Math.min(q,Math.PI-q)*57.3},k=Math.floor((100-(v.top-y*v.cell+c[1]*u[1]))/40),d=turn(a-h);off+=w[o]*d;all+=w[o]
      if(k<0||k>6)continue
      by[k][0]+=w[o]*d;by[k][1]+=w[o]*turn(a-.5*Math.atan2(mS[o],mC[o]));by[k][2]+=w[o]*turn(h-.5*Math.atan2(nS[o],nC[o]));by[k][3]+=w[o]
    }
    out.push({name:v.name,off:+(off/all).toFixed(1),by:by.map(b=>b[3]>20?[b[0],b[1],b[2]].map(x=>(x/b[3]).toFixed(0)).join('/'):'.').join('  ')})
  }
  return out
}

// The fine short hairs along the hairline and the parting, turned the way the long ones beside them run: a little off toward the bare side, and bent back again. The build made as many
// as cover what the pictures show covered when long hair stood straight up from its edge; now that it lies along it, `share` of them are enough.
export function young(L,folder,{share=.5,off=[.10,.45],seed=1}={}){
  const get=unpacked(folder)
  const of=get('wisp.clump'),offset=get('wisp.offset'),lean=get('wisp.lean'),curl=get('wisp.curl'),P=L.points,out=[],unit=v=>{const l=Math.hypot(...v)||1;return v.map(q=>q/l)},dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
  const {mean,side}=L.field_??=field(L),dice=(i,k)=>{const s=Math.sin(i*12.9898+k*78.233+seed)*43758.5453;return s-Math.floor(s)}
  for(let i=0;i<of.length;i++){
    const c=of[i],r=[...L.raw.subarray(3*c*P,3*c*P+3)],q=r.map((v,a)=>v+offset[3*i+a]),l=[...lean.subarray(4*i,4*i+4)],u=[...curl.subarray(4*i,4*i+4)],keep=()=>out.push(c,...offset.subarray(3*i,3*i+3),...l,...u)
    if(l[0]>=20&&u[3]>.99&&u[2]>=1.5){keep();continue} // those that slip out before the ears hang by themselves
    if(!temples(L).has(c)&&dice(i,1)>share)continue // before the ears all of them
    const n=unit(q),e1=unit(cross([1,0,0],n)),e2=cross(n,e1),flat=v=>{const k=dot(v,n);return unit(v.map((x,a)=>x-k*n[a]))},s=side(q),like=flat([0,1,2].map(a=>L.place[3*(c*P+Math.round((P-1)/6))+a]-L.place[3*c*P+a])),way=p=>{const S=mean(p,s);return S[6]>.02?flat(strongest(S,like)):like}
    // Short ones before the ears, below where the hair is full, are not combed along: they hang, and bend back toward it.
    const hang=temples(L).has(c)?ease(.8,.35,L.hairy(...q)):0,down=(v,w)=>w>0?flat(v.map((x,a)=>x*(1-w)-(a===1?1.3*w:0))):v,long=l[0]*(1+.5*hang),d=down(way(q),.8*hang),d2=down(way(q.map((v,a)=>v+.7*long*d[a])),.15*hang),turn=(a,b)=>Math.atan2(dot(cross(a,b),n),dot(a,b)),b=cross(n,d)
    // Which side of it is bare.
    const more=L.hairy(...q.map((v,a)=>v+6*b[a]))-L.hairy(...q.map((v,a)=>v-6*b[a])),bare=Math.abs(more)>.05?-Math.sign(more):dice(i,2)<.5?-1:1,away_=bare*(off[0]+(off[1]-off[0])*dice(i,3))*(dice(i,4)<.85?1:-1)
    const bow=1e3*(turn(d,d2)-away_*(.6+.8*dice(i,5)))/(.7*long)+18*(2*dice(i,6)-1),aim=Math.atan2(dot(d,e2),dot(d,e1))+away_,D=e1.map((v,a)=>v*Math.cos(aim)+e2[a]*Math.sin(aim)),B=cross(n,D),w=Math.abs(bow)<1?1:Math.max(-120,Math.min(120,bow))
    // How the skin falls away under it, from half-way and where it ends.
    const spot=f=>{const a=w*f*1e-3;return q.map((v,k)=>v+1e3*(D[k]*Math.sin(a)+B[k]*(1-Math.cos(a)))/w)},high=p=>{let t=0;for(let k=0;k<4;k++){const x=p.map((v,a)=>v+n[a]*t),o=L.out(...x);t-=L.skin(...x)/Math.max(.35,dot(o,n))}return t},zero=high(q),half=(zero-high(spot(.5*long)))*1e-3,whole=(zero-high(spot(long)))*1e-3,m=long*1e-3
    l[1]=Math.max(-8,Math.min(40,2*(whole-2*half)/m**2));l[2]=Math.max(-.6,Math.min(.6,(whole-l[1]*m*m)/m));u[0]=aim;u[1]=w
    keep()
  }
  return Float32Array.from(out)
}

// For each lock two others that hang beside it all the way down and never on the other side of an ear, for hairs that change over; itself where there are none.
function partners(L,{near=3,far=14,most=22}={}){
  const {count:n,points:J,place:p,load}=L,at=[.2,.4,.6,.8,1],key=new Map(),cell=most,out=new Float32Array(2*n),q=new Float32Array(3*n*at.length)
  for(let c=0;c<n;c++)at.forEach((f,k)=>{const j=c*J+Math.round(f*(J-1));for(let a=0;a<3;a++)q[3*(c*at.length+k)+a]=p[3*j+a]})
  const cellOf=(c,k)=>[0,1,2].map(a=>Math.floor(q[3*(c*at.length+k)+a]/cell)),dice=(i,k)=>{const s=Math.sin(i*12.9898+k*78.233)*43758.5453;return s-Math.floor(s)}
  for(let c=0;c<n;c++){const k=cellOf(c,2).join();key.has(k)?key.get(k).push(c):key.set(k,[c])}
  const ears=earsOf(L)
  for(let c=0;c<n;c++){
    out[2*c]=out[2*c+1]=c;if(!(load[c*J+1]>0))continue
    const b=cellOf(c,2),fit=[]
    for(let x=-1;x<2;x++)for(let y=-1;y<2;y++)for(let z=-1;z<2;z++)for(const e of key.get([b[0]+x,b[1]+y,b[2]+z].join())??[]){
      if(e===c||!(load[e*J+1]>0))continue
      let sum=0,ok=true;for(let k=0;k<at.length&&ok;k++){const i=3*(c*at.length+k),j=3*(e*at.length+k),d=Math.hypot(q[i]-q[j],q[i+1]-q[j+1],q[i+2]-q[j+2]);sum+=d;if(d>most)ok=false}
      if(!ok||sum<near*at.length||sum>far*at.length)continue
      for(const s of ears)for(let j=1;j<J&&ok;j++){const i=3*(c*J+j),g=3*(e*J+j),u=.5*(p[i]+p[g]),v=.5*(p[i+1]+p[g+1]),w=.5*(p[i+2]+p[g+2]);if(u*s.side>40&&v<s.high&&w>s.rear&&w<s.front&&L.bare(u,v,w)<0)ok=false}
      if(ok)fit.push(e)
    }
    const same=L.ribbons?fit.filter(e=>L.ribbons[e]===L.ribbons[c]):[],from=same.length?same:L.ribbons&&L.ribbons.some((r,i)=>r!==i)?[]:fit // within its ribbon, or strands would cross
    if(from.length){out[2*c]=from[Math.floor(dice(c,1)*from.length)];out[2*c+1]=from[Math.floor(dice(c,2)*from.length)]}
  }
  return out
}

// A lock that has grown runs on along its guide where the first dump has nothing of it. A second one, of the hair as laid (its new lengths, still hanging), says where that is.
export function asLaid(L,again,folder){
  const R=open(again,folder);let off=0;for(let c=0;c<L.count;c++)off=Math.max(off,Math.abs(R.cut[c]/L.cut[c]-1))
  if(off>.02)console.log('NOT used, other lengths:',again,off.toFixed(3));else Object.assign(L,L.every===1&&R.whole?{raw:R.whole.place,way:R.whole.way,side:R.whole.side}:{raw:R.raw,way:R.way,side:R.side},{was:L.cut})
  return off
}

export function write(L,file,more=null){
  // A lock that was cut or has grown lies elsewhere along its guide.
  const {count:n,points:J,raw,place,way,side,cut,was}=L,out=new Float32Array(3+n+3*n*J);out.set([n,J,L.every]);out.set(cut,3)
  const read=(f,c,j,a)=>{const x=Math.min(J-1.0001,j*cut[c]/was[c]),k=Math.floor(x),i=3*(c*J+k)+a;return f[i]+(f[i+3]-f[i])*(x-k)}
  for(let q=0;q<n*J;q++){
    const i=3*q,c=Math.floor(q/J),j=q%J,v=f=>[0,1,2].map(a=>read(f,c,j,a)),unit=u=>{const l=Math.hypot(...u)||1;return u.map(x=>x/l)},r=v(raw),d=[0,1,2].map(a=>place[i+a]-r[a]),w=unit(v(way)),s0=v(side),e=s0[0]*w[0]+s0[1]*w[1]+s0[2]*w[2],s=unit(s0.map((x,a)=>x-e*w[a])),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
    out.set([dot(d,w),dot(d,s),dot(d,[w[1]*s[2]-w[2]*s[1],w[2]*s[0]-w[0]*s[2],w[0]*s[1]-w[1]*s[0]])],3+n+i)
  }
  // Then the fine hairs, how many and twelve numbers each, and the lock each hangs in, three numbers.
  // The two others that some of its hairs change over to come last.
  const fine=more??new Float32Array(0),locks=L.locks??new Float32Array(3*n),next=partners(L),parts=[out,Float32Array.of(more?fine.length/12:-1),fine,locks,next],all=new Float32Array(parts.reduce((v,a)=>v+a.length,0));let to=0;for(const a of parts){all.set(a,to);to+=a.length}
  writeFileSync(file,new Uint8Array(all.buffer))
}

// How far behind the outside of its room the hair lies that one sees from a picture's side, and how much of that is a dent: deeper than what lies around it.
export function dents(L,v,{px=4,enough=5,around=26,least=4}={}){
  const c=v.centre.map((q,a)=>1e3*(q-L.middle[a])),t=v.toward,r=v.right,u=v.up,near=v.near/1e3,W=Math.ceil(v.wide*v.cell/px),H=Math.ceil(v.high*v.cell/px),{place:p,points:J,count:n,along,load}=L,deep=roomOf(L)
  const tops=L.tops_??=new Map(),key=v.name+px;let top=tops.get(key)
  if(!top){
    top=new Float32Array(W*H).fill(-999);tops.set(key,top)
    for(let Y=0;Y<H;Y++)for(let X=0;X<W;X++){const sx=v.left+(X+.5)*px,sy=v.top-(Y+.5)*px;for(let d=190;d>-190;d-=4){const k=1-near*d,x=c[0]+sx*k*r[0]+sy*k*u[0]+d*t[0],y=c[1]+sx*k*r[1]+sy*k*u[1]+d*t[1],z=c[2]+sx*k*r[2]+sy*k*u[2]+d*t[2];if(y>12||L.skin(x,y,z)<1)break;if(deep(x,y,z)>3){top[Y*W+X]=d;break}}}
  }
  const bins=new Array(W*H),spot=(x,y,z)=>{const X=x-c[0],Y=y-c[1],Z=z-c[2],d=X*t[0]+Y*t[1]+Z*t[2],k=1/(1-near*d);return [Math.floor(((X*r[0]+Y*r[1]+Z*r[2])*k-v.left)/px),Math.floor((v.top-(X*u[0]+Y*u[1]+Z*u[2])*k)/px),d]}
  for(let k=0;k<n;k++){const i=k*J,h=along[i+J-1]/(J-1),m=Math.max(1,Math.ceil(h/px));for(let j=1;j<J;j++){if(!(load[i+j]>0))continue;const a=3*(i+j-1),b=a+3;for(let s=0;s<m;s++){const f=(s+.5)/m,[X,Y,d]=spot(p[a]*(1-f)+p[b]*f,p[a+1]*(1-f)+p[b+1]*f,p[a+2]*(1-f)+p[b+2]*f);if(X<0||Y<0||X>=W||Y>=H)continue;(bins[Y*W+X]??=[]).push([d,load[i+j]*h/m])}}}
  const seen=new Float32Array(W*H).fill(-999),back=new Float32Array(W*H).fill(-1),outer=new Float32Array(W*H)
  for(let Y=1;Y<H-1;Y++)for(let X=1;X<W-1;X++){
    const o=Y*W+X;if(top[o]<-900)continue
    const all=[];for(let b=-1;b<2;b++)for(let a=-1;a<2;a++){const w=bins[o+b*W+a];if(w)all.push(...w)}
    for(const [d,w] of all)if(d>top[o]-25)outer[o]+=w
    all.sort((a,b)=>b[0]-a[0]);let sum=0;for(const [d,w] of all)if((sum+=w)>enough*(px/3)**2){seen[o]=d;back[o]=Math.max(0,top[o]-d);break}
  }
  // The level around: what a quarter of the places within `around` millimetres do not reach.
  const R=Math.round(around/px),dent=new Float32Array(W*H)
  for(let Y=0;Y<H;Y++)for(let X=0;X<W;X++){const o=Y*W+X;if(back[o]<0)continue;const some=[];for(let b=-R;b<=R;b+=2)for(let a=-R;a<=R;a+=2){if(a*a+b*b>R*R||X+a<0||X+a>=W||Y+b<0||Y+b>=H)continue;const q=back[o+b*W+a];if(q>=0)some.push(q)}
    if(some.length>8){some.sort((a,b)=>a-b);dent[o]=Math.max(0,back[o]-some[some.length>>2]-least)}}
  return {W,H,top,seen,back,dent,outer,spot}
}

for(const k of ['round','fill','layer'])steps[k]=wide(steps[k])

// Each row: a step above and its options. First strokes, outline and length, then how it hangs: ends that would lie flat on the shoulder are taken off, the foremost locks come down before it, and what has
// come furthest lies on top. Only then the locks get their waves, in as many points as a wave needs.
export const usual=[
  ["follow",{"rounds":3}],
  ["roots",{}],
  ["share",{"to":-262}],
  ["ends",{"yes":0.4,"longest":1.75}],
  ["share",{"to":-262}],
  ["ends",{"yes":0.4,"longest":1.75}],
  ["follow",{"rounds":4,"more":2}],
  ["share",{"much":0.6,"to":-262}],
  ["ends",{"yes":0.4,"longest":1.75}],
  ["match",{"rounds":10,"coat":3,"crown":0.28}],
  ["follow",{"rounds":3,"more":2.2}],
  ["ends",{"yes":0.4,"longest":1.75}],
  ["match",{"rounds":10,"coat":3,"crown":0.28}],
  ["comb",{"deep":0.05,"jitter":1.6,"yes":0.8,"crown":[0.55,-4]}],
  ["roots",{}],
  ["follow",{"rounds":2,"reach":45,"more":2.4}],
  ["match",{"rounds":8,"coat":3,"crown":0.28}],
  ["ends",{"yes":0.4,"longest":1.75}],
  ["follow",{"rounds":2,"reach":30,"more":2.4}],
  ["match",{"rounds":6,"rooted":[3,30],"coat":3,"crown":0.28}],
  ["comb",{"deep":0.05,"jitter":1.6,"yes":0.8,"crown":[0.55,-4]}],
  ["match",{"rounds":5,"rooted":[3,30],"coat":3,"crown":0.28}],
  ["level",{}],
  ["fill",{"rounds":60,"most":2}],
  ["roots",{"own":10,"far":45,"back":60,"temple":[24,44,50]}],
  ["round",{"first":2,"wide":7,"clear":4.5}],
  ["rise",{}],
  ["hang",{"sigma":36}],
  ["match",{"rounds":6,"rooted":[3,30],"coat":3,"crown":0.28}],
  ["hang",{"sigma":26}],
  ["front",{"past":60}],
  ["bare",{}],
  ["layer",{}],
  ["finer",{}],
  ["curl",{"open":[1.7,110],"vary":0.5,"flick":[9,45],"much":0.86,"strand":{"wide":6.5,"much":0.62,"from":10,"full":-70},"raise":1.2,"even":0.8,"together":24,"start":[95,45],"soon":[6,50]}],
  ["round",{"first":2,"wide":7,"clear":4.5}],
  ["fill",{"rounds":12}],
  ["bare",{"rounds":6,"spread":14}],
  ["tress",{}],
  ["tidy",{"far":16,"few":0.025}],
  ["loosen",{}]
]

if(process.argv[1]?.endsWith('/lay.mjs')){
  const [,,hung,folder,file,how,again]=process.argv,L=open(hung,folder)
  for(const [k,o] of how?JSON.parse(how):usual){const t=performance.now(),r=steps[k](L,o);console.log(k,JSON.stringify(r),Math.round(performance.now()-t)+' ms')}
  const J=existsSync(folder+'/hair.json')?JSON.parse(readFileSync(folder+'/hair.json')):null
  const fine=J&&!J.rest?.fine?young(L,folder):null
  if(again==='-'){ // the page hangs these locks, and says at our door where they came to lie
    write(L,file,fine);console.log('LAID');const said=readFileSync(0,'utf8').trim()
    if(said){asLaid(L,said,folder);write(L,file,null)} // those that have been turned already stay as they are
  }else{
    if(again&&existsSync(again))asLaid(L,again,folder)
    write(L,file,fine)
  }
}
