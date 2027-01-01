// What a finger takes along it takes through the whole lip. Along the surface the lining lies far from the finger, so by itself it stayed where it was, and skin that was pulled aside or
// pressed in came to lie behind it: a black crescent stood on the upper lip. So every point of the lining goes with the skin that lies in front of it,
// whoever asks which skin a finger reaches; that of the upper lip with the upper one's skin, though the lower one's may be nearer while they touch.
export function under(surface,data){
  if(!surface?.spread)return ()=>{}
  const own=surface.spread,R=surface.position;let behind=null
  const find=()=>{
    const inside=new Set(),lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9];data.vertex.forEach((v,i)=>{if(data.ink[4*i]>0){inside.add(v);for(let c=0;c<3;c++){lo[c]=Math.min(lo[c],R[3*v+c]);hi[c]=Math.max(hi[c],R[3*v+c])}}})
    const line=data.lip_vertex.reduce((a,v)=>a+R[3*v+1],0)/data.lip_vertex.length,known=new Map();data.vertex.forEach((v,i)=>{const u=data.follow[4*i+1],l=data.follow[4*i+2];if(u+l>.004)known.set(v,u>l)})
    const upper=v=>known.get(v)??R[3*v+1]>line
    const CELL=.006,cells=new Map(),key=(x,y,z)=>`${x},${y},${z}`,at=x=>Math.floor(x/CELL)
    for(let v=0;v<surface.count;v++){
      if(inside.has(v)||[0,1,2].some(c=>R[3*v+c]<lo[c]-.03||R[3*v+c]>hi[c]+.03))continue
      const k=key(at(R[3*v]),at(R[3*v+1]),at(R[3*v+2]));(cells.get(k)??cells.set(k,[]).get(k)).push(v)
    }
    behind=new Map()
    for(const w of inside){
      const x=R[3*w],y=R[3*w+1],z=R[3*w+2],a=at(x),b=at(y),c=at(z);let best=1e9,near=-1;const up=upper(w)
      for(let r=0;r<6&&best>((r-1)*CELL)**2;r++)for(let i=-r;i<=r;i++)for(let j=-r;j<=r;j++)for(let k=-r;k<=r;k++){
        if(Math.max(Math.abs(i),Math.abs(j),Math.abs(k))!==r)continue
        for(const v of cells.get(key(a+i,b+j,c+k))??[]){if(upper(v)!==up)continue;const d=(R[3*v]-x)**2+(R[3*v+1]-y)**2+(R[3*v+2]-z)**2;if(d<best){best=d;near=v}}
      }
      if(near>=0)(behind.get(near)??behind.set(near,[]).get(near)).push(w)
    }
  }
  const mine=surface.spread=(hit,reach,each)=>{
    if(!behind)find()
    const later=[],c=own.call(surface,hit,reach,(v,s,direct)=>{each(v,s,direct);for(const w of behind.get(v)??[])later.push([w,s,direct])})
    for(const q of later)each(...q) // after the skin, because the lining may have been reached by itself, round the edge of the lip
    return c
  }
  return ()=>{if(surface.spread===mine)delete surface.spread}
}

// A press can push the skin behind a tooth. In that case reject a ray
// only if it cannot pass between the two bent rims. Project their segments
// along the actual eye ray. The x positions can turn back on themselves in
// three-quarter view, so a binary search on x at an estimated depth cuts
// rectangular holes through the tongue. Deliberately keep ambiguous rays:
// the skin itself resolves them in the depth buffer.
const PRESSED=.55 // share of its thickness that flesh keeps between a finger and the teeth
export const covered=(n,far=.007)=>`
bool mouthCovered(vec3 p){
  vec3 d=mouthEye-p;
  if(d.z<.5*length(d))return false;
  vec2 slope=d.xy/d.z,room=${far}*sqrt(vec2(1.)+slope*slope);
  vec2 u=mouthUpper[0].xy-p.xy-slope*(mouthUpper[0].z-p.z);
  vec2 l=mouthLower[0].xy-p.xy-slope*(mouthLower[0].z-p.z);
  bool top=false,bottom=false;
  for(int i=1;i<${n};i++){
    vec2 a=mouthUpper[i].xy-p.xy-slope*(mouthUpper[i].z-p.z);
    vec2 b=mouthLower[i].xy-p.xy-slope*(mouthLower[i].z-p.z);
    top=top||(min(u.x,a.x)<=room.x&&max(u.x,a.x)>=-room.x&&max(u.y,a.y)>=-room.y);
    bottom=bottom||(min(l.x,b.x)<=room.x&&max(l.x,b.x)>=-room.x&&min(l.y,b.y)<=room.y);
    if(top&&bottom)return false;
    u=a;l=b;
  }
  return true;
}`

// Teeth and gum are hard. The page's finger only bends skin, and when she moves her head while somebody holds her lip, or somebody pulls across the bend of the jaw, that skin went into her
// teeth and they came out through it. So after the finger has had its way, every point about the mouth is put back in front of them, as thick as pressed flesh is there.
export const firm=(lips,skull)=>({ // skull: which bone the head is. Its place is read as the skin reads it: a picture's delay was enough, when pictures come slowly, to push her upper lip out
  uniforms:{mouthHands:{value:0}},
  pars:`uniform float mouthHands;
float mouthReachAt(vec3 p,float row){ // how far teeth and gum reach out from the middle of the mouth, in that direction and at that height
  float a=degrees(atan(p.x-(${lips.axis[0].toFixed(6)}),p.z-(${lips.axis[1].toFixed(6)}))),h=(p.y-(row<.5?${lips.base[0].toFixed(6)}:${lips.base[1].toFixed(6)}))/${lips.stepY.toFixed(6)}-.5;
  if(h<-.5||h>${(lips.heights-.5).toFixed(1)})return 0.;
  vec2 q=vec2(clamp((a+${lips.span.toFixed(1)})/${(2*lips.span/lips.angles).toFixed(6)}-.5,0.,${(lips.angles-1.001).toFixed(3)}),clamp(h,0.,${(lips.heights-1.001).toFixed(3)})),t=fract(q);ivec3 c=ivec3(ivec2(q)+ivec2(0,row<.5?0:${lips.heights}),4);
  return mix(mix(texelFetch(mouthMaps,c,0).r,texelFetch(mouthMaps,c+ivec3(1,0,0),0).r,t.x),mix(texelFetch(mouthMaps,c+ivec3(0,1,0),0).r,texelFetch(mouthMaps,c+ivec3(1,1,0),0).r,t.x),t.y);
}`,
  code:at=>`if(mouthHands>.5){
  float thick_=texelFetch(mouthMaps,ivec3(${at},3),0).w;
  if(thick_>-.5){
    const vec2 mid_=vec2(${lips.axis.map(v=>v.toFixed(6)).join()});mat4 head_=bindMatrixInverse*getBoneMatrix(${skull}.)*bindMatrix;vec3 p_=transpose(mat3(head_))*(transformed-head_[3].xyz),was_=p_;
    for(int k=0;k<2;k++){
      vec2 o_=p_.xz-mid_;float far_=length(o_);vec3 q_=transpose(mouthTurn)*(p_-mouthMove);
      if(far_>.004)p_.xz+=o_/far_*clamp(max(mouthReachAt(p_,0.)-far_,mouthReachAt(q_,1.)-length(q_.xz-mid_))+${PRESSED.toFixed(2)}*thick_,0.,.02);
    }
    transformed+=mat3(head_)*(p_-was_);
  }
}
`})
// Where a finger has taken the lips' edges, for all that asks how far the mouth is open: light, the dark behind it, what one sees of the teeth. Gives back what a finger does to any point.
export function pulled(touch,lips,data,world){
  const {now}=lips,{lip_vertex:id,lip_share:share}=data,N=now[0].length,R=world.elements,p={},d=[0,0,0];let open=0,hole=0,last=0
  const bent=(v,out,w=1)=>{const o=3*v;p[o]=p[o+1]=p[o+2]=0;touch.move(v,p,o);const x=p[o],y=p[o+1],z=p[o+2];delete p[o];delete p[o+1];delete p[o+2];for(let c=0;c<3;c++)out[c]+=w*(R[4*c]*x+R[4*c+1]*y+R[4*c+2]*z)}
  for(let l=0;l<2;l++)for(let i=0;i<N;i++){d.fill(0);for(const k of [0,1])bent(id[2*(l*N+i)+k],d,k?share[l*N+i]:1-share[l*N+i]);const e=now[l][i];e.x+=d[0];e.y+=d[1];e.z+=d[2]}
  for(let i=0;i<N;i++){const d=Math.max(0,now[0][i].y-now[1][i].y-lips.gap0[i]);open=Math.max(open,d);if(i)hole+=.5*(d+last)*Math.abs(now[0][i].x-now[0][i-1].x);last=d}
  lips.open=open;lips.hole=hole;return bent
}
