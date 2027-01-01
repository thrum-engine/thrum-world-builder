// Tendons that stand out under the skin: which are taut now, and how the light sees them. Where they run comes from softbody/cords.py.

const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),ease=(a,b,x)=>{const t=clamp((x-a)/(b-a));return t*t*(3-2*t)},DEG=180/Math.PI
const turn=(q,o,[a,b,c])=>{const x=q[o],y=q[o+1],z=q[o+2],w=q[o+3],i=2*(y*c-z*b),j=2*(z*a-x*c),k=2*(x*b-y*a);return [a+w*i+y*k-z*j,b+w*j+z*i-x*k,c+w*k+x*j-y*i]}
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]

const FINGERS=['Index','Middle','Ring','Pinky']
export class Cords{
  // head: the character's file; bones: where joints are and how they are turned (`Bones`)
  constructor(head,tables,vertices,bones){
    const at=n=>4*head.names.indexOf(n),{muscles}=head
    Object.assign(this,{bones,at,names:head.cords??[],front:head.front,pull:new Float32Array(24),effort:(work,s,k)=>work[muscles.indexOf(k)+(s==='Right'?muscles.length:0)]??0})
    // A byte each: off its middle in 16ths of a half width, from 128, 0 where no cord is near; height in 40ths of a mm, 0 for none; which cord; for a pair, how far each is off the middle.
    const a=this.near=new Uint8Array(4*vertices),byte=x=>Math.round(clamp(x,0,255))
    tables.cord_vertex?.forEach((v,i)=>{a[4*v]=byte(Math.max(-127,16*tables.cord_off[i])+128);a[4*v+1]=byte(40*tables.cord_high[i]);a[4*v+2]=tables.cord_which[i];a[4*v+3]=byte(16*tables.cord_gap[i])})
    const foot=s=>this.bend(head.given,s+'Leg',s+'Foot',s+'ToeBase',3)
    this.foot={Left:foot('Left'),Right:foot('Right')} // resting angle between shin and foot
  }
  // Degrees between the bone from a to b and the one from b to c.
  bend(P,a,b,c,rows){
    const p=rows?P.flat():P,k=rows?this.at(a)*3/4:this.at(a),l=rows?this.at(b)*3/4:this.at(b),m=rows?this.at(c)*3/4:this.at(c)
    const u=[p[l]-p[k],p[l+1]-p[k+1],p[l+2]-p[k+2]],v=[p[m]-p[l],p[m+1]-p[l+1],p[m+2]-p[l+2]]
    return Math.acos(clamp(dot(u,v)/Math.hypot(...u)/Math.hypot(...v),-1))*DEG
  }
  step(work){
    const {bones:{place:P,turn:Q},at,pull,names}=this
    // The head against the chest: a tendon stands out on the side the face turns away from.
    const c=at('Spine2'),h=at('Head'),f=turn(Q,h,[0,0,1]),back=[-Q[c],-Q[c+1],-Q[c+2],Q[c+3]],g=turn(back,0,f),yaw=Math.atan2(g[0],g[2])*DEG
    for(let i=0;i<names.length;i++){
      const s=names[i].startsWith('Left')?'Left':'Right',k=names[i].slice(s.length),e=m=>this.effort(work,s,m)
      let v=0
      if(k==='Neck')v=.4+.75*ease(8,55,s==='Left'?-yaw:yaw)+.5*e('NeckSide')
      else if(k.startsWith('Knee')){const b=this.bend(P,s+'UpLeg',s+'Leg',s+'Foot');v=ease(20,70,b)*ease(128,100,b)*(.4+.6*clamp(3*e('Hamstrings')))}
      else if(k==='Elbow'){const b=this.bend(P,s+'Arm',s+'ForeArm',s+'Hand');v=ease(30,75,b)*ease(135,105,b)*(.3+.7*clamp(3*e('Biceps')))}
      else if(k.startsWith('Wrist')){
        const hand=turn(Q,at(s+'Hand'),this.front[s+'Hand']),along=['HandMiddle1'].map(n=>{const a=at(s+'Hand'),b=at(s+n);return [P[b]-P[a],P[b+1]-P[a+1],P[b+2]-P[a+2]]})[0]
        const l=Math.hypot(...along),a=at(s+'ForeArm'),b=at(s+'Hand'),low=[P[b]-P[a],P[b+1]-P[a+1],P[b+2]-P[a+2]],ll=Math.hypot(...low)
        const into=Math.asin(clamp(-dot(low,hand)/ll,-1))*DEG,fist=this.bend(P,s+'HandMiddle1',s+'HandMiddle2',s+'HandMiddle3')
        v=l>0?clamp(.15+Math.max(ease(35,85,fist),ease(12,45,into))+e('Flexors')):0
      }
      else if(FINGERS.includes(k)){ // stretched fingers and a bent back hand; not in a fist, where they lie flat over the knuckles
        const a=at(s+'Hand'),b=at(`${s}Hand${k}1`),c=at(`${s}Hand${k}2`),hand=turn(Q,a,this.front[s+'Hand']),v1=[P[c]-P[b],P[c+1]-P[b+1],P[c+2]-P[b+2]],up=-Math.asin(clamp(dot(v1,hand)/Math.hypot(...v1),-1))*DEG
        const fa=at(s+'ForeArm'),low=[P[a]-P[fa],P[a+1]-P[fa+1],P[a+2]-P[fa+2]],back=Math.asin(clamp(dot(low,hand)/Math.hypot(...low),-1))*DEG
        v=.12+.75*ease(-22,8,up)+.35*ease(8,45,back)*ease(-60,-20,up)
      }
      else if(k==='Heel')v=.35+.8*clamp(1.6*e('Calf'))
      else if(k==='Ankle')v=clamp(.15+ease(4,24,this.foot[s]-this.bend(P,s+'Leg',s+'Foot',s+'ToeBase'))+1.5*e('Shin'))
      pull[i]=clamp(v,0,1.2)
    }
    return pull
  }
}

// In the vertex shader: hands the fragment shader how far off the middle it is, in half widths, and how tall the cord stands there, in mm,
// and how far apart a pair is.
export const CORD_PARS=`
#ifdef STAGE_LIT
uniform float softPull[24];varying vec3 vCord;
#endif`
export const CORD_CODE=`
#ifdef STAGE_LIT
vCord=softOn>.5&&softByte.x>0.?vec3((softByte.x-128.)/16.,softByte.y/40.*softPull[int(softByte.z+.5)],softByte.w/16.):vec3(0.);
#endif`
// In the fragment shader: a rounded ridge with a shallow hollow on either side, as a tilt of the light. Too narrow for the body's own points.
export const CORD_LIGHT=`
varying vec3 vCord;
float softRidge(float d){return exp(-1.4*d*d)-.4*exp(-1.6*(d-1.8)*(d-1.8));}
vec3 softCords(vec3 n,vec3 p){
  float h=.001*vCord.y*softRidge(abs(abs(vCord.x)-vCord.z));
  vec3 sx=dFdx(p),sy=dFdy(p),r1=cross(sy,n),r2=cross(n,sx);float det=dot(sx,r1);
  vec3 t=sign(det)*(dFdx(h)*r1+dFdy(h)*r2),o=abs(det)*n-t;
  return dot(o,o)>1e-24?normalize(o):n;
}`
