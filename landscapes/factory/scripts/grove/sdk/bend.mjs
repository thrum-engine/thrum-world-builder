// Conservative horizontal motion of a Thrum wood at a specified gust.
// The simulator can change independently. Keep these constants in sync
// with wood/stand.rs (lean) and wood/bend.wgsl (flutter and contact).
// This is an envelope over phase, not a sampled animation or a guarantee
// about unmodelled forces, locomotion, weather gusts above the request, etc.
// The contact limit includes the existing lean. A frond can fold farther
// than its stem bends, even in a light breeze. Allow for leaf shake too.
export function windAllowance(metresPerSecond,tall,stem=1.44,flutter=1,bendAway=false){
  if(metresPerSecond<.05)metresPerSecond=0
  const p=metresPerSecond**2
  const lean=.13*p/(p+19**2)*Math.hypot(1.34,.17)
  const shake=.004*Math.SQRT2*metresPerSecond/(metresPerSecond+9)
  const sweep=bendAway&&stem>0?.62:0
  return Math.max(0,tall)*(Math.max(lean*stem,sweep)+shake*flutter)
}

const branchPhase=(x,y,z,h)=>(.71*x+1.13*z)/Math.max(.05,Math.hypot(x,z))+2.2*y/h
const leafPhase=(x,y,z,offset)=>.61*x+.83*y+.47*z+offset

// Integer cycles make the 64 second sample repeat. A tiny change in
// exported height can change a whole cycle for only some neighbours.
export const defaultPhase=243/1024
export function swayCycles(tall,own=defaultPhase){
  const swing=64/(1.1+.19*tall)*(.88+.24*own)
  return [swing,1.7*swing,.83*swing].map(Math.round)
}

// Two vec4 uniforms per plant. Update once per frame, outside the vertex
// loop. The angle is in local radians from +X towards +Z. The branch and
// leaf phases stay with the model when the direction of the wind changes.
export function windFrame(tall,speed,seconds,own=defaultPhase,angle=0,out=new Float32Array(8)){
  if(!(tall>0&&Number.isFinite(tall)&&speed>=0&&Number.isFinite(speed+seconds+own+angle)&&out.length>=8))
    throw new RangeError('Choose a positive height, finite wind, time, phase and angle, and eight output values')
  const beat=seconds/64-Math.floor(seconds/64)
  const sine=(turns,offset)=>Math.sin(Math.PI*2*(beat*turns+offset))
  const [swing,harmonic,cross]=swayCycles(tall,own)
  const strength=speed<.05?0:speed**2
  const lean=.13*tall*strength/(strength+19**2)
  const dx=lean*(1+.24*sine(swing,own)+.1*sine(harmonic,3.1*own))
  const dz=.17*lean*sine(cross,5.3*own)
  const dy=-.66*(dx*dx+dz*dz)/tall
  const c=Math.cos(angle),s=Math.sin(angle)
  out[0]=dx*c-dz*s
  out[1]=dy
  out[2]=dz*c+dx*s
  out[3]=speed<.05?0:tall*speed/(speed+9)
  out[4]=tall
  out[5]=own
  out[6]=beat
  out[7]=0
  return out
}

// CPU reference for a painted plant at unit scale facing +Z. Sample the
// original positions each time, never a previously bent copy. Authoring
// tests can supply a different phase to look at neighbours side by side.
export function windSample(tall,speed,seconds,own=defaultPhase,angle=0){
  const [dx,dy,dz,force,,,beat]=windFrame(tall,speed,seconds,own,angle,new Array(8))
  const sine=(turns,offset)=>Math.sin(Math.PI*2*(beat*turns+offset))
  return function displacement(p,w,i,out){
    const j=i*4,k=i*3,bend=w[j]/255
    let nod=0,shake=0
    if(force&&(w[j+1]||w[j+2])){
      const x=p[k],y=p[k+1],z=p[k+2]
      const round=branchPhase(x,y,z,tall)+own
      nod=.013*force*w[j+1]/255*(sine(61,round)+.5*sine(97,1.7*round+.3))
      shake=.004*force*w[j+2]/255*sine(173,leafPhase(x,y,z,w[j+3]/255)+own)
    }
    out[0]=dx*bend+shake
    out[1]=dy*bend*Math.sqrt(bend)+nod
    out[2]=dz*bend-shake
    return out
  }
}

// WebGL vertex helper for the same pose. Paint is normalized _WIND.
// Use the original local position in both the colour and shadow passes.
export const windGLSL=`
vec3 groveBend(vec3 p, vec4 paint, vec4 top, vec4 cycle) {
  vec3 lean=top.xyz*paint.x;
  lean.y*=sqrt(paint.x);
  if (top.w<=0.0 || (paint.y==0.0 && paint.z==0.0)) return p+lean;
  float phase=dot(p.xz,vec2(.71,1.13))/max(.05,length(p.xz))+2.2*p.y/cycle.x+cycle.y;
  float leaf=dot(p,vec3(.61,.83,.47))+paint.w+cycle.y;
  vec3 wave=sin(6.28318530718*fract(cycle.z*vec3(61.,97.,173.)+vec3(phase,1.7*phase+.3,leaf)));
  float nod=.013*paint.y*(wave.x+.5*wave.y);
  float shake=.004*paint.z*wave.z;
  return p+lean+top.w*vec3(shake,nod,-shake);
}
`
