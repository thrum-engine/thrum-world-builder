// One field of air for hair, cloth, water and skin. Metres and metres a second.
// The formula is written twice, once here and once as GLSL. play.checkWind() in the page's console measures how far the two are apart.
// Calm is exactly zero, so whoever reads it can skip their work.

const DUCT=.045,OPEN=.17 // mouth of the dryer, and how fast a free round jet widens with distance
export const FULL=9 // metres a second at the top of the slider: a stiff breeze

const glsl=`
uniform vec3 windMean;uniform vec3 windGone;uniform vec4 windJet;uniform vec3 windAim;uniform vec4 windHit;uniform vec4 windBalls[3];
vec3 windAt(vec3 p){
  vec3 v=vec3(0.);
  float U=length(windMean);
  if(U>0.){
    // Gusts are carried along by the wind itself.
    vec3 d=windMean/U,q=p-windGone;float s=dot(q,d);
    v=windMean*(1.+.3*sin(2.1*s+.8*q.y)+.2*sin(5.3*s-1.7*q.x+1.1*q.z));
    v+=U*.2*vec3(sin(6.1*q.y+2.3*q.z+1.7),sin(5.2*q.z+3.1*q.x+.4),sin(6.7*q.x+2.9*q.y+4.2));
  }
  if(windJet.w>0.){
    vec3 r=p-windJet.xyz;float x=dot(r,windAim),b=max(${DUCT/2},${OPEN}*x);
    vec3 across=r-windAim*x;
    float c=windJet.w*min(1.,${6*DUCT}/max(x,1e-3))*smoothstep(-.012,.004,x);
    v+=windAim*c*exp2(-dot(across,across)/(b*b));
    // Where the jet meets the body the air has nowhere to go but outward along the skin.
    if(windHit.w>0.){
      vec3 h=p-windHit.xyz;float up=dot(h,windAim),w=max(${DUCT/2},${OPEN}*length(windHit.xyz-windJet.xyz));
      vec3 o=h-windAim*up;float l=length(o),k=l/w;
      if(l>1e-4)v+=o/l*windHit.w*1.36*k/(1.+k*k)*exp(-up*up/(w*w*2.5));
    }
  }
  // Air bends around a ball as an ideal fluid does, then leaves a calm behind it.
  for(int i=0;i<3;i++){
    vec4 B=windBalls[i];vec3 r=p-B.xyz;float l=length(r),R=B.w,V=length(v);
    if(R<=0.||l>4.*R||V<1e-4||l<1e-5)continue;
    vec3 n=r/l,e=v/V;float k=min(1.,R/l);k=k*k*k;
    float m=dot(r,e)/R,side=length(r-e*dot(r,e))/R;
    v+=k*(.5*v-1.5*dot(v,n)*n);
    v*=1.-.8*smoothstep(.1,1.1,m)*exp(-1.4*side*side)*exp(-.45*max(0.,m-1.1));
  }
  return v;
}`

const step=(a,b,x)=>{const t=Math.min(1,Math.max(0,(x-a)/(b-a)));return t*t*(3-2*t)}

export class Wind{
  constructor(T){
    this.level=0       // the room, 0..1
    this.heading=-60   // where the breeze comes from, degrees round from the front, positive to the character's left
    this.jet={on:0,speed:0}
    this.glsl=glsl
    this.uniforms={windMean:{value:new T.Vector3()},windGone:{value:new T.Vector3()},windJet:{value:new T.Vector4()},windAim:{value:new T.Vector3(0,0,-1)},
      windHit:{value:new T.Vector4()},windBalls:{value:[0,1,2].map(()=>new T.Vector4())}}
    this.mean=0
  }

  // Point the dryer: from and along are world vectors, reach the distance to whatever it hits, or 0.
  blow(from,along,speed,reach=0){
    const u=this.uniforms
    u.windJet.value.set(from.x,from.y,from.z,u.windJet.value.w)
    u.windAim.value.copy(along)
    this.jet.speed=speed
    this.reach=reach
  }

  step(dt,t){
    const u=this.uniforms,noise=Math.sin(.31*t)*.5+Math.sin(.83*t+1.3)*.3+Math.sin(1.97*t+.4)*.2
    // Lulls and gusts; the breeze takes about a second to rise or fall.
    const want=this.level*FULL*(1+.45*noise)
    this.mean+=(want-this.mean)*(1-Math.exp(-dt/.9))
    if(!this.level&&this.mean<.02){this.mean=0;u.windGone.value.set(0,0,0)} // starts again from nothing, so the numbers never grow large
    const a=this.heading*Math.PI/180+.18*Math.sin(.21*t)
    u.windMean.value.set(-Math.sin(a),.04*Math.sin(.6*t),-Math.cos(a)).multiplyScalar(this.mean)
    u.windGone.value.addScaledVector(u.windMean.value,dt)
    const jet=u.windJet.value,w=this.jet.speed,rise=w>jet.w?.12:.25
    jet.w+=(w-jet.w)*(1-Math.exp(-dt/rise))
    if(!w&&jet.w<.05)jet.w=0
    const hit=u.windHit.value
    if(this.reach>0&&jet.w>0){
      const c=jet.w*Math.min(1,6*DUCT/this.reach)
      hit.set(jet.x,jet.y,jet.z,c)
      hit.x+=u.windAim.value.x*this.reach;hit.y+=u.windAim.value.y*this.reach;hit.z+=u.windAim.value.z*this.reach
    }else hit.w=0
    this.calm=this.mean===0&&jet.w===0
  }

  // What stands in the way: up to three balls as [x, y, z, radius].
  shelter(balls){this.uniforms.windBalls.value.forEach((v,i)=>{const b=balls[i];b?v.set(b[0],b[1],b[2],b[3]):v.set(0,0,0,0)})}

  at(p,out){
    const u=this.uniforms,M=u.windMean.value,G=u.windGone.value,J=u.windJet.value,A=u.windAim.value,H=u.windHit.value
    let x=0,y=0,z=0
    const U=Math.hypot(M.x,M.y,M.z)
    if(U>0){
      const qx=p.x-G.x,qy=p.y-G.y,qz=p.z-G.z,s=(qx*M.x+qy*M.y+qz*M.z)/U
      const g=1+.3*Math.sin(2.1*s+.8*qy)+.2*Math.sin(5.3*s-1.7*qx+1.1*qz)
      x=M.x*g+U*.2*Math.sin(6.1*qy+2.3*qz+1.7)
      y=M.y*g+U*.2*Math.sin(5.2*qz+3.1*qx+.4)
      z=M.z*g+U*.2*Math.sin(6.7*qx+2.9*qy+4.2)
    }
    if(J.w>0){
      const rx=p.x-J.x,ry=p.y-J.y,rz=p.z-J.z,d=rx*A.x+ry*A.y+rz*A.z,b=Math.max(DUCT/2,OPEN*d)
      const ax=rx-A.x*d,ay=ry-A.y*d,az=rz-A.z*d
      const c=J.w*Math.min(1,6*DUCT/Math.max(d,1e-3))*step(-.012,.004,d)*2**(-(ax*ax+ay*ay+az*az)/(b*b))
      x+=A.x*c;y+=A.y*c;z+=A.z*c
      if(H.w>0){
        const hx=p.x-H.x,hy=p.y-H.y,hz=p.z-H.z,up=hx*A.x+hy*A.y+hz*A.z,w=Math.max(DUCT/2,OPEN*Math.hypot(H.x-J.x,H.y-J.y,H.z-J.z))
        const ox=hx-A.x*up,oy=hy-A.y*up,oz=hz-A.z*up,l=Math.hypot(ox,oy,oz),k=l/w
        if(l>1e-4){const f=H.w*1.36*k/(1+k*k)*Math.exp(-up*up/(w*w*2.5))/l;x+=ox*f;y+=oy*f;z+=oz*f}
      }
    }
    for(const B of u.windBalls.value){
      const rx=p.x-B.x,ry=p.y-B.y,rz=p.z-B.z,l=Math.hypot(rx,ry,rz),R=B.w,V=Math.hypot(x,y,z)
      if(R<=0||l>4*R||V<1e-4||l<1e-5)continue
      const nx=rx/l,ny=ry/l,nz=rz/l,k=Math.min(1,R/l)**3,along=(rx*x+ry*y+rz*z)/V,m=along/R
      const side=Math.hypot(rx-x/V*along,ry-y/V*along,rz-z/V*along)/R,vn=x*nx+y*ny+z*nz
      const calm=1-.8*step(.1,1.1,m)*Math.exp(-1.4*side*side)*Math.exp(-.45*Math.max(0,m-1.1))
      x=(x+k*(.5*x-1.5*vn*nx))*calm;y=(y+k*(.5*y-1.5*vn*ny))*calm;z=(z+k*(.5*z-1.5*vn*nz))*calm
    }
    return out.set(x,y,z)
  }
}

// The largest difference, in metres a second, between what the graphics card and this file say at 4,096 places around the character.
export function compare(T,renderer,wind){
  const side=64,n=side*side,P=new Float32Array(4*n),got=new Float32Array(4*n),a=new T.Vector3(),w=new T.Vector3()
  for(let i=0;i<n;i++)P.set([(Math.random()-.5)*1.6,Math.random()*2,(Math.random()-.5)*1.6,1],4*i)
  const places=new T.DataTexture(P,side,side,T.RGBAFormat,T.FloatType),target=new T.WebGLRenderTarget(side,side,{type:T.FloatType,depthBuffer:false})
  places.needsUpdate=true
  const material=new T.ShaderMaterial({uniforms:{...wind.uniforms,places:{value:places}},vertexShader:'void main(){gl_Position=vec4(position.xy,0.,1.);}',
    fragmentShader:wind.glsl+'\nuniform sampler2D places;void main(){gl_FragColor=vec4(windAt(texelFetch(places,ivec2(gl_FragCoord.xy),0).xyz),1.);}'})
  const page=new T.Mesh(new T.PlaneGeometry(2,2),material),was=renderer.getRenderTarget()
  page.frustumCulled=false
  renderer.setRenderTarget(target);renderer.render(page,new T.OrthographicCamera(-1,1,1,-1,0,1));renderer.readRenderTargetPixels(target,0,0,side,side,got);renderer.setRenderTarget(was)
  let worst=0,fastest=0
  for(let i=0;i<n;i++){wind.at(a.fromArray(P,4*i),w);worst=Math.max(worst,Math.hypot(got[4*i]-w.x,got[4*i+1]-w.y,got[4*i+2]-w.z));fastest=Math.max(fastest,w.length())}
  for(const o of [places,target,material,page.geometry])o.dispose()
  return {worst,fastest}
}
