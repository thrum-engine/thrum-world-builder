// Specks and bits of down that ride the air, so the wind can be seen. Nothing is drawn in calm air.

const BOX=[[-1.25,1.25],[.05,2.15],[-.85,1.05]]

export class Motes{
  constructor({T,scene,wind,tier}){
    const n=this.n=tier==='phone'?90:240
    Object.assign(this,{wind,p:new Float32Array(3*n),v:new Float32Array(3*n),life:new Float32Array(n),a:new T.Vector3(),w:new T.Vector3(),shown:0})
    const g=new T.InstancedBufferGeometry()
    g.setAttribute('position',new T.Float32BufferAttribute([-1,-1,0,1,-1,0,1,1,0,-1,1,0],3));g.setIndex([0,1,2,0,2,3])
    this.at=new T.InstancedBufferAttribute(new Float32Array(4*n),4).setUsage(T.DynamicDrawUsage)
    this.way=new T.InstancedBufferAttribute(new Float32Array(4*n),4).setUsage(T.DynamicDrawUsage)
    g.setAttribute('moteAt',this.at);g.setAttribute('moteWay',this.way)
    const m=new T.ShaderMaterial({transparent:true,depthWrite:false,blending:T.AdditiveBlending,uniforms:{strength:{value:0}},vertexShader:`
attribute vec4 moteAt,moteWay;varying vec2 at;varying float glow,long_;
void main(){
  vec4 c=modelViewMatrix*vec4(moteAt.xyz,1.);vec2 v=(modelViewMatrix*vec4(moteWay.xyz,0.)).xy;
  // Drawn out along its path, as far as it travels while a shutter is open.
  float r=moteAt.w,l=min(length(v)*.0045,.028),k=1.+l/r;vec2 u=l>1e-6?normalize(v):vec2(1.,0.);
  at=position.xy*vec2(k,1.);long_=k-1.;glow=moteWay.w/pow(k,.35)*smoothstep(.12,.45,-c.z);
  c.xy+=u*position.x*r*k+vec2(-u.y,u.x)*position.y*r;
  gl_Position=projectionMatrix*c;
}`,fragmentShader:`
varying vec2 at;varying float glow,long_;uniform float strength;
void main(){float d=length(vec2(max(abs(at.x)-long_,0.),at.y)),a=smoothstep(1.,.1,d)*mix(1.,smoothstep(long_+1.,0.,abs(at.x)),min(long_,1.));gl_FragColor=vec4(vec3(1.,.95,.88)*a*glow*strength,1.);}`})
    this.mesh=new T.Mesh(g,m)
    Object.assign(this.mesh,{frustumCulled:false,renderOrder:7,visible:false})
    this.mesh.userData.stage=true
    scene.add(this.mesh)
    for(let i=0;i<n;i++)this.birth(i,true)
  }

  birth(i,anywhere){
    const {p,wind:{uniforms:u}}=this,o=3*i,M=u.windMean.value,J=u.windJet.value,A=u.windAim.value,rnd=(a,b)=>a+(b-a)*Math.random()
    this.life[i]=1.5+4*Math.random()
    if(J.w>3&&Math.random()<.4){ // close to the dryer's mouth
      const s=.02+.12*Math.random(),r=.05
      p[o]=J.x+A.x*s+rnd(-r,r);p[o+1]=J.y+A.y*s+rnd(-r,r);p[o+2]=J.z+A.z*s+rnd(-r,r);this.life[i]=.25+.6*Math.random()
    }else{
      BOX.forEach(([a,b],d)=>{p[o+d]=rnd(a,b)})
      if(!anywhere){ // come in on the side the wind blows from
        const x=Math.abs(M.x)>Math.abs(M.z)?0:2,v=x?M.z:M.x
        p[o+x]=v>0?BOX[x][0]:BOX[x][1]
      }
    }
    this.v.fill(0,o,o+3)
  }

  step(dt,t){
    const {wind,p,v,a,w,at,way,mesh,n}=this,u=wind.uniforms,want=Math.min(1,Math.max(wind.mean/2.2,u.windJet.value.w/9))
    this.shown+=(want-this.shown)*(1-Math.exp(-dt/.35))
    mesh.visible=this.shown>.01
    if(!mesh.visible)return
    mesh.material.uniforms.strength.value=.5*this.shown
    for(let i=0;i<n;i++){
      const o=3*i
      this.life[i]-=dt
      if(this.life[i]<0||p[o]<BOX[0][0]||p[o]>BOX[0][1]||p[o+1]<.02||p[o+1]>BOX[1][1]||p[o+2]<BOX[2][0]||p[o+2]>BOX[2][1])this.birth(i,Math.random()<.35)
      wind.at(a.set(p[o],p[o+1],p[o+2]),w)
      const k=1-Math.exp(-dt/(.03+.05*(i%7)/7)) // some are heavier than others
      v[o]+=(w.x-v[o])*k;v[o+1]+=(w.y-.06-v[o+1])*k;v[o+2]+=(w.z-v[o+2])*k
      p[o]+=v[o]*dt;p[o+1]+=v[o+1]*dt;p[o+2]+=v[o+2]*dt
      const q=4*i,down=i%9===0
      at.array.set([p[o],p[o+1],p[o+2],down?.0017:.0007+.0005*(i%5)/5],q)
      way.array.set([v[o],v[o+1],v[o+2],Math.min(1,this.life[i]*3)*(down?.55:.8)],q)
    }
    at.needsUpdate=way.needsUpdate=true
  }

  warm(){this.mesh.visible=true}

  dispose(){this.mesh.geometry.dispose();this.mesh.material.dispose()}
}
