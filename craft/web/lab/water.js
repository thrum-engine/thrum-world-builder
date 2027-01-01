// Water: drops that fly, land, cling, run, meet and drip, and a map of where the skin is wet that hair and cloth can read too.
//
// Drops move on the CPU, on the real triangles, so they cross texture seams and follow a moving body. Volumes are in cubic millimetres.
// On skin a drop is a cap with a contact angle of 65 degrees (Baier 1978); it lets go when its weight along the slope beats the pull of its
// rim (Furmidge 1962) and then runs at a speed that grows with its surplus (Podgorski 2001). A wet path holds it less than a dry one.

const HOLD=.35,CAP=1.136,TENSION=.072 // rim's grip, volume of a cap over its radius cubed, newtons a metre
const rim=v=>Math.cbrt(v/CAP) // radius of the wetted circle, mm
const bond=(g,v)=>.01389*g*Math.cbrt(v)**2 // weight against surface tension
const LONGEST=2.2 // milliseconds for finding out which drops have landed, each time that is done
const FULL=55 // the largest drop skin carries, before it is a stream
const DRY=bond(9.81,(138*HOLD/9.81)**1.5),WET=DRY*.3

const quad=T=>{const g=new T.InstancedBufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute([-1,-1,0,1,-1,0,1,1,0,-1,1,0],3));g.setIndex([0,1,2,0,2,3]);return g}

// A picture of wetness: x is how damp, y is water standing on top (1 is about a third of a millimetre), z is how fast it runs.
class WetMap{
  constructor({T,renderer},size,most){
    Object.assign(this,{T,renderer,size,most,count:0,wait:0,wetUntil:-1})
    const make=()=>new T.WebGLRenderTarget(size,size,{type:T.HalfFloatType,format:T.RGBAFormat,depthBuffer:false,generateMipmaps:false,minFilter:T.LinearFilter,magFilter:T.LinearFilter})
    this.a=make();this.b=make()
    this.camera=new T.OrthographicCamera(-1,1,1,-1,0,1)
    this.value={value:this.a.texture}
    const flat='attribute vec3 position;varying vec2 p;void main(){p=position.xy*.5+.5;gl_Position=vec4(position.xy,0.,1.);}'
    this.old=new T.RawShaderMaterial({depthTest:false,depthWrite:false,blending:T.NoBlending,uniforms:{map:{value:null},dt:{value:0},px:{value:1/size},rate:{value:1}},vertexShader:flat,fragmentShader:`
precision highp float;varying vec2 p;uniform sampler2D map;uniform float dt,px,rate;
void main(){
  vec4 w=texture2D(map,p);
  // The film evens out and drains, thick water much faster than thin (its speed goes with the square of its depth); what is left dries slowly.
  vec2 around=(texture2D(map,p+vec2(px,0.)).yz+texture2D(map,p-vec2(px,0.)).yz+texture2D(map,p+vec2(0.,px)).yz+texture2D(map,p-vec2(0.,px)).yz)*.25;
  float film=mix(w.y,around.x,min(.5,dt*1.4)),runs=mix(w.z,around.y,min(.5,dt*4.))*exp(-dt*rate/.22);
  film=max(0.,film-dt*rate*(film*film*film*2.6+film/8.+.010));
  float damp=max(w.x*exp(-dt*rate/42.)-dt*rate*.002,smoothstep(0.,.12,film));
  gl_FragColor=vec4(max(damp,0.),film,runs,1.);
}`})
    const g=quad(T)
    this.spots=new Float32Array(most*4);this.turns=new Float32Array(most*4);this.sizes=new Float32Array(most*4)
    this.buffers=[['spot',this.spots,4],['turn',this.turns,4],['shape',this.sizes,4]].map(([n,a,k])=>{const b=new T.InstancedBufferAttribute(a,k).setUsage(T.DynamicDrawUsage);g.setAttribute(n,b);return b})
    // Each mark is a capsule in millimetres on the skin, laid into the picture by the local slope of the texture layout.
    const shader={depthTest:false,depthWrite:false,transparent:true,side:T.DoubleSide,vertexShader:`
attribute vec3 position;attribute vec4 spot,turn,shape;varying vec2 at;varying vec4 s;varying float len,runs;
void main(){at=position.xy*vec2(shape.x+shape.y,shape.x);s=vec4(shape.x,spot.zw,shape.z);len=shape.y;runs=shape.w;
  vec2 uv=spot.xy+turn.xy*at.x+turn.zw*at.y;gl_Position=vec4(uv*2.-1.,0.,1.);}`}
    this.wet=new T.RawShaderMaterial({...shader,blending:T.CustomBlending,blendEquation:T.MaxEquation,blendSrc:T.OneFactor,blendDst:T.OneFactor,fragmentShader:`
precision highp float;varying vec2 at;varying vec4 s;varying float len,runs;
void main(){vec2 q=vec2(max(0.,abs(at.x)-len),at.y)/s.x;float d=dot(q,q);if(d>=1.)discard;
  float k=1.-d,film=s.y*mix(k*k,min(1.,k*2.2),s.w);gl_FragColor=vec4(s.z*smoothstep(0.,.35,k),film,runs*smoothstep(0.,.5,k),1.);}`})
    this.dry=new T.RawShaderMaterial({...shader,blending:T.CustomBlending,blendEquation:T.AddEquation,blendSrc:T.ZeroFactor,blendDst:T.SrcColorFactor,fragmentShader:`
precision highp float;varying vec2 at;varying vec4 s;varying float len,runs;
void main(){float d=dot(at,at)/(s.x*s.x);if(d>=1.)discard;float k=1.-s.y*(1.-d)*(1.-d);gl_FragColor=vec4(mix(1.,k,.5),k,1.,1.);}`})
    this.marks=new T.Mesh(g,this.wet);this.marks.frustumCulled=false
    const full=new T.PlaneGeometry(2,2);this.page=new T.Mesh(full,this.old);this.page.frustumCulled=false
    this.clear()
  }

  // shape: radius and half length in metres, how square the edge is, how fast it runs
  mark(u,v,m,radius,half,film,damp,flat=0,runs=0){
    if(this.count>=this.most)return
    const i=this.count++
    this.spots.set([u,v,film,damp],4*i);this.turns.set(m,4*i);this.sizes.set([radius,half,flat,runs],4*i)
  }

  into(target,mesh,clear){
    const r=this.renderer,was=r.getRenderTarget(),auto=r.autoClear
    r.autoClear=false;r.setRenderTarget(target);if(clear)r.clear(true,false,false);if(mesh)r.render(mesh,this.camera);r.setRenderTarget(was);r.autoClear=auto
  }
  clear(){const c=new this.T.Color(),a=this.renderer.getClearAlpha();this.renderer.getClearColor(c);this.renderer.setClearColor(0,0);this.into(this.a,null,true);this.into(this.b,null,true);this.renderer.setClearColor(c,a);this.wetUntil=-1}

  flush(material=this.wet){
    if(!this.count)return
    for(const b of this.buffers){b.clearUpdateRanges();b.addUpdateRange(0,this.count*b.itemSize);b.needsUpdate=true}
    this.marks.geometry.instanceCount=this.count
    this.marks.material=material
    this.into(this.a,this.marks)
    this.count=0
  }

  step(dt,t,rate){
    if(this.count)this.wetUntil=t+150
    if(t>this.wetUntil)return
    this.wait+=dt*rate
    // Drying is slow, so a third of the frames is plenty.
    if(this.wait>.05){
      this.old.uniforms.map.value=this.a.texture;this.old.uniforms.dt.value=Math.min(this.wait,.6);this.old.uniforms.rate.value=1
      this.into(this.b,this.page);[this.a,this.b]=[this.b,this.a];this.value.value=this.a.texture;this.wait=0
    }
    this.flush()
  }
  dispose(){for(const o of [this.a,this.b,this.old,this.wet,this.dry,this.marks.geometry,this.page.geometry])o.dispose()}
}

export class Water{
  constructor(stage){
    const {T,tier}=stage
    this.stage=stage
    this.phone=tier==='phone'
    this.map=new WetMap(stage,this.phone?1024:2048,this.phone?900:2600)
    this.pool=new WetMap(stage,this.phone?256:512,300)
    this.uniforms={wetMap:this.map.value,wetOn:{value:0},wetTime:{value:0}}
    this.glsl='uniform sampler2D wetMap;vec2 wetAt(vec2 bodyUv){return texture2D(wetMap,bodyUv).xy;}'
    this.hits=[]
    this.spent={}
    this.tests=[]
    // How wet, roughly, on the CPU: value and when it was written. It dries by itself.
    this.rough=new Float32Array(2*256*256)
    this.flux=new Float32Array(2*256*256) // mm³ that came past lately, and when: tells a stream from single drops
    const fly=this.phone?300:1100,cling=this.phone?320:1000
    this.air={n:0,most:fly,p:new Float32Array(3*fly),v:new Float32Array(3*fly),size:new Float32Array(fly),age:new Float32Array(fly),from:new Float32Array(3*fly),wait:new Uint8Array(fly)}
    this.beads=[]
    this.mostBeads=cling
    this.rate=1
    this.pouring=null
    this.a=new T.Vector3();this.b=new T.Vector3();this.c=new T.Vector3();this.w=new T.Vector3()
    this.paint()
    this.models()
  }

  // ---- what others read
  at(uv){const x=Math.floor(uv.x*256),y=Math.floor(uv.y*256);if(x<0||y<0||x>255||y>255)return 0;const i=2*(256*y+x);return this.rough[i]*Math.exp(-(this.now-this.rough[i+1])*this.rate/30)}
  solid(test){this.tests.push(test);return ()=>{this.tests=this.tests.filter(t=>t!==test)}}
  get busy(){return this.air.n>0||this.beads.length>0||this.map.wetUntil>this.now}

  // ---- the visitor's side
  // Called every frame while the pointer is held on the character. A short tap throws a glass of water; holding pours.
  pour(ray,point,t){
    const p=this.pouring??=({t0:t,left:0});p.ray=ray.clone();p.point=point.clone()
    p.on=t-p.t0>.2
  }
  stop(cancel){const p=this.pouring;this.pouring=null;if(p&&!p.on&&!cancel)this.splash(p.ray,p.point)}

  splash(ray,point,litres=.09){
    this.stage.noises?.splash()
    const n=Math.round((this.phone?130:420)*(this.stage.effort??1)),{a,b,c}=this,d=ray.direction,far=Math.min(.62,ray.origin.distanceTo(point)*.8),speed=4.6
    a.crossVectors(d,this.stage.camera.up).normalize();b.crossVectors(a,d)
    this.queue=[]
    for(let i=0;i<n;i++){
      const r=Math.sqrt(Math.random())*.115,q=Math.random()*6.283,size=(litres*1e6/n)*Math.exp(2.1*(Math.random()+Math.random()+Math.random()-1.5))*.38,s=speed*(.86+.28*Math.random()),time=far/s
      c.copy(point).addScaledVector(d,-far).addScaledVector(b,-.05).addScaledVector(a,.05)
      const v=[point.x+a.x*r*Math.cos(q)+b.x*r*Math.sin(q)-c.x,point.y+a.y*r*Math.cos(q)+b.y*r*Math.sin(q)-c.y,point.z+a.z*r*Math.cos(q)+b.z*r*Math.sin(q)-c.z].map(x=>x/time)
      v[1]+=4.905*time
      this.queue.push({t:this.now+.11*Math.random()**1.4,p:[c.x+(Math.random()-.5)*.03,c.y+(Math.random()-.5)*.03,c.z+(Math.random()-.5)*.03],v,size})
    }
    this.queue.sort((x,y)=>y.t-x.t)
  }

  dry(){this.fast=1.1}

  // Run every shader once before the visitor arrives, so that the first splash does not stall the page.
  warm(){
    for(const m of [this.map,this.pool])for(const look of [m.wet,m.dry]){m.mark(-9,-9,[0,0,0,0],.001,0,0,0);m.flush(look)}
    this.map.old.uniforms.map.value=this.pool.a.texture;this.map.into(this.map.b,this.map.page);this.map.clear()
    for(const o of [this.on,this.off]){o.mesh.visible=true;o.g.instanceCount=0}
  }

  // ---- drops in the air
  launch(x,y,z,vx,vy,vz,size){
    const a=this.air
    if(a.n>=a.most||size<.15)return false
    const i=a.n++
    a.p.set([x,y,z],3*i);a.from.set([x,y,z],3*i);a.v.set([vx,vy,vz],3*i);a.size[i]=size;a.age[i]=0;a.wait[i]=i&1
    return true
  }
  land(i){const a=this.air,l=--a.n;if(i!==l){a.p.copyWithin(3*i,3*l,3*l+3);a.v.copyWithin(3*i,3*l,3*l+3);a.from.copyWithin(3*i,3*l,3*l+3);a.size[i]=a.size[l];a.age[i]=a.age[l];a.wait[i]=a.wait[l]}}

  fly(dt){
    this.beat=(this.beat??0)+1
    const start=performance.now(),look=this.beat%(this.phone?3:2)===0
    const A=this.air,{surface,wind}=this.stage,{a,b,w}=this,{p,v,size}=A,calm=wind.calm,tall=this.tall??=surface.position.reduce((m,x,i)=>i%3===1&&x>m?x:m,0)+.15
    for(let i=A.n-1;i>=0;i--){
      const o=3*i,V=size[i],r=.62*Math.cbrt(V)/1000
      A.age[i]+=dt
      // Drag as for a falling drop of that size; small ones are carried off by the wind.
      if(calm)w.set(0,0,0);else wind.at(a.set(p[o],p[o+1],p[o+2]),w)
      const ux=w.x-v[o],uy=w.y-v[o+1],uz=w.z-v[o+2],u=Math.hypot(ux,uy,uz),k=Math.min(1/dt,.00055*u/r*.5)
      v[o]+=dt*k*ux;v[o+1]+=dt*(k*uy-9.81);v[o+2]+=dt*k*uz
      const dx=v[o]*dt,dy=v[o+1]*dt,dz=v[o+2]*dt,x=p[o],y=p[o+1],z=p[o+2]
      let hit=null
      if(this.tests.length){
        a.set(x,y,z);b.set(x+dx,y+dy,z+dz)
        for(const test of this.tests){const h=test(a,b);if(h){hit=h;break}}
        if(hit){
          this.hits.push({point:hit.point.clone(),velocity:b.set(v[o],v[o+1],v[o+2]).clone(),radius:r*2.5,ml:V/1000})
          const back=(1-(hit.soak??1))*V;if(back>1){const n=hit.normal,s=v[o]*n.x+v[o+1]*n.y+v[o+2]*n.z;this.launch(hit.point.x+n.x*.004,hit.point.y+n.y*.004,hit.point.z+n.z*.004,v[o]*.3-1.2*s*n.x,v[o+1]*.3-1.2*s*n.y,v[o+2]*.3-1.2*s*n.z,back)}
          this.land(i);continue
        }
      }
      // Each drop is tested over its whole path since the last test, so a test can wait. All are tested in the same frame, every second or third,
      // because they share the work of finding the skin. Only so many milliseconds go on it, more for drops that have waited long.
      // The finest spray is too small for anyone to see where it ends up.
      const wait=++A.wait[i]
      if(V>2&&((look&&performance.now()-start<LONGEST*(wait>7?2:1))||y+dy<=0)){
        A.wait[i]=0
        const f=A.from,sx=f[o],sy=f[o+1],sz=f[o+2],ex=x+dx-sx,ey=y+dy-sy,ez=z+dz-sz,far=Math.hypot(ex,ey,ez)
        f[o]=x+dx;f[o+1]=y+dy;f[o+2]=z+dz
        if(far>1e-7&&sy<tall){
          const h=surface.cast(sx,sy,sz,ex/far,ey/far,ez/far,far+r*.5,true)
          if(h){const s=[v[o],v[o+1],v[o+2]];this.land(i);this.arrive({...h},s,V);continue}
        }
      }
      p[o]=x+dx;p[o+1]=y+dy;p[o+2]=z+dz
      if(p[o+1]<=0){
        const R=1.2*Math.cbrt(V)*(1+.25*Math.min(6,-v[o+1]))/1000,s=1/3.2
        if(Math.abs(x)<1.55&&Math.abs(z)<1.55)this.pool.mark(.5+(x+dx)*s,.5+(z+dz)*s,[s,0,0,s],R*1.3,0,.5,.9,1)
        if(V>14&&-v[o+1]>1.8&&A.n<A.most*.6)for(let k=0;k<2;k++){const q=Math.random()*6.283,f=.3+.4*Math.random();this.launch(x+dx,.002,z+dz,Math.cos(q)*f,.5+.7*Math.random(),Math.sin(q)*f,V*.02+.3)}
        this.drip?.(V,-v[o+1])
        this.land(i)
      }else if(A.age[i]>6)this.land(i)
    }
  }

  // ---- a drop meets the skin
  arrive(h,v,V){
    const {stage}=this,{surface}=stage,n=[h.nx,h.ny,h.nz],down=-(v[0]*n[0]+v[1]*n[1]+v[2]*n[2]),r=rim(V)/1000
    this.hits.push({point:new stage.T.Vector3(h.x,h.y,h.z),velocity:new stage.T.Vector3(...v),radius:r*2.5,ml:V/1000})
    if(down>1.2&&h.y>this.eyeLine-.12)stage.flinch(Math.min(1,.25+V/60))
    // A hard hit throws part of itself off again as finer drops.
    let left=V
    if(down>1.6&&V>4&&this.air.n<this.air.most*.8){
      const lost=Math.min(.5,.09*(down-1.2)),k=1+(Math.random()*2.4|0)
      left*=1-lost
      for(let i=0;i<k;i++){const j=()=>(Math.random()-.5)*1.3,s=.16+.22*Math.random();this.launch(h.x+n[0]*.003,h.y+n[1]*.003,h.z+n[2]*.003,(v[0]+down*n[0])*.45+down*n[0]*s+j(),(v[1]+down*n[1])*.45+down*n[1]*s+j(),(v[2]+down*n[2])*.45+down*n[2]*s+j(),V*lost/k*(.4+Math.random()*.6))}
    }
    const m=this.lay(h),spread=r*Math.min(3.4,1.25+.42*down)
    this.uv??=[0,0]
    surface.uvAt(h,this.uv)
    this.map.mark(this.uv[0],this.uv[1],m,spread,0,Math.min(1,.3+.12*down),1,.7,1)
    this.note(this.uv,1)
    if(this.clad(h)||this.inner(h.tri))return // cloth drinks it, and so does an open mouth
    left*=.5+.1*Math.random()
    const o=this.near(h,r),busy=this.stream(this.uv,left)
    if(o){ // it runs into the one that is there
      const V=Math.min(FULL,o.V+left);o.flat=Math.max(o.flat??0,busy);if(o.V+left>FULL)o.s=Math.max(o.s,.16)
      o.V=V
      return
    }
    this.bead(h,left,[v[0]*.25,v[1]*.25,v[2]*.25],busy)
    // Round the place it leaves small drops that stay where they are.
    if(V>6)for(let k=down>2.6?this.phone?1:3:Math.random()<.2?1:0;k--;)this.scatter(h,spread*(.55+1.1*Math.random()),.4+7*Math.random()**4)
  }

  // A small drop somewhere on a circle round h.
  scatter(h,far,V){
    if(this.beads.length>this.mostBeads*.85)return
    const g={tri:h.tri,b1:h.b1,b2:h.b2,nx:h.nx,ny:h.ny,nz:h.nz,x:h.x,y:h.y,z:h.z},q=Math.random()*6.283,l=Math.hypot(h.nx,h.nz)||1,ux=h.nz/l,uz=-h.nx/l,vx=h.ny*uz,vy=h.nz*ux-h.nx*uz,vz=-h.ny*ux,c=far*Math.cos(q),s=far*Math.sin(q),S=this.stage.surface
    if(S.walk(g,ux*c+vx*s,vy*s,uz*c+vz*s)&&!this.inner(g.tri)&&!this.clad(g)){S.place(g);this.bead(g,V)}
  }

  // Whoever sits within reach of h, by the places of the last frame.
  near(h,r){
    const {head,next,all,cube}=this
    if(!head)return null
    const X=Math.floor(h.x*167),Y=Math.floor(h.y*167),Z=Math.floor(h.z*167)
    for(let c=0;c<27;c++)for(let k=head[cube(X+c%3-1,Y+(c/3|0)%3-1,Z+(c/9|0)-1)];k>=0;k=next[k]){
      const o=all[k]
      if(!o.gone&&o.V>0&&Math.hypot(o.x-h.x,o.y-h.y,o.z-h.z)<(rim(o.V)/1000+r)*.8&&o.nx*h.nx+o.ny*h.ny+o.nz*h.nz>.3)return o
    }
    return null
  }

  // How much of a stream runs here, 0..1. V more has just come past.
  stream(uv,V){
    const x=Math.floor(uv[0]*256),y=Math.floor(uv[1]*256)
    if(x<0||y<0||x>255||y>255)return 0
    const i=2*(256*y+x),F=this.flux,f=F[i]*Math.exp(-(this.now-F[i+1])/.3)
    if(V){F[i]=f+V;F[i+1]=this.now}
    return Math.min(1,Math.max(0,(f+V-70)/110))
  }

  bead(h,V,push,flat=0){
    if(V<.4)return
    if(this.beads.length>=this.mostBeads){ // the smallest of a few makes room
      let k=0;for(let i=0;i<8;i++){const j=Math.random()*this.beads.length|0;if(this.beads[j].V<this.beads[k].V)k=j}
      if(this.beads[k].V>=V)return
      this.beads.splice(k,1)
    }
    this.beads.push({tri:h.tri,b1:h.b1,b2:h.b2,V,s:0,d:[push?.[0]??0,push?.[1]??-1,push?.[2]??0],seed:Math.random(),swing:0,turn:0,x:h.x,y:h.y,z:h.z,nx:h.nx,ny:h.ny,nz:h.nz,run:0,flat,cell:-1})
  }

  // From metres along and across a direction to steps in the texture layout: [du along, dv along, du across, dv across].
  lay(h,dir){
    const {index:I,p,uv}=this.stage.surface,t=3*h.tri,s=this.stage.surface,a=s.pose(I[t]),b=s.pose(I[t+1]),c=s.pose(I[t+2])
    const ex=p[b]-p[a],ey=p[b+1]-p[a+1],ez=p[b+2]-p[a+2],fx=p[c]-p[a],fy=p[c+1]-p[a+1],fz=p[c+2]-p[a+2]
    let dx=dir?.[0]??ex,dy=dir?.[1]??ey,dz=dir?.[2]??ez
    const k=dx*h.nx+dy*h.ny+dz*h.nz;dx-=k*h.nx;dy-=k*h.ny;dz-=k*h.nz
    let l=Math.hypot(dx,dy,dz);if(l<1e-9){dx=ex;dy=ey;dz=ez;l=Math.hypot(ex,ey,ez)}
    dx/=l;dy/=l;dz/=l
    const cx=h.ny*dz-h.nz*dy,cy=h.nz*dx-h.nx*dz,cz=h.nx*dy-h.ny*dx,ee=ex*ex+ey*ey+ez*ez,ff=fx*fx+fy*fy+fz*fz,ef=ex*fx+ey*fy+ez*fz,D=ee*ff-ef*ef||1e-30
    const i0=2*I[t],i1=2*I[t+1],i2=2*I[t+2],ue=uv[i1]-uv[i0],ve=uv[i1+1]-uv[i0+1],uf=uv[i2]-uv[i0],vf=uv[i2+1]-uv[i0+1]
    const along=(x,y,z)=>{const de=x*ex+y*ey+z*ez,df=x*fx+y*fy+z*fz,q=(ff*de-ef*df)/D,r=(ee*df-ef*de)/D;return [q*ue+r*uf,q*ve+r*vf]}
    return [...along(dx,dy,dz),...along(cx,cy,cz)]
  }

  clad(h){const {uniforms,touch}=this.stage;if(uniforms.suit.value<.5)return false;return (this.hem??=touch.inside)[this.stage.surface.index[3*h.tri]]>0}
  inner(tri){const g=this.stage.give;return g?g[this.stage.surface.index[3*tri]]===255:false}
  note(uv,wet){const x=Math.floor(uv[0]*256),y=Math.floor(uv[1]*256);if(x<0||y<0||x>255||y>255)return;const i=2*(256*y+x);this.rough[i]=Math.max(wet,this.at({x:uv[0],y:uv[1]}));this.rough[i+1]=this.now}

  // ---- drops on the skin
  crawl(dt){
    const S=this.stage.surface,{wind,T}=this.stage,{a,w}=this,calm=wind.calm,L=this.beads,uv=this.uv??=[0,0],n=[0,0,0]
    // Where everybody is, in cubes of 6 mm, so that neighbours can be found.
    const head=this.head??=new Int32Array(4096),next=this.next??=new Int32Array(this.mostBeads+64),all=this.all??=[],cube=this.cube??=(x,y,z)=>(Math.imul(x,73856093)^Math.imul(y,19349663)^Math.imul(z,83492791))&4095
    head.fill(-1)
    const turn=this.turn=(this.turn??0)+1,added=S.face||S.shift||S.extra
    for(let i=0;i<L.length;i++){
      const d=all[i]=L[i]
      // What features add to the skin is asked for every fourth frame under a drop that lies still, and always under one that moves.
      if(!added)S.place(d)
      else if(d.s===0&&d.off&&(i+turn)%4){S.place(d,true);d.x+=d.off[0];d.y+=d.off[1];d.z+=d.off[2]}
      else{S.place(d,true);const {x,y,z}=d,o=d.off??=[0,0,0];S.place(d);o[0]=d.x-x;o[1]=d.y-y;o[2]=d.z-z}
      const k=cube(Math.floor(d.x*167),Math.floor(d.y*167),Math.floor(d.z*167));next[i]=head[k];head[k]=i
    }
    const drop=i=>{const l=L.pop();if(i<L.length)L[i]=l}
    for(let i=L.length-1;i>=0;i--){
      const d=L[i]
      if(d.gone){drop(i);continue}
      // One that lies still is looked at every fourth frame.
      if(d.s===0&&calm&&(i+turn)%4){d.V-=dt*this.rate*(.05+.02*Math.cbrt(d.V)**2);if(d.V<.35)drop(i);continue}
      const r=rim(d.V)/1000
      S.uvAt(d,uv)
      // What pulls along the skin: gravity, and air that meets the drop from the side.
      let gx=0,gy=-9.81,gz=0
      if(!calm){
        wind.at(a.set(d.x+d.nx*.004,d.y+d.ny*.004,d.z+d.nz*.004),w)
        const u=w.length(),k=.62*u*u*1.1/(1000*r);gx+=k*w.x/(u||1);gy+=k*w.y/(u||1);gz+=k*w.z/(u||1)
      }
      const k=gx*d.nx+gy*d.ny+gz*d.nz,tx=gx-k*d.nx,ty=gy-k*d.ny,tz=gz-k*d.nz,g=Math.hypot(tx,ty,tz)
      const wet=this.at({x:uv[0],y:uv[1]}),under=d.ny<-.2,hold=under?WET*.35:wet>.25?WET+(DRY-WET)*(1-wet)*.6:DRY,pull=bond(g,d.V),free=pull-(d.s>.004?hold*.72:hold*(.8+.45*d.seed))
      const want=free>0?Math.min(.5,.2*free+(under?.012:.006)):0
      d.s+=(want-d.s)*(1-Math.exp(-dt/(want>d.s?.07:.045)))
      d.V-=dt*this.rate*(.05+.02*Math.cbrt(d.V)**2)
      if(d.V<.35){drop(i);continue}
      // Hanging from the underside, it falls once its weight breaks its neck.
      if(d.ny<-.25&&(bond(-9.81*d.ny,d.V)>1.5||(d.s>.22&&d.ny<-.45))){
        const V=d.V*.86;this.launch(d.x+d.nx*.003,d.y+d.ny*.003,d.z+d.nz*.003,d.d[0]*d.s*.6,-.05-d.s*.3,d.d[2]*d.s*.6,V);d.V-=V;d.s=0
        if(d.V<.6)drop(i)
        continue
      }
      if(d.s>.002&&g>1e-4){
        // It wanders a little: skin is not smooth.
        d.turn-=d.s*dt*1000;if(d.turn<0){d.turn=2+5*Math.random();d.aim=(Math.random()-.5)*1.5}
        d.swing+=((d.aim??0)-d.swing)*Math.min(1,d.s*dt*260)
        const cs=Math.cos(d.swing),sn=Math.sin(d.swing),ux=tx/g,uy=ty/g,uz=tz/g,vx=d.ny*uz-d.nz*uy,vy=d.nz*ux-d.nx*uz,vz=d.nx*uy-d.ny*ux
        let left=d.s*dt
        const steps=Math.min(6,Math.ceil(left/.0022)),step=left/steps
        d.d[0]=ux*cs+vx*sn;d.d[1]=uy*cs+vy*sn;d.d[2]=uz*cs+vz*sn
        for(let q=0;q<steps;q++){
          const from=d.tri,ok=S.walk(d,d.d[0]*step,d.d[1]*step,d.d[2]*step)
          if(!ok||(d.tri!==from&&this.inner(d.tri))){d.fall=true;break}
          S.place(d,true);if(d.off){d.x+=d.off[0];d.y+=d.off[1];d.z+=d.off[2]} // near enough; exactly again at the start of the next frame
          S.uvAt(d,uv)
          const m=this.lay(d,d.d),thin=wet>.4?.35:1
          const flood=Math.max(d.flat,d.V>24?Math.min(.45,(d.V-24)/60):0) // a heavy drop, or a crowd, drags a sheet along
          this.map.mark(uv[0],uv[1],m,r*(.62+.75*flood),step*.5,.34+.66*flood,1,.15+.5*flood,Math.min(1,d.s*6)*flood)
          d.V-=thin*.055*step*1000*rim(d.V)*.5
          d.run+=step
          // Its tail breaks up into beads.
          if((d.drop=(d.drop??.008)-step)<0&&d.s>.02&&d.V>6){d.drop=.004+.014*Math.random();const v=.3+2.2*Math.random()**2;d.V-=v;this.scatter(d,r*(.7+.3*Math.random()),v)}
        }
        this.note(uv,.9)
        if(this.clad(d)){this.map.mark(uv[0],uv[1],this.lay(d),r*3,0,.2,1,.5);drop(i);continue}
        if(d.fall||d.V<.35){if(d.fall&&d.V>.8)this.launch(d.x+d.nx*.004,d.y+d.ny*.004,d.z+d.nz*.004,d.nx*.12,-.05,d.nz*.12,d.V);drop(i);continue}
        // Whoever is in the way is taken along.
        let crowd=0
        const X=Math.floor(d.x*167),Y=Math.floor(d.y*167),Z=Math.floor(d.z*167)
        for(let c=0;c<27;c++){
          for(let k=head[cube(X+c%3-1,Y+(c/3|0)%3-1,Z+(c/9|0)-1)];k>=0;k=next[k]){const o=all[k];if(o===d||o.gone||o.V<=0)continue;const q=Math.hypot(o.x-d.x,o.y-d.y,o.z-d.z);if(q<(rim(o.V)/1000+r)*(under?1.35:.85)&&o.nx*d.nx+o.ny*d.ny+o.nz*d.nz>.2){
              // Two make one while the sum is still a drop. More than that is a stream: the one in front is pushed on.
              if(d.V+o.V<FULL){d.s=(d.s*d.V+o.s*o.V)/(d.V+o.V);d.V+=o.V;o.gone=true}
              else{crowd++;if(o.s<d.s*.8)o.s=d.s*.8}
            }}
        }
        const cell=256*Math.floor(uv[1]*256)+Math.floor(uv[0]*256),busy=Math.max(Math.min(1,crowd/2),this.stream(uv,cell===d.cell?0:d.V))
        d.cell=cell
        d.flat+=(busy-d.flat)*Math.min(1,dt*(busy>d.flat?14:5))
      }else{d.s=0;d.flat*=Math.exp(-dt*(calm?20:5))} // looked at every fourth frame, hence four times the rate
    }
  }

  step(dt,t){
    this.now=t
    this.eyeLine??=this.stage.face().y
    this.hits.length=0
    if(this.fast>0){this.fast-=dt;this.rate=70;if(this.fast<=0){this.beads.length=0;this.rate=1;this.map.clear();this.pool.clear();this.rough.fill(0)}}else this.rate=1
    const q=this.queue
    while(q?.length&&q.at(-1).t<=t){const d=q.pop();this.launch(...d.p,...d.v,d.size)}
    const p=this.pouring
    if(p?.on&&dt>0){
      // A jug held above the place pointed at.
      p.left+=dt*(this.phone?90:260)*(this.stage.effort??1)
      while(p.left>1){
        p.left--
        const s=Math.random(),h=.2,o=p.ray.direction,x=p.point.x-o.x*.05,z=p.point.z-o.z*.05
        this.launch(x+(Math.random()-.5)*.009,p.point.y+h-s*dt*.6,z+(Math.random()-.5)*.009,o.x*.42+(Math.random()-.5)*.14,-.6,o.z*.42+(Math.random()-.5)*.14,16+34*Math.random())
      }
    }
    const time=(k,f)=>{const s=performance.now();f();this.spent[k]=performance.now()-s}
    if(dt>0){
      time('crawl',()=>this.crawl(dt))
      time('fly',()=>{if(this.air.n)this.fly(dt)})
      this.blowDry(dt)
    }
    time('map',()=>{this.map.step(dt,t,this.rate);this.pool.step(dt,t,this.rate)})
    this.uniforms.wetOn.value=this.map.wetUntil>t?1:0
    this.uniforms.wetTime.value=t%600
    this.poolOn.value=this.pool.wetUntil>t?1:0
    time('pose',()=>this.pose())
  }

  // The dryer dries what it blows on.
  blowDry(dt){
    const {wind,surface}=this.stage,J=wind.uniforms.windJet.value,A=wind.uniforms.windAim.value
    if(J.w<3||this.map.wetUntil<this.now||!wind.reach)return
    const w=.17*wind.reach,uv=[0,0]
    this.map.flush()
    for(let k=0;k<(this.phone?4:9);k++){
      const j=()=>(Math.random()+Math.random()-1)*w*1.5/wind.reach,x=A.x+j(),y=A.y+j(),z=A.z+j(),l=Math.hypot(x,y,z),h=surface.cast(J.x,J.y,J.z,x/l,y/l,z/l,1)
      if(h){surface.uvAt(h,uv);this.map.mark(uv[0],uv[1],this.lay(h),.016,0,Math.min(.5,dt*7),0);const i=2*(256*Math.floor(uv[1]*256)+Math.floor(uv[0]*256));this.rough[i]*=.8}
    }
    this.map.flush(this.map.dry)
  }

  // ---- what it looks like
  paint(){
    const {stage}=this,{body,floor}=stage
    this.undo=stage.patch(body,'water',s=>{
      Object.assign(s.uniforms,this.uniforms)
      s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec2 vWetUv;').replace('#include <begin_vertex>','#include <begin_vertex>\nvWetUv=uv;')
      s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec2 vWetUv;uniform float wetOn,wetTime;${this.glsl}
vec2 wet=vec2(0.);float coat=0.;
vec3 wetHash(vec3 p){p=fract(p*vec3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33);return fract((p.xxy+p.yxx)*p.zyx);}
// Slope of a smooth random field, for the waves on running water.
vec3 wetWave(vec3 p){
  vec3 i=floor(p),f=p-i,u=f*f*(3.-2.*f),d=6.*f*(1.-f);vec4 a=vec4(wetHash(i).x,wetHash(i+vec3(1.,0.,0.)).x,wetHash(i+vec3(0.,1.,0.)).x,wetHash(i+vec3(1.,1.,0.)).x),b=vec4(wetHash(i+vec3(0.,0.,1.)).x,wetHash(i+vec3(1.,0.,1.)).x,wetHash(i+vec3(0.,1.,1.)).x,wetHash(i+vec3(1.)).x);
  vec4 m=mix(a,b,u.z);vec2 r=mix(m.xz,m.yw,u.x),s=mix(a.xz,a.yw,u.x),t=mix(b.xz,b.yw,u.x);
  return d*vec3(mix(m.y-m.x,m.w-m.z,u.y),r.y-r.x,mix(t.x-s.x,t.y-s.y,u.y));
}
// Thin water does not lie flat on skin, it draws together into beads: balls in space, cut by the surface. Returns slope and height.
vec4 pearls(vec3 p,float fill){
  vec3 i=floor(p),f=p-i;vec4 top=vec4(0.);
  for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)for(int z=-1;z<=1;z++){
    vec3 g=vec3(x,y,z),h=wetHash(i+g);if(h.z>fill)continue;
    vec3 r=g+.5+(h-.5)*.8-f;float R=.16+.34*h.x*h.x+.12*h.y,d=R*R-dot(r,r);
    if(d>top.w*top.w){float q=sqrt(d);top=vec4(r/max(q,.8*R),q);}
  }
  return top;
}`)
        .replace('#include <color_fragment>',`if(wetOn>.5){
  wet=wetAt(vWetUv);
  diffuseColor.rgb*=mix(vec3(1.),mix(vec3(.94,.90,.885),vec3(.42),cloth),mix(smoothstep(.1,1.,wet.x),smoothstep(0.,.8,wet.x),cloth));
}
#include <color_fragment>`)
        .replace('#include <metalnessmap_fragment>',`roughnessFactor=mix(roughnessFactor,mix(.3,.7,cloth),.7*smoothstep(.1,.9,wet.x));
#include <metalnessmap_fragment>`)
        .replace('#include <clearcoat_normal_fragment_maps>',`#include <clearcoat_normal_fragment_maps>
#ifdef USE_CLEARCOAT
if(wetOn>.5&&wet.x>.01&&cloth<.99){
  float sheet=smoothstep(.06,.34,wet.y),px=max(length(dFdx(vStageRest)),length(dFdy(vStageRest)))*1000.;
  // The edge of the film, from its height in metres.
  vec3 sx=dFdx(vViewPosition),sy=dFdy(vViewPosition);float h0=wet.y,hx=wetAt(vWetUv+dFdx(vWetUv)).y-h0,hy=wetAt(vWetUv+dFdy(vWetUv)).y-h0;
  vec3 r1=cross(sy,clearcoatNormal),r2=cross(clearcoatNormal,sx);float det=dot(sx,r1);
  clearcoatNormal=normalize(abs(det)*clearcoatNormal-sign(det)*(hx*r1+hy*r2)*.00042);
  // Running water carries waves down with it.
  float runs=texture2D(wetMap,vWetUv).z*sheet;
  if(runs>.02){
    vec3 q=vStageRest*1000.+vec3(0.,wetTime*95.,0.),g=wetWave(q*vec3(.10,.17,.10))+.7*wetWave(q*vec3(.21,.33,.21)+vec3(7.,wetTime*4.,3.));
    g=mat3(viewMatrix)*g*runs*.55*(1.-smoothstep(1.2,3.5,px));
    clearcoatNormal=normalize(clearcoatNormal-g+clearcoatNormal*dot(g,clearcoatNormal));
  }
  float fill=.62*smoothstep(.05,.75,wet.x)*(1.-sheet),seen=(1.-smoothstep(.35,.9,px))*smoothstep(.12,.45,dot(nonPerturbedNormal,normalize(vViewPosition)));
  if(fill>.01&&seen>.01){
    vec4 b=pearls(vStageRest*1000./2.6,fill);
    if(b.w>0.){vec3 g=mat3(viewMatrix)*b.xyz*.55*seen;clearcoatNormal=normalize(clearcoatNormal-g+clearcoatNormal*dot(g,clearcoatNormal));coat=smoothstep(0.,.12,b.w)*seen;}
  }
  coat=max(coat,max(sheet,.35*wet.x*(1.-seen)))*(1.-cloth);
  // Seen at a slant, a bead's far side is hidden by the bead. Left as it is, it would mirror the dark behind the head.
  vec3 toEye=normalize(vViewPosition);float lean=dot(clearcoatNormal,toEye),least=min(.3,.8*max(dot(nonPerturbedNormal,toEye),.1));
  if(lean<least)clearcoatNormal=normalize(clearcoatNormal+toEye*(least-lean));
}
#endif`)
        .replace('#include <lights_physical_fragment>',`#include <lights_physical_fragment>
#ifdef USE_CLEARCOAT
material.clearcoat=coat;material.clearcoatF0=vec3(.024);material.clearcoatRoughness=max(.0525,.06+geometryRoughness);
#endif`)
    })
    body.material.clearcoat=1
    // The floor keeps what falls on it.
    this.poolOn={value:0}
    this.stage.ground.wet(this.pool.value,this.poolOn)
  }

  models(){
    const {T,scene}=this.stage
    // A cap for drops on skin (u along the run, v across, w up), a ball for drops in the air.
    const dome=new T.SphereGeometry(1,this.phone?10:16,this.phone?5:7,0,Math.PI*2,0,Math.PI/2),ball=new T.IcosahedronGeometry(1,this.phone?1:2)
    const look=(count,free)=>{
      const g=new T.InstancedBufferGeometry(),from=free?ball:dome
      if(from.index)g.setIndex(from.index)
      g.setAttribute('position',from.attributes.position);g.setAttribute('normal',from.attributes.normal)
      const at=new T.InstancedBufferAttribute(new Float32Array(4*count),4).setUsage(T.DynamicDrawUsage),up=new T.InstancedBufferAttribute(new Float32Array(4*count),4).setUsage(T.DynamicDrawUsage),way=new T.InstancedBufferAttribute(new Float32Array(4*count),4).setUsage(T.DynamicDrawUsage)
      g.setAttribute('dropAt',at);g.setAttribute('dropUp',up);g.setAttribute('dropWay',way)
      const m=new T.MeshPhysicalMaterial({color:'#000',roughness:.05,metalness:0,ior:1.333,transparent:true,depthWrite:false,envMapIntensity:1.5,blending:T.CustomBlending,blendSrc:T.OneFactor,blendDst:T.OneMinusSrcAlphaFactor,blendEquation:T.AddEquation})
      m.onBeforeCompile=s=>{
        s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
attribute vec4 dropAt,dropUp,dropWay;varying vec3 vDrop;varying float vThin;`)
          .replace('#include <beginnormal_vertex>',`vec3 dropN=normalize(dropUp.xyz),dropU=normalize(dropWay.xyz-dropN*dot(dropWay.xyz,dropN)+vec3(1e-6)),dropV=cross(dropN,dropU);
mat3 lie=mat3(dropU,dropV,dropN);
${free?`vec3 shape=position,way=normal,size=vec3(dropAt.w*(1.+dropWay.w),vec2(dropAt.w/sqrt(1.+dropWay.w)));`
:`// A ball cut where it meets the skin at 65 degrees, with an outline that is never quite round, drawn out behind when it runs.
vec2 round2=vec2(position.x,-position.z);float out2=length(round2),bendA=acos(clamp(position.y,0.,1.))*.7222;round2/=max(out2,1e-5);
vec3 way=vec3(round2*sin(bendA),cos(bendA)),shape=vec3(round2*sin(bendA)/.9063,(cos(bendA)-.4226)/.9063);
float angle=atan(round2.y,round2.x),seed=fract(dropUp.w),low=1.-.085*floor(dropUp.w),nose=shape.x,odd=1.+(.10*sin(2.*angle+seed*40.)+.07*sin(3.*angle+seed*91.))*(1.-min(1.,dropWay.w*4.));
vec3 size=dropAt.w*vec3(odd*(1.+dropWay.w*(nose<0.?1.1:.12)),odd*(1.-dropWay.w*(nose<0.?.42*nose*nose:0.)),low);`}
vec3 objectNormal=normalize(lie*(way/size));
#ifdef USE_TANGENT
vec3 objectTangent=vec3(1.,0.,0.);
#endif`)
          .replace('#include <begin_vertex>',`vec3 transformed=dropAt.xyz+lie*(shape*size${free?'':'-vec3(0.,0.,.0002)'});
vDrop=shape;vThin=${free?'0.':'floor(dropUp.w)*.1'};`)
        s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec3 vDrop;varying float vThin;`)
          // A drop is a small lens: it holds light back on the side the lamp is on and gathers it on the far side.
          .replace('#include <opaque_fragment>',`{
  vec3 n=normal,v=normalize(vViewPosition);float face=clamp(dot(n,v),0.,1.),dim=0.;vec3 lit=vec3(0.);
#if NUM_DIR_LIGHTS>0
  vec3 l=directionalLights[0].direction;float shade=1.;
  float side=dot(normalize(n-v*face+vec3(1e-5)),normalize(l-v*dot(l,v)+vec3(1e-5))),edge=1.-face;
  dim=${free?'.12+.5*edge*edge':'(.10+.34*edge)*smoothstep(-.35,.8,side)+.22*edge*edge'};
  lit=directionalLights[0].color*${free?'vec3(.05,.055,.06)*smoothstep(.3,1.,-side)*edge':'vec3(.095,.062,.050)*smoothstep(.1,1.,-side)*smoothstep(0.,.55,edge)*smoothstep(-.15,.4,dropLit)'};
#endif
  float here=1.-.85*smoothstep(.1,.8,vThin); // in a stream the drop is only a swelling of the sheet
  outgoingLight=(totalSpecular+lit)*here;diffuseColor.a=clamp(dim,0.,.85)*here;
}
#include <opaque_fragment>`)
          .replace('vec3 totalSpecular =',`float dropLit=${free?'1.':'dot(normalize(vDropUp),directionalLights[0].direction)'};
vec3 totalSpecular =`)
        if(!free){
          s.vertexShader=s.vertexShader.replace('varying vec3 vDrop;','varying vec3 vDrop;varying vec3 vDropUp;').replace('vDrop=shape;','vDrop=shape;vDropUp=mat3(viewMatrix)*dropN;')
          s.fragmentShader=s.fragmentShader.replace('varying vec3 vDrop;','varying vec3 vDrop;varying vec3 vDropUp;')
        }
      }
      m.customProgramCacheKey=()=>'drop'+free
      const mesh=new T.Mesh(g,m)
      mesh.frustumCulled=false;mesh.renderOrder=free?6:5;mesh.userData.stage=true;mesh.visible=false
      scene.add(mesh)
      return {mesh,at,up,way,g}
    }
    this.on=look(this.mostBeads,false)
    this.off=look(this.air.most,true)
  }

  pose(){
    const show=(m,n)=>{m.mesh.visible=n>0;m.g.instanceCount=n;if(n)for(const b of [m.at,m.up,m.way]){b.clearUpdateRanges();b.addUpdateRange(0,4*n);b.needsUpdate=true}}
    const {on,off,beads:L}=this,A=this.air,S=this.stage.surface,n=[0,0,0]
    let k=0
    for(const d of L){
      if(d.gone)continue
      S.smooth(d,n)
      const r=rim(d.V)/1000,o=4*k++
      on.at.array[o]=d.x;on.at.array[o+1]=d.y;on.at.array[o+2]=d.z;on.at.array[o+3]=r
      on.up.array[o]=n[0];on.up.array[o+1]=n[1];on.up.array[o+2]=n[2];on.up.array[o+3]=d.seed*.99+Math.round(10*d.flat)
      on.way.array[o]=d.d[0];on.way.array[o+1]=d.d[1];on.way.array[o+2]=d.d[2];on.way.array[o+3]=Math.min(1.5,d.s*5)
    }
    show(on,k)
    for(let i=0;i<A.n;i++){
      const o=4*i,q=3*i,s=Math.hypot(A.v[q],A.v[q+1],A.v[q+2])
      off.at.array[o]=A.p[q];off.at.array[o+1]=A.p[q+1];off.at.array[o+2]=A.p[q+2];off.at.array[o+3]=.62*Math.cbrt(A.size[i])/1000
      off.up.array[o]=A.v[q+1];off.up.array[o+1]=A.v[q+2];off.up.array[o+2]=A.v[q]+1e-4;off.up.array[o+3]=0
      off.way.array[o]=A.v[q];off.way.array[o+1]=A.v[q+1];off.way.array[o+2]=A.v[q+2];off.way.array[o+3]=Math.min(2.2,s*.28)
    }
    show(off,A.n)
  }

  dispose(){this.undo?.();this.map.dispose();this.pool.dispose();for(const m of [this.on,this.off]){m.g.dispose();m.mesh.material.dispose()}}
}
