import * as T from 'three'
import {section} from '/terrain.mjs'
import {surface} from './light.js'
import {stitched} from './tiles.js'
import {horizon,backdropVS} from './horizon.js'
import {cellKey} from '/pages.mjs'

// A shared index grid is displaced by the page. Height and normals use the
// guard texels from its neighbours. Fade to the survey beyond a 48 m radius.
const vs=`
uniform sampler2D survey,patchHeight;
uniform vec3 viewer;
uniform vec4 gridBox;
uniform vec2 origin;
uniform float localStep,detailed;
varying vec3 pos,n;
varying vec2 route;
varying float fade;
vec4 lookup(ivec2 cell){
  return texelFetch(survey,clamp(cell,ivec2(0),textureSize(survey,0)-ivec2(1)),0);
}
float h(ivec2 p){return texelFetch(patchHeight,p,0).r;}
void main(){
  #ifdef USE_INSTANCING
  vec2 q=instanceMatrix[3].xz+position.xz;
  #else
  vec2 q=origin+position.xz;
  #endif
  vec2 cell=q-gridBox.xy;
  ivec2 ij=ivec2(floor(cell));
  vec2 uv=fract(cell);
  vec4 s=lookup(ij)*(1.-max(uv.x,uv.y))+lookup(ij+ivec2(1))*min(uv.x,uv.y)
    +lookup(ij+(uv.x>uv.y?ivec2(1,0):ivec2(0,1)))*abs(uv.x-uv.y);
  float height=s.x;
  vec2 gradient=s.yz;
  fade=(1.-smoothstep(27.,48.,distance(q,viewer.xz)))*detailed;
  if(fade>0.){
    ivec2 t=ivec2(round(position.xz/localStep))+ivec2(1);
    ivec2 d=ivec2(1,0);
    height=mix(height,h(t),fade);
    vec2 g=vec2(h(t-d.xy)-h(t+d.xy),h(t-d.yx)-h(t+d.yx));
    gradient=mix(gradient,g/localStep,fade);
  }
  pos=vec3(q.x,height,q.y);
  n=vec3(gradient.x,2.,gradient.y);
  route=vec2(q.x-s.w,.49);
  gl_Position=projectionMatrix*viewMatrix*vec4(pos,1.);
}`
const fs=surface+`
uniform sampler2D gravel,duff,moss,gneiss,gravelN,duffN,mossN,gneissN,deposit,needles,needlesN;
uniform float hasNeedles;
uniform vec4 localBox;
varying float fade;
varying vec3 pos,n;
varying vec2 route;
void main(){
  float y=pos.y+pos.z*fall-datum;
  if(reflection>.5&&y<-.01)discard;
  vec3 norm=normalize(n);
  vec2 p=pos.xz;
  float d=distance(pos,cameraPosition);
  float patches=nv(p*.48+vec2(.31,.77));
  float stain=nv(p*.91)+.48*nv(p*2.7)+.21*nv(p*7.7);
  float bare=1.-smoothstep(.59,1.51,abs(route.x)+.63*(stain-.74)+.34*(patches-.5));
  float beach=1.-smoothstep(.42,.93,y+.41*(stain-.8)+.53*(patches-.49));
  vec2 zone=(p-localBox.xy)/localBox.zw;
  float influence=fade;
  vec4 depositSample=texture2D(deposit,zone);
  vec3 layer=depositSample.rgb;
  float catchment=influence*layer.r,heat=layer.b*influence;
  bare=mix(bare,clamp(layer.g+.39*(stain-.85),0.,1.),influence);
  beach*=1.-.56*catchment;
  float cliffs=1.-smoothstep(.50,.83,norm.y+.24*(stain-.81));
  float blanket=(1.-bare)*smoothstep(.46,1.15,.42*stain+patches+.21*route.y);
  float channel=clamp(beach*(.85+.22*heat)+bare*(.18+.32*heat),0.,1.);
  vec2 offset=vec2(.078*stain,.1*patches);
  vec2 sandST=p*1.25+offset,leafST=spin*p*.76+offset,stoneST=spin*spin*p*.26+offset;
  vec3 stone=texture2D(gneiss,stoneST).rgb;
  vec3 sand=texture2D(gravel,sandST).rgb;
  vec3 soil=texture2D(duff,leafST).rgb;
  vec3 pad=texture2D(moss,p*.88).rgb;
  sand=mix(sand,sand*vec3(.52,.61,.71),alien);
  soil=mix(soil,mix(stone*vec3(.42,.49,.59),soil.bgr*vec3(.41,.44,.53),.53),alien);
  pad=mix(pad,pad.bgr*vec3(.27,.44,.51),alien);
  blanket=clamp((blanket+.6*catchment+.17*heat)*(1.-.88*bare),0.,1.);
  vec3 fibre=texture2D(duffN,leafST).rgb;
  if(hasNeedles>.5){
    vec2 bed=vec2(.87*p.x+.49*p.y,.87*p.y-.49*p.x)*1.24+offset;
    vec3 mulch=texture2D(needles,bed).rgb;
    float fill=.59*stain+.33*patches+catchment+.21*min(1.,mulch.r*3.);
    float litter=(1.-.91*bare)*smoothstep(.45,1.03,fill);
    soil=mix(soil*1.36,mulch*1.04,litter);
    fibre=mix(fibre,texture2D(needlesN,bed).rgb,litter);
    blanket*=1.-.61*litter;
    pad*=1.27;
  }
  vec3 floorColor=mix(soil*mix(.82,1.31,bare),pad*.74,blanket);
  vec3 base=mix(floorColor,sand,channel);
  base=mix(base,stone*.72,clamp(cliffs+.46*heat*heat,0.,1.));
  base=mix(base,soil*vec3(1.11,.94,.76),catchment*.56);
  vec3 far=mix(vec3(.026,.048,.031),vec3(.024,.037,.048),alien);
  base=mix(base,mix(far,stone*.47,cliffs),smoothstep(41.,137.,d)*(1.-beach));
  float stains=(.71+.28*stain+.33*(nv(p*.22)-.5));
  vec3 N1=mix(fibre,texture2D(mossN,p*.88).rgb,blanket);
  vec3 N2=mix(N1,texture2D(gravelN,sandST).rgb,channel);
  vec3 N=mix(N2,texture2D(gneissN,stoneST).rgb,cliffs)*2.-1.;
  vec3 normal=normalize(norm+vec3(N.x,0.,-N.y)*.71);
  float occlusion=mix(1.,depositSample.a,influence)*mix(.92,1.,bare);
  vec3 lit=landscapeLight(pos,base*stains,normal,.89,occlusion,0.,1.);
  gl_FragColor=vec4(fog(lit,pos),1.);
}`

export function terrain(scene,lib,shared){
  const {scene:{world,layout},heights,textures,pages}=lib
  const {step,origin:[x0,z0],width,length}=world.grid
  const nx=width/step+1,nz=length/step+1
  const field=new Float32Array(nx*nz*4)
  for(let j=0;j<nz;j++){
    const path=section(world,z0+j).path
    for(let i=0;i<nx;i++){
      const k=j*nx+i
      field[k*4]=heights[k]
      field[k*4+1]=heights[k-(i?1:0)]-heights[k+(i<nx-1?1:0)]
      field[k*4+2]=heights[k-(j?nx:0)]-heights[k+(j<nz-1?nx:0)]
      field[k*4+3]=path
    }
  }
  const survey=new T.DataTexture(field,nx,nz,T.RGBAFormat,T.FloatType)
  survey.needsUpdate=true
  const parameters={...shared,survey:{value:survey},gridBox:{value:new T.Vector4(x0,z0,nx,nz)}}
  for(const name of ['gravel','duff','moss','gneiss']){
    parameters[name]={value:textures[name+'.jpg']}
    parameters[name+'N']={value:textures[name+'.normal.jpg']}
  }
  parameters.hasNeedles={value:textures['needles.jpg']?1:0}
  parameters.needles={value:textures['needles.jpg']||textures['duff.jpg']}
  parameters.needlesN={value:textures['needles.normal.jpg']||textures['duff.normal.jpg']}
  const horizonMat=new T.ShaderMaterial({vertexShader:backdropVS,fragmentShader:fs,side:T.DoubleSide,
    uniforms:{...parameters,deposit:{value:textures['duff.normal.jpg']},localBox:{value:new T.Vector4(0,0,1,1)}}})
  const backdrop=new T.Mesh(horizon(lib),horizonMat)
  backdrop.name='horizon'
  scene.add(backdrop)
  const pieces=new Map(),vertices=new Map(),geometry=new Map()
  function mesh(w,h,resolution,stride,sides){
    const W=w*resolution+1,H=h*resolution+1
    const code=[W,H,resolution].join('_')
    if(!vertices.has(code)){
      const positions=new Float32Array(W*H*3)
      for(let j=0;j<H;j++)for(let i=0;i<W;i++){
        positions[(j*W+i)*3]=i/resolution
        positions[(j*W+i)*3+2]=j/resolution
      }
      vertices.set(code,new T.BufferAttribute(positions,3))
    }
    const key=[code,stride,sides].join('_')
    if(!geometry.has(key)){
      const geo=new T.BufferGeometry()
      geo.setAttribute('position',vertices.get(code))
      geo.setIndex(new T.BufferAttribute(stitched(W,H,stride,resolution,sides),1))
      geometry.set(key,geo)
    }
    return geometry.get(key)
  }
  const depthFS='void main(){gl_FragColor=vec4(1.);}'
  for(const [key,{x,z,w,h}] of Object.entries(layout.index)){
    const uniforms={...parameters,origin:{value:new T.Vector2(x,z)},localStep:{value:1},detailed:{value:0},
      patchHeight:{value:survey},deposit:{value:textures['duff.normal.jpg']},localBox:{value:new T.Vector4(x,z,w,h)}}
    const mats=[fs,depthFS].map(fragmentShader=>new T.ShaderMaterial({vertexShader:vs,fragmentShader,uniforms,side:T.DoubleSide}))
    const part=new T.Mesh(mesh(w,h,1,1,0),mats[0])
    let min=Infinity,max=-Infinity
    for(let j=0;j<=h;j++)for(let i=0;i<=w;i++){
      const y=heights[(z-z0+j)*nx+x-x0+i]
      min=Math.min(min,y);max=Math.max(max,y)
    }
    const center=new T.Vector3(x+w*.5,(min+max)*.5,z+h*.5)
    part.boundingSphere=new T.Sphere(center,Math.hypot(w*.5,h*.5,(max-min)*.5+1))
    part.name='ground/'+key;part.matrixAutoUpdate=false
    scene.add(part);pieces.set(key,{part,mats,uniforms,w,h,center})
  }
  function add(key,{meta,heights,surface}){
    const p=pieces.get(key),u=p.uniforms,{nx,nz,step,origin}=meta
    const detail=new T.DataTexture(heights,nx,nz,T.RedFormat,T.FloatType)
    const deposit=new T.DataTexture(surface,nx,nz,T.RGBAFormat,T.UnsignedByteType)
    deposit.magFilter=deposit.minFilter=T.LinearFilter
    detail.needsUpdate=deposit.needsUpdate=true
    u.patchHeight.value=detail;u.deposit.value=deposit
    u.localBox.value.set(origin[0]-step/2,origin[1]-step/2,nx*step,nz*step)
    u.localStep.value=step;u.detailed.value=1
    p.fine=1/step
  }
  function remove(key){
    const p=pieces.get(key),u=p.uniforms
    u.patchHeight.value.dispose();u.deposit.value.dispose()
    u.patchHeight.value=survey;u.deposit.value=textures['duff.normal.jpg']
    u.detailed.value=0;p.fine=0
  }
  function edges(){
    for(const key of pages.cells.keys()){
      const [i,j]=key.split('-').map(Number)
      pieces.get(key).sides=[[i-1,j],[i+1,j],[i,j-1],[i,j+1]].reduce((bits,[a,b],n)=>
        pages.cells.has(cellKey(a,b))?bits:bits|(1<<n),0)
    }
  }
  for(const pair of pages.cells)add(...pair)
  lib.hooks.add=add;lib.hooks.remove=remove
  lib.listeners.add(edges);edges()
  const outer=new Map(),tmp=new T.Matrix4(),frustum=new T.Frustum()
  const common={...parameters,origin:{value:new T.Vector2()},localStep:{value:1},detailed:{value:0},
    patchHeight:{value:survey},deposit:{value:textures['duff.normal.jpg']},localBox:{value:new T.Vector4(0,0,1,1)}}
  const lowMaterials=[fs,depthFS].map(fragmentShader=>new T.ShaderMaterial({vertexShader:vs,fragmentShader,uniforms:common,side:T.DoubleSide}))
  function addCoarse(w,h,stride,center,depth){
    const key=[w,h,stride].join('-')
    let group=outer.get(key)
    if(!group){
      group=new T.InstancedMesh(mesh(w,h,1,stride,0),lowMaterials[depth],pieces.size)
      group.name='ground/'+key+'-survey'
      group.count=0;group.frustumCulled=false;group.matrixAutoUpdate=false
      group.instanceMatrix.setUsage(T.DynamicDrawUsage)
      scene.add(group);outer.set(key,group)
    }
    group.setMatrixAt(group.count++,tmp.makeTranslation(center.x-w*.5,0,center.z-h*.5))
  }
  return (pass,eye,view)=>{
    const depth=+(pass==='depth'),reflect=pass==='reflection'
    backdrop.visible=!depth
    frustum.setFromProjectionMatrix(tmp.multiplyMatrices(view.projectionMatrix,view.matrixWorldInverse))
    for(const b of outer.values())b.count=0
    for(const {part,mats,w,h,center,fine,sides} of pieces.values()){
      part.visible=false
      if(!frustum.intersectsSphere(part.boundingSphere))continue
      const dx=Math.abs(center.x-eye.x),dz=Math.abs(center.z-eye.z)
      const dist=Math.max(0,dx-w*.5,dz-h*.5)
      if(!fine){
        addCoarse(w,h,dist<98?1:dist<169?2:dist<314?4:8,center,depth)
        continue
      }
      const main=dist<5.4?1:dist<16?2:dist<35?4:8
      const stride=Math.min(fine,Math.max(depth?2:reflect?4:1,main))
      part.visible=true;part.material=mats[depth]
      part.geometry=mesh(w,h,fine,stride,sides)
    }
    for(const b of outer.values()){
      b.material=lowMaterials[depth]
      b.visible=b.count>0
      b.instanceMatrix.clearUpdateRanges()
      if(b.count){
        b.instanceMatrix.addUpdateRange(0,b.count*16)
        b.instanceMatrix.needsUpdate=true
      }
    }
  }
}
