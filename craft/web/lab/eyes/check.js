// Counts what must never be seen: the eyeball in front of a lid that should cover it, any of it once the lids are shut, the inside of a lid, and the
// inside of the head through a gap, and the place behind the head through a hole. Every pixel says what it shows and how far away that is. Everything is drawn, then the lids and the body again
// without the eyes: where an eye was seen although the skin of a lid lies right behind it, it has broken through. Nothing is judged by colour.
// The page must hold its own drawing still meanwhile.

import * as T from 'three'

const DEG=Math.PI/180
const FROM={front:[0,0,1],side:[1,.02,.18],below:[.12,-.62,1],above:[.05,.62,1],nose:[-.55,.05,1]}

export async function leaks(stage,eyes,{size=640,wide=.040,steps=11,views=Object.keys(FROM),gazes=[[0,0],[-30,0],[30,0],[0,20],[0,-25],[-24,16],[24,16],[-24,-20],[24,-20]],near=.003,both=true,level=0,after=()=>{},tell=()=>{},see=null}={}){
  const {renderer,scene,body}=stage,{lids,balls,wet,rest,about}=eyes,gl=renderer.getContext()
  const target=new T.WebGLRenderTarget(size,size,{type:T.FloatType,minFilter:T.NearestFilter,magFilter:T.NearestFilter}),pixels=new Float32Array(4*size*size),bare=new Float32Array(4*size*size)
  const camera=new T.PerspectiveCamera(8,1,.05,5),dark=new T.Color(0,0,0),per=about.columns*about.rows
  const front=about.edge-2 // from this row of the strip outward it is skin
  // ---- what each surface writes, with its row in the strip and its distance: 1 eyeball, 2 corner tissue, 3 lid from outside, 4 lid from behind, 5 body, 6 body from inside
  const second=(()=>{const S=lids.store;let i=per;while(i<lids.n&&S[32*i+10]<-50)i++;return i})()
  const skin=new T.MeshDepthMaterial({side:T.DoubleSide,blending:T.NoBlending})
  skin.onBeforeCompile=(s,r)=>{
    body.customDepthMaterial.onBeforeCompile(s,r)
    s.vertexShader=s.vertexShader.replace('void main() {','flat varying vec2 vWhat;\nvoid main() {').replace('#include <project_vertex>',`#include <project_vertex>
vWhat=vec2(lidStrip<0?-1.:float((lidStrip<${second}?lidStrip:lidStrip-${second})%${about.rows}),0.);`)
    s.fragmentShader='flat varying vec2 vWhat;void main(){gl_FragColor=vec4(vWhat.x<0.?(gl_FrontFacing?5.:6.):(gl_FrontFacing?3.:4.),vWhat.x,1./gl_FragCoord.w,1.);}'
  }
  skin.customProgramCacheKey=()=>'eye-check-skin|'+body.customDepthMaterial.customProgramCacheKey()
  const inner=what=>new T.ShaderMaterial({side:T.DoubleSide,vertexShader:'void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:`void main(){gl_FragColor=vec4(${what}.,0.,1./gl_FragCoord.w,1.);}`})
  const swaps=[...balls.map(b=>[b.mesh,inner(1)]),...wet.meshes.filter(m=>/corner/.test(m.name)).map(m=>[m,inner(2)])]
  const hidden=[],was=new Map()
  scene.traverse(o=>{if((o.isMesh||o.isPoints||o.isLine)&&o!==body&&o!==lids.mesh&&!swaps.some(([m])=>m===o)&&o.visible){hidden.push(o);o.visible=false}})
  const old={target:renderer.getRenderTarget(),background:scene.background,tone:renderer.toneMapping,skin:body.material,shadow:renderer.shadowMap.autoUpdate,clear:renderer.getClearColor(new T.Color()),alpha:renderer.getClearAlpha(),close:{...eyes.close},gaze:{...eyes.gaze},wide:eyes.wide,idle:eyes.idle}
  scene.background=null;renderer.toneMapping=T.NoToneMapping;renderer.shadowMap.autoUpdate=false
  body.material=skin
  for(const [m,k] of swaps){was.set(m,m.material);m.material=k}
  const out={pictures:0,beyond:0,shut:0,inside:0,through:0,hole:0,worst:null,area:0,byView:{},byStep:Array(steps).fill(0)},mm=wide*1000/size,P=new T.Vector3(),D=new T.Vector3(),Q=new T.Quaternion()
  eyes.idle=false
  const level0=eyes.levels.fixed
  eyes.levels.fixed=level
  try{
    for(let k=0;k<steps;k++){tell(out.pictures);await new Promise(r=>setTimeout(r));for(const [yaw,pitch] of gazes){
      const close=k/(steps-1)
      Object.assign(eyes.close,{left:close,right:close});Object.assign(eyes.gaze,{on:true,yaw,pitch})
      eyes.settle(0,stage.time)
      scene.updateMatrixWorld()
      for(const side of both?[0,1]:[0])for(const v of views){
        const e=eyes.forms[side],f=FROM[v]
        P.set(e.centre[0],e.centre[1]+.001,e.centre[2]+.009).applyMatrix4(rest.matrixWorld)
        D.set(side?-f[0]:f[0],f[1],f[2]).applyQuaternion(Q.setFromRotationMatrix(rest.matrixWorld)).normalize()
        camera.position.copy(P).addScaledVector(D,wide/2/Math.tan(4*DEG));camera.lookAt(P);camera.updateMatrixWorld()
        const take=into=>{renderer.setRenderTarget(target);renderer.setClearColor(dark,0);renderer.clear();renderer.render(scene,camera);renderer.readRenderTargetPixels(target,0,0,size,size,into)}
        for(const [m] of swaps)m.visible=false
        take(bare)
        for(const [m] of swaps)m.visible=true
        take(pixels)
        let beyond=0,shut=0,inside=0,through=0
        for(let i=0;i<pixels.length;i+=4){
          const what=pixels[i]
          if(what===1||what===2){
            if(bare[i]===3&&bare[i+1]>=front&&bare[i+2]-pixels[i+2]<near)beyond++
            if(close===1)shut++
          }else if(what===4)inside++
          else if(what===6)through++
        }
        // Nothing at all, with something all round it: what is empty and hangs together with the border of the picture lies beside the head.
        const outside=new Uint8Array(size*size),todo=[];let hole=0
        const empty=i=>pixels[4*i]===0&&!outside[i]&&(outside[i]=1,todo.push(i))
        for(let i=0;i<size;i++){empty(i);empty(size*(size-1)+i);empty(size*i);empty(size*i+size-1)}
        while(todo.length){const i=todo.pop(),x=i%size;if(x)empty(i-1);if(x<size-1)empty(i+1);if(i>=size)empty(i-size);if(i<size*(size-1))empty(i+size)}
        for(let i=0;i<size*size;i++)if(pixels[4*i]===0&&!outside[i])hole++
        see?.({v,side,close,yaw,pitch,beyond,shut,inside,through,hole,size,pixels,bare,front,near}) // for whoever wants to paint the finds
        out.pictures++;out.beyond+=beyond;out.shut+=shut;out.inside+=inside;out.through+=through;out.hole+=hole
        const all=beyond+shut+inside+through+hole,b=out.byView[v]??={beyond:0,shut:0,inside:0,through:0,hole:0};b.beyond+=beyond;b.shut+=shut;b.inside+=inside;b.through+=through;b.hole+=hole;out.byStep[k]+=all
        if(all*mm*mm>out.area){out.area=all*mm*mm;out.worst=`${(all*mm*mm).toFixed(2)} mm² from ${v}, ${side?'right':'left'} eye, ${Math.round(close*100)}% shut, looking ${yaw}, ${pitch}`;out.at={v,side,close,yaw,pitch,beyond,shut,inside,through}}
      }
    }}
  }finally{
    eyes.levels.fixed=level0
    body.material=old.skin
    for(const [m,k] of was)m.material=k
    for(const [,m] of swaps)m.dispose()
    for(const o of hidden)o.visible=true
    renderer.setRenderTarget(old.target);scene.background=old.background;renderer.toneMapping=old.tone;renderer.shadowMap.autoUpdate=old.shadow;renderer.setClearColor(old.clear,old.alpha)
    Object.assign(eyes.close,old.close);Object.assign(eyes.gaze,old.gaze);eyes.wide=old.wide;eyes.idle=old.idle
    target.dispose();skin.dispose()
    after()
    eyes.settle(0,stage.time)
  }
  return out
}
