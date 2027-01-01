// A feature that goes wrong on purpose, to prove that the page carries on. ?fault=attach, step, shader (the skin's), bend, mesh (its own),
// late (its own, while it is still loading), own (in a picture it draws for itself, once), empty (body data that is not there), short (body data
// for some of the vertices only, a moment after loading), hollow (its own mesh loses its data later on), draw (throws in the middle of the
// picture), slow, stuck, touch, dispose or bare.

export function attach(stage){
  const kind=new URLSearchParams(location.search).get('fault')
  const mess=new stage.T.Mesh(new stage.T.SphereGeometry(.02),new stage.T.MeshBasicMaterial({color:'#f0f'}))
  mess.position.set(.3,1.5,0)
  stage.scene.add(mess) // a careless feature leaves this lying about
  if(kind==='attach')throw new Error('I was told to fail while starting')
  if(kind==='bare')stage.uniforms.suit.value=0 // takes the suit away and then falls over
  if(kind==='stuck')return new Promise(()=>{})
  if(kind==='shader')stage.patch(stage.body,'faults',s=>{s.fragmentShader=s.fragmentShader.replace('#include <color_fragment>','#include <color_fragment>\nthis is not a shader;')})
  if(kind==='mesh')mess.material=new stage.T.ShaderMaterial({vertexShader:'void main(){gl_Position=vec4(position,1.);}',fragmentShader:'void main(){gl_FragColor=missing;}'})
  if(kind==='late'){mess.material=new stage.T.ShaderMaterial({vertexShader:'void main(){gl_Position=vec4(position,1.);}',fragmentShader:'void main(){gl_FragColor=missing;}'});return new Promise(r=>setTimeout(()=>r({step(){}}),2500))}
  if(kind==='own'){
    const {T,renderer}=stage,scene=new T.Scene(),to=new T.WebGLRenderTarget(4,4),was=renderer.getRenderTarget()
    scene.add(new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({vertexShader:'void main(){gl_Position=vec4(position,1.);}',fragmentShader:'void main(){gl_FragColor=vec4(1.--0.5);}'})))
    renderer.setRenderTarget(to);renderer.render(scene,new T.Camera());renderer.setRenderTarget(was)
  }
  if(kind==='empty')stage.body.geometry.setAttribute('faults',new stage.T.BufferAttribute(undefined,1))
  if(kind==='bend')stage.deform('faults',{pars:'',code:'transformed.y+=notDeclared;',uniforms:{}})
  let n=0
  return {
    step(){
      n++
      if((kind==='step'&&n>30)||kind==='bare')throw new Error('I was told to fail while running')
      if(kind==='short'&&n===20)stage.body.geometry.setAttribute('faults',new stage.T.BufferAttribute(new Float32Array(300),1))
      if(kind==='hollow'&&n===20)mess.geometry.setAttribute('position',new stage.T.BufferAttribute(undefined,3))
      if(kind==='draw'&&n===20)mess.material=new Proxy(mess.material,{get(t,k){if(k==='visible')throw new TypeError('I was told to fail while being drawn');return t[k]}})
      if(kind==='slow'){const until=performance.now()+70;while(performance.now()<until);}
    },
    touch(){if(kind==='touch')throw new Error('I was told to fail when touched');return null},
    dispose(){if(kind==='dispose')throw new Error('I was told to fail while leaving');stage.scene.remove(mess)}
  }
}
