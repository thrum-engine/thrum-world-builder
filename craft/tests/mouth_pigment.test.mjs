import test from 'node:test'
import assert from 'node:assert/strict'
import {outline} from '../web/lab/mouth/outline.js'
import {Red} from '../web/lab/mouth/red.js'

test('only the master-registered pigment follows the calibrated edge directly',()=>{
  const uniforms={mouthRegistered:{value:0},mouthStrong:{value:{set(){}}}}
  const about={}
  const host={lips:{data:{about}},uniforms,exposed(){}}
  const run=portrait=>{ Red.prototype.lines.call(host,null,{},portrait);return uniforms.mouthRegistered.value }
  const fitted={red:[[1],[1]],shape:{}}
  assert.equal(run(fitted),0)
  about.registration={master:'original-pair'}
  assert.equal(run(fitted),1)
  assert.equal(run({shape:{}}),0)
  assert.equal(run(undefined),0)
})

// Feed two different lips through the actual atlas sampler. The brightest
// and darkest texels are those trapped in the closed contact at rest.
function atlas(empty=false){
  const first={},pass=[],clear={}
  const renderer={
    autoClear:false,target:first,getRenderTarget(){return this.target},
    getClearColor:()=>clear,getClearAlpha:()=>.7,
    setClearColor(c,a){this.clear=[c,a]},setRenderTarget(t){this.target=t},
    render(scene){pass.push(scene.children[0].material.uniforms.colour.value)},
    readRenderTargetPixels(target,x,y,w,h,raw){
      assert.equal(this.target,target)
      for(let y=0;y<h;y++)for(let x=0;x<w;x++){
        const upper=x<w/2,lip=y<80,contact=y<16
        const base=lip?[64,upper?160:175,255,140]:[78,65,0,140]
        const colour=contact?[0,255]:upper?[119,125]:[136,132]
        if(!empty)raw.set(pass.at(-1)?colour:base,4*(x+y*w))
      }
    }
  }
  const result=outline(renderer,{}, {ring:[[],[]]},null,null)
  assert.deepEqual(pass,[false,true])
  assert.equal(renderer.target,first)
  assert.equal(renderer.autoClear,false)
  assert.deepEqual(renderer.clear,[clear,.7])
  return result
}

test('the extension carries pigment and residuals from the same material on each lip',()=>{
  const {inside,residual}=atlas()
  const at=(s,i)=>[...s.subarray(i*2,i*2+2)].map(v=>Math.round(v*255))
  for(let i=0;i<33;i++){
    assert.deepEqual(at(inside,i),[64,160])
    assert.deepEqual(at(inside,i+33),[64,175])
    assert.deepEqual(at(residual,i),[119,125])
    assert.deepEqual(at(residual,i+33),[136,132])
  }
})

test('an absent atlas has zero residual and legacy shaders do not read nonexistent channels',()=>{
  assert.ok(atlas(true).residual.every(v=>Math.round(255*v)===128))
  assert.doesNotMatch(Red.colour('vec4 p4=skinRead();'),/skinFair|skinRosy/)
  const body=Red.colour('uniform float skinFairRange,skinRosyRange;vec4 p4=skinRead();')
  assert.match(body,/skinFair=mix\(skinFair,.*mouthCarry\)/)
  assert.match(body,/skinRosy=mix\(skinRosy,.*mouthCarry\)/)
})

test('master contact has independent losses and widths at material stations',()=>{
  const make=()=>({value:Array.from({length:33},()=>({set(...q){this.q=q}}))})
  const uniforms={mouthClosure:{value:0},mouthSeam:make(),mouthContact:make()}
  const table=Array.from({length:33},(_,i)=>[[i,2,3,.4],[5,i+7,6,.8]])
  const stations=table.map((_,i)=>i)
  stations[14]=14.5
  const host={uniforms}
  const run=()=>Red.prototype.contact.call(host,table,stations)
  run()
  assert.equal(uniforms.mouthClosure.value,1)
  assert.deepEqual(uniforms.mouthSeam.value[14].q,[2,.4,21.5,.8])
  assert.deepEqual(uniforms.mouthContact.value[14].q,[14.5,3,5,6])
  assert.equal(uniforms.mouthContact.value[32].q[0],32)
  const ratios=new Float32Array(2*33).fill(1)
  ratios[28]=.5
  Red.prototype.compression.call(host,ratios)
  assert.deepEqual(uniforms.mouthSeam.value[14].q,[1.5,.4,21.5,.8])
  assert.deepEqual(uniforms.mouthContact.value[14].q,[10.875,2.25,5,6])
  Red.prototype.compression.call(host,null)
  assert.deepEqual(uniforms.mouthContact.value[14].q,[14.5,3,5,6])
  table[10][1][3]=0
  assert.throws(run,/Invalid measured lip contact/)
  table[10][1][3]=NaN
  assert.throws(run,/Invalid measured lip contact/)
})
