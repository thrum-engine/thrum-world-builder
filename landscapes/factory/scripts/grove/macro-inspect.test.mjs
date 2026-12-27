import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,readFileSync,rmSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {BoxGeometry} from 'three'
import sharp from 'sharp'
import {inspectSurfaces,renderView} from './macro-inspect.mjs'

function box(x,y,z){
  const {attributes:a,index}=new BoxGeometry(x,y,z).translate(0,y/2,0)
  const surface={p:a.position.array,n:a.normal.array,uv:a.uv.array,i:index.array,
    count:a.position.count,material:'ochre',paint:{tint:[.43,.23,.09]}}
  return {name:'Timber <A> & B',parts:()=>[surface],tags:{inspect:[]}}
}

test('six measured views fit a long beam, repair an empty detail and reproduce the same sheet',async t=>{
  const root=mkdtempSync(join(tmpdir(),'grove-sheet-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const model=box(6,.08,.28),file=join(root,'review.png')
  model.tags.inspect.push({name:'Off target',eye:[0,12,2],point:[0,12,0],width:.01})
  const {views,panels,misses}=await inspectSurfaces(model,{},file,192)
  assert.equal(panels,6)
  assert.deepEqual(misses,['Off target'])
  assert.deepEqual(views.map(v=>v.name),['Front','High angle','Reverse','Base detail','Upper surface','Rear detail'])
  for(const [i,v] of views.entries()){
    assert(v.coverage>0&&v.coverage<=1)
    if(i<3)assert.equal(v.edge,0)
    else assert(v.width<views[i-3].width)
    const [x,y,z]=v.hit
    assert(Math.abs(x)<=3.00001&&y>=-.00001&&y<=.08001&&Math.abs(z)<=.14001)
  }
  const bytes=readFileSync(file)
  const {width,height}=await sharp(bytes).metadata()
  assert(width>3*192&&height>2*192)
  await inspectSurfaces(model,{},file,192)
  assert.deepEqual(readFileSync(file),bytes)
  await assert.rejects(inspectSurfaces(model,{},file,127),/panel size/)
  await assert.rejects(inspectSurfaces({...model,parts:()=>[]},{},file,192),/Empty Front/)
  assert.deepEqual(readFileSync(file),bytes)
})

test('a close inspection across a long face clips in eye space and preserves the original surface coordinates',()=>{
  const W=101,H=73,eye=[0,0,0],target=[0,0,-1]
  // depth = 0.4 + y. The lower edge is behind the camera. One face
  // has two hidden corners and the other has one. Both cover the frame.
  const p=[-1,-1,.6,1,-1,.6,1,1,-1.4,-1,1,-1.4]
  const i=[0,1,2,2,3,0],part={p,i,count:4,paint:{},frontOnly:true}
  const model={parts:()=>[part]}
  part.shade=(buf,offset,eye,a,b,c,u,v,w,back)=>{
    assert(!back&&Math.abs(u+v+w-1)<1e-6&&Math.min(u,v,w)>=-1e-6)
    for(let k=0;k<2;k++)buf[offset+k]=Math.round(128+100*(p[3*a+k]*u+p[3*b+k]*v+p[3*c+k]*w))
    buf[offset+2]=255
  }
  const stats={},buf=renderView(model,{},eye,target,60,W,H,{stats})
  const f=H*.5/Math.tan(Math.PI/6)
  assert.equal(stats.pixels,W*H)
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const v=(H*.5-y-.5)/f,z=.4/(1-v),k=(y*W+x)*3
    assert.equal(buf[k+2],255)
    assert(Math.abs(buf[k]-(128+100*(x+.5-W*.5)*z/f))<.501)
    assert(Math.abs(buf[k+1]-(128+100*v*z))<.501)
  }
  part.i=[...i].reverse()
  renderView(model,{},eye,target,60,W,H,{stats})
  assert.equal(stats.pixels,0)
  part.i=i
  for(let j=2;j<p.length;j+=3)p[j]=-.004
  renderView(model,{},eye,target,60,W,H,{stats})
  assert.equal(stats.pixels,0)
})

test('reproject the actual hit in a rectangular frame and respect transparent texels',()=>{
  const model=box(1,1,1),eye=[0,.5,2],p=[0,.5,0],stats={}
  const buf=renderView(model,{},eye,p,60,101,63,{stats})
  const mid=(31*101+50)*3
  assert(buf[mid]>buf[mid+1]&&buf[mid+1]>buf[mid+2])
  assert.deepEqual(stats.hit,[0,.5,.5])
  model.parts()[0].paint.base='leaf'
  const empty={}
  renderView(model,{leaf:{w:1,h:1,mask:true,data:Buffer.of(30,80,40,0)}},eye,p,60,101,63,{stats:empty})
  assert.equal(empty.pixels,0)
  assert.equal(empty.hit,undefined)
})
