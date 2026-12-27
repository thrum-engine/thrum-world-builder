import test from 'node:test'
import assert from 'node:assert/strict'
import {stoneGrain} from './mineral.mjs'
import {reduceLevel} from './mips.mjs'

test('stone grain keeps the entire normal and a neutral flat plane across mips',()=>{
  const size=16,base=Buffer.alloc(3*size*size,112),normal=Buffer.alloc(base.length)
  for(let i=0;i<normal.length;i+=3)normal.set([128,121,255],i)
  const data=stoneGrain(base,normal,size,size)
  for(let j=0;j<data.length;j+=4){
    assert.deepEqual([...data.slice(j,j+4)],[128,121,255,128])
  }
  assert.equal(reduceLevel(data,size,size,'linear')[3],128)
  assert.throws(()=>stoneGrain(base,normal,size,20))
})

test('shifting the tiling source under a seam shifts its grain identically',()=>{
  const w=32,h=16,normal=Buffer.alloc(w*h*3)
  const sample=(dx,dy)=>{
    const a=Buffer.alloc(normal.length)
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const n=(x+dx)%w+(y+dy)%h*w
      a.set([70+((n*199)%133),n%243,180-((n*73)%119)],3*(y*w+x))
    }
    return stoneGrain(a,normal,w,h)
  }
  const a=sample(0,0),b=sample(3,5)
  let min=255,max=0
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const v=b[4*(y*w+x)+3]
    assert.equal(v,a[4*((y+5)%h*w+(x+3)%w)+3])
    min=Math.min(min,v);max=Math.max(max,v)
  }
  assert(min<85&&max>171)
})


test('the middle band survives the distance where a seam spans two to four pixels',()=>{
  const n=256,base=Buffer.alloc(n*n*3)
  for(let i=0;i<n*n;i++){
    const v=Math.round(116+15*Math.cos(i*2*Math.PI/32)+9*Math.sin(i*2*Math.PI/4))
    base.fill(v,i*3,i*3+3)
  }
  const bytes=stoneGrain(base,base,n,n)
  let min=255,max=0,ave=0
  for(let i=0;i<n;i+=8){
    let value=0
    for(let j=0;j<8;j++)value+=bytes[4*(i+j)+3]/8
    min=Math.min(min,value)
    max=Math.max(max,value)
    ave+=value*8/n
  }
  assert(Math.abs(ave-128)<1&&max-min>62)
})

