import {test} from 'node:test'
import assert from 'node:assert/strict'
import {Flesh} from '../web/flesh.js'

// A block of flesh on a slab of bone.
function block(nx=5,ny=5,nz=5,h=.035){
  const id=(i,j,k)=>(i*ny+j)*nz+k,rest=[],move=[],tets=[]
  for(let i=0;i<nx;i++)for(let j=0;j<ny;j++)for(let k=0;k<nz;k++){rest.push(i*h,j*h,k*h);move.push(k===0?0:Math.min(1,k/3))}
  const paths=[[0,1,3,7],[0,3,2,7],[0,2,6,7],[0,6,4,7],[0,4,5,7],[0,5,1,7]]
  for(let i=0;i<nx-1;i++)for(let j=0;j<ny-1;j++)for(let k=0;k<nz-1;k++){
    const c=[...Array(8).keys()].map(b=>id(i+(b&1),j+(b>>1&1),k+(b>>2&1)))
    for(const p of paths)tets.push(...p.map(q=>c[q]))
  }
  const n=move.length,joints=new Uint32Array(4*n),weights=new Float32Array(4*n)
  for(let i=0;i<n;i++)weights[4*i]=1
  return {count:n,rest:new Float32Array(rest),move:new Float32Array(move),joints,weights,tets:new Uint32Array(tets)}
}
const at=(x=0,y=0,z=0)=>[1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]
const reach=f=>{let m=0;for(let i=0;i<f.count;i++)m=Math.max(m,Math.hypot(f.shift[4*i],f.shift[4*i+1],f.shift[4*i+2]));return m*1000}

test('flesh at rest stays where the sculpt put it',()=>{
  const f=new Flesh(block())
  f.aim(at());f.settle()
  for(let i=0;i<240;i++){f.aim(at());f.step(1/60)}
  assert.ok(reach(f)<1,`drifted ${reach(f)} mm`)
})

test('a jolt makes it lag, swing and come back without turning inside out',()=>{
  const f=new Flesh(block())
  f.aim(at());f.settle()
  let peak=0,low=1
  for(let i=0;i<30;i++){f.aim(at(0,.1*Math.min(1,i/6),0));f.step(1/60);peak=Math.max(peak,reach(f));low=Math.min(low,f.squeeze())}
  assert.ok(peak>4,`barely moved: ${peak} mm`)
  assert.ok(low>.4,`volume fell to ${low}`)
  for(let i=0;i<240;i++){f.aim(at(0,.1,0));f.step(1/60)}
  assert.ok(reach(f)<1.5,`never settled: ${reach(f)} mm`)
})

test('a pressing hand dents it and the dent recovers',()=>{
  const f=new Flesh(block())
  f.aim(at());f.settle()
  f.poke={point:[.07,.07,.155],radius:.035}
  let low=1
  for(let i=0;i<60;i++){f.aim(at());f.step(1/60);low=Math.min(low,f.squeeze())}
  assert.ok(reach(f)>5);assert.ok(low>.15,`volume fell to ${low}`)
  f.poke=null
  for(let i=0;i<240;i++){f.aim(at());f.step(1/60)}
  assert.ok(reach(f)<1.5)
})

test('one slow frame does not blow it up',()=>{
  const f=new Flesh(block())
  f.aim(at());f.settle();f.aim(at(.4,0,0));f.step(1)
  for(let i=0;i<240;i++){f.aim(at(.4,0,0));f.step(1/60)}
  assert.ok(reach(f)<2);assert.ok(f.squeeze()>.8)
})

// A joint already changes the shape and spacing of its skin anchors.
// A lattice cell near a fold may even span two otherwise distant limbs.
function hinge(){
  const data=block()
  for(let i=0;i<data.count;i++){
    const u=data.rest[3*i]/.14
    data.joints[4*i+1]=1
    data.weights[4*i]=1-u
    data.weights[4*i+1]=u
  }
  return new Flesh(data)
}
function bent(a){
  const c=Math.cos(a),s=Math.sin(a)
  return [...at(),c,s,0,0,-s,c,0,0,0,0,1,0,.07*(1-c),-.07*s,0,1]
}

test('holding a bent joint creates no secondary force on a resting surface',()=>{
  const f=hinge()
  f.aim(bent(-.82));f.settle()
  for(let i=0;i<60;i++)f.step(1/60)
  assert.ok(reach(f)<.01,`pose alone displaces tissue by ${reach(f)} mm`)
})

test('bending has inertia and returns to the new pose, including at a half turn',()=>{
  const f=hinge()
  f.aim(bent(0));f.settle()
  let lag=0
  for(let i=1;i<=30;i++){f.aim(bent(-Math.PI*i/30));f.step(1/60);lag=Math.max(lag,reach(f))}
  assert.ok(lag>1&&lag<100,`peak lag ${lag} mm`)
  for(let i=0;i<180;i++)f.step(1/60)
  assert.ok(reach(f)<.1,`did not settle: ${reach(f)} mm`)
})

test('pressing the same bent arm after a rigid change of frame gives the same displacement',()=>{
  const a=hinge(),b=hinge()
  // Rotate a quarter turn around Y and translate. Apply to both bones and the finger.
  const transform=([x,y,z])=>[.35+z,.12+y,.24-x]
  const M=bent(-.93),N=M.slice()
  for(let i=0;i<32;i+=4){
    const [x,y,z]=M.slice(i,i+3)
    const p=(i%16===12)?transform([x,y,z]):[z,y,-x]
    N.splice(i,3,...p)
  }
  a.aim(M);b.aim(N);a.settle();b.settle()
  const point=Array.from(a.x.slice(-3));point[2]+=.012
  a.poke={point,radius:.03}
  b.poke={point:transform(point),radius:.03}
  let largest=0
  for(let i=0;i<100;i++){
    if(i===22)a.poke=b.poke=null
    a.step(1/60);b.step(1/60)
    largest=Math.max(largest,reach(a))
    for(let k=0;k<a.x.length;k+=3){
      const p=transform(a.x.subarray(k,k+3))
      for(let j=0;j<3;j++)assert.ok(Math.abs(p[j]-b.x[k+j])<1e-8,`at frame ${i} vertex ${k/3} dimension ${j}, error ${p[j]-b.x[k+j]}`)
    }
  }
  assert.ok(largest>5&&reach(a)<.1)
})

