import test from 'node:test'
import assert from 'node:assert/strict'
import {apron} from './apron.mjs'
import {assembly} from './recipe.mjs'
import {shooting} from './thrum-scene.mjs'

const world={grid:{step:1,origin:[-64,-80],width:144,length:112},river:{enabled:false}}
const plane=(x,z)=>12+x*.125+z*.25
const ridge=(x,z)=>plane(x,z)+3*Math.sin(.21*x+.09*z)+5*Math.exp(-((x-51)**2+(z+39)**2)/117)
const rect=[-32,-48,32,16]
test('the terrain outside the walking window is watertight and the tree anchors follow the emitted triangles',()=>{
  const {positions:p,indices:idx,height,stats}=apron(world,rect,ridge)
  const edges=new Map()
  let area=0
  for(let i=0;i<idx.length;i+=3){
    const t=idx.slice(i,i+3)
    const [a,b,c]=t.map(k=>p.slice(3*k,3*k+3))
    const y=(b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2])
    assert(y>0)
    area+=y*.5
    for(const [u,v] of [[.33,.23],[.016,.71],[.79,.16]]){
      const [x,h,z]=a.map((f,k)=>f*u+b[k]*v+(1-u-v)*c[k])
      assert(Math.abs(height(x,z)-h)<1e-5)
    }
    for(let k=0;k<3;k++){
      const u=t[k],v=t[(k+1)%3]
      const key=u<v?u+','+v:v+','+u
      edges.set(key,(edges.get(key)??0)+1)
    }
  }
  assert.equal(area,144*112-64*64)
  assert.equal(stats.triangles,idx.length/3)
  let boundary=0
  for(const [key,n] of edges){
    if(n===2)continue
    assert.equal(n,1)
    const [a,b]=key.split(',').map(k=>p.slice(3*k,3*k+3))
    assert.equal(Math.hypot(a[0]-b[0],a[2]-b[2]),1)
    assert(a[0]===b[0]?[-64,-32,32,80].includes(a[0]):[-80,-48,16,32].includes(a[2]))
    boundary++
  }
  assert.equal(boundary,2*(144+112+64+64))
  assert.deepEqual(apron(world,rect,ridge).indices,idx)
  const flat=apron(world,rect,plane)
  assert(flat.stats.triangles<flat.stats.regular)
  assert(apron(world,[...rect.slice(0,3),13],plane))
  assert.equal(apron(world,[...rect.slice(0,3),13.5],plane),null)
  assert.equal(apron(world,[-64,-80,80,32],plane),null)
})

test('surface overrides select the retained source and keep the layer used by the game',()=>{
  const world={canopy:'fir',understory:{}}
  const choice=o=>assembly({...world,materials:{layers:{duff:o}}})
  const swapped=choice({source:'tread',gain:.84,depth:.56,roughness:.71})
  assert(swapped.inputs.includes('tread')&&swapped.includes.includes('duff')&&!swapped.inputs.includes('duff'))
  assert.throws(()=>choice({source:'../tread'}))
  assert.throws(()=>choice({source:'tread',roughness:1.9}))
  assert.throws(()=>choice({source:'tread',wrongKey:4}))
})

test('out-of-range light fixtures are rejected before reaching Thrum',()=>{
  const probe={shots:[{eye:[0,1.65,0]}],extent:[1280,720],sun:[205,6]}
  const light={position:[0,7,3],candela:[2800,1240,210],radius:13}
  const make=fixture=>shooting(probe,{world},'stills',{lights:[{...light,...fixture}]})
  assert.deepEqual(make({}).lights,[light])
  assert.throws(()=>make({candela:[0,0,10001]}))
  assert.throws(()=>make({radius:129}))
})


test('neutral photography costs no pass and grading settings are bounded',()=>{
  const probe={shots:[{eye:[0,1.66,0]}],extent:[1280,720],sun:[331,2]}
  const make=look=>shooting(probe,{world},'stills',{look})
  assert(!make({}).look)
  assert(!make({shadow:[1,1,1],saturation:1}).look)
  assert.equal(make({saturation:1.22}).look.saturation,1.22)
  assert.throws(()=>make({contrast:1.501}))
  assert.throws(()=>make({shadow:[.95,.85]}))
  assert.throws(()=>make({roll:-.2}))
})


// Negative survey origins and partial survey edges are common in imported
// maps. Count every shared edge, including the last 25 cm of a corner.
test('adaptive survey tiles meet an offset fine window without T-junctions',()=>{
  for(const [w,h,inner] of [[144,112,[-32,-40,32,8]],[77,85,[-41,-62,-8,-17]],[48,40,[-62,-78,-25,-51]]]){
    const spec={...world,grid:{...world.grid,width:w,length:h}}
    // Piecewise linear along the edges of a one-metre survey.
    const samples=(x,z)=>{
      const i=Math.floor(x),j=Math.floor(z),u=x-i,v=z-j
      return ridge(i,j)*(1-Math.max(u,v))+ridge(i+1,j+1)*Math.min(u,v)+ridge(i+(u>v),j+(v>=u))*Math.abs(u-v)
    }
    const {indices,positions:p,height,stats}=apron(spec,inner,samples,{edgeStep:.25})
    const open=new Map(),vertices=new Set()
    let area=0
    for(let i=0;i<indices.length;i+=3){
      const ids=indices.slice(i,i+3)
      const [a,b,c]=ids.map(k=>p.slice(3*k,3*k+3))
      const face=(b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2])
      assert(face>0);area+=face/2
      const [x,y,z]=a.map((v,k)=>(v+2*b[k]+3*c[k])/6)
      assert(Math.abs(height(x,z)-y)<1e-5)
      for(let j=0;j<3;j++){
        const a=ids[j],b=ids[(j+1)%3]
        if(!open.delete(b+'/'+a)){
          assert(!open.has(a+'/'+b))
          open.set(a+'/'+b,[a,b])
        }
      }
    }
    const [l,t,r,b]=inner
    let fine=0,outer=0
    for(const [a,d] of open.values()){
      const [x,y,z]=p.slice(3*a,3*a+3),[u,,v]=p.slice(3*d,3*d+3)
      const dist=Math.hypot(u-x,v-z)
      assert(Math.abs(samples(x,z)-y)<1e-5)
      if((x===u&&[l,r].includes(x)&&Math.min(z,v)>=t&&Math.max(z,v)<=b)||
         (z===v&&[t,b].includes(z)&&Math.min(x,u)>=l&&Math.max(x,u)<=r)){
        assert.equal(dist,.25)
        vertices.add(x+'/'+z)
        fine++
      }else{
        assert(x===u&&[-64,-64+w].includes(x)||z===v&&[-80,-80+h].includes(z))
        assert.equal(dist,1)
        outer++
      }
    }
    assert.equal(area,w*h-(r-l)*(b-t))
    assert.equal(outer,2*(w+h))
    assert.equal(fine,8*(r-l+b-t))
    assert.equal(vertices.size,fine)
    assert.equal(stats.extra,6*(r-l+b-t))
  }
})

