import test from 'node:test'
import assert from 'node:assert/strict'
import {webDetail,browserScale} from './browser-detail.mjs'
import {webTiming,distribution} from './browser-timing.mjs'
import {webFit,boundProducts,identify,equalWeights} from './browser-fit.mjs'
import {charge} from './surface-audit.mjs'
import {maple} from './maple.mjs'
import {topology} from './topology.mjs'
import {woodline} from './woodline.mjs'
import {ridges} from '../../viewers/grove/ridges.js'
import * as math from './math.mjs'

test('all vine maple tiers keep coherent winding, spacing and joint weights',()=>{
  for(let id=0;id<4;id++)for(let level=0;level<3;level++){
    const model=maple(id,level)
    const t=topology({name:model.name,parts:model.parts().map(p=>p.buffers())})
    assert(t.triangles>0)
    for(const n of [t.uvZero,t.degenerate,t.shading.inverted,t.shading.opposing,t.inconsistentWind])
      assert.equal(n,0,model.name)
  }
})
test('browser cooker selects only the resources used by the game',()=>{
  const files=['fir.cutout.png','bark.jpg','bark-normal.linear.png','tree.glb','wind.linear.png','unused.glb']
  const draws=[{mesh:'tree',color:'bark',normal:'bark-normal',mask:'wind'},{mesh:'tree',color:'fir'}]
  assert.deepEqual(boundProducts(files,draws),files.slice(0,5))
  assert.throws(()=>boundProducts(files.slice(1),draws),/Missing bound resources fir/)
  assert.equal(identify('bark-normal.linear.png'),'bark-normal')
  assert.equal(identify('fir.cutout.png'),'fir')
})
test('portable budget includes the mip tail and leaves room for alignment',()=>{
  assert.equal(charge(4,4,'RGBA8'),(16+4+1)*4)
  const images=['alluvium.jpg','breeze.linear.png'].map(name=>({name,width:1024,height:1024}))
  const plan=webFit(images,7*1024*1024)
  assert.deepEqual(plan.levels,{'alluvium.jpg':0,'breeze.linear.png':1})
  assert(plan.total+2*16384<=7*1024*1024)
  assert.throws(()=>webFit(images,20000),/alignment/)
})
test('the gills share the stem’s angular texels only when the mip budget permits',()=>{
  const pair=['stipe.jpg','lamella.jpg'].map(name=>({name,width:1024,height:1024}))
  const limit=charge(1024,1024,'RGBA8')+charge(1024,512,'RGBA8')+32768
  const p=webFit(pair,limit)
  assert.deepEqual(p.between['lamella.jpg'],[1024,512])
  assert.equal(p.total,limit-32768)
  const lean=webFit(pair,limit-1)
  assert(!lean.between?.['lamella.jpg'])
  assert(lean.total+32768<limit)
})

test('browser projections retain solid objects and share thinning across detail and material boundaries',()=>{
  const bytes=Buffer.alloc(28*9)
  for(let i=0;i<9;i++)bytes.writeUInt32LE(i%2?0xFFFFFFFE:i,28*i)
  const a={mesh:'mesh-tuft-2-0-blade',bank:[0,4],band:[.9,.2,0,4],shadow:true}
  const b={mesh:'mesh-tuft-2-1-blade',bank:[0,6],band:[.9,.2,4,10],shadow:true}
  const c={mesh:'mesh-rock-0-0-stone',bank:[6,3],band:[.3,.1,0,8],shadow:true}
  const input=[a,b,{...b,mesh:'mesh-tuft-2-1-culm'},c,{mesh:'soil'}]
  const full=webDetail(input,bytes)
  assert.equal(full.summary.before,19)
  assert.deepEqual(full.bytes,bytes)
  const p=webDetail(input,bytes,'balanced')
  assert.deepEqual(p,webDetail(input,bytes,'balanced'))
  assert.deepEqual(p.draws.map(d=>d.bank),[[0,2],[0,3],[0,3],[3,3],undefined])
  assert.equal(p.draws[0].band[3],p.draws[1].band[2])
  assert(p.draws[0].shadow&&!p.draws[1].shadow&&p.draws[3].shadow)
  assert.equal(a.band[3],4)
  assert.deepEqual(p.bytes.subarray(3*28),bytes.subarray(6*28))
  assert.throws(()=>webDetail([a],Buffer.alloc(28),'lean'))
  assert.throws(()=>webDetail(input,bytes,'unknown'))
})
test('benchmark separates callback, submission and camera progression',()=>{
  const rows=[11,11,11,12,13,13].map((n,i)=>({ready:[0,3,4].includes(i),clock:i*20,
    delta:20,cpuMs:3,capacity:8000+i,presented:n,metres:Math.min(12,n)}))
  const t=webTiming({rows})
  assert.equal(t.submittedHz,20)
  assert.equal(t.moving,1)
  assert.equal(t.missedInARow,2)
  assert.equal(t.presentIntervals.p50,20)
  assert.equal(t.peakWasmCapacity,8005)
  assert.equal(t.skipped,3)
  assert.equal(distribution([]).p95,null)
  assert.throws(()=>webTiming({rows:[rows[0],rows[4]]}))
})


test('compression-block wind weights collapse only under exact lookups',()=>{
  const texture=(size)=>({info:{width:size,height:size,channels:4},data:Buffer.alloc(size*size*4)})
  const src=texture(8),dst=texture(2)
  dst.data[4]=82
  for(let y=0;y<4;y++)for(let x=4;x<8;x++)src.data[(y*8+x)*4]=82
  assert.equal(equalWeights(src,dst,2),64)
  src.data[1]=1
  assert.throws(()=>equalWeights(src,dst,2),/0, 0/)
})
test('relief extension meets all four game edges and stays out of player cells',()=>{
  const width=72,length=80
  const grid={origin:[0,0],width,length}
  const world={grid,seed:36,river:{enabled:false,datum:0,fall:0}}
  const api={section:()=>({center:5,half:4}),...math}
  const terrain=Float32Array.from({length:(width+1)*(length+1)},(_,i)=>6+Math.sin(i))
  const hinterland={height:232,downstream:.47,strike:13,woods:{reach:90,spacing:9}}
  const r=ridges(world,terrain,api,hinterland)
  const border=new Set()
  for(let i=0;i<r.pos.length;i+=3){
    let x=r.pos[i],z=r.pos[i+2]
    if(x<0||x>width||z<0||z>length)continue
    assert(x===0||x===width||z===0||z===length)
    x=Math.round(x);z=Math.round(z)
    assert.equal(r.pos[i+1],terrain[z*(width+1)+x])
    border.add(x+','+z)
  }
  assert.equal(border.size,2*(width+length))
  const scene={world,hinterland,stream:{names:['a','b']}}
  const registry={a:{canopy:true,role:'adult',ranges:[17,464],height:20},b:{canopy:true,role:'snag',ranges:[9,200],height:21}}
  const trees=woodline(scene,registry,r)
  assert(trees.length>20)
  assert.deepEqual(trees,woodline(scene,registry,r))
  assert.equal(new Set(trees.map(t=>t.key)).size,trees.length)
  for(const p of trees){
    assert(p.outside&&p.asset==='a'&&p.y>0)
    assert(p.x<0||p.z<0||p.x>width||p.z>length)
  }
  assert(!woodline({...scene,hinterland:undefined},registry,r).length)
})


test('fir envelopes preserve the original needle silhouette and pin each folded bud to its parent',async()=>{
  const {conifers}=await import('./materials.mjs')
  const {footprint}=await import('./shoot.mjs')
  const {quadArea}=await import('./mask-quad.mjs')
  const {treeMesh,growFir}=await import('./fir.mjs')
  const {family,json}=await import('./files.mjs')
  const {mkdtempSync,rmSync}=await import('node:fs')
  const {tmpdir}=await import('node:os')
  const {join}=await import('node:path')
  const dir=mkdtempSync(join(tmpdir(),'grove-sprays-'))
  try{
    const frames=await conifers(dir)
    const profile=json(join(family,'recipes/fir.json'))
    for(const f of Object.values(frames)){
      assert(footprint(f.fine)<.73&&footprint(f.fold)<.78)
      assert(f.taper.length===2&&footprint(f.taper)<.86)
      assert(f.taper.every(([,lo,hi])=>lo<f[4]&&hi>f[4]))
      assert(quadArea(f.quad)<footprint(f.taper)*.944)
      assert(f.quad[0][1]===0&&f.quad[3][1]===0&&f.quad[0][0]<f[4]&&f[4]<f.quad[3][0])
      assert(f.fine[0][1]<f[4]&&f[4]<f.fine[0][2])
    }
    for(const variant of [3,4,5]){
      const graph=growFir(profile,variant)
      const model=treeMesh(graph,0,frames)
      const parts=model.parts().map(p=>p.buffers())
      const summary=topology({name:model.name,parts})
      assert.equal(summary.shading.opposing+summary.degenerate+summary.uvZero+summary.inconsistentWind,0)
      assert(model.tags.buds>28)
      assert(summary.triangles<26000)
      const {POSITION:p,_WIND:w,TEXCOORD_0:uv}=parts.find(s=>s.material==='fir').attributes
      const anchors=new Map()
      for(let i=0;i<uv.length/2;i++){
        const frame=uv[2*i]>.5?frames.fan:frames.bough
        if(uv[2*i+1]!==frame[5]||Math.abs(uv[2*i]-mixUV(frame))>1.e-6)continue
        const key=p.slice(3*i,3*i+3).join('/')
        const wind=w.slice(4*i,4*i+4).join('/')
        if(anchors.has(key))assert.equal(wind,anchors.get(key))
        anchors.set(key,wind)
      }
      assert.equal(anchors.size,graph.shoots.length)
      function mixUV([l,,r,,u]){return l+(r-l)*u}
    }
  }finally{rmSync(dir,{recursive:true,force:true})}
})

test('tapering fir bark holds its weave through the tips and the coarse tiers',async()=>{
  const {treeMesh,growFir}=await import('./fir.mjs')
  const {family,json}=await import('./files.mjs')
  const {textureStretch}=await import('./topology.mjs')
  const {join}=await import('node:path')
  const profile=json(join(family,'recipes/fir.json'))
  for(let id=0;id<profile.forms.length;id++){
    const g=growFir(profile,id)
    for(let i=0;i<3;i++){
      const m=treeMesh(g,i,{fan:[.5,0,1,1],bough:[0,0,.5,1]})
      const b=textureStretch(m.surfaces.bark.buffers())
      assert(b.peak<8&&b.p95Bound<=4,m.name)
    }
  }
})

test('use the space between mips only for priority cutouts and bill every level',async()=>{
  const {filterMask,reduceLevel}=await import('./mips.mjs')
  const red=Buffer.from([255,0,0,255]),clear=Buffer.from([0,255,0,0])
  const cells=Buffer.concat([red,clear,clear,red])
  assert.deepEqual(filterMask(cells,2,2,1,1),reduceLevel(cells,2,2,'mask'))
  assert.deepEqual([...filterMask(Buffer.concat([red,clear,clear]),3,1,2,1)],[255,0,0,170,0,255,0,0])
  const images=[{name:'fir.cutout.png',width:2048,height:1024}]
  const bytes=charge(1280,640,'RGBA8')
  const a=webFit(images,bytes+16384)
  assert.equal(a.total,bytes)
  assert.deepEqual(a.between[images[0].name],[1280,640])
  assert.deepEqual(webFit(images,bytes+16383).between,{})
  assert.deepEqual(webFit([{...images[0],name:'bark.jpg'}],bytes+16384).between,{})
})

test('share terrain density at a common range and filter substrate independently from diffuse',async()=>{
  const {filterMask,reduceLevel}=await import('./mips.mjs')
  const red=Buffer.from([255,0,0,255]),blue=Buffer.from([0,0,255,0])
  const cells=Buffer.concat([red,blue,blue,red])
  assert.deepEqual([...reduceLevel(cells,2,2,'color')],[188,0,188,128])
  assert.deepEqual(filterMask(cells,2,2,1,1,false),reduceLevel(cells,2,2,'color'))
  const images=[{name:'bed-0.png',width:320,height:320},{name:'bed-1.png',width:512,height:512}]
  const p=webFit(images,charge(256,256,'RGBA8')+charge(320,320,'RGBA8')+32768)
  assert.deepEqual(p.between['bed-0.png'],[256,256])
  assert.equal(p.total,2*charge(256,256,'RGBA8'))
})


test('isolated draw costs preserve route, blockers, wind and source publication',async()=>{
  const {omitLayer,compareRoute}=await import('./browser-lab.mjs')
  const rows=[0,5,16,24,33,83].map((metres,i)=>({
    metres,presented:i,clock:i*50,cpuMs:3*i,triangles:i*10,quality:{tier:1,scale:'Half'}
  }))
  const data={route:[[0,1],[9,9]],survey:{metres:85},weather:{},water:{},impostors:[{shadow:true}],
    draws:['fir-2','rock-1','rock-6','salal-1'].map(id=>({bank:[1,5],mesh:'mesh-'+id+'-0',shadow:true}))}
  const shot=omitLayer(data,'groundcover')
  assert.deepEqual(shot.route,data.route)
  assert.equal(shot.draws.length,3)
  assert(shot.draws.some(d=>d.mesh.includes('rock-6')))
  const control=omitLayer(data,'water')
  assert.equal(control.omitWater,true)
  assert.deepEqual(control.water,data.water)
  assert.deepEqual(control.weather,data.weather)
  assert(!data.omitWater)
  const dry={...data,water:null,weather:{ground:{heights:[2,1,1,0]}}}
  assert.deepEqual(omitLayer(dry,'water'),dry)
  assert.equal(omitLayer(data,'shadow').impostors[0].shadow,false)
  assert.equal(omitLayer(data,'foliage').impostors.length,0)
  assert.throws(()=>omitLayer(data,'madeup'))
  assert(data.impostors[0].shadow&&data.draws.length===4&&data.water)
  const result=compareRoute({rows},80,15)
  assert.equal(result.hz,20)
  assert.equal(result.complete,true)
  assert.equal(result.cpu.p50,9)
  assert.equal(result.gaps.frames,2)
  assert.deepEqual(result.states,{'Half-1':3})
  assert(!compareRoute({rows:rows.slice(0,4)},80,15).complete)
})

test('recover a complete foreground chart only when every mip and alignment fits after grading the floor',()=>{
  const list=[512,320,1024].map((width,i)=>({name:i===2?'wax.png':'bed-'+i+'.png',width,height:width}))
  const floor=charge(256,256,'RGBA8')*2,reserve=list.length*16384
  const exact=floor+charge(1024,1024,'RGBA8')+reserve
  const p=webFit(list,exact),q=webFit(list,exact-1)
  assert.deepEqual(p.between,{'bed-1.png':[256,256]})
  assert.equal(p.levels['wax.png'],0)
  assert.equal(p.total,exact-reserve)
  assert.equal(q.levels['wax.png'],1)
  assert.equal(q.total,floor+charge(512,512,'RGBA8'))
})


test('camera-controlled browser stills keep the requested resolution without changing live quality',()=>{
  const game=Object.freeze({percent:100,adaptive:true})
  assert.deepEqual(browserScale(game,'bank.json'),{percent:100,adaptive:false})
  assert.deepEqual(browserScale(game),game)
  assert.deepEqual(browserScale({percent:75},true),{percent:75,adaptive:false})
  assert.throws(()=>browserScale({percent:75,adaptive:true},true),/adaptive/)
})

