import {test} from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,rmSync,readFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {Vector3} from 'three'
import {directions,attachCrowns,crownAtlas,prepareCrowns} from './impostor.mjs'
import {webDetail} from './browser-detail.mjs'
import {webFit,boundProducts} from './browser-fit.mjs'
import {charge} from './surface-audit.mjs'
import sharp from 'sharp'

test('crown views cover a closed sphere with continuous orientation, including nadir and zenith',()=>{
  const {views,triangles}=directions()
  const ref=new Map(),degs=[]
  for(const [a,b,c] of triangles){
    for(const [s,t] of [[a,b],[b,c],[c,a]]){
      const edge=[s,t].sort((a,b)=>a-b).join(',')
      let row=ref.get(edge)??[]
      row.push(s<t?1:-1)
      ref.set(edge,row)
    }
    const [x,y,z]=[a,b,c].map(i=>new Vector3(...views[i].direction))
    degs.push(x.dot(y.cross(z)))
  }
  assert.equal(views.length-ref.size+triangles.length,2)
  assert(degs.every(n=>n>.01)||degs.every(n=>n<-.01))
  for(const row of ref.values())assert.deepEqual(row.sort(),[-1,1])
  for(const {direction,right,up} of views){
    const d=new Vector3(...direction),r=new Vector3(...right),u=new Vector3(...up)
    assert(r.cross(u).distanceTo(d)<1.e-6)
  }
  assert.equal(views.filter(r=>Math.abs(r.direction[1])===1).length,2)
})

const ids=['fir-colour.cutout.png','fir-shape.linear.png']
test('registered crown maps retain their exact pixel coordinates under browser fitting',()=>{
  const images=ids.map(name=>({name,width:304,height:128}))
  images.push({name:'bark.jpg',width:1024,height:1024})
  const bytes=2*charge(304,128,'RGBA8')
  const fit=webFit(images,bytes+920000)
  assert(fit.levels['bark.jpg']>0)
  assert.equal(fit.first,bytes+charge(1024,1024,'RGBA8'))
  for(const id of ids)assert.equal(fit.levels[id],0)
  assert.throws(()=>webFit(images,bytes),/crown atlas/)
  const names=boundProducts([...ids,'old.glb','fir.glb','vista.cutout.png'],[{mesh:'fir'},
    {colour:'fir-colour',data:'fir-shape'}])
  assert.deepEqual(names,[...ids,'fir.glb'])
  assert.throws(()=>boundProducts(ids.slice(0,1),[{colour:'fir-colour',data:'fir-shape'}]),/fir-shape/)
})

test('camera bands remain adjacent across all materials after browser rebasing and thinning',()=>{
  const tables={'fir-4':{views:[{extent_m:[1,16]}],pivot_m:[0,2.2,0]}}
  const draw=(m,c,b,n)=>({mesh:'mesh-'+m,color:c,band:b,bank:n})
  const start=[12,2,0,45]
  const draws=[draw('tuft-2-a','blade',[.4,.1,0,8],[0,2]),
    draw('fir-4-stem','bark',start,[2,6]),draw('fir-4-leaf','fir',start,[2,6]),
    draw('fir-4-far','vista',[12,2,45,380],[2,9])]
  const raw=Buffer.alloc(28*11)
  raw.writeUInt32LE(4294967295,0)
  const detail=webDetail(draws,raw,'balanced')
  const ready=prepareCrowns({draws:detail.draws,crowns:{tables}})
  const [imp]=ready.impostors
  assert.deepEqual(imp.bank,[1,9])
  assert.equal(imp.shadow,false)
  assert.equal(ready.draws.length,3)
  for(const d of ready.draws.slice(1)){
    assert.deepEqual(d.band,[16,2.2,0,45*.79*16/12])
    assert.equal(d.bank[0],imp.bank[0])
    assert(Math.abs(imp.threshold-360*16/(Math.tan(29*Math.PI/180)*d.band[3]))<1.e-8)
  }
  assert(!('crowns'in ready))
  const blended=prepareCrowns({draws:structuredClone(draws),crowns:{tables,blend:.15}})
  const [crown]=blended.impostors
  const pixels=360*12/(Math.tan(29*Math.PI/180)*45)
  assert(Math.abs(crown.transition[0]-.925*pixels)<1e-8)
  assert(Math.abs(crown.threshold-1.075*pixels)<1e-8)
  assert.equal(crown.transition[1],crown.threshold)
  assert(!('transition'in imp))
  assert.deepEqual(start,[12,2,0,45])
  assert.throws(()=>attachCrowns({draws},tables,{gain:[1,2,-1]}))
  for(const blend of [1,-.01,NaN,'0'])assert.throws(()=>attachCrowns({draws},tables,{blend}),/crownBlend/)
})

test('baked colour and shape have matching, deterministic, disjoint view tiles',async()=>{
  const base=mkdtempSync(join(tmpdir(),'grove-crowns-'))
  try{
    const source={models:{tip:{parts:[{material:'blade',indices:[0,2,1,1,2,3,3,2,0,1,3,0],attributes:{
      POSITION:[-2,0,1,2,0,1,0,10,0,0,0,-2],NORMAL:[-.6,.2,.4,.6,.2,.4,0,1,0,0,0,-1]}}]}},
      registry:{'fir-0':{canopy:true,levels:[{name:'tip',bounds:[[-2,0,-2],[2,10,1]]}]}}}
    const make=()=>crownAtlas(source,base,['fir-0'],{side:64,superSample:2})
    const t=(await make())['fir-0'],[width,height]=t.atlas_extent_px
    const before=ids.map(n=>readFileSync(join(base,n)))
    assert.equal(t.pivot_m[1],2.2)
    assert.deepEqual(t,(await make())['fir-0'])
    const pixels=new Uint8Array(width*height)
    for(const v of t.views){
      const [x,y,w,h]=v.tile
      assert(x>=0&&y>=0&&x+w<=width&&y+h<=height&&v.covered>0)
      for(let j=y;j<y+h;j++)for(let i=x;i<x+w;i++)assert.equal(pixels[i+j*width]++,0)
    }
    for(const [k,n] of ids.entries()){
      const bytes=readFileSync(join(base,n)),m=await sharp(bytes).metadata()
      assert.deepEqual(bytes,before[k])
      assert.deepEqual([m.width,m.height,m.channels],[width,height,4])
    }
  }finally{rmSync(base,{recursive:true,force:true})}
})


test('sampled bytes cover shared wind masks, colour and relightable crowns exactly once',async()=>{
  const {textureUse,residentEstimate}=await import('./browser-fit.mjs')
  const draws=[{color:'bark',mask:'bark'},{mask:'fan'},{mask:'fan'},{colour:'green',data:'normal'}]
  const images=['bark.jpg','fan.linear.png','green.cutout.png','normal.linear.png']
    .map(name=>({name,width:128,height:128}))
  const plan={levels:{'fan.linear.png':2},between:{'bark.jpg':[64,64]}}
  const regular=charge(64,64,'RGBA8'),crown=2*charge(128,128,'RGBA8'),wind=charge(32,32,'RGBA8')
  const usage=textureUse(draws,images,plan)
  assert.deepEqual(usage,{material:regular,motion:wind,crown})
  const expected=wind+regular+crown+12
  for(const textures of [regular+12,regular+wind+12,expected])
    assert.equal(residentEstimate({drawResidency:{textures},impostorBytes:crown},usage).estimate,expected)
  assert.throws(()=>textureUse(draws,images.slice(0,2),plan),/Incomplete/)
})


test('non-fir crowns preserve their own cutouts and centre when the renderer changes detail',()=>{
  const tables={'parasol-7':{family:'crown',views:[{extent_m:[1,18]}],pivot_m:[0,2.1,0]}}
  const draw=(m,c,b)=>({mesh:'mesh-parasol-7-'+m,color:c,band:b,bank:[20,33]})
  const scene={crowns:{tables},draws:[draw('0-stipe','stipe',[12,2,0,55]),draw('3-cap','vista',[12,2,55,350])]}
  prepareCrowns(scene)
  assert.equal(scene.draws.length,1)
  assert.deepEqual(scene.draws[0].band,[18,2.1,0,82.5])
  assert.equal(scene.impostors[0].colour,'crown-colour')
  assert.equal(scene.impostors[0].data,'crown-shape')
  assert.deepEqual(scene.impostors[0].bank,scene.draws[0].bank)
  const px=360*18/(Math.tan(29*Math.PI/180)*scene.draws[0].band[3])
  assert.equal(scene.impostors[0].threshold,px)
})

test('a tree projected large gets the pixels to resolve its trunk without growing the shared maps',async()=>{
  const {crownTiles}=await import('./crown-tiles.mjs')
  const {views}=directions(.3*Math.PI)
  const model={parts:[{attributes:{POSITION:[-2,0,-2,2,0,2,2,12,-2,-2,12,2]}}]}
  const plans=[50,350,120,190,103,114,82].map(pixels=>({pixels,model,pivot:[0,2,0]}))
  const width=608,height=1792
  const tiles=crownTiles(views,plans,width,height,128)
  assert.deepEqual(tiles,crownTiles(views,plans,width,height,128))
  assert.equal(tiles.length,views.length*plans.length)
  assert(tiles[18][3]>2*tiles[0][3])
  const blocks=new Set()
  for(const [x,y,w,h] of tiles){
    assert(w>=32&&h>=32&&x>=2&&y>=2&&x+w+2<=width&&y+h+2<=height)
    assert.equal(((x-2)|(y-2)|w|h)&3,0)
    for(let i=x-2;i<x+w+2;i+=4)for(let j=y-2;j<y+h+2;j+=4){
      const k=i+j*width
      assert(!blocks.has(k),'View touches another tile’s filter guard')
      blocks.add(k)
    }
  }
  assert.throws(()=>crownTiles(views,plans,32,32,128),/No room/)
})
