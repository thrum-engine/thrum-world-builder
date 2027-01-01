import assert from 'node:assert/strict'
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,resolve} from 'node:path'
import test from 'node:test'
import {fileHash,json,repo,save} from './files.mjs'
import {drop,stability,triangle} from './settle/contact.mjs'
import {describeSettle,settleLayout,settleSchema,settleStage} from './settle.mjs'
import {stock} from './sdk/stock.mjs'
import {makeDeck} from './sdk/decks.mjs'
import {delivered} from './sdk/seat.mjs'
import {previous} from './sdk/managed.mjs'
import {furnish} from './sdk/staging.mjs'
import {validateProduction} from './sdk/validate.mjs'

function plane(x,z,w,d,y){
  const a=[x-w,y,z-d],b=[x+w,y,z-d],c=[x+w,y,z+d],e=[x-w,y,z+d]
  return [triangle(a,b,c),triangle(c,e,a)]
}

test('continuous fall finds crossed edges even when neither rectangle has a vertex inside its neighbour',()=>{
  const body=plane(0,0,1.1,.1,-.2)
  const support=plane(0,0,.2,1.6,.772)
  const hit=drop(body,support,.001)
  assert(Math.abs(hit.y-.972)<1.1e-6)
  assert(hit.gap_m>=0&&hit.gap_m<1.1e-6)
  assert(Math.abs(stability(hit.rim,[0,0])-.1)<1e-8)
  assert(stability(hit.rim,[.21,0])<0)
  assert.equal(drop(body,plane(2,2,.1,.1,1),.001),undefined)
})

test('load spans two independent feet but cannot balance on one exposed edge or a ramp',()=>{
  const body=plane(0,0,.45,.34,0)
  const feet=[...plane(.3,0,.05,.4,.6),...plane(-.3,0,.05,.4,.6)]
  assert(stability(drop(body,feet,.001).rim,[0,0])>.3)
  assert(stability(drop(body,feet.slice(2),.001).rim,[0,0])<0)
  const ramp=[triangle([-2,0,-1],[2,1,-1],[0,.5,2])]
  assert(stability(drop(body,ramp,.001).rim,[0,0])<0)
})

const demo=settleSchema.examples[0]
test('strict plans require an actual support, stable ids and at least 1.2 m of reserved path',async()=>{
  assert.equal(describeSettle().plan,settleSchema)
  for(const plan of [{...demo,water:3},{...demo,surfaces:[{id:'p',ground:true,deck:'q'}]},
    {...demo,surfaces:[...demo.surfaces,...demo.surfaces]},
    {...demo,lanes:[{points:[[0,1],[1,1]],width_m:1.19}]},{...demo,items:[]},
    {...demo,items:[{...demo.items[0],at:[0,1,2]}]}]){
    await assert.rejects(settleLayout(plan,{assets:'unused'}),/support|layout/)
  }
})

if(process.env.THRUM_TEST_KITS){
  const assets=resolve(process.env.THRUM_TEST_KITS)
  const run=(items,extra={})=>settleLayout({...demo,items,...extra},{assets})
  const [base,line]=demo.items
  const crate={...base,id:'top',on:'base'}
  function trialStage(){
    const outputs=new Map(),grid={x:0,z:0,cell:1,width:65,side:64,bounds:[-32,-15,32,15]}
    const controls={kind:'coast',mean:0,high:.35,surge:.9}
    return {outputs,grid,stock:stock(outputs,{},assets),source:{id:'quay',ground:()=>900},
      stage:{anchors:new Map(),clear:[]},items:[],decks:[],ground:()=>1.25,
      siteWater:{controls,sample:()=>({...controls,flood_threshold:-1})}}
  }
  test('SDK delivers settled props and resolves marks on their anchors before a game exists',async t=>{
    const site=mkdtempSync(join(tmpdir(),'first-settle-'))
    t.after(()=>rmSync(site,{recursive:true,force:true}))
    const {grid,outputs,stock,ground}=trialStage()
    save(join(site,'inputs.json'),{world:{},spec:{}})
    const source={id:'quay',site,scene:{game:{player:{stepHeight:.3}}},ground}
    const settle={...demo,surfaces:[{id:'pad',ground:true}]}
    const design={settle,marks:[{id:'manifest',at:{anchor:'line',offset:[0,.25,0]}}]}
    validateProduction({schema:1,worlds:{quay:design}})
    const render=plan=>furnish(source,grid,plan,stock,()=>{},undefined,{ground,outputs})
    const {report}=await render(design)
    assert(report.settled.ok)
    assert.deepEqual(report.items.map(i=>i.id),['base','line'])
    assert.equal(report.anchors.manifest.at[1],report.anchors.line.at[1]+.25)
    assert(outputs.has('assets/world/stock/wharf/rope.glb'))
    await assert.rejects(render({...design,props:[{id:'other',kit:'wharf',member:'keg',at:[0,0]}]}),
      /No valid support/)
  })
  test('first pass on delivered ground protects held trees, reserved approaches and visible attachments',async()=>{
    const stage=trialStage(),plan={...demo,surfaces:[{id:'pad',ground:true}],dry_at:'surge'}
    const fit=()=>settleStage(plan,stage)
    const clear=await fit()
    assert(clear.ok)
    assert.equal(clear.props[0].at[1],1.25)
    assert.equal(clear.site.world,'quay')
    assert(![...stage.outputs.keys()].some(path=>path.endsWith('.glb')))
    stage.source.scene={protected:['held']}
    stage.source.registry={tree:{radius:.3}}
    stage.source.instances=[{id:'held',asset:'tree',x:0,z:0,scale:[1,1,1]}]
    assert.equal((await fit()).errors[0].other,'held')
    stage.source.scene.protected=[]
    assert.deepEqual(clear,await fit())
    stage.stage.clear.push({id:'sill',x:0,z:0,cos:1,sin:0,w:.5,d:1})
    assert.equal((await fit()).errors[0].other,'sill')
    stage.stage.clear=[]
    const model=stage.stock.kit('wharf').model('mooring.glb')
    stage.items.push({id:'bollard',at:[0,1.25,0],yaw:90,model,solid:false})
    const collision=await fit()
    assert.equal(collision.errors[0].other,'bollard')
    assert.equal(collision.errors[0].code,'OCCUPIED')
    stage.stage.anchors.set('base',{at:[1,2,3],yaw:0})
    await assert.rejects(fit(),/Duplicate stage anchor/)
    await assert.rejects(settleStage(plan,{...stage,stock:stock(new Map(),{wharf:{fingerprint:'0'.repeat(24)}},assets),
      items:[]}),/fingerprint|pin|changed|stale/i)
  })

  test('first pass seats on newly emitted board cuts, respects tidal connection and fails without the mesh',async()=>{
    const stage=trialStage()
    stage.ground=()=>.4
    const deck=await makeDeck({id:'test-pier',points:[[-2,0],[4,0]],levels:[.6,.6],
      tread:.32,width:1.9,landing:'water',boardGap:.006,boards:['trail-board'],
      support:{kit:'trail-pile',spacing:2,inset:.2,braces:true}},stage.stock,stage.ground,stage.grid,{stepHeight:.3})
    stage.items.push({id:deck.id,at:deck.at,yaw:0,solid:'mesh',model:'art::DECK_TEST_PIER'})
    stage.decks.push({id:deck.id,...deck.survey})
    const plan={...demo,surfaces:[{id:'pad',deck:deck.id}],dry_at:'high'}
    const fit=()=>settleStage(plan,stage)
    await assert.rejects(fit(),/Missing emitted deck/)
    stage.outputs.set('deck-test-pier.glb',deck.bytes)
    const result=await fit()
    assert(result.ok)
    const y=result.props[0].at[1]
    // Board tops can differ from their nominal cuts by up to a millimetre.
    assert(Math.abs(y-.6)<=deck.survey.maxError+1e-6)
    assert(Math.abs(result.contacts[0].water_over_base_m.surge-(.9-y))<1e-6)
    plan.dry_at='surge'
    assert.equal((await fit()).errors[0].code,'WET')
    stage.siteWater.sample=()=>({...stage.siteWater.controls,flood_threshold:2})
    assert((await fit()).ok)
  })
  test('real stacks round-trip through placement JSON, with a byte-stable inspection sheet and proof',async t=>{
    const root=mkdtempSync(join(tmpdir(),'settle-layout-'))
    t.after(()=>rmSync(root,{recursive:true,force:true}))
    const run=out=>settleLayout(demo,{assets,out:join(root,out)})
    const result=await run('a')
    assert(result.ok)
    assert.equal(result.props[0].at[1],1.5)
    assert.equal(result.contacts[1].on,'base')
    assert(result.contacts[1].margin_m>.1)
    validateProduction({schema:1,pins:result.pins,worlds:{quay:{props:result.props}}})
    assert.deepEqual(result,await run('b'))
    assert.deepEqual(result,await run('a'))
    assert.equal(fileHash(join(root,'a/preview.png')),fileHash(join(root,'b/preview.png')))
    writeFileSync(join(root,'a/plan.json'),'edited')
    await assert.rejects(run('a'),/Changed product/)
  })

  test('reject incomplete layouts, unsupported loads, blocked routes, duplicate objects and unstable stacks',async()=>{
    const cases=[
      [[base,{...crate,on:'pad'}],'COLLISION'],
      [[base,{...line,on:'missing'}],'UNKNOWN_SUPPORT'],
      [[base,{...line,at:[.87,0]}],'NO_CONTACT'],
      [[base,{...line,at:[.406,0]}],'UNSTABLE'],
      [[base,{...crate,at:[.2,0]},{...crate,id:'third',on:'top',at:[.2,0]}],'STACK_TIP'],
      [[{...base,at:[1.34,.1]}],'OFF_EDGE'],
      [[base],'ROUTE',{lanes:[{points:[[-1,0],[1,0]],width_m:1.2}]}]
    ]
    for(const [items,code,extra] of cases){
      const report=await run(items,extra)
      assert(!report.ok)
      assert.equal(report.errors[0].code,code)
      assert.deepEqual(report.props,[])
    }
    await assert.rejects(run([base,base]),/Duplicate/)
    await assert.rejects(run([{...base,member:'lantern'}]),/ground pivot/)
    const shift=await run([base,{...crate,on:'pad',search_m:.72}])
    assert(shift.ok)
    assert(shift.contacts[1].move_m>.54)
    assert.deepEqual(shift,await run([base,{...crate,on:'pad',search_m:.72}]))
  })

  if(process.env.THRUM_TEST_BERTH){
    const game=resolve(process.env.THRUM_TEST_BERTH)
    test('dry cargo matches offline proof when measured from live inputs to the compiler',async()=>{
      const plan=json(join(repo,'examples/settle/port-dry.json'))
      const offline=await settleLayout(plan,{game,assets,world:'port'})
      const {report}=previous(game)
      const world=report.worlds.find(({id})=>id==='port')
      const {grid}=world.terrain,{controls}=world.hydrology
      const physical=json(join(game,'build/grove/products',world.source.site,'inputs.json'))
      const outputs=new Map(),source={id:world.id,descriptor:world.source,physical}
      const inventory=stock(outputs,{},assets)
      for(const row of report.stock)for(const file of Object.keys(row.files)){
        if(file.endsWith('.glb'))inventory.kit(row.id).model(file)
      }
      const heights='assets/world/port/heights.data.bin'
      for(const path of [heights,'assets/world/port/deck-salt-pier.glb'])outputs.set(path,readFileSync(join(game,path)))
      const ground=delivered(grid,outputs.get(heights))
      const {items,decks,anchors}=world.staging
      const managed=new Set(offline.props.map(p=>p.id))
      const stage={anchors:new Map(Object.entries(anchors).filter(([id])=>!managed.has(id))),clear:[]}
      const siteWater={controls,sample:()=>({...controls,flood_threshold:-2})}
      const live=await settleStage(plan,{source,grid,stock:inventory,stage,items:items.filter(i=>!managed.has(i.id)),
        decks,siteWater,ground,outputs})
      assert.deepEqual(live,offline)
    })
    test('measured high and low pier, urban ground and a separate wetland pier',async()=>{
      const trial=(id,change={})=>settleLayout({...json(join(repo,'examples/settle/'+id+'.json')),...change},
        {game,assets,world:id==='lowwater'?'lowwater':'port'})
      const hi=await trial('port-dry')
      assert(hi.ok)
      assert(hi.contacts.every(c=>c.water_over_base_m.surge===0))
      assert.equal(hi.props.length,5)
      assert(hi.separation.signals.gap_m>.7)
      assert(hi.separation['salt-pier-end'].gap_m>10)
      assert.deepEqual(hi,await trial('port-dry'))
      const wet=await trial('port',{dry_at:'surge'})
      assert(!wet.ok)
      assert.equal(wet.errors[0].code,'WET')
      assert.equal(wet.errors[0].depth_m,.2)
      assert.equal(wet.errors.at(-1).code,'SUPPORT_REJECTED')
      assert(!wet.errors.at(-1).at)
      const lo=await trial('port')
      assert(lo.ok)
      assert.equal(lo.contacts[0].water_over_base_m.surge,.2)
      const ferry=await trial('lowwater')
      assert(ferry.ok,JSON.stringify(ferry.errors))
      const current=previous(game).report.worlds.find(w=>w.id==='lowwater')
      if(current.staging.settled?.props.some(p=>p.id==='porch-line')){
        const {items}=json(join(repo,'examples/settle/lowwater.json'))
        items.find(p=>p.id==='porch-line').yaw+=1
        const changed=await trial('lowwater',{items})
        assert.deepEqual(changed.props,[])
        assert.equal(changed.errors.at(-1).code,'RETAINED_POSE')
      }
      assert((await trial('apron')).ok)
    })
  }
}
