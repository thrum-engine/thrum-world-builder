import test from 'node:test'
import assert from 'node:assert/strict'
import {calibrationCast} from '../web/lab/cast.js'
import {selectActor,displayName,openingPortrait,portraits,available,readyChapters,optionsFor} from '../web/lab/showcase/cast.js'
import {chapters} from '../web/lab/showcase/chapters.js'
import {stepsFor} from '../web/lab/showcase/tour.js'

test('an explicit build never falls back to another person, and version selection stays within a family',()=>{
  const casts=[{id:'one-two-v3',name:'One Two v3'},{id:'ruth-v99'},{id:'one-two-v12'},{id:'one-two-v2'}]
  assert.equal(selectActor(casts,null).id,'one-two-v12')
  assert.equal(selectActor(casts,'missing'),undefined)
  assert.equal(displayName(selectActor(casts,'one-two-v3')),'One Two')
  assert.equal(selectActor([]),undefined)
  casts[0].featured=true
  assert.equal(selectActor(casts).id,'one-two-v3')
})

test('the first decoded picture chooses the opening view, never an absent portrait',async t=>{
  const choices=[{id:'cast'},{id:'front'},{id:'side'}],tried=[]
  const warn=t.mock.method(console,'warn',()=>{})
  const found=await openingPortrait(choices,async id=>{
    tried.push(id)
    if(id==='cast')throw new Error('not decoded')
  })
  assert.deepEqual(tried,['cast','front'])
  assert.deepEqual(found,[{id:'front'},{id:'side'}])
  assert.equal(choices.length,3)
  assert.equal(warn.mock.callCount(),1)
  assert.deepEqual(await openingPortrait(choices,async()=>{throw new Error('missing')}),[])
  assert.deepEqual(await openingPortrait([],()=>assert.fail()),[])
})

test('the front is first with either portrait naming scheme, and no unrelated sheet is included',()=>{
  const face={lamp:{},picture:'p.jpg',camera:{}}
  const book={x_hair_front:face,'one-two_hair_front':face,hair_front_east:face,head:{picture:'a'},body:face}
  assert.deepEqual(portraits('one-two-v4',book).map(x=>x.id),['one-two_hair_front','hair_front_east'])
  book.hair_front=face
  assert.deepEqual(portraits('one-two-v4',book).map(x=>x.id),['hair_front','hair_front_east'])
  assert.deepEqual(portraits('one-two-v4',book).map(x=>x.name),['Front','Her right'])
  book['one-two_cast']=face // a face is compared with the picture it was built from, before any other
  assert.deepEqual(portraits('one-two-v4',book).map(x=>x.id),['one-two_cast','hair_front','hair_front_east'])
  assert.deepEqual(portraits('one-two-v4',book).map(x=>x.name),['Casting picture','Hair, front','Hair, right'])
})

test('the casting picture and its calibrated face profile precede any hair references',()=>{
  const front={lamp:{},picture:'targets/first-last_cast.jpg',camera:{}}
  const profile={...front,picture:'targets/first-last_side.jpg',view:'side'}
  const book={side:profile,other_side:profile,'first-last_side':profile}
  const choices=()=>portraits('first-last-v3',book)
  assert.deepEqual(choices(),[])
  book['first-last_cast']=front
  book.hair_front={...front,picture:'hair.jpg'}
  assert.deepEqual(choices().map(x=>x.id),['first-last_cast','first-last_side','hair_front'])
  assert.equal(choices()[1].name,'Profile')
  for(const change of [{picture:'unrelated.jpg'},{camera:null},{lamp:null},{view:'body'}]){
    book['first-last_side']={...profile,...change}
    assert.deepEqual(choices().map(x=>x.id),['first-last_cast','hair_front'])
  }
})

test('missing packages are skipped while genuine failures are surfaced',async()=>{
  const read=async(url,{method,cache})=>{
    assert.equal(method,'HEAD')
    assert.equal(cache,'no-cache')
    if(url.endsWith('/one-two/speech.json'))return new Response('')
    if(url.endsWith('average.json'))return new Response('',{headers:{'Content-Type':'text/html'}})
    if(url.endsWith('/outfit.json'))return new Response('')
    if(url.endsWith('/flesh.json'))throw new Error('dropped')
    return new Response('',{status:404})
  }
  assert.deepEqual(await available('one-two-v1',['skin','speech','mouth','clothing','expressions','softbody'],read),
    ['skin','speech','clothing','softbody'])
})

function menu(parts){
  const p={stage:{id:'river-v2',clips:['Walk','Idle'],wind:{},light:{places:{}}},facts:{},part:k=>parts[k],portraits:[],layers:{list:[]}}
  const menu=readyChapters(chapters(p),p)
  const choices=id=>optionsFor(menu.find(c=>c.id===id),p)
  p.offers=(id,o)=>menu.some(c=>c.id===id)&&(!o||choices(id).some(x=>x.id===o))
  return {p,menu,choices}
}

test('the tour and the menus agree on what a partly built actor can do',async()=>{
  const {p,choices}=menu({eyes:{},skin:{}})
  assert.equal(p.offers('voice'),false)
  assert.equal(p.offers('pose'),false)
  assert.equal(p.offers('wear'),false)
  assert.equal(p.offers('close','mouth'),false)
  assert.equal(p.offers('close','eyes'),true)
  assert.deepEqual(choices('move').map(o=>o.id),['Idle','Walk'])
  const calls=[]
  p.open=(id,o)=>calls.push([id,o])
  p.light=()=>{}
  for(const [,go] of stepsFor(p))await go(p)
  assert.ok(calls.length>0)
  for(const [id,o] of calls)assert.ok(p.offers(id,o),id+' '+o)
})

test('an actor has only its own photographed poses, spoken lines and actual wardrobe',()=>{
  const held=[]
  const {choices,p}=menu({expressions:{own:['Laugh','Kiss'],hold:m=>held.push(m)},
    speech:{lines:[{id:'singular',text:'Good morning.'}]},clothing:{sets:[{id:'sport'}]}})
  assert.equal(p.offers('wear','dress'),false)
  assert.equal(p.offers('wear','sport'),true)
  assert.ok(p.offers('voice','singular'))
  assert.equal(p.offers('voice','back'),false)
  assert.deepEqual(choices('pose').map(o=>o.id),['Calm','Laugh','Kiss'])
  for(const o of choices('pose'))o.go(p)
  assert.deepEqual(held,[{},{Laugh:1},{Kiss:1}])
})

test('retired links select the featured build across families and ambiguous links fail closed',()=>{
  const current={id:'north-new-v1',name:'North',featured:true,aliases:['north','north-v8']}
  const people=[{id:'other-v4'},current]
  for(const name of [null,'north-new-v1','north','north-v8'])assert.equal(selectActor(people,name),current)
  assert.equal(selectActor(people,'north-v9'),undefined)
  assert.equal(selectActor([...people,{id:'north'}],'north'),undefined)
})

test('a wardrobe already names its outfits so the old single outfit should never be requested',async()=>{
  const urls=[]
  const ready=await available('bay-v1',['clothing'],async url=>{urls.push(url);return new Response('')})
  assert.deepEqual(ready,['clothing'])
  assert.deepEqual(urls,['/lab/clothing/bay-v1/wardrobe.json'])
})

test('only an explicitly addressed newer export is available to the calibration page',()=>{
  const north={id:'north-new-v3',aliases:['north','north-v8','north-new-v2','north-new-v4'],featured:true}
  const published=[north,{id:'bay-v1'}]
  for(const id of [null,false,'north','north-v8','north-new-v2','north-new-v3','north-new-v5']){
    assert.equal(calibrationCast(published,id),published)
  }
  const preview=calibrationCast(published,'north-new-v4')
  assert.deepEqual(preview.map(p=>p.id),['north-new-v4','bay-v1'])
  assert.equal(selectActor(preview,'north-new-v4').id,'north-new-v4')
  assert.equal(selectActor(published,'north-new-v4'),north)
  assert.equal(selectActor(published),north)
})
