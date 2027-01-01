import test from 'node:test'
import assert from 'node:assert/strict'
import Ajv from 'ajv'
import {castSchema} from './sdk/cast-schema.mjs'
import {activities,populate} from './sdk/cast.mjs'
import {deckHeight,treadAt} from './sdk/adaptation.mjs'
import {offset} from './sdk/syntax.mjs'
import {deckPoint} from '../world/deck.mjs'

const valid=new Ajv({strict:true}).compile(castSchema)
const call={id:'host',activity:'stand',kit:'apprentice',at:{anchor:'booth',offset:[0,0,1]},greet:6}
const trip={id:'runner',activity:'round',kit:'apprentice',at:[2,4],via:[[2,7]],rest:2,delay:1}
const shore={id:'hunter',activity:'wade',kit:'stork',at:[5,5],radius:3,refuge:[9,5]}
const fly={id:'flight',activity:'circle',kit:'stork',at:[5,9,5],radii:[3,3],seconds:14}
const book=row=>({schema:1,worlds:{river:[row]}})
function scene(ground=()=>0) {
  const anchors=new Map([['booth',{at:[5,1,7],yaw:90}]])
  const stage={
    anchors,clear:[],
    locate({at,yaw=0}) {
      if(Array.isArray(at))return {at:at.length===3?at:[at[0],ground(...at),at[1]],yaw}
      const parent=anchors.get(at.anchor)
      return {at:offset(parent.at,parent.yaw,at.offset),yaw:parent.yaw+yaw}
    },
    save(id,at,yaw=0) {
      assert(!anchors.has(id))
      const q={at,yaw}
      anchors.set(id,q)
      return q
    },
    reserve(id,{at,yaw},size,top) {
      const a=yaw*Math.PI/180
      this.clear.push({id,x:at[0],z:at[2],cos:Math.cos(a),sin:Math.sin(a),w:size[0]/2,d:size[1]/2,top})
    }
  }
  const motion={loop:true,seconds:1}
  const workers={Walk:{...motion,speed_mps:1.13},Idle:motion,Wave:motion}
  const bird={Fish:motion,Watch:motion,Fly:motion}
  const kits=[]
  const stock={kit:id=>({
    art:'art::'+id+'::',cast(){kits.push(id);return 'art::'+id+'::MODEL'},
    manifest:{kind:'being',entry:id+'.glb',semantics:{origin:'soles',forward:'+Z',
      motions:id==='apprentice'?workers:bird}}
  })}
  return {stage,stock,kits,lines:[],source:{instances:[],registry:{},ground},
    tide:{mean:0,low:-.4,high:.35,surge:.6},
    grid:{cell:.5,bounds:[0,0,10,10]},local:([x,y,z])=>[x-5,y,z-5]}
}

test('the strict cast schema keeps role-specific controls local',()=>{
  for(const sample of castSchema.examples)assert(valid(sample))
  for(const row of [call,trip,shore,fly])assert(valid(book(row)))
  for(const row of [{...trip,via:[]},{...call,depth:.18},{...shore,refuge:undefined},
    {...fly,phase:2},{...shore,id:'bad()'},{...trip,at:{anchor:'../bad'}}])assert(!valid(book(row)))
})

test('shop sockets, checkable kit motions and actual metres per second reach the SDK',()=>{
  const context=scene()
  const actors=populate(context,[call,trip])
  assert.deepEqual(actors[0].at,[6,1,7])
  assert.equal(actors[0].yaw,90)
  assert.deepEqual(context.kits,['apprentice','apprentice'])
  assert.match(context.lines[0],/Transform3d::at\(1.0, 1.0, 2.0\).*Figure::new\(\).*::WAVE/)
  assert.equal(context.lines.filter(line=>line.includes('level.set_mark(Mark::new("round-runner")')).length,2)
  assert.match(context.lines.at(-1),/Walker3d::new\(\).walks\(1.13\)/)
  assert.match(activities(),/walk_round\(job.posts, job.rest\)/)
  assert.throws(()=>populate(context,[trip]),/Duplicate anchor/)
  assert.throws(()=>populate(scene(),[{...trip,kit:'stork'}]),/Missing checked Idle/)
  assert.throws(()=>populate(scene(),[{...trip,id:'unsafe";'}]),/Invalid SDK name/)
})

test('reject intersecting work routes, unsupported ground and occupied airspace',()=>{
  const a=scene()
  a.stage.reserve('cart',{at:[2,0,5],yaw:25},[1,2],1.2)
  assert.throws(()=>populate(a,[trip]),/Occupied post or path/)
  assert.throws(()=>populate(scene((x,z)=>z===5?1:0),[trip]),/Unsupported walk/)
  const b=scene()
  b.stage.reserve('tower',{at:[8,0,5],yaw:0},[.6,.6])
  assert.throws(()=>populate(b,[fly]),/Obstructed flight/)
  b.stage.clear[0].top=4
  populate(b,[fly])
  assert.match(b.lines[0],/turned_y\(Angle::degrees\(180\)\).*::FLY/)
})

test('a rest on a drainage joint moves onto a real board, including on a mitre',()=>{
  const run={x:5,z:6,u:0,v:-1,length:2.19,half:2.85,level:1.93,rise:0,count:7,enter:0,leave:0}
  const deck={id:'jetty',runs:[run],boardGap:.006}
  const a=scene()
  a.stage.decks=[deck]
  a.stage.save('jetty-start',[5,1.93,6])
  a.stage.reserve('jetty',{at:[5,1.93,4.905],yaw:0},[5.7,2.19],1.93)
  const post=offset=>({...call,at:{anchor:'jetty-start',offset}})
  const [worker]=populate(a,[post([2.03,0,-.62])])
  assert.deepEqual(worker.at,[5+2.03,1.93,6-1.5*2.19/7])
  assert.throws(()=>populate(a,[{...post([4,0,-.62]),id:'visitor'}]),/outside deck/)
  const turn={...run,enter:-.2,leave:.37}
  const [x,z]=deckPoint(turn,2/7,1.9)
  const profile={...deck,runs:[turn]}
  const {seats}=treadAt(profile,[x,0,z])
  assert.equal(seats.length,2)
  for(const p of seats) {
    assert.equal(deckHeight(profile,p),1.93)
    assert.equal(treadAt(profile,p).seats.length,0)
  }
  assert.equal(treadAt({...profile,boardGap:0},[x,0,z]).seats.length,0)
  assert.equal(treadAt({...deck,runs:[{...turn,rise:.1}]},[x,0,z]).seats.length,0)
})

test('connected shoals, low-water shelves and flood refuges survive a replay',()=>{
  const habitat=()=>scene(x=>x*.2-1.08)
  const a=habitat(),b=habitat()
  const report=populate(a,[shore])
  assert.deepEqual(report,populate(b,[shore]))
  assert.deepEqual(a.lines,b.lines)
  const [{shoal,ebb,refuge}]=report
  for(const band of [shoal,ebb])assert(Math.abs(band.depth-.08)<.001)
  assert(ebb.at[1]<shoal.at[1]&&refuge[1]>.6)
  assert.match(a.lines[0],/super::Wader.*::WATCH.*::FISH.*::FLY/)
  assert.match(a.lines[0],/ebb_bearing: Angle::degrees/)
  assert.equal(a.stage.anchors.get('hunter-ebb').yaw,ebb.yaw)
  assert.match(activities(),/level\.water\(bird\.shoal\)/)
  assert.match(activities(),/level\.water\(bird\.ebb\)/)
  assert.throws(()=>populate({...habitat(),tide:null},[shore]),/Missing tidal survey/)
  assert.throws(()=>populate(habitat(),[{...shore,depth:.17,limit:.14}]),/retreat limit/)
  assert.throws(()=>populate(habitat(),[{...shore,refuge:[7,5]}]),/Submerged refuge/)
  const closed=scene((x,z)=>x>1&&x<8&&z>1&&z<9?x*.2-1.08:.8)
  assert.throws(()=>populate(closed,[shore]),/No clear flight.*0 mean, 0 low/)
  const trees=habitat()
  trees.source.registry.tree={radius:.3,reach:.85}
  for(let z=0;z<=10;z++)trees.source.instances.push({asset:'tree',x:7,y:0,z,scale:[1,1,1]})
  assert.throws(()=>populate(trees,[shore]),/No clear flight/)
})
