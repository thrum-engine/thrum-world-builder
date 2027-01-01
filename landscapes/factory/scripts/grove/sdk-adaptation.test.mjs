import assert from 'node:assert/strict'
import test from 'node:test'
import {connections,deckHeight,exposure,stationarySeat,treadAt} from './sdk/adaptation.mjs'
import {deckPoint} from '../world/deck.mjs'
import {validateCast,validateProduction} from './sdk/validate.mjs'

function shoreline(bed=.25) {
  const world={grid:{step:1,origin:[0,0],width:4,length:4}}
  const controls={kind:'coast',low:-.5,mean:0,high:.625,surge:1.5,freeboard:.4}
  const layer=n=>new Float32Array(25).fill(n)
  const fields={wet_fraction:layer(.3),flood_threshold:layer(bed),high_water:layer(.625),
    surge_water:layer(1.5),drift:layer(.4),scour:layer(.03),accretion:layer(.01)}
  const source={h:layer(bed),fields,hydrologyReport:{controls}}
  return exposure({physical:{world,spec:{hydrology:controls},source},ground:()=>bed})
}

const site={footprint:[[-1,-1],[1,-1],[1,1],[-1,1]],tide:{
  piles_xz_m:[[0,0],[1,1]],bed_min_m:-3.8,bed_max_m:-.34,embed_m:.4,toe_m:-4.2,
  gauge:[.7,-1.9,1],low_m:-2.4,mean_m:-1.9,high_m:-1.275,surge_m:-.4}}
const walkway={id:'link',points:[[2,1],[2,1.8],[2,3.8]],width:1,levels:[.25,1.9,1.9],
  tread:.08,start:[2,.25,1],end:[2,1.9,3.8],from:'land',landing:'door'}

test('one model ties navigable edges and occupied floors to site stages',()=>{
  const s=shoreline()
  const deck=s.resolveDeck({id:'step',points:[[0,0],[2,1],[2,3]],
    levels:[{datum:'ground'},{datum:'high',offset:.28},{datum:'safe'}]})
  assert.deepEqual(deck.levels,[.25,.905,1.9])
  const pose={at:[2,.25,2],yaw:30}
  assert.throws(()=>s.foundation({id:'hall'},site,pose),/below design level/)
  const footing=s.foundation({id:'hall',foundation:'piles'},site,pose)
  assert.equal(pose.at[1],1.9)
  assert.equal(footing.piles,2)
  assert.ok(footing.embed>.4)
  assert.throws(()=>shoreline(-2.2).foundation({id:'hall',foundation:'piles'},site,pose),/needs a bed/)
  const wrong={...site,tide:{...site.tide,surge_m:-.5}}
  assert.throws(()=>s.foundation({id:'hall',foundation:'piles'},wrong,pose),/water mark/)
  assert.throws(()=>s.resolveDeck({...walkway,elevation:1}),/levels or an elevation/)
})

test('a raised sill needs a real tread and room for both feet',()=>{
  const door={id:'entry',at:[2,1.9,3.8],access:'link',yaw:180}
  assert.equal(connections([walkway],[door],.23)[0].to,'entry')
  assert.equal(deckHeight(walkway,[2,0,1.01]),.25)
  assert.equal(deckHeight(walkway,[2,0,1.75]),1.9)
  assert.equal(deckHeight(walkway,[3,0,1.5]),null)
  assert.throws(()=>connections([{...walkway,width:.48}],[door],.23),/Unreachable sill/)
  assert.throws(()=>connections([walkway],[{...door,at:[2,.1,3.8]}],.23),/misses its door/)
  assert.throws(()=>connections([{...walkway,landing:'deck'}],[],.23),/misses its deck/)
})

test('a stand is centred on its tread even when only a heel catches the bevel',()=>{
  const porch={points:[[14,-5],[14,-7.19]],width:5.7,levels:[1.93,1.93],tread:.32,boardGap:.006}
  const post=[11.51,1.93,-5.49]
  // The root clears the joint here, but in the SDK a planted foot fell
  // 69 mm through it. Keep the runner's waypoint and seat a standing load.
  assert.deepEqual(treadAt(porch,post).seats,[])
  const {seats}=stationarySeat(porch,post)
  assert.deepEqual(seats,[[11.51,1.93,-5-1.5*2.19/7]])
  assert.deepEqual(stationarySeat(porch,seats[0]).seats,seats)
  assert.deepEqual(stationarySeat({...porch,boardGap:0},post).seats,[])
  assert.deepEqual(stationarySeat({...porch,levels:[1.93,2.4]},post).seats,[])
  assert.equal(stationarySeat(porch,[10,1.93,-5.49]),null)
})

test('a mitred stand keeps the lateral station, with a second option only at a joint',()=>{
  const run={x:2,z:5,u:.8,v:-.6,length:3,half:2,level:2,rise:0,count:10,enter:-.35,leave:.2}
  const deck={runs:[run],boardGap:.006}
  function point(t) {
    const [x,z]=deckPoint(run,t,1.2)
    return [x,2,z]
  }
  for(const [t,centres] of [[.23,[.25]],[.299,[.25,.35]],[.301,[.35,.25]],[1,[.95]]]) {
    const {seats}=stationarySeat(deck,point(t))
    assert.equal(seats.length,centres.length)
    for(const [i,p] of seats.entries()) {
      const expected=point(centres[i])
      assert(p.every((v,k)=>Math.abs(v-expected[k])<1e-8))
      assert.equal(deckHeight(deck,p),2)
    }
  }
})

test('schema tooling checks game-owned steps and activities before cooking',()=>{
  const deck={id:'walk',width:1.2,tread:.25,boards:['oak'],support:{kit:'pile',spacing:2,inset:.2},
    points:[[0,0],[2,0]],levels:[{datum:'ground'},{datum:'safe'}]}
  const check=span=>validateProduction({schema:1,worlds:{estuary:{decks:[span]}}})
  check(deck)
  assert.throws(()=>check({...deck,levels:[0,{datum:'strom'}]}),/levels/)
  assert.throws(()=>validateCast({schema:1,worlds:{estuary:[{activity:'wade'}]}}),/cast.json/)
})
