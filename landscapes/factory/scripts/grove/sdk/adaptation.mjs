// Inundation is a property of the site. Keep foundation selection independent
// of architecture, dimensions and style, which belong to the stock kit.
import assert from 'node:assert/strict'
import {deckPoint,station,topOf} from '../../world/deck.mjs'
import {waterHistory} from '../hydrology.mjs'
import {offset} from './syntax.mjs'

const tolerance = .002

// A painted gauge is a measurement. Re-evaluate the inscription at this
// site. Only a separately verified neutral assembly may replace a mismatch.
export function markedFor(tide,controls) {
  return !tide?.gauge||['low','mean','high','surge'].every(k=>
    Math.abs(tide[k+'_m']+controls.surge+controls.freeboard-controls[k])<=.02)
}

export function pileMember(semantics,site,controls,wanted) {
  const {elevated,unmarked}=semantics
  assert(controls&&elevated&&(!wanted||wanted===elevated||wanted===unmarked),'Expected a pile-supported building on surveyed water')
  const mismatch=!markedFor(site.tide,controls)||controls.kind==='river'
  const member=wanted??(mismatch&&unmarked?unmarked:elevated)
  if(member===elevated)return {member,site}
  const limits=site.unmarked_limits
  assert(site.unmarked===member&&limits&&limits.bed_min_m<limits.bed_max_m&&
    -controls.freeboard<=limits.max_water_m+tolerance,'Check the neutral pile clearances and dry margin.')
  const tide={...site.tide,...limits,gauge:null}
  return {member,site:{...site,tide}}
}

export function exposure(source) {
  const {world,spec,source:data} = source.physical??{}
  const controls = spec?.hydrology
  const ground=source.ground
  if(controls)assert(data.fields?.flood_threshold,'Rebuild the site with its flood survey')
  function sample(x,z) {
    if(!controls)return null
    const history=waterHistory(data,world,x,z)
    const {high_water:high,surge_water:surge}=history
    const base=high-controls.high
    return {...history,low:base+controls.low,mean:base+controls.mean,high,surge,safe:surge+controls.freeboard}
  }
  function elevation(value,[x,z]) {
    if(Number.isFinite(value))return value
    const {datum,offset=0}=value??{}
    if(datum==='ground')return ground(x,z)+offset
    assert(controls,'A water datum needs hydrology in stand.json')
    const y=sample(x,z)[datum]
    assert(Number.isFinite(y),'Unknown water datum '+datum)
    return y+offset
  }
  function resolveDeck(p) {
    assert((p.levels!=null)!==(p.elevation!=null),p.id+' needs levels or an elevation')
    if(p.levels)assert.equal(p.levels.length,p.points.length,p.id+' needs one level per point')
    const levels=p.points.map((point,i)=>elevation(p.levels?.[i]??p.elevation,point))
    const {elevation:_,...recipe}=p
    return {...recipe,levels}
  }
  // Sample the perimeter as well as the centre. For a river the upslope
  // corner may see a materially higher flood crest than the front door.
  function foundation(p,site,pose) {
    const {at,yaw}=pose
    const raised=p.foundation==='piles'
    if(!controls&&!raised)return null
    assert(controls,p.id+' needs a flood survey for a pile foundation')
    const detail=site.tide
    if(raised) {
      assert(detail?.piles_xz_m.length,p.id+' kit has no pile bearings')
      assert(p.lift===undefined,p.id+' uses surge freeboard, remove the fixed lift')
    }
    const test=(point)=>{
      const [x,,z]=offset(at,yaw,[point[0],0,point[1]])
      return {x,z,ground:ground(x,z),...sample(x,z)}
    }
    const points=[[0,0],...site.footprint].map(test)
    const bearings=raised?detail.piles_xz_m.map(test):[]
    const footprint=[...points,...bearings]
    const design=Math.max(...footprint.map(b=>b.surge))
    const exposed=footprint.some(b=>b.connected&&b.surgeDepth>0)
    if(raised)at[1]=design+controls.freeboard
    const margin=at[1]-design
    assert(!exposed||margin+tolerance>=controls.freeboard,
      p.id+' finished floor '+at[1].toFixed(3)+' m is below design level '+(design+controls.freeboard).toFixed(3)+
      ' m. Raise the pad or choose a pile-supported building with dry access.')
    const report={id:p.id,foundation:p.foundation??'pad',floor:at[1],design,margin,exposed,
      peakDepth:Math.max(...footprint.map(b=>b.surgeDepth)),
      period:Math.max(...footprint.map(b=>b.wet_fraction))}
    if(raised) {
      for(const b of bearings) {
        const seat=b.ground-at[1]
        assert(seat+tolerance>=detail.bed_min_m && seat-tolerance<=detail.bed_max_m,
          p.id+' pile at '+[b.x,b.z]+' needs a bed in ['+detail.bed_min_m+', '+detail.bed_max_m+'] m relative to the floor, found '+seat)
      }
      report.piles=bearings.length
      report.embed=Math.min(...bearings.map(b=>b.ground-at[1]-detail.toe_m))
      report.clearance=Math.min(...bearings.map(b=>at[1]-b.ground))
      assert(report.embed+tolerance>=detail.embed_m,p.id+' lacks toe depth')
      if(detail.gauge) {
        const [x,,z]=offset(at,yaw,detail.gauge)
        const datum=sample(x,z)
        for(const key of ['low','mean','high','surge']) {
          const line=at[1]+detail[key+'_m']
          assert(Math.abs(datum[key]-line)<=.02,p.id+' '+key+' water mark is '+Math.abs(datum[key]-line).toFixed(3)+
            ' m off. Regenerate the marked support for the local tide table.')
        }
      }
    }
    return report
  }
  return {sample,controls,elevation,resolveDeck,foundation}
}

// A straight-span check is also useful before the board fitter runs. Once it
// has run, always query its actual cuts, including mitres on the inside bend.
function straightRuns(deck) {
  return deck.points.slice(1).map(([a,b],i)=>{
    const [x,z]=deck.points[i],length=Math.hypot(a-x,b-z)
    const count=Math.ceil(length/deck.tread-1e-7)
    const level=deck.levels[i],rise=(deck.levels[i+1]-level)/Math.max(1,count-1)
    return {x,z,length,u:(a-x)/length,v:(b-z)/length,half:deck.width/2,enter:0,leave:0,count,level,rise}
  })
}

// A route point landing on a joint or its bevel can miss the floor.
// Check both neighbouring board centres, nearest first, for clearance.
export function treadAt(deck,point,epsilon=0) {
  return fitTread(deck,point,epsilon,false)
}

// For somebody who stays here, a clear root ray can still leave a heel
// in the joint. On open, level planking maximise the room on both sides
// by centring on the requested tread. Retain the lateral station even on
// skew cuts. The caller still checks each candidate against nearby props.
export function stationarySeat(deck,point) {
  return fitTread(deck,point,0,true)
}

function fitTread(deck,[x,,z],epsilon,stationary) {
  for(const r of deck.runs??straightRuns(deck)) {
    const side=(z-r.z)*r.u-(x-r.x)*r.v
    const span=r.length+side*(r.leave-r.enter)
    let t=station(r,x,z)
    if(t===undefined) {
      if(!epsilon||Math.abs(side)>r.half+epsilon)continue
      const d=(x-r.x)*r.u+(z-r.z)*r.v-side*r.enter
      if(d< -epsilon||d>span+epsilon)continue
      t=Math.max(0,Math.min(1,d/span))
    }
    const height=topOf(r,t),joint=Math.round(t*r.count)
    const distance=(t-joint/r.count)*span
    const seats=[]
    if(!r.rise && deck.boardGap>0) {
      const centre=index=>{
        const [u,v]=deckPoint(r,(index+.5)/r.count,side)
        seats.push([u,height,v])
      }
      if(joint>0 && joint<r.count && Math.abs(distance)<deck.boardGap/2+.015) {
        centre(distance<=0?joint-1:joint)
        centre(distance<=0?joint:joint-1)
      } else if(stationary)centre(Math.min(r.count-1,Math.floor(t*r.count)))
    }
    return {height,seats}
  }
  return null
}

// Check the actual approach under the player. A label alone cannot join a
// path to a distant deck or make a doorway in midair walkable.
export function deckHeight(deck,point,epsilon=.025) {
  return treadAt(deck,point,epsilon)?.height??null
}

export function connections(decks,entries,step) {
  const near=(a,b)=>Math.abs(a-b)<=step+tolerance
  const joins=[]
  for(const d of decks) {
    for(const [end,mode] of [['start',d.from],['end',d.landing]]) {
      if(!['door','deck'].includes(mode))continue
      const at=d[end]
      const matches=mode==='door'?entries.filter(e=>e.access===d.id&&
        Math.hypot(e.at[0]-at[0],e.at[2]-at[2])<.15&&near(at[1],e.at[1])):decks.filter(k=>{
          if(k===d)return false
          const y=deckHeight(k,at)
          return y!==null&&near(at[1],y)
        })
      assert(matches.length,d.id+' '+end+' misses its '+mode+' at '+at)
      joins.push({deck:d.id,end,to:matches[0].id})
    }
  }
  for(const {id,at,yaw,access} of entries) {
    if(!access)continue
    const deck=decks.find(d=>d.id===access)
    assert(deck,id+' needs access deck '+access)
    for(const x of [-.38,0,.38])for(const z of [.08,.44,.86]) {
      const y=deckHeight(deck,offset(at,yaw,[x,0,z]))
      assert(y!==null&&near(y,at[1]),'Unreachable sill '+id+' from '+access)
    }
  }
  return joins
}
