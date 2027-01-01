// Fit a pedestrian bridge or stair-lane to measured ground and water
// levels. Lower to Grove's normal walkway, keeping its joint, support,
// miter, guard, tread, and player-clearance checks in one place.
import {sample} from '../world/terrain.mjs'
import {deckCorners,deckPoint,topOf} from '../world/deck.mjs'
import {traverse} from './path-profile.mjs'
import {lineOf} from './street-profile.mjs'
import {walkway} from './walkway.mjs'
import {checkWalkway} from './walkway-check.mjs'
import {extent} from './support.mjs'
import {mix} from './math.mjs'
import {requireValue} from './problems.mjs'

export function elevate(street,world,data,player){
  const {grid,river}=world,{origin:[x,z],width:w,length:l}=grid
  const {id,points,width,maxGrade,deck}=street
  const line=lineOf(points),ground=(x,z)=>sample(data,world,x,z)
  const path='settlement/streets/'+id+'/deck'
  const step=player.stepHeight??.23,radius=player.radius??.24
  const grade=Math.min(maxGrade,player.maxGrade??1)
  const feature={tread:.26,...deck,id:id+'-deck',kind:'walkway',path:id,width,levels:points.map(()=>0)}
  const inside=([u,v])=>u>=x&&u<=x+w&&v>=z&&v<=z+l
  const {runs}=walkway(feature,[street],inside)
  const capacity=[],minimum=[]
  for(const r of runs){
    const short=r.length-r.half*Math.abs(r.leave-r.enter)
    capacity.push((r.count-1)*Math.min(step,grade*short/r.count))
    minimum.push(Array.from({length:r.count},(_,i)=>{
      const corners=deckCorners(r,i/r.count,(i+1)/r.count)
      return extent(grid,1,corners,(u,v)=>{
        const water=river.enabled===false?-Infinity:(river.datum??0)-v*river.fall
        return Math.max(ground(u,v)+.015,water+.1)
      }).max
    }))
  }
  // An endpoint cannot sit more than one step above its lowest approach.
  // Forward and backward cones bound every station from both landings.
  const ceiling=points.map(()=>Infinity)
  for(const end of [0,1]){
    const i=end?runs.length:0,r=end?runs.at(-1):runs[0]
    traverse(grid,deckPoint(r,end,-radius),deckPoint(r,end,radius),(a,b)=>{
      ceiling[i]=Math.min(ceiling[i],ground(a,b)+step-.001)
    })
  }
  for(let i=0;i<runs.length;i++)ceiling[i+1]=Math.min(ceiling[i+1],ceiling[i]+capacity[i])
  for(let i=runs.length-1;i>=0;i--)ceiling[i]=Math.min(ceiling[i],ceiling[i+1]+capacity[i])
  // Find the lowest flat cap on the feasible envelope that clears the
  // highest triangle beneath every board. In a ravine this naturally
  // leaves a level middle span and stairs only at the approaches.
  let low=Infinity,high=-Infinity
  for(const row of minimum)for(const y of row){low=Math.min(low,y);high=Math.max(high,y)}
  function clears(cap,strict=false){
    for(let i=0;i<runs.length;i++){
      const row=minimum[i],a=Math.min(cap,ceiling[i]),b=Math.min(cap,ceiling[i+1])
      for(let j=0;j<row.length;j++){
        const y=mix(a,b,j/Math.max(1,row.length-1))
        if(y>=row[j])continue
        requireValue(!strict,id+' cannot clear the terrain within the step and grade limits.',
          'STREET_LANDING',path,y,row[j],'Move the landing to level ground, add a bend, or shorten the treads.',
          {at:deckPoint(runs[i],(j+.5)/row.length,0),unit:'m'})
        return false
      }
    }
    return true
  }
  for(const y of ceiling)high=Math.max(high,y)
  clears(high,true)
  for(let i=0;i<24;i++){
    const m=(low+high)/2
    if(clears(m))high=m
    else low=m
  }
  feature.levels=ceiling.map(y=>Math.min(y,high))
  return {street,line,feature}
}

export function inspectElevated(street,deck,world,ground,player,resolution){
  const {length,grade}=checkWalkway(deck,world,ground,player,resolution)
  const {id,kind,width,speed,maxGrade:limit}=street
  const centerline=[]
  for(const run of deck.runs){
    for(let j=0;j<run.count;j++){
      const t=(j+.5)/run.count,[x,z]=deckPoint(run,t,0)
      centerline.push([x,topOf(run,t),z])
    }
  }
  return {id,kind,width,speed,length,bends:0,centerline,maxGrade:grade,worst:null,limit,
    minCrest:null,minDip:null,crestAt:null,dipAt:null,limits:null,clear:true}
}
