// Low-level surveys, flood comparisons and high-level briefs share the same units.
import {choice,fields,id,list,meters,natural,number,object,positive,range,tuple} from './schema-types.mjs'
const featureId={...id,not:{const:'trail'}}
export const erosion=object({
  passes:{...natural,maximum:96,default:3},rain:range(0,10),erodibility:range(0,2),
  repose:{...range(10,85),description:'Angle of repose, in degrees.'},coast:range(0,2),wind:range(0,3),
  bearing:{...range(-360,360),description:'Sand transport direction clockwise from north.'},
  floodplain:object({width:range(5,1024),relief:range(0,3),braids:{...natural,maximum:64},depth:range(.12,12),armWidth:range(3,64)}),
  glacier:object({width:range(4,2048),depth:range(.01,256)})
})
export const waterStage={...range(-20000,20000),description:'Absolute metres on a coast, offset above the channel profile in a river.'}
export const hydrology=object({kind:choice('coast','river'),low:waterStage,mean:waterStage,high:waterStage,surge:waterStage,
  period:{...range(.1,864000),description:'Normal water cycle in seconds.'},
  freeboard:{...range(0,100),description:'Dry margin above surge in metres.'},
  events:{...natural,maximum:24,default:3,description:'Historical floods ending in a surge. Zero surveys without reshaping.'},
  strength:range(0,2),raise:{...object({to:choice('high','surge'),
    pads:{...list(featureId),uniqueItems:true},paths:{...list(featureId),uniqueItems:true}}),
    anyOf:['paths','pads'].map(key=>object({[key]:list(featureId,1)},[key],true))}})
export const weatherHistory=object({
  gust:{...tuple(2,range(-150,150)),description:'Peak wind [east,south], metres per second.'},
  years:{...range(0,5000),description:'Time since the event, in years.'},
  recover:{...range(.1,5000),default:12,description:'Years until new growth closes the storm gaps.'},
  stage:choice('high','surge'),lee:{...range(1,80),default:12,description:'Sheltered distance for one metre of rise.'},
  roof:{...range(0,1000),description:'Approximate roof rise on the surveyed lots in metres.'},
  breaks:{...list(object({at:meters,size:tuple(2,{...positive,maximum:4096}),yaw:number,
    top:{...range(-20000,20000),description:'Absolute top of the windbreak, metres.'}},['at','size','top'])),maxItems:512}
},['gust'])
