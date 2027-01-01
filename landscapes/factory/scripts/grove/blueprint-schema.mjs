// The shipped command publishes this contract alongside each blueprint.
// Validation is development-only, so the game installer needs no schema engine.
const number={type:'number'},text={type:'string'},positive={type:'number',exclusiveMinimum:0}
const list=items=>({type:'array',items})
const tuple=n=>({...list(number),minItems:n,maxItems:n})
const point=tuple(2)
const modules={anyOf:[text,{...list(text),minItems:1}]}
const boardGap={oneOf:[{const:0},{type:'number',minimum:.001,maximum:.012}]}
const record=(properties,optional=[])=>({type:'object',properties,
  required:Object.keys(properties).filter(k=>!optional.includes(k)),additionalProperties:false})
const issue=record({code:{enum:['grade','depth','width','bounds','footing']},path:text,at:point,limit:number,actual:number})
const path=record({id:text,kind:{enum:['trail','footpath','road']},width:positive,points:{...list(point),minItems:2},
  length:positive,ascent:number,descent:number,maxGrade:number,gradeLimit:positive,steepest:{anyOf:[point,{type:'null'}]},
  maxDepth:number,issues:list(issue)})
const feature=record({id:text,kind:{enum:['pad','terrace','plaza','parcel','meadow','clearing','sightline','boulders','ledge',
  'embed','line','walkway','pond','stream','anchor','reserve','zone','log','lot','edit','deck','route','building']},center:point,size:point,yaw:number,points:list(point),
  tread:positive,boardGap,levels:list(number),support:record({asset:text,spacing:positive,inset:positive,scale:positive,
    braces:{type:'boolean'}},['scale','braces']),
  guard:record({side:{enum:['left','right','both']},radius:positive,inset:positive,asset:text,scale:positive,
    rail:record({asset:text,heights:list(positive),scale:positive},['scale'])},['scale']),
  path:text,spacing:positive,start:number,end:positive,offset:number,gaps:list(point),
  rail:record({asset:modules,heights:list(positive),scale:positive},['scale']),
  wall:record({asset:modules,height:positive,step:{type:'number',minimum:.01},datum:number,
    cap:{type:'number',minimum:0},scale:positive,maxCourseChange:{type:'integer',minimum:0}},['datum','cap','scale','maxCourseChange']),
  width:positive,radius:positive,feather:positive,elevation:number,raise:number,asset:modules,talus:{type:'number',minimum:0,maximum:2},
  count:{type:'integer',minimum:1,maximum:64},scale:positive,face:{enum:['left','right']},rise:positive,depth:positive,
  terraces:record({side:{enum:['+x','-x','+z','-z']},width:{type:'number',minimum:1.5},
    rise:{type:'number',not:{exclusiveMinimum:-.01,exclusiveMaximum:.01}},count:{type:'integer',minimum:1}},['count']),
  entry:record({side:{enum:['+x','-x','+z','-z']},width:positive,depth:positive,offset:number},['offset'])},
  ['center','size','yaw','points','width','radius','feather','elevation','raise','asset','count','scale','face','rise','depth','entry','talus',
    'path','spacing','start','end','offset','gaps','rail','wall','terraces','tread','boardGap','levels','support','guard'])
const line=record({id:text,radius:positive,length:positive,spans:list({...list({type:'integer',minimum:0}),minItems:2,maxItems:2}),
  posts:list(record({id:text,center:point,station:number,yaw:number,level:number}))})
const wetProfile=record({id:text,kind:{enum:['pond','stream']},samples:{type:'integer',minimum:1},
  shallowest:point,minDepth:number,maxDepth:number,wet:{type:'boolean'}})
const count={type:'integer',minimum:0}
const nullable=value=>({anyOf:[value,{type:'null'}]})
const terrainBudget=record({passes:count,changed:count,sinks:count,maxCut:number,maxFill:number,netM3:number,
  erodedM3:number,depositedM3:number,exportedM3:number,suspendedM3:number,slumpedM3:number,
  abrasionM3:number,saltationM3:number,roundoffM3:number,
  arms:list(record({start:point,end:point,length:positive,minDepth:number,at:point,wet:{type:'boolean'}}))})
const hydrology=record({kind:{enum:['coast','river']},low:number,mean:number,high:number,surge:number,period:positive,
  freeboard:number,events:count,strength:number,locked:{type:'boolean'},lowWetM2:number,meanWetM2:number,
  highWetM2:number,surgeWetM2:number,isolatedM2:number,intertidalM2:number,scourM3:number,accretionM3:number,exportedM3:number,
  raise:record({to:{enum:['high','surge']},pads:list(text),paths:list(text)}),
  access:list(record({id:text,kind:{enum:['pad','path']},highDepth:number,surgeDepth:number,needed:number,worst:nullable(point)})),
  earthwork:record({fillM3:number,areaM2:number,maxFill:number})},['raise','earthwork'])
const polygon={...list(point),minItems:3}
const access=record({width:positive,grade:number,wet:{type:'boolean'},maxError:number})
const lot=record({id:text,address:text,street:text,station:number,kit:text,center:point,size:point,entry:point,
  approach:point,yaw:number,elevation:number,polygon,cut:number,fill:number,access},['kit'])
const street=record({id:text,kind:{enum:['road','footpath']},width:positive,speed:positive,length:positive,bends:count,
  centerline:list(tuple(3)),maxGrade:number,worst:nullable(point),limit:positive,minCrest:nullable(number),minDip:nullable(number),
  crestAt:nullable(point),dipAt:nullable(point),limits:nullable(record({crest:positive,dip:positive})),clear:{type:'boolean'}})
const nodeIds={type:'object',additionalProperties:count}
const graph=record({nodes:list(tuple(3)),edges:list(record({id:text,kind:text,from:count,to:count,width:positive,length:positive})),
  doors:nodeIds,plazas:nodeIds,components:count})
const settlement=record({streets:list(street),lots:list(lot),rejected:list(record({address:text,reason:text,polygon})),graph,
  issues:list(record({id:text,code:text,path:text,actual:number,limit:number,suggestion:text,at:point,unit:text},['unit']))})
const perspective=record({mode:{const:'survey'},width:{const:1024},height:{const:576},gridM:{const:10},placements:count,
  images:{...list(record({name:text,file:{type:'string',pattern:'^view-[0-9]{3,}\\.png$'},
    eye:tuple(3),at:tuple(3),fov:{type:'number',exclusiveMinimum:0,exclusiveMaximum:180},
    counts:record({sky:count,ground:count,water:count,path:count,footprint:count,opening:count,zoneEdge:count,structures:count}),
    visible:list(record({id:text,pixels:{type:'integer',minimum:1}}))})),minItems:1}})
export const blueprintSchema={
  $schema:'http://json-schema.org/draft-07/schema#',
  title:'Grove world blueprint',
  ...record({schema:{const:1},id:text,name:text,units:{const:'metres'},bounds:tuple(4),detail:tuple(4),
    elevation:point,contourInterval:positive,heights:{type:'string',pattern:'^[a-f0-9]{64}$'},
    incision:record({depth:positive,span:positive,changed:{type:'integer',minimum:0},
      peak:{type:'number',minimum:0},removedM3:{type:'number',minimum:0}}),
    earthwork:{anyOf:[{type:'null'},record({areaM2:number,cutM3:number,fillM3:number,maxCutM:number,maxFillM:number})]},
    water:record({enabled:{type:'boolean'},submergedSampleFraction:{type:'number',minimum:0,maximum:1},
      course:list(point),profiles:list(wetProfile)},['profiles']),
    player:record({radius:positive,maxGrade:positive,wadingDepth:{type:'number',minimum:0}}),
    paths:list(path),features:list(feature),lines:list(line),erosion:terrainBudget,hydrology,settlement,
    pads:list(record({id:text,level:number,areaM2:positive,samples:{type:'integer',minimum:4},
      maxError:{type:'number',minimum:0}})),
    walkways:list(record({id:text,boards:{type:'integer',minimum:1},flights:{type:'integer',minimum:0},
      length:positive,grade:number,maxStep:number,entries:point,minClearance:positive,depth:number,samples:{type:'integer',minimum:4},
      freeWidth:positive,guardPosts:{type:'integer',minimum:2},rails:{type:'integer',minimum:1},boardGap,joints:count},
      ['guardPosts','rails','boardGap','joints'])),
    terraces:list(record({id:text,tiers:list(record({level:number,areaM2:positive,
      samples:{type:'integer',minimum:3},maxError:{type:'number',minimum:0,maximum:.001}}))})),
    conflicts:list(record({code:{const:'placement'},feature:text,id:text,at:point,suggestion:text})),
    choices:list({oneOf:[record({action:{const:'keep'},id:text,center:point}),record({action:{const:'omit'},id:text})]}),
    perspective,
    sightlines:list(record({name:text,from:point,to:point,distance:number,hit:{enum:['ground','water','boundary']}}))},
    ['lines','terraces','walkways','pads','incision','perspective','erosion','hydrology','settlement'])
}
