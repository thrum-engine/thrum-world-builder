// The same schema is used by grove describe and by the headless build.
import {settlePlanSchema} from '../settle.mjs'
import {soundscapeSchema} from './soundscape.mjs'
import {bool,choice,count,hash,id,integer,list,map,meters,natural,nonnegative,number,
  object,oneOf,points,positive,range,sample,text,tuple} from '../schema-types.mjs'

export const SOILS=['grass','mud','gravel','rock','sand','snow']
const label={...id,pattern:'^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$',maxLength:96}
const glb={...text,pattern:'^[a-z][a-z0-9-]*\\.glb$'}
const v3=tuple(3)
const at=oneOf(meters,v3,object({anchor:label,offset:v3,ground:bool},['anchor']))
const pose={id:label,at,yaw:number,lift:number}
const mark=object({...pose,machine:object({kit:label,margin:range(0,3)},['kit'])},['id','at'])
const solid=choice(false,'mesh','box')
const dressing={kit:label,member:label,lod:{...integer,minimum:0},yaw:number,lift:number,solid,attach:map({$ref:'#/definitions/attachment'},label)}
const row=object({step:v3,members:list(label,1),count:{...count,maximum:512},ground:bool},['step','count'])
const prop=object({...pose,...dressing,row},['id','kit','member','at'])
const facade={model:glb,kit:label,enter:bool,lift:number,foundation:choice('pad','piles'),access:label}
const buildings=object({
  places:list(object({...pose,...facade},['id','kit','at'])),
  district:object({open:{...list(label),uniqueItems:true},overrides:map(object(facade),label)})})
const support=object({kit:label,spacing:positive,inset:positive,scale:positive,braces:bool},['kit','spacing','inset'])
const rail=object({kit:label,heights:list(positive,1),scale:positive},['kit','heights'])
const guard=object({side:choice('left','right','both'),kit:label,scale:positive,inset:positive,
  radius:positive,rail},['side','kit','inset','radius','rail'])
const level=oneOf(number,object({datum:choice('ground','low','mean','high','surge','safe'),offset:number},['datum']))
const deck=object({id:label,points,levels:list(level,2),elevation:level,
  from:choice('land','deck','door'),landing:choice('land','water','deck','door'),
  tread:positive,thickness:range(.025,.35),boardGap:nonnegative,width:positive,boards:list(label,1),support,guard},
  ['id','points','tread','width','boards','support'])
const water=oneOf(object({kind:{const:'sea'},height:number},['kind','height']),
  object({kind:{const:'lake'},height:number,at:meters},['kind','height','at']))
const layer=object({soil:label,map:choice('path','scree','litter','paving','road','yard','wetland','alluvium','scour','drift'),
  below:tuple(2),above:tuple(2),steep:tuple(2),patchy:tuple(2),repeats:positive,
  grass:nonnegative,thick:nonnegative,dry:nonnegative},['soil'])
const plantLod=oneOf({const:'auto'},{...integer,minimum:0})
export const patchSchema=object({
  id:label,kit:label,members:{...list(label,1),uniqueItems:true},lod:oneOf({const:'auto'},{...integer,minimum:0,maximum:8}),
  bounds:tuple(4),corridor:object({points,radius:positive},['points','radius']),spacing:range(.08,500),density:range(0,1),scale:tuple(2,range(.01,40)),
  ranges:map(tuple(2),{...text,pattern:'^[a-z][a-zA-Z0-9_]*$'}),
  clumps:object({size:positive,contrast:range(0,1)},['size','contrast']),
  clearance:range(0,20),habitat:bool,bendAway:bool,shelter:bool,gust:range(0,150),seed:integer,minimum:{...integer,minimum:0},maximum:count,
  flood:choice('dry','periodic','wet'),solid:bool
},['id','kit','bounds','spacing'])
const world=object({
  soundscape:soundscapeSchema,
  water:list(water), soils:object({base:label,layers:list(layer)}),
  horizon:object({distance:range(24,480),relief:range(0,240),forest:range(0,4),
    colour:{type:'array',items:range(0,1),minItems:3,maxItems:3}}),
  paving:object({verge:range(0,24),feather:{...positive,maximum:12}}),
  patches:list(patchSchema),plants:map(object({lod:plantLod,radius:nonnegative,bendAway:bool,shelter:bool}),label),
  plantBudget:object({viewMiB:nonnegative,glbMiB:nonnegative,instances:natural,
    largestModelTriangles:natural,allMeshTriangles:natural}),
  settle:settlePlanSchema,marks:list(mark),props:list(prop),decks:list(deck),buildings
})
const pin=object({biome:label,kind:label,fingerprint:{...text,pattern:'^[a-f0-9]{24}$'}})
export const productionSchema=sample('Public SDK scene delivery',
  {...object({schema:{const:1},worlds:map(world,label),pins:map(pin,label),
    include:map(oneOf({const:'actor'},{...list(glb,1),uniqueItems:true}),label),
    references:map(hash,label),concepts:map(hash,label)},['schema','worlds']),
    definitions:{attachment:object(dressing,['member'])}},
  {schema:1,worlds:{estuary:{water:[{kind:'sea',height:0}],marks:[{id:'start',at:[5,10]}],
    props:[{id:'market',kit:'wharf',member:'stall',at:[8,4],row:{step:[3.5,0,0],count:3,ground:true},
      attach:{lamp:{member:'lantern'}}}]}},include:{skiff:['skiff.glb']}})
