// A design is one chosen direction. Roles and images live in the enclosing
// brief, not here. All dimensions in metres unless a field names its unit.
import {bool,choice,id,integer,list,longId,map,meters,object,oneOf,points,range,sample,text} from '../schema-types.mjs'
import {erosion,hydrology,weatherHistory} from '../forces-schema.mjs'

const label={...id,pattern:'^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$',maxLength:35}
const share=range(0,1)
const position={bank:choice('east','west'),along:{...range(.1,.85),description:'Fraction downstream, starting at the north edge.'}}
const landing=object({kind:{const:'landing'},...position,house:id,boat:oneOf(id,{const:false}),assembly:id,approach:range(8,45),
  clearWidth:range(1.6,4.2),work:bool,roost:bool,stores:bool},['kind'])
const street=object({kind:{const:'street'},...position,length:range(28,800),distance:range(7,512),width:range(3,14),
  buildings:list(id,1),openEvery:{...integer,minimum:1,maximum:32},market:bool},['kind'])
const area=object({kind:{const:'grove'},...position,beside:id,depth:range(3,420),length:range(3,1000),
  distance:range(0,512),density:map(range(0,12)),maturity:share},['kind'])
export const designSchema=sample('One chosen site, resolved onto a measured terrain',
  object({seed:{...integer,minimum:1,maximum:2147483647},size:{...integer,minimum:64,maximum:2048,multipleOf:2},
    biome:longId,land:choice('estuary','valley','hillside'),
    channel:object({width:range(6,256),depth:range(.35,24),fall:range(0,.15),bends:share,
      bank:range(.06,30),relief:range(1,270),course:list(meters,2)}),
    erosion,water:hydrology,weather:weatherHistory,
    sound:oneOf(id,{const:false}),town:id,places:{...map(oneOf(landing,street,area),label),maxProperties:36},
    start:label,cover:range(0,2),age:share,
    clear:map(object({path:points,width:range(.5,64)},['path','width'])),
    notes:{...text,maxLength:900}
  },['land','biome']),
  {land:'estuary',biome:'red-tide',seed:46,places:{ferry:{kind:'landing'},backwater:{kind:'grove',bank:'west',density:{mangrove:2}}}})
export const designInput={...designSchema}
delete designInput.$schema
delete designInput.examples
