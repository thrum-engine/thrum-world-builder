// A game chooses work and habitat. Kit metadata supplies motion names and pace.
import {bool,id,list,map,meters,number,object,oneOf,range,sample,tuple} from '../schema-types.mjs'

const label={...id,pattern:'^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$'}
const point=oneOf(meters,tuple(3),object({anchor:label,offset:tuple(3),ground:bool},['anchor']))
const shared={id:label,kit:label,at:point}
const required=['id','kit','at','activity']
const person={...shared,yaw:number,greet:range(1,12)}
const station=object({...person,activity:{const:'stand'}},required)
const round=object({...person,activity:{const:'round'},via:{...list(point,1),maxItems:31},
  rest:range(0,300),delay:range(0,300)},[...required,'via'])
const shore=object({...shared,activity:{const:'wade'},radius:range(1,64),refuge:point,
  alternates:{...list(point,1),maxItems:12,description:'Other surveyed roosts to try if high water or an obstruction closes the first.'},
  depth:range(.06,.17),limit:range(.1,.34),speed:range(2,12)},[...required,'radius','refuge'])
const circuit=object({...shared,activity:{const:'circle'},radii:tuple(2,range(3,256)),
  seconds:range(4,240),phase:range(0,1),reverse:bool},[...required,'radii','seconds'])
export const castSchema=sample('World activity and wildlife',
  object({schema:{const:1},worlds:map(list(oneOf(station,round,shore,circuit)),label)},['schema','worlds']),
  {schema:1,worlds:{estuary:[
    {id:'route',kit:'guide',activity:'round',at:[2,8],via:[[2,1],[9,1]],rest:4},
    {id:'fisher',kit:'heron',activity:'wade',at:[-8,3],radius:7,refuge:{anchor:'roost'}}
  ]}})
