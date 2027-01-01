// Shared by the JSON command and the project-local stdio server. Keep the
// tool list short. Full authoring schemas are fetched only on demand.
import {choice,hash,id,integer,list,map,meters,object,range,text} from '../schema-types.mjs'
import {kitSearchSchema} from '../kit-search.mjs'

const game={...text,maxLength:320,description:'Game directory relative to this workspace, e.g. projects/showcases/lowwater'}
const world={...id,description:'World ID from the game’s grove.json'}
const location={game,world}
const required=['game','world']
const query={type:'object'}
const change=object({id,op:choice('add','replace','remove'),value:query},['id','op'])
const edit={changes:{...list(change,1),maxItems:128},
  commit:{...hash,description:'Omit for a preview. Use the preview revision to apply that exact change.'}}
const criteria={...kitSearchSchema}
delete criteria.$schema
delete criteria.examples

function tool(name,description,inputSchema,readOnlyHint=false) {
  return {name,description,inputSchema,annotations:{readOnlyHint,openWorldHint:false}}
}

export const verbs=[
  tool('describe','List the workflow and project worlds, or fetch one Draft 7 schema with examples.',
    object({game,schema:text}),true),
  tool('brief','Read project intent, forces and visits. Match required roles to measured kits and list gaps for capture or fitting.',
    object({game,world,request:query},['game']),true),
  tool('design','Expand ONE chosen worldBrief into an editable survey, ecology, buildings, schedules and access checks. Without commit return a blueprint and source revision. Use adjust for a small change to a single world design.',
    object({game,world,request:query,adjust:query,commit:hash,walk:{type:'boolean'},build:{type:'boolean'}},['game'])),
  tool('asset','Find verified kits by measured size, material, sockets, access or available depth at low water.',
    criteria,true),
  tool('concept','Use stage recipes to list image builders or specify family for its schema. Prepare one new game recipe from a locked Reference Studio pack. Fit, build or review an id or batch ids from world/concepts. Return private pins for design or lay.',
    object({game,id,ids:{...list(id,1),uniqueItems:true,maxItems:64},family:id,reference:id,pin:hash,overrides:query,stage:choice('recipes','prepare','plan','fit','build','review','verify'),
      size:{...integer,minimum:128,maximum:1536},samples:{...integer,minimum:1,maximum:128}},['stage'])),
  tool('terrain','Compile the physical survey and annotated blueprint. Ask about one point, or seek nearby matches using field ranges.',
    object({...location,at:meters,radius:range(.1,4096),ranges:query},required)),
  tool('city','Inspect a sloped settlement, its access graph, lot addresses, slopes and earthworks.',
    object({...location,lot:id},required)),
  tool('flood','Compare several alternative or cumulative floods using the flood schema, without changing the source survey.',
    object({...location,study:query},[...required,'study'])),
  tool('inspect','Trace one delivered anchor or pixel logical_id back to its measured footing, pose and water history.',
    object({...location,id:{...text,maxLength:192}},[...required,'id']),true),
  tool('settle','Test upright loads against the delivered terrain, supports, walking lanes and water stages. Use the settle schema. Put the plan in production to keep it.',
    object({...location,plan:query},[...required,'plan'])),
  tool('lay','Preview or apply geometric edits by ID. Values are complete production entries. Use buildings for individual places.',
    object({...location,group:choice('props','marks','decks','buildings','patches','pins'),concepts:map(hash),...edit},[...required,'group'])),
  tool('populate','Preview or apply an actor batch using the cast schema. Stations, worker rounds, fishing shelves and flight paths are surveyed.',
    object({...location,...edit},[...required,'changes'])),
  tool('check','Validate the game without replacing authored or generated SDK files. Optional route uses the last delivery and the drywalk schema.',
    object({game,world,route:query},['game'])),
  tool('deliver','Compile game recipes and verified stock to managed public SDK sources and assets.',
    object({game},['game'])),
  tool('visit','Replay named visits in the game and write a contact sheet, receipts and picked identities. Windowless targets only.',
    object({game,name:id,target:choice('offscreen','chrome-webgpu'),feedback:{type:'object',description:'The downloaded review notes. Replays up to the last marked frame and returns picked identities.'}},['game','name']))
]
