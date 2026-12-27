// Draft 7 contracts for authoring, also available in an offline install.
// The terrain survey remains the authority for spatial relationships.
import {join} from 'node:path'
import {existsSync} from 'node:fs'
import {json,family} from './files.mjs'
import {templates} from './project.mjs'
import {blueprintSchema} from './blueprint-schema.mjs'
import {groundRoles} from './layers.mjs'
import {familyLimitNames} from './production.mjs'

const number={type:'number'},bool={type:'boolean'},integer={type:'integer'},text={type:'string',minLength:1}
const positive={...number,exclusiveMinimum:0},natural={...integer,minimum:0},count={...integer,minimum:1}
const nonnegative={...number,minimum:0},range=(minimum,maximum)=>({type:'number',minimum,maximum})
const id={...text,pattern:'^[a-z][a-z0-9-]{0,62}$'},longId={...text,pattern:'^[a-z][a-z0-9-]{1,63}$'}
const hash={...text,pattern:'^[a-f0-9]{64}$'}
const map=(values,keys=id)=>({type:'object',propertyNames:keys,additionalProperties:values})
const list=(items,minItems=0)=>({type:'array',items,minItems})
const tuple=(n,s=number)=>({...list(s,n),maxItems:n})
const record=(...items)=>({type:'array',items,minItems:items.length,maxItems:items.length})
const oneOf=(...choices)=>({oneOf:choices})
const maybe=s=>oneOf(s,{type:'null'})
const object=(properties={},required=[],additionalProperties=false)=>({type:'object',properties,required,additionalProperties})
const fields=(...names)=>object(Object.fromEntries(names.map(k=>[k,{}])),names,true)
const either=(a,b)=>oneOf(fields(a),fields(b))
const sample=(title,schema,...examples)=>({$schema:'http://json-schema.org/draft-07/schema#',title,...schema,examples})
const choice=(...values)=>({enum:values})
const meters={...tuple(2),description:'[x, z] in metres, north toward negative z.'}
const points=list(meters,2)
const camera=object({name:text,x:number,z:number,yaw:number,pitch:number,height:positive},['name','x','z','yaw','pitch','height'],true)
const glb={...text,pattern:'\\.[gG][lL][bB]$'},modules=oneOf(glb,list(glb,1))
const featureId={...id,not:{const:'trail'}}
const width={...positive,maximum:64},blend=range(1,64)
const path=object({id:featureId,kind:choice('footpath','road'),points,width:range(1,64),shoulder:width,
  maxGrade:positive,crossing:{const:'ford'}},['id','points','width'])
const side=choice('+x','-x','+z','-z')
const entry=object({side,width:positive,depth:range(.5,16),offset:number},['side','width','depth'])
const terraces=object({side,width:{...number,minimum:1.5},rise:oneOf(range(-24,-.01),range(.01,24)),count},
  ['side','width','rise'])
const rail=asset=>object({asset,heights:{...list(positive,1),uniqueItems:true},scale:positive},['asset','heights'])
const wall=object({asset:modules,height:positive,step:{...number,minimum:.01},datum:number,cap:nonnegative,
  scale:positive,maxCourseChange:natural},['asset','height','step'])
const postRadius={...number,minimum:.025}
const support=object({asset:glb,spacing:range(.5,8),inset:positive,scale:positive,braces:bool},['asset','spacing','inset'])
const guard=object({side:choice('left','right','both'),asset:glb,scale:positive,inset:positive,radius:postRadius,
  rail:rail(glb)},['side','asset','inset','radius','rail'])
function shape(kinds,props,required,condition={}){
  return {...object({id:featureId,kind:choice(...kinds.split(' ')),...props},['id','kind',...required]),...condition}
}
const rectangle={center:meters,size:tuple(2,positive),yaw:number,feather:width}
const flow={depth:range(.12,12),feather:blend}
const along={asset:modules,path:featureId,points}
const feature=oneOf(
  shape('clearing meadow',{center:meters,radius:positive,feather:width},['center','radius']),
  shape('pad terrace plaza',{...rectangle,elevation:number},['center','size']),
  shape('parcel',rectangle,['center','size']),
  shape('embed',{...rectangle,asset:glb,scale:positive,size:tuple(2,range(.3,48)),feather:blend,elevation:number,
    entry,terraces,talus:range(0,2)},['asset','center','size']),
  shape('boulders',{center:meters,radius:{...number,minimum:1},yaw:number,count:{...count,maximum:64},scale:range(.3,3)},
    ['center','radius']),
  shape('sightline',{points,width,feather:width},['points','width']),
  shape('ledge',{points,width:range(2,64),rise:{...positive,maximum:24},face:choice('left','right'),feather:blend},
    ['points','width','rise','face']),
  shape('stream',{...flow,points,width:range(3,64)},['points','width','depth']),
  shape('pond',{...flow,center:meters,size:tuple(2,{...number,minimum:4}),radius:{...number,minimum:2},yaw:number},
    ['center','depth'],either('size','radius')),
  shape('line',{...along,radius:postRadius,spacing:{...positive,maximum:16},offset:number,yaw:number,scale:positive,
    start:nonnegative,end:positive,rail:rail(modules),wall,gaps:list(tuple(2,nonnegative))},['asset','radius','spacing'],
    {...either('points','path'),not:fields('rail','wall')}),
  shape('walkway',{...along,width:range(.7,12),tread:range(.15,4),boardGap:oneOf({const:0},range(.001,.012)),
    support,guard,levels:list(number,2),elevation:number},
    ['asset','width','tread','support'],{allOf:[either('points','path'),either('levels','elevation')]})
)

const zone={...object({id:longId,radius:positive,center:meters,path:points,feather:nonnegative,maturity:range(0,1),
  density:{...map(range(0,12)),minProperties:1}},['id','radius']),...either('center','path'),
  anyOf:[fields('maturity'),fields('density')]}
const climate=object({sun:number,cover:nonnegative,moisture:number})
const layout=object({schema:{const:1},id:longId,paths:list(path),features:list(feature),zones:list(zone)},['schema','id'])
const paletteBudget=object({remainingMeshMiB:nonnegative,remainingMetalTextureMiB:nonnegative,
  remainingChromeTextureMiB:nonnegative,maxNewDraws:natural})
const variants={...list(natural,1),uniqueItems:true}
const pin=object({file:{...text,pattern:'^(?!.*(?:^|/)\\.{1,2}/)(?!.*//)[^/:\\\\][^:\\\\]*\\.(?:[pP][nN][gG]|[jJ][pP][eE]?[gG]|[wW][eE][bB][pP])$'},sha256:hash},['file','sha256'])
const source=object({...pin.properties,normal:pin,orm:pin,tileable:bool,flipY:bool},pin.required)
source.dependencies={flipY:['normal']}
const pixel={...natural,maximum:8192}
const material=object({source:oneOf(id,source),crop:record(pixel,pixel,{...pixel,minimum:16}),gain:range(.1,3),depth:range(0,5),
  tint:tuple(3,range(.1,3)),roughness:range(.05,1)},['source'])
material.not=object({source:fields('orm'),roughness:{}},['source','roughness'],true)
const layers=map(maybe(oneOf(id,material)),choice(...groundRoles))
const biome=object({id,label:text,canopy:maybe(id),climate,understory:map(variants),density:map(nonnegative),paletteBudget,layers})
const controls=object({seed:integer,forms:map(object({rings:{...count,maximum:80},lean:{...number,exclusiveMinimum:-1,exclusiveMaximum:1},
  crown:range(0,.98),gaps:range(0,1),sun:range(0,1)},[],{...number,exclusiveMinimum:.01,maximum:120}))})
const thresholds=names=>Object.fromEntries(names.map(k=>[k,nonnegative]))
const tier={...object(thresholds(familyLimitNames.level)),minProperties:1}
const levels={...map(tier,{...text,pattern:'^(last|0|[1-9][0-9]*)$'}),minProperties:1}
const limits=object({...thresholds(familyLimitNames.family),levels})
const familyBudgets=map(limits,oneOf(id,{const:'*'}))
const brief=object({id:longId,kind:id,variants:{...list(oneOf(natural,text),1),uniqueItems:true},growth:controls,
  tags:list(text),intent:text,limits},['kind'])
const niche=object({dy:tuple(2),slope:tuple(2),moisture:tuple(2),shade:tuple(2),sun:tuple(2),trail:nonnegative})
const species=object({id:{...text,pattern:'^[a-z][a-z0-9]{1,62}$'},template:id,biome:id,label:text,scientific:text,
  layer:choice('tree','shrub','ground','epiphyte'),estMeshKiB:positive,pitch:positive,crownRadius:positive,stemRadius:nonnegative,
  soilDepth:nonnegative,variants,forms:list(object({},[],true),1),ranges:tuple(3,positive),atlas:{...list(id,1),uniqueItems:true},
  foliageMat:text,niche,transmission:maybe(tuple(4))},['id'],true)
species.anyOf=[fields('template'),fields(...Object.keys(species.properties).filter(k=>!['template','transmission'].includes(k)))]
const cells={...count,maximum:16}
const group=object({material:id,source:pin,windGrid:cells,traceGrid:cells,transmission:tuple(4),
  cutout:bool,side:choice(16,32,64,128,256,512,1024,2048,4096)},['source'])
group.not=object({cutout:{const:false},traceGrid:cells},['cutout','traceGrid'],true)
const atlasGroups=map(group)
const prop=object({label:text,front:choice('+x','-x','+z','-z'),closed:bool,
  inspect:{...list(object({name:text,point:tuple(3),eye:tuple(3),width:positive},['name','point','width'])),maxItems:3},
  lods:list(object({id,distance:positive},['id','distance']))})
const player=object({eyeHeight:positive,radius:{...positive,exclusiveMaximum:2},walkMps:positive,sprintMps:positive,
  stepHeight:positive,wadingDepth:nonnegative,maxGrade:{...positive,exclusiveMinimum:.01,maximum:4}},[],true)
const device=object({meshMiB:positive,textureMiB:positive,uploadMiBPerFrame:positive},
  ['meshMiB','textureMiB','uploadMiBPerFrame'],true)
const delivery=object({terrainSamplesPerMetre:choice(2,4,8),maxInstances:count,maxPlacementKiB:count,maxShapes:count,families:familyBudgets,
  qualityCellMetres:count,devices:{...map(device,text),minProperties:1}},
  ['terrainSamplesPerMetre','maxInstances','maxPlacementKiB','maxShapes','qualityCellMetres','devices'],true)
const game=object({schema:{const:1},game:text,intent:text,engine:choice('preview','godot','thrum'),player,delivery,
  worlds:{...map(text,longId),minProperties:1}},['schema','game','worlds','delivery'],true)
game.if=object({engine:{const:'thrum'}},['engine'],true)
game.then=object({delivery:object({terrainSamplesPerMetre:choice(2,4)},[],true)},[],true)
const dimension={...integer,minimum:8,maximum:2048}
const transects=object({
  profiles:list(object({z:number,knots:{...list(tuple(2),2),description:'Ordered [signed offset, height] pairs in metres. Start at the centre of a dry wash or each water edge.'}},['z','knots']),1),
  warp:range(0,128),scale:range(4,512),grain:range(0,20),
  spurs:list(object({points,radius:range(1,2048),crest:range(0,.95),rise:range(-1024,1024)},['points','radius','rise'])),
  beds:object({interval:range(.5,64),strength:range(0,1),above:number,strike:number,dip:range(-60,60)},['interval','strength'])
},['profiles'])
const terrain=object({name:text,seed:integer,
  grid:object({origin:meters,width:dimension,length:dimension,step:{const:1}},['origin','width','length','step']),
  river:object({enabled:bool,datum:number,width:nonnegative,depth:nonnegative,fall:nonnegative,speed:nonnegative,
    course:{...list(tuple(2),2),description:'Ordered [z, x] knots spanning the grid.'}},[],true),
  transects,
  relief:object({height:positive,slope:positive,weathering:{...natural,maximum:100}},['height','slope','weathering'],true),
  trail:oneOf({const:false},object({side:choice(1,-1),width:positive,offset:positive,enabled:bool})),
  bars:list(object({z:number,side:choice(1,-1),length:positive,width:positive},['z','side','length','width'])),
  views:list(camera,1),paths:list(path),features:list(feature)},['seed','grid','views'],true)

const strata=object({
  strength:range(0,3),above:{...number,minimum:3},strike:number,dip:range(-65,65),spacing:range(3,65),
  cycles:{...natural,maximum:12},fracture:range(0,2),
  incision:object({depth:{...range(0,16),description:'Maximum channel cut in metres before settling.'},
    span:{...range(6,64),default:18,description:'Typical joint spacing in metres.'}},['depth']),
  talus:object({passes:{...natural,maximum:96},resistance:range(0,2),runoff:range(0,2)},[],true)
},[],true)

// Host adapters have extra fields. Keep the extensible top level open
// and describe the closed records consumed by the procedural generator.
const world={...object({id:longId,name:text,seed:integer,terrain:text,surface:object({file:text,sha256:hash,detail:bool},['file']),
  biome:id,canopy:maybe(id),canopyBrief:text,variants,growth:controls,understory:map(maybe(variants)),strata,
  forest:object({density:nonnegative,maturity:range(0,1),spacing:positive},['density','spacing'],true),
  floor:object({density:map(maybe(nonnegative)),sediment:text},[],true),patch:tuple(4),walk:maybe(tuple(2)),
  marks:list(camera),ground:object({resolution:choice(2,4,8),cell:count,drift:nonnegative,outcrops:nonnegative,
    sweep:nonnegative,wrack:nonnegative,relief:nonnegative,weathering:nonnegative},[],true),sky:object({},[],true),
  zones:list(zone),paletteBudget,familyBudgets,climate,materials:object({layers,needles:bool},[],true),trial:text},
  ['id','name','terrain','seed','forest','ground'],true),anyOf:[fields('canopy'),fields('canopyBrief'),fields('biome')]}
const held={id:text,action:{const:'keep'},key:text,asset:text,x:number,z:number,yaw:number,scale:tuple(3,{...positive,exclusiveMaximum:16}),tone:number,range:number}
const choices=object({schema:{const:1},id:longId,trees:list(oneOf(object(held,Object.keys(held),true),
  object({id:text,action:{const:'omit'},key:text},['id','action','key'])))},['schema','id','trees'])
const log=object({id:text,start:meters,end:meters,radius:positive},['id','start','end','radius'])
const trial=object({anchors:list(record(text,text,number,number,positive,number)),protected:list(text),
  clearings:list(object({x:number,z:number,radius:positive},['x','z','radius'])),logs:list(log),
  cut:object({id:text,stump:text,radius:positive,scale:positive,log,
    probes:list(object({at:meters,walkable:tuple(2,bool)},['at','walkable']))})})
const diagnostic=object({code:{...text,pattern:'^[A-Z][A-Z_0-9]+$'},path:text,actual:{},limit:{},suggestion:text,
  at:meters,unit:text},['code','path','actual','limit','suggestion'],true)
const problem=object({...diagnostic.properties,message:text,more:list(diagnostic,1)},[...diagnostic.required,'message'],true)

export function inputSchemas(){
  const example=name=>json(join(templates,'world',name+'.json'))
  return {
    game:sample('Game profile and budgets',game,json(join(templates,'grove.json'))),
    world:sample('World recipe',world,example('stand')),
    terrain:sample('Terrain survey and layout',terrain,example('world'),{
      name:'Dry wash',seed:341,grid:{origin:[-64,-96],width:128,length:160,step:1},
      river:{enabled:false,course:[[-96,-17],[-31,4],[12,-3],[64,17]]},
      transects:{profiles:[
        {z:-48,knots:[[-62,41],[-26,35],[-19,7],[-5,.6],[0,0],[12,.9],[24,4],[58,33]]},
        {z:32,knots:[[-64,25],[-14,3],[0,1],[9,1.8],[29,7],[37,25],[62,29]]}
      ],warp:3.1,scale:28,grain:.25,spurs:[{points:[[-36,-19],[-21,-33]],rise:18,radius:12,crest:.3}],
        beds:{interval:3.7,strength:.8,above:3,strike:16,dip:2.5}},
      views:[{name:'Opening',x:3,z:18,yaw:4,pitch:6,height:1.65}]
    }),
    layout:sample('World additions and edit input',layout,{schema:1,id:'river-bend',
      paths:[{id:'spur',width:2,points:[[25,18],[32,14]]}],
      features:[{id:'camp',kind:'clearing',center:[35,15],radius:5}],
      zones:[{id:'view',center:[32,14],radius:7,density:{fir:.4}}]}),
    trial:sample('Optional authored trial landmarks',trial,example('stand-trial')),
    visit:sample('Ordered stops for a directed walk',
      {...list(oneOf(meters,record(number,number,{...number,minimum:.36,description:'Arrival radius in metres. Defaults to 1.5.'})),1),
        maxItems:128},[[-9,-19.5,2],[-15,-28],[-21,-32,2],[-15,-28,2]]),
    choices:sample('Held, moved and omitted trees',choices,existsSync(join(templates,'world/river-bend.choices.json'))?
      example('river-bend.choices'):{schema:1,id:'river-bend',trees:[]}),
    path:sample('Open path in metres',path,{id:'bank',kind:'footpath',points:[[20,10],[24,18]],width:2}),
    feature:sample('Layout feature',feature,
      ...['clearing','meadow'].map(kind=>({id:'camp',kind,center:[24,18],radius:5})),
      ...['parcel','pad','terrace','plaza'].map(kind=>({id:'camp',kind,center:[24,18],size:[6,5]})),
      {id:'hut',kind:'embed',asset:'../props/hut.glb',center:[36,10],size:[6,5],entry:{side:'-z',width:1.6,depth:2}},
      {id:'rim',kind:'ledge',points:[[42,-18],[45,-4]],width:3.8,face:'right',rise:2.6},
      {id:'pond',kind:'pond',center:[26,10],size:[8,14],depth:1.2},
      {id:'braid',kind:'stream',points:[[-2,-34],[-17,-28],[-6,-12]],width:4.7,depth:.74},
      {id:'vista',kind:'sightline',points:[[25,10],[0,-25]],width:3},
      {id:'scree',kind:'boulders',center:[32,-14],radius:5,count:7},
      {id:'fence',kind:'line',points:[[24,8],[32,10]],asset:'../props/post.glb',spacing:2,radius:.1},
      {id:'pier',kind:'walkway',points:[[24,8],[32,8]],asset:'../props/board.glb',tread:.35,boardGap:.008,width:1.8,elevation:2,
        support:{asset:'../props/post.glb',spacing:2,inset:.2}}),
    zone:sample('Local density and age controls',zone,{id:'glade',center:[32,12],radius:8,density:{fir:.35}}),
    brief:sample('Family brief',brief,{id:'young-fir',kind:'fir',variants:['young']},json(join(family,'recipes/windswept.json')),
      {kind:'sorrel',variants:[0,1],limits:{levels:{last:{maxTriangles:600}}}}),
    material:sample('Terrain layer',material,{source:'gravel',gain:.98}),
    biome:sample('Game biome defaults',biome,{id:'foothills',canopy:'fir',climate:{cover:.48,sun:174}}),
    species:sample('Data exported as spec by a species module',species,{id:'ashmat',template:'cushionmoss',pitch:.8}),
    atlasGroups:sample('Optional atlasGroups export keyed by atlas ID',atlasGroups,{}),
    prop:sample('Optional GLB inspection settings',prop,{label:'Lookout',front:'-z',closed:true}),
    blueprint:blueprintSchema,
    error:sample('Command failure on stderr',problem,{code:'PATH_GRADE',path:'paths/spur',actual:.31,limit:.25,
      at:[12,15],unit:'rise/run',suggestion:'Lengthen the climb with a switchback.',message:'The game checks failed for ridge.'})
  }
}
