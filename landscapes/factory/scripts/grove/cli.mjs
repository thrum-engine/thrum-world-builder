// A game chooses its adapter. Individual asset and terrain commands stay
// independent, so neither a game build nor a service key is needed to begin.
import {join,resolve,dirname,relative} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import {existsSync,mkdirSync,renameSync} from 'node:fs'
import assert from 'node:assert/strict'
import {json,save} from './files.mjs'
import {doctor,init,toolchain,adopt,find,requestFor,record} from './project.mjs'
import {detect,gamePlan} from './game.mjs'
import {selections} from './starters.mjs'
import {diagnostic,failure,issue,requireValue,rejectChecks} from './problems.mjs'

const help=`Grove • asset families and game worlds
  doctor                          Identify the game, content, settings and tools
  describe [command|schema|biomes|species|assets|tools] [name]  Inspect commands, contracts and available content
  init [engine] [${selections.join('|')}]   Add editable inputs. Thrum starts with a small river and floodplain
  reference <image> [intent]      Record a private image brief and palette
  material <role> <base> [normal|-] [orm] [--crop=left,top,size] [--as name]  Pin a ground layer
  adopt <brief.json>              Add a family recipe to this game's library
  list [search terms]             Find a family or prop
  asset <family|brief.json>       Publish GLBs. For plants, --motion adds a viewer and --wind-loop 12 exports animation at 12 m/s
  stamp <rock|windthrow> [variant]  Take a shared kit or one stock variant as three GLBs
  prop <id> [--as name]           Build a trail prop. Add --as to install its GLBs in world/props
  craft <species|family|prop> id  Check the mesh, bearing and levels. --size N sets panel width
  craft <leaves|bark> id image    Prepare and inspect a game-owned study
  craft material id role          Inspect a named terrain layer in its intended slot
  revisions <old kit> <new kit> [ids]  Compare geometry and silhouettes at matched distances
  outlines <family|brief.json> [ids]  Check shape changes, loose fragments and leaf intersections
  review <family|brief.json> [ids]  Inspect exported models, e.g. fir-2,fir-4
  --world ID   Use with review or outlines to check every tier in the built world
  circuit <new folder>            Add a vehicle, reservoir and city racing example
  example <new folder> [godot|preview|thrum]   Create a game on an imported ridge

With grove.json in the game root
  route world               Check handling and export a road, districts and survey
  blueprint [world|all]     Map relief, routes and sightlines. Add --perspective to see the survey from game cameras
  flood world cases.json    Compare bank changes, flood stages and dry access without changing the site
  drywalk world route.json  Check a walking route over the delivered terrain, stairs and decks at a chosen water level
  edit world show           Read game additions and their revision
  edit world carve id x z radius  Open a clearing without moving chosen trees
  edit world link id width x z x z ...  Connect points with a graded footpath
  edit world embed id asset.glb x z width depth [yaw]  Seat a game structure
  edit world thin id x z radius fraction  Set the fraction of canopy density to retain
  edit world apply file.json  Merge paths, features and zones in one survey
  edit world remove id      Remove an addition after reviewing its revision
  embed [world|all]         Fit game GLBs and test foundations, doorways, walls, rails and walkways
  terrain [world|all]       Generate or verify elevation without placing assets
  build [world|all]         Rebuild changed inputs and publish an offline scene
  why world x z [file [layer]]  Inspect ground, potential growth and optional prefab fit
  why world x z --survey    Read physical fields on the current terrain before planting
  seek world x z metres <tree [scale]|file.json [layer]>  Suggest nearby sites without editing
  seek world x z metres ranges.json --survey  Find nearby sites inside measured terrain ranges
  place world <layer.json>  Select sites for prefabs and encounters. --bounds=x0,z0,x1,z1 --map
  footing world [id]        Frame the most difficult stem contact or a chosen tree from below and above
  field world [family]      Survey habitat, coverage and walkability. --history --bounds=x0,z0,x1,z1
  field world --survey      Export a physical field atlas without building any plants
  check [world|all]         Check the entire landscape against the game's budgets
  keep <world> <tree ids>   Preserve generated trees across regrowth
  move <world> <tree id> <X> <Z> [yaw in degrees]  Transplant a tree and hold it
  omit <world> <tree ids>   Exclude those generated trees from the game
  release <world> <tree ids>  Remove a game decision and resume generation
  preview [world|all]       Walk the local Three.js review build
  evidence [world|all]      Capture a Three.js review and optional motion test
  surfaces [world|all]      Author registered layers and wetness
  appearance [world|all]    Prepare Thrum's proposed four-layer source. --against EXHIBIT tests replacement budgets
  kits [criteria]           Find verified members by size, sockets, access or water depth. Supply JSON or a file
  brief [world]             Return the human brief, measured catalogue matches and missing reference requests
  bootstrap                 Add a first-person SDK walk to a bare game or an untouched SDK template
  sdk                       Compile the game's worlds and verified kits to the public Thrum SDK
  visit name                Capture a game-owned route via thrum mcp. Use --target chrome-webgpu for headless Chrome
  portable [world|all]      Export the study patch as a static glTF file
  stage [world|all]         Build checked editions without switching the game
  editions world            List staged editions and the active binding
  contacts world edition    Check ground contact and terrain seams in a historical Thrum recording
  changes world edition [from]  Compare shipped assets and population with another edition
  activate world edition    Switch to a retained edition. --dry-run verifies without switching
  attach [world|all]        Publish a stable game binding for Thrum or Godot
  zone world file           Add local density and maturity controls
  pick world x z [n]        Nearest editable tree IDs, in metres
  diff world area           Compare a build to an earlier area key
  deliver [world|all]       Verify and deliver to the engine named by this game
  workload <take> [samples]  Profile geometry and pixel coverage by family, tier and mesh
  --edition ID   Replay workload or continuity on a staged Thrum world without rendering it
  retakes <trace folders...>  Bundle matched cameras for rebuilds, separating stress views
  trace <take> <frame|time> <u> <v> [--candidate N]  Identify a plant, save close, low and overhead cameras
  lens <Thrum recording directory>  Find vegetation close to the camera in play
  sway <wind run> <still run>  Compare repeated Thrum views with --still-air
  ripples <river run> <control>  Inspect the contribution of river flow bands with --no-flow-bands
  explore <reach folder> [walk folders...]  Measure movement coverage, suggest the next Thrum walk
  continuity <Thrum motion run>  Replay detail changes. --frames N or A-B selects arrivals. --pixels estimates visible cuts, optionally tracking --site KEY. --against RUN tests another delivery
                               Add --pixels to measure visible changes at a fixed eye
  response run run          Compare two locked Thrum views varying detailProbe.ratio
  streaming <Thrum run directory>  Check the live ground pages, gaps and timing
  playback <film or recorded run>  Find discontinuities and frames worth a closer look
  match <before> <after>    Verify Thrum review camera, clock, lighting and render scale. --out adds sheets
  compare run...            Check Thrum timing runs against the same physical replay
  native world [physics|reach|stills|film|play|revisit|drive|race|lap]  Play or inspect a delivered Godot world

--game DIR   --out DIR   --trial or --wild   --port N   --reverse   --dry-run (attach, activate, edit)
Use edit --dry-run --map for a survey. Replacing or removing an addition needs --expect REVISION.
For blueprint and edit, --bounds=x0,z0,x1,z1 sets map detail and --perspective accepts --settings FILE.
--video FPS   --duration SECONDS   --benchmark N   --roam
For Thrum use sdk or attach, then thrum check --cook. Use visit for Metal and Chrome.
Thrum deliveries cover every recipe in the game. Stage and activate use a shared edition.
Godot physics --settings FILE follows a directed visit. Add --walk to test at walking speed.
Use --map with a directed Godot physics run to inspect the path and arrivals.
Godot revisit --settings FILE repeats selected player eye positions and can inspect the mirror pass.
GODOT_BIN points to the editor for desktop texture compression.`

function switches(){
  const options=Object.fromEntries(['game','out','world','port','video','duration','benchmark','settings','light','views','against','edition','cases','bounds','crop','candidate','as'].map(k=>[k,{type:'string'}]))
  options.size={type:'string'}
  options.expect={type:'string'}
  options.frames={type:'string'}
  options.site={type:'string'}
  options.perspective={type:'boolean'}
  options.survey={type:'boolean'}
  options.motion={type:'boolean'}
  options['wind-loop']={type:'string'}
  options.target={type:'string'}
  options.feedback={type:'string'}
  for(const name of ['help','map','history','force','trial','wild','reverse','roam','final','dry-run','diagnose','no-timing','fallback','walk','record','tileable','flip-y','still-air','no-flow-bands','pixels'])options[name]={type:'boolean'}
  return options
}
export function optionsFor(args){
  const options=switches()
  // Negative map coordinates and yaw are positional values. Keep unknown
  // option names strict and still allow the usual explicit -- separator.
  const signed=/^-(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/
  const {values:f,positionals:[cmd,...pos]}=parseArgs({args:args.map(v=>signed.test(v)?' '+v:v),options,allowPositionals:true})
  for(const [i,s] of pos.entries())if(s[0]===' '&&signed.test(s.slice(1)))pos[i]=s.slice(1)
  if(cmd==='kits')assert(pos.length<=1&&Object.keys(f).every(k=>['help','game'].includes(k)),
    'Use kits [criteria] with one JSON object or a path to a JSON file')
  if(f.feedback)assert(cmd==='visit','Use --feedback with visit')
  if(f.motion)assert(cmd==='asset'&&!f.world,'Use asset <species> --motion for a standalone plant family')
  if(f['wind-loop']!==undefined){
    const speed=Number(f['wind-loop'])
    assert(cmd==='asset'&&!f.world&&speed>=.05&&speed<=150,
      'Use asset <species> --wind-loop <m/s> with a speed from 0.05 to 150')
  }
  if(f.target)assert(cmd==='visit','Use --target with visit')
  if(cmd==='drywalk')requireValue(pos.length===2&&pos[0]!=='all'&&Object.keys(f).every(k=>['help','game','out'].includes(k)),
    'Choose a site and a set of walking waypoints.','INVALID_ARGUMENT','drywalk',pos,null,
    'Use drywalk WORLD ROUTE.json [--game GAME] [--out DIR].')
  if(cmd==='flood')requireValue(pos.length===2&&pos[0]!=='all'&&Object.keys(f).every(k=>['help','game','out'].includes(k)),
    'Choose a site and a set of flood cases.','INVALID_ARGUMENT','flood',pos,null,
    'Use flood WORLD CASES.json [--game GAME] [--out DIR].')
  if(cmd==='brief')assert(pos.length<=1&&Object.keys(f).every(k=>['help','game'].includes(k)),'Use brief [WORLD] [--game GAME]')
  if(cmd==='visit')assert(pos.length===1 && Object.keys(f).every(k=>['help','game','target','out','feedback'].includes(k)),
    'Use visit NAME [--feedback NOTES.json] [--target offscreen|chrome-webgpu] [--game GAME] [--out DIR]')
  if(f.force)assert(['sdk','attach','stage','deliver'].includes(cmd),'Use --force with SDK delivery')
  if(cmd==='bootstrap')assert(!pos.length&&Object.keys(f).every(k=>['help','game','dry-run'].includes(k)),
    'Use bootstrap [--game GAME] [--dry-run]')
  if(cmd==='init')assert(pos.length<=2&&Object.keys(f).every(k=>['help','game'].includes(k)),
    'Use init [engine] [starter] [--game GAME]')
  if(cmd==='sdk')assert(!pos.length && Object.keys(f).every(k=>['help','game','force','dry-run'].includes(k)),
    'Use sdk [--game GAME] [--dry-run] [--force]')
  if(cmd==='stamp')for(const key of Object.keys(f))requireValue(['game','out','help'].includes(key),
    'Unexpected option for a stock stamp.','INVALID_ARGUMENT','--'+key,f[key],['game','out'],
    'Use stamp rock 7 --out DIR for one variant or stamp rock --out DIR for the shared kit.')
  for(const [key,min,max] of [['candidate',0,65535],['port',0,65535],['video',0,120],['duration',1,3600],['benchmark',0,6000]]){
    if(f[key]==null)continue
    requireValue(/^\d+$/.test(f[key])&&+f[key]>=min&&+f[key]<=max,'Invalid --'+key,
      'INVALID_ARGUMENT','--'+key,f[key],[min,max],'Use an integer between '+min+' and '+max+'.')
    f[key]=+f[key]
  }
  if(f.edition!=null)assert(/^[a-f0-9]{20}$/.test(f.edition)&&!f.against&&['workload','continuity'].includes(cmd),'Use --edition ID with workload or continuity, without --against')
  if(f.world!=null)assert(f.world&&['review','outlines'].includes(cmd),'Use --world ID with review or outlines')
  if(f.as!=null)assert(cmd==='material'||cmd==='prop','Use --as with material or prop')
  if(f.size!=null)assert(cmd==='craft','Use --size with craft')
  if(f.expect!=null)assert(cmd==='edit','Use --expect with edit')
  if(f.survey)requireValue(['why','seek','field'].includes(cmd)&&Object.keys(f).every(k=>['survey','out','game','help'].includes(k)),
    'Use --survey with field, why or seek.','INVALID_ARGUMENT','--survey',cmd,['field','why','seek'],
    'Use field WORLD --survey, why WORLD X Z --survey or seek WORLD X Z METRES RANGES.json --survey.')
  if(f.perspective)requireValue(cmd==='blueprint'||cmd==='edit'&&pos[1]!=='show',
    'Use --perspective with blueprint or an edit operation.','INVALID_ARGUMENT','--perspective',cmd,null,
    'Use blueprint to inspect a saved layout or edit --dry-run to see a draft.')
  if(f.settings!=null&&['blueprint','edit'].includes(cmd))requireValue(f.perspective&&f.settings.trim(),
    'Survey camera settings need --perspective and a file.','INVALID_ARGUMENT','--settings',f.settings,null,
    'Pass --perspective --settings FILE with a camera array or Thrum settings.')
  if(f.frames!=null)requireValue(cmd==='continuity','Use --frames with continuity',
    'INVALID_ARGUMENT','--frames',cmd,'continuity','Give one source frame or an inclusive range to continuity.')
  if(f.site!=null)requireValue(cmd==='continuity'&&f.pixels,'Use --site with continuity --pixels',
    'INVALID_ARGUMENT','--site',f.site,null,'Add --pixels and supply a placement key from trace or switches.json.')
  assert(!(f.trial&&f.wild),'Choose either --trial or --wild')
  return {cmd,pos,f}
}
function receipt(dir,id,data){
  const tmp=join(dir,'.'+id+'-'+process.pid+'.json')
  save(tmp,data)
  renameSync(tmp,join(dir,id+'.json'))
}
const log=value=>console.log(JSON.stringify(value))
export async function run(root=process.cwd(),argv=process.argv.slice(2)){
  const {cmd:operation,pos,f}=optionsFor(argv)
  const cmd=operation==='stage'?'attach':operation
  if(operation==='stage')f.stage=true
  if(!cmd||cmd==='help'||f.help)return console.log(help)
  requireValue(/^[a-z]+$/.test(cmd)&&help.includes('\n  '+cmd+' '),'Unknown command. Run with --help',
    'UNKNOWN_COMMAND','argv',cmd,null,'Run describe command to list the supported operations.')
  root=resolve(f.game??root)
  if(['asset','review','outlines','adopt'].includes(cmd)&&pos[0]&&!f.world&&existsSync(join(root,'world/species'))){
    const request=cmd==='adopt'?json(resolve(pos[0])):requestFor(root,pos[0])
    const {withGameSpecies}=await import('./game-species.mjs')
    return withGameSpecies(root,[typeof request==='string'?request:request.kind],()=>dispatch(root,cmd,pos,f))
  }
  if(cmd==='move'&&pos[0]&&pos[0]!=='all'&&existsSync(join(root,'world/species'))){
    const {withWorldSpecies}=await import('./game-species.mjs')
    return withWorldSpecies(root,gamePlan(root,pos[0],f)[0].file,()=>dispatch(root,cmd,pos,f))
  }
  const delivered=f.world??(cmd==='native'?pos[0]:null)
  if(delivered&&delivered!=='all'&&!f.against){
    const {withDeliveredSpecies}=await import('./game-species.mjs')
    const products=join(f.out?resolve(f.out):join(root,'build/grove'),'products')
    return withDeliveredSpecies(products,gamePlan(root,delivered,f)[0].id,()=>dispatch(root,cmd,pos,f))
  }
  return dispatch(root,cmd,pos,f)
}
async function dispatch(root,cmd,pos,f){
  if(cmd==='kits'){
    const {searchKits}=await import('./kit-search.mjs')
    const {defaultAssetsRoot}=await import('./thrum-assets.mjs')
    const query=pos[0]?.trim()??'{}'
    return log(searchKits(defaultAssetsRoot(),query.startsWith('{')?JSON.parse(query):json(resolve(query))))
  }
  if(cmd==='brief'){
    const {brief}=await import('./sdk/brief.mjs')
    return log(brief(root,{world:pos[0]}))
  }
  if(cmd==='visit'){
    const {visit}=await import('./sdk/visit.mjs')
    return log(await visit(root,pos[0],{target:f.target,out:f.out,feedback:f.feedback?json(resolve(f.feedback)):undefined}))
  }
  if(cmd==='sdk'){
    const {sdk}=await import('./sdk.mjs')
    return log(await sdk(root,{dryRun:f['dry-run'],force:f.force}))
  }
  if(cmd==='revisions'){
    assert(pos.length>=2&&pos.length<=3,'Supply two shared kit directories and optional family or ids')
    const {revisions}=await import('./outline.mjs')
    const result=await revisions(resolve(pos[0]),resolve(pos[1]),pos[2])
    if(!f.out)return log(result)
    const dir=resolve(f.out)
    mkdirSync(dir,{recursive:true})
    const file=join(dir,'revisions.json')
    save(file,result)
    const changes=Object.values(result.assets).flat(),paired=changes.filter(v=>v.iou)
    return log({file,assets:Object.keys(result.assets).length,matched:paired.length,
      reachChanges:changes.filter(v=>v.reach).length,
      worst:paired.sort((a,b)=>a.iou.min-b.iou.min).slice(0,4).map(v=>({from:v.from,to:v.to,model:v.is.model,...v.iou}))})
  }
  if(cmd==='playback'){
    assert(pos.length===1,'Specify a film or live run folder')
    const {inspectReplay}=await import('./playback.mjs')
    return log(await inspectReplay(resolve(pos[0]),f.out?resolve(f.out):undefined))
  }
  if(cmd==='match'){
    assert(pos.length===2,'Supply two Thrum still runs with --views')
    const {match}=await import('./match.mjs')
    return log(await match(pos[0],pos[1],f.out))
  }
  if(cmd==='compare'){
    const {compare}=await import('./compare.mjs')
    return log(compare(pos.map(d=>resolve(d))))
  }
  if(cmd==='doctor')return log(doctor(root))
  if(cmd==='describe'){
    const {describeGrove}=await import('./describe.mjs')
    return log(describeGrove(root,pos,help,switches()))
  }
  if(cmd==='edit'){
    const {edit}=await import('./edit.mjs')
    return log(await edit(root,pos,f))
  }
  if(cmd==='stamp'){
    const {makeStamp}=await import('./stamps.mjs')
    return log(await makeStamp(root,pos,f))
  }
  if(cmd==='prop'){
    const {makeProp}=await import('./prop-kit.mjs')
    return log(await makeProp(root,pos,f))
  }
  if(cmd==='craft'){
    const {craft}=await import('./verify-asset.mjs')
    return log(await craft(root,pos,f))
  }
  if(cmd==='bootstrap'){
    const {bootstrap}=await import('./sdk/bootstrap.mjs')
    return log(bootstrap(root,{dryRun:!!f['dry-run']}))
  }
  if(cmd==='init'){
    const thrum=pos[0]?pos[0]==='thrum':detect(root).join()==='thrum'
    const result=init(root,pos[0],pos[1]??(thrum?'gorge':'both'))
    if(!thrum)return log(result)
    const program=toolchain().thrum
    if(!program)return log({...result,next:'Put thrum on PATH and run grove bootstrap'})
    const {bootstrap}=await import('./sdk/bootstrap.mjs')
    try{
      return log({...result,walk:bootstrap(root,{program})})
    }catch(error){
      if(!error.message.startsWith('Keeping existing game code.'))throw error
      return log({...result,next:error.message})
    }
  }
  if(cmd==='reference'){
    assert(pos[0],'Give a reference file and optional intent')
    const {reference}=await import('./reference.mjs')
    return log(await reference(root,pos[0],pos.slice(1).join(' ')))
  }
  if(cmd==='adopt')return log(adopt(root,json(resolve(pos[0]))))
  if(cmd==='list'){
    for(const row of find(root,pos.join(' ')))log(row)
    return
  }
  if(cmd==='circuit'){
    assert(pos.length===1,'Choose a new game folder')
    const {deltaGame}=await import('./delta.mjs')
    deltaGame(resolve(pos[0]))
    return log({game:resolve(pos[0])})
  }
  if(cmd==='example'){
    assert(pos.length>=1&&pos.length<=2,'Provide an empty directory for the example')
    const {ridgeGame}=await import('./ridge.mjs')
    ridgeGame(resolve(pos[0]),{engine:pos[1]})
    return log({game:resolve(pos[0])})
  }
  const base=f.out?resolve(f.out):join(root,'build/grove')
  const out=join(base,'products')
  mkdirSync(base,{recursive:true})
  const {once}=await import('./project.mjs')
  once(base,'.gdignore','')
  if(['editions','activate','changes','contacts'].includes(cmd)){
    assert(pos[0]&&pos[0]!=='all'&&(cmd==='editions'?pos.length===1:pos.length===2||cmd==='changes'&&pos.length===3),
      'Use editions <world>, contacts <world> <edition>, activate <world> <edition> or changes <world> <edition> [from]')
    const plan=gamePlan(root,pos[0],f,{verifyWorlds:false})[0]
    const {editions,activate,changes}=await import('./editions.mjs')
    if(cmd==='contacts'){
      const {contacts}=await import('./contacts.mjs')
      const report=contacts(base,plan,pos[1])
      log(report)
      if(!report.ok)throw failure('Ground contact checks failed for '+plan.id,
        ...report.flagged.map(name=>issue('CONTACT_FAILED','contacts/'+name,true,false,
          'Check this section in the contact report. Inspect the base and seam in the staged edition.',{world:plan.id,edition:pos[1]})))
      return
    }
    if(cmd==='editions')return log(await editions(root,base,plan))
    if(cmd==='changes')return log(await changes(root,base,plan,pos[1],pos[2]))
    return log(await activate(root,base,plan,pos[1],!!f['dry-run']))
  }
  if(cmd==='material'){
    const [role,...paths]=pos
    const {extensionName}=await import('./game-data.mjs')
    if(f.as!=null)assert(extensionName(f.as),'Expected a material name such as river-grit')
    const {localLayer,pinLayer,publishLayer}=await import('./layers.mjs')
    if(f.crop!=null)assert(/^\d+,\d+,\d+$/.test(f.crop),'Expected --crop=left,top,size')
    const layer=pinLayer(root,role,paths,{tileable:f.tileable,flipY:f['flip-y'],crop:f.crop?.split(',').map(Number)})
    const {dir,key,report}=await publishLayer(out,role,layer,layer.source,localLayer(root,layer.source))
    const named=f.as&&record(root,'world/materials/'+f.as+'.json',layer)
    return log({materials:{layers:{[role]:f.as??layer}},dir,key,report,named})
  }
  if(cmd==='asset'||cmd==='review'||cmd==='outlines'){
    const [name,selection]=pos
    assert(name&&pos.length<=(cmd==='asset'?1:2),'Provide a family name or brief')
    let product
    if(f.world){
      const {builtFamily}=await import('./kit-review.mjs')
      assert(f.world!=='all','Review one built world at a time')
      const [{id}]=gamePlan(root,f.world,f)
      product=builtFamily(out,id,name)
    }else{
      const {makeFamily}=await import('./family.mjs')
      const request=requestFor(root,name)
      if(f.motion||f['wind-loop']!==undefined){
        const {supportsMotion}=await import('./motion-source.mjs')
        assert(supportsMotion(typeof request==='string'?request:request.kind),
          'Use --motion or --wind-loop with a plant family such as alder or fir')
      }
      const config=join(root,'grove.json')
      const limits=existsSync(config)?json(config).delivery?.families:undefined
      product=await makeFamily(out,request,limits)
    }
    const {dir,report,kit}=product
    let motion,loop
    if(f.motion||f['wind-loop']!==undefined){
      const {motionFiles}=await import('./motion-source.mjs')
      const files=motionFiles(dir)
      if(f.motion){
        const {motionReview}=await import('./motion-review.mjs')
        motion=motionReview(join(base,'review',report.key,'motion'),files)
      }
      if(f['wind-loop']!==undefined){
        const {loopFamily}=await import('./wind-loop.mjs')
        const speed=Number(f['wind-loop'])
        loop=loopFamily(join(base,'loops',report.key,String(speed)),files,speed)
      }
    }
    log({world:kit.descriptor?.id,scope:f.world?'assembled':'standalone',cost:product.family,motion,loop,
      family:dir,shared:kit.dir,kitCached:kit.cache.hit,stamps:kit.cache.stamps,prototypes:report.prototypes,levels:report.meshes,
      production:join(kit.dir,'production.md'),review:report.production.review})
    if(cmd!=='asset'){
      const ids=selection?selection.split(','):Object.keys(kit.registry)
      for(const id of ids)assert(Object.hasOwn(kit.registry,id),'Unknown prototype '+id)
      if(cmd==='outlines'){
        const result=json(join(kit.dir,'profiles.json')),folder=join(base,'review',report.key)
        assert.equal(result.kit,kit.key,'Profiles belong to a different kit')
        for(const tag of ['assets','penetration','contacts','connectivity'])for(const id of Object.keys(result[tag]))
          if(!ids.includes(id))delete result[tag][id]
        mkdirSync(folder,{recursive:true})
        const file=join(folder,'profiles.json')
        save(file,result)
        const worstDetached=Object.fromEntries(ids.map(id=>[id,result.connectivity[id].map(l=>l.worst.detached)]))
        const pierced=Object.fromEntries(Object.entries(result.penetration).map(([k,v])=>[k,[v.pierced,v.total]]))
        const contacts=Object.fromEntries(Object.entries(result.contacts).map(([id,rows])=>[id,
          rows.map(r=>({bodies:r.bodies,joins:r.joins.length,unexpected:r.joins.filter(q=>
            q.shells[0]!==0||q.shells[0]===q.shells[1]||q.materials.some(m=>m!=='stipe')).length}))]))
        return log({file,worstDetached,pierced,contacts,minimumIoU:Object.fromEntries(ids.map(id=>[id,result.assets[id].map(l=>l.iou?.min)]))})
      }
      const {review}=await import('./review.mjs')
      const source=f.world?{built:kit}:{recipe:join(dir,'recipe.json')}
      await review(out,report.kind,ids,join(base,'review',report.key),{levels:true,...source})
    }
    return
  }
  if(cmd==='native'){
    const [target,mode='physics']=pos
    assert(target&&target!=='all','Specify a delivered world')
    const {id,profile}=gamePlan(root,target,f)[0]
    if(f.map)assert(mode==='physics'&&(profile.engine!=='godot'||f.settings),
      'Use --map with a directed physics run. Include --settings FILE for Godot.')
    assert.equal(profile.engine,'godot','For Thrum use visit NAME or visit NAME --target chrome-webgpu')
    const {native}=await import('./native.mjs')
    return log(await native(root,id,base,mode,f))
  }
  if(cmd==='zone'){
    const {validateZone,zoneSpecies}=await import('./zones.mjs')
    const [id,file]=pos
    assert(id&&id!=='all'&&file&&!f.trial&&!f.wild,'Choose one main world and an art zone file')
    const plan=gamePlan(root,id)[0],zone=validateZone(json(resolve(file)),zoneSpecies(root))
    return log(record(root,relative(root,join(dirname(plan.file),id+'.zones',zone.id+'.json')),zone))
  }
  if(cmd==='drywalk'){
    const {checkDryWalk}=await import('./drywalk.mjs')
    const plan=gamePlan(root,pos[0])[0]
    const route=pos[1].trimStart().startsWith('{')?JSON.parse(pos[1]):json(resolve(pos[1]))
    const result=await checkDryWalk(base,plan,route)
    if(!result.ok)process.exitCode=1
    return log(result)
  }
  if(cmd==='flood'){
    const {compareFloods}=await import('./flood.mjs')
    const plan=gamePlan(root,pos[0])[0]
    const cases=pos[1].trimStart().startsWith('{')?JSON.parse(pos[1]):json(resolve(pos[1]))
    return log(await compareFloods(base,plan,cases))
  }
  if(f.survey){
    assert(pos[0]&&pos[0]!=='all','Select one world for a terrain question.')
    const plan=gamePlan(root,pos[0])[0]
    const {landscape}=await import('./build.mjs')
    const {queryCommand}=await import('./survey-query.mjs')
    return log(await queryCommand(cmd,pos,base,landscape(plan.file,plan)))
  }
  if(cmd==='why'){
    const [id,x,z,file,which]=pos
    assert([3,4,5].includes(pos.length)&&id!=='all'&&x.trim()&&z.trim()&&gamePlan(root,id,f).length===1,'Choose a built world, X, Z and optional layer')
    const {why}=await import('./placement.mjs')
    return log(why(base,id,Number(x),Number(z),file?json(resolve(file)):undefined,which))
  }
  if(cmd==='seek'){
    const [id,x,z,within,item,detail]=pos
    assert([5,6].includes(pos.length)&&id!=='all'&&x.trim()&&z.trim()&&gamePlan(root,id,f).length===1,
      'Choose a world, X, Z, search distance, then either a canopy model and scale or a placement file and layer')
    const {seek}=await import('./placement.mjs')
    const target=item.endsWith('.json')?{layer:json(resolve(item)),which:detail}:{tree:item,scale:Number(detail??1)}
    return log(seek(base,id,Number(x),Number(z),Number(within),target))
  }
  if(cmd==='place'){
    const [id,file]=pos
    assert(pos.length===2&&id!=='all'&&gamePlan(root,id,f).length===1,'Select one built world and a placement layer')
    const {place}=await import('./placement.mjs')
    return log(await place(base,id,json(resolve(file)),f.bounds?.split(',').map(s=>s.trim()?Number(s):NaN),{map:f.map}))
  }
  if(cmd==='field'){
    const [id,focus]=pos
    assert(id&&id!=='all'&&pos.length<=2&&gamePlan(root,id,f).length===1,'Select one built world and optional family')
    const {field}=await import('./field.mjs')
    return log(await field(base,id,f.bounds?.split(',').map(s=>s.trim()?Number(s):NaN),focus,{history:f.history}))
  }
  if(cmd==='sway'||cmd==='ripples'){
    assert(pos.length===2,'Specify repeated fixed Thrum views and the matching control')
    const {auditMotion}=await import('./sway.mjs')
    return log(await auditMotion(base,resolve(pos[0]),resolve(pos[1]),cmd))
  }
  if(cmd==='explore'){
    assert(pos.length,'Provide a native reach recording and any prior Thrum walks')
    const {explore}=await import('./explore.mjs')
    return log(await explore(root,base,resolve(pos[0]),pos.slice(1).map(d=>resolve(d)),f))
  }
  if(cmd==='response'){
    assert(pos.length===2,'Supply two Thrum still runs with detailProbe views')
    const {detailResponse}=await import('./detail-response.mjs')
    return log(await detailResponse(base,resolve(pos[0]),resolve(pos[1])))
  }
  let target
  if(cmd==='workload'||cmd==='continuity'){
    if(f.edition){
      const {stagedScene}=await import('./staged-scene.mjs')
      target=id=>stagedScene(base,gamePlan(root,id,f,{verifyWorlds:false})[0],f.edition)
    }else if(f.against)target=resolve(f.against)
  }
  if(cmd==='workload'){
    assert(pos.length===1||pos.length===2,'Supply a Thrum walk or native capture and optional sample count (1–240)')
    const {workload}=await import('./workload.mjs')
    return log(await workload(base,resolve(pos[0]),pos.length===2?Number(pos[1]):undefined,target))
  }
  if(cmd==='continuity'){
    assert(pos.length===1,'Specify a browser measurement, native pace run or native film')
    if(f.pixels){
      const {switchReport}=await import('./switches.mjs')
      return log(await switchReport(base,resolve(pos[0]),target,f.frames,f.site))
    }
    const {continuity}=await import('./continuity.mjs')
    return log(continuity(base,resolve(pos[0]),target,f.frames))
  }
  if(cmd==='streaming'){
    assert(pos.length===1,'Specify a Thrum measurement or native film')
    const {auditStreaming}=await import('./stream-audit.mjs')
    return log(await auditStreaming(resolve(pos[0]),base))
  }
  if(cmd==='retakes'){
    const {inspectionSet}=await import('./retakes.mjs')
    return log(inspectionSet(base,pos.map(dir=>resolve(dir))))
  }
  if(cmd==='trace'){
    assert(pos.length===4,'Use trace <recording folder> <frame or 12.35s> <x fraction> <y fraction>')
    const {inspectPoint}=await import('./trace.mjs')
    return log(await inspectPoint(base,resolve(pos[0]),pos[1],Number(pos[2]),Number(pos[3]),f.candidate))
  }
  if(cmd==='lens'){
    assert(pos.length===1,'Specify a retained Thrum browser measure, native measure, pace or film directory')
    const {inspectLens}=await import('./lens.mjs')
    return log(await inspectLens(base,resolve(pos[0])))
  }
  if(cmd==='footing'){
    const [id,tree]=pos
    assert(id&&id!=='all'&&pos.length<=2&&gamePlan(root,id,f).length===1,'Select one built world and optionally one tree')
    const {footing}=await import('./footing.mjs')
    return log(footing(root,base,id,tree,f.settings))
  }
  if(cmd==='pick'||cmd==='diff'){
    const [id,value,z,n=5]=pos
    assert(id&&value&&gamePlan(root,id,f).length===1,'Select one built world')
    if(cmd==='pick'){
      const {lookup}=await import('./choices.mjs')
      assert([value,z,n].every(x=>Number.isFinite(+x))&&+n>0&&+n<=100)
      return log([...lookup(out,id).trees.values()].map(t=>({...t,distance:Math.hypot(t.x-value,t.z-z)})).sort((a,b)=>a.distance-b.distance).slice(0,+n))
    }
    const {compare}=await import('./diff.mjs')
    const after=json(join(out,id+'.json')).area
    assert([after,value].every(v=>/^area-[a-f0-9]{20}$/.test(v)))
    return log(compare(join(out,value),join(out,after)))
  }
  if(cmd==='move'){
    assert((pos.length===4||pos.length===5)&&pos[0]!=='all','Choose a single world, tree ID, X, Z and optional yaw in degrees')
    const plan=gamePlan(root,pos[0],f)[0]
    const {applyChoice}=await import('./choices.mjs')
    const {landscape}=await import('./build.mjs')
    const {grow}=await import('./plant.mjs')
    const {survey}=await import('./survey.mjs')
    const {assembly}=await import('./recipe.mjs')
    // Reject a conflict before replacing the game's decisions. This is
    // just the large sites pass, without textures or millions of seedlings.
    function validate(decisions,registry){
      const {spec,world,study,source,works}=landscape(plan.file,plan)
      const {profile}=assembly(spec)
      grow({...spec,decisions},world,survey(world,source),{registry,profile},study.logs,works)
    }
    return log(applyChoice(plan,out,'keep',[pos[1]],{x:Number(pos[2]),z:Number(pos[3]),
      degrees:pos.length===5?Number(pos[4]):undefined,validate}))
  }
  if(['keep','omit','release'].includes(cmd)){
    assert(pos[0]&&pos[0]!=='all'&&pos[1],'Choose one world and at least one tree ID')
    const {applyChoice}=await import('./choices.mjs')
    return log(applyChoice(gamePlan(root,pos[0],f)[0],out,cmd,pos.slice(1)))
  }
  if(cmd==='route'){
    assert(pos.length===1&&pos[0]!=='all','Choose a single world')
    const plan=gamePlan(root,pos[0],f)[0]
    const {landscape}=await import('./build.mjs')
    const {works,world,spec}=landscape(plan.file,plan)
    assert(works,'Name a course file in this world')
    const {publishWorks}=await import('./structures.mjs')
    return log(await publishWorks(base,world,spec,works))
  }
  assert(['blueprint','embed','terrain','build','check','preview','evidence','portable','surfaces','appearance','deliver','attach'].includes(cmd),'Unknown command. Run with --help')
  assert(pos.length<=1,'Choose a world or all')
  const plans=gamePlan(root,pos[0],f)
  const engine=plans[0].profile.engine
  if(engine==='thrum'&&['deliver','attach'].includes(cmd)){
    assert(!pos.length||pos[0]==='all'||Object.keys(json(join(root,'grove.json')).worlds).length===1,
      'Thrum installs one game. Omit the world or use all.')
    assert(Object.keys(f).every(k=>['game','dry-run','stage','force'].includes(k)),
      'SDK delivery accepts --game, --dry-run and --force. Use thrum check --cook to cook the game.')
    const options={dryRun:!!f['dry-run'],stage:!!f.stage,force:!!f.force}
    if(cmd==='deliver'){
      const {sdk}=await import('./sdk.mjs')
      return log(await sdk(root,options))
    }
    const {prepareSdk}=await import('./editions.mjs')
    return log(await prepareSdk(root,options))
  }
  if(f['dry-run'])assert(cmd==='attach','--dry-run previews attachment to an existing project')
  if(cmd==='attach')assert.equal(engine,'godot','Attach requires a Thrum or Godot game profile')
  assert(!f.final&&!f.force,'Use --force with Thrum. Use thrum check --cook for the game build.')
  if(cmd==='deliver')assert(engine!=='preview','Select the receiving game engine, or use portable for a scene study')
  // Node retains the first imported module for the entire build. Never
  // label a loaded exporter with the revision of an edit made mid-build.
  const validation=['check','deliver','attach'].includes(cmd)?await import('./reuse.mjs'):null
  const revision=validation?.rules()
  const {buildWorld,landscape}=await import('./build.mjs')
  const {withWorldSpecies}=await import('./game-species.mjs')
  async function processWorld(plan){
    const {file,id,profile}=plan
    if(cmd==='embed'){
      const {previewEmbeds}=await import('./embed-plan.mjs')
      log(await previewEmbeds(base,root,file,landscape(file,plan),profile.player))
      return
    }
    if(cmd==='blueprint'){
      const {publishBlueprint}=await import('./blueprint.mjs')
      assert(f.bounds==null||typeof f.bounds==='string','Use --bounds=x0,z0,x1,z1')
      const bounds=f.bounds?.split(',').map(s=>s.trim()?Number(s):NaN)
      const options=f.perspective?{root,file,profile,settings:f.settings}:null
      log(await publishBlueprint(base,landscape(file,plan),profile.player,bounds,options))
      return
    }
    if(cmd==='terrain'){
      const {publishSurvey}=await import('./survey.mjs')
      const {world,source}=landscape(file,plan)
      const {dir,report}=await publishSurvey(join(base,'surveys'),world,source)
      log({id,terrain:dir,heights:report.heights,heightmap:join(dir,'terrain.height.png'),
        fields:join(dir,'fields.json'),...(source?.fields?{preview:join(dir,'fields.png'),diagnostics:join(dir,'survey.json')}:{})})
      return
    }
    const cache={reusedPages:0,newPages:0}
    const onRegion=({keys,reused})=>cache[reused?'reusedPages':'newPages']+=keys.length
    const {report,descriptor,dir,kit,palette}=await buildWorld(file,out,{...plan,root,reverse:f.reverse,onRegion})
    cache.families=kit.cache
    cache.wholeArea=!cache.reusedPages&&!cache.newPages
    assert.equal(id,descriptor.id)
    log({game:profile.name,engine,id,site:dir,area:descriptor.area,kit:descriptor.kit,production:join(out,descriptor.kit,'production.md'),instances:report.instances,cache,palette})
    if(cmd==='build'||cmd==='preview')return
    if(cmd==='evidence'){
      const {collect}=await import('./evidence.mjs')
      await collect(out,id,join(base,'evidence',descriptor.site),{
        video:f.video,duration:f.duration,benchmark:f.benchmark,mode:f.roam?'roam':'route'})
      return
    }
    const {read}=await import('./read.mjs')
    if(cmd==='surfaces'||cmd==='appearance'){
      const {surfaces}=await import('./surfaces.mjs')
      const source=read(out,id,[0,0,0,0])
      const {dir,report}=await surfaces(source,join(base,'surfaces'))
      log({id,dir,registration:report.registration,metrics:report.metrics})
      if(cmd==='appearance'){
        const {appearance}=await import('./appearance.mjs')
        const master=await appearance(dir,join(base,'appearance'))
        const {pairedPublication}=await import('./registration.mjs')
        const alignment=pairedPublication(source,master.dir,base)
        log({id,source:master.dir,surface:master.report.surface,alignment})
        if(f.against){
          const {auditAppearance}=await import('./appearance-audit.mjs')
          log({id,profiles:await auditAppearance(dir,f.against,base,profile.delivery.devices,process.env.THRUM_COOK)})
        }
      }else if(f.against){
        const {auditSurfaces}=await import('./surface-audit.mjs')
        log({id,profiles:await auditSurfaces(dir,f.against,join(base,'surface-checks'),profile.delivery.devices,process.env.THRUM_COOK)})
      }
      return
    }
    if(cmd==='portable'){
      const {portable}=await import('./portable.mjs')
      log(await portable(read(out,id),join(base,'portable')))
      return
    }
    const {preflight}=await import('./check.mjs')
    const rgba=engine==='godot'&&(profile.delivery.textureFormat??(process.env.GODOT_BIN?'bc7':'rgba8'))==='rgba8'
    const {rules,inputs,checked}=validation
    assert.equal(rules(),revision,'Generator code changed during the build. Rerun '+cmd+' '+id+' to use one revision.')
    const verified={...inputs(out,id),tools:revision}
    const format=rgba?'rgba8':'blocks'
    const {stats,reused}=checked(base,verified,format,cmd==='check',()=>preflight(out,id,{format}))
    const checks=join(base,'checks')
    mkdirSync(checks,{recursive:true})
    receipt(checks,id,stats)
    log({id,ok:stats.ok,reused,report:join(checks,id+'.json'),failures:stats.budget.failures,pathIssues:stats.paths?.flatMap(p=>p.issues),
      waterIssues:stats.waterProfiles?.filter(p=>!p.wet),contact:stats.fits,stand:stats.stand})
    if(!stats.ok)rejectChecks(stats,id,join(checks,id+'.json'))
    if(cmd!=='deliver'&&cmd!=='attach')return
    const dest=join(base,engine)
    if(engine==='godot'){
      const {godot}=await import('./godot.mjs')
      const {dir,report}=await godot(read(out,id,[0,0,0,0]),dest)
      receipt(dest,id,{directory:id+'-'+report.key,entry:report.entry})
      log({game:dir,entry:report.entry,textures:report.textures})
      if(cmd==='attach'){
        const {prepare}=await import('./editions.mjs')
        log(await prepare(root,base,plan,f,stats,{dir,report}))
      }
    }
  }
  for(const plan of plans){
    if(['blueprint','terrain','embed'].includes(cmd))await processWorld(plan)
    else await withWorldSpecies(root,plan.file,()=>processWorld(plan))
  }
  if(cmd==='preview'){
    const {serve}=await import('./serve.mjs')
    return serve(out,f.port??5747)
  }
}
// Library callers use run() and get a rejected promise. The direct and
// installed entry points keep progress on stdout and one error on stderr.
export async function main(root=process.cwd(),argv=process.argv.slice(2)){
  try{await run(root,argv)}
  catch(error){
    let cmd
    try{cmd=optionsFor(argv).cmd}catch{}
    console.error(JSON.stringify(diagnostic(error,cmd)))
    process.exitCode=1
  }
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url))await main()
