import {join,resolve,relative,isAbsolute} from 'node:path'
import {existsSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {json} from './files.mjs'
import {requireValue} from './problems.mjs'

const engines=new Set(['thrum','godot','preview'])
const defaults={eyeHeight:1.65,radius:.24,walkMps:1.78,sprintMps:5,stepHeight:.23,wadingDepth:.36}

// Only inspect project metadata. Never run a project's build scripts for
// discovery. A game may be in development before its first native host.
export function detect(root){
  const found=[]
  if(existsSync(join(root,'project.godot')))found.push('godot')
  const cargo=join(root,'Cargo.toml')
  if(existsSync(cargo)){
    // Read declarations only. Both a packaged SDK game and an outside
    // consumer of the engine workspace may bring their own player.
    const deps=readFileSync(cargo,'utf8').replace(/#.*/g,'')
    if(/(?:^\s*["']?thrum-(?:engine|app)["']?\s*(?:\.(?:workspace|path|version)\s*)?=|\bpackage\s*=\s*["']thrum-(?:engine|app)["']|^\s*\[[^\]\n]*dependencies\.(?:thrum-engine|thrum-app)\])/m.test(deps))found.push('thrum')
  }
  return found
}
export function game(root,{verifyWorlds=true}={}){
  root=resolve(root)
  const input=json(join(root,'grove.json'))
  requireValue(input?.schema===1&&typeof input.game==='string'&&input.game.trim()&&input.worlds&&
    typeof input.worlds==='object'&&!Array.isArray(input.worlds)&&Object.keys(input.worlds).length,
    'Missing game or worlds in grove.json','GAME_PROFILE','grove.json',input?.schema,1,
    'Give the game a name and at least one world. Use describe schema game for a complete example.')
  const found=detect(root)
  const engine=input.engine??(found.length===1?found[0]:null)
  requireValue(engines.has(engine),'Choose the game engine in grove.json. Available here: '+[...engines].join(', '),
    'ENGINE','grove.json#/engine',engine,[...engines],'Choose preview, thrum or godot for this game.')
  requireValue(!found.length||engine==='preview'||found.includes(engine),'Engine does not match the project at '+root,
    'ENGINE_MISMATCH','grove.json#/engine',engine,[...found,'preview'],'Check the game root and select its installed engine.')
  const player={...defaults,...input.player}
  for(const name of Object.keys(defaults)){
    const min=name==='wadingDepth'?0:.001
    requireValue(Number.isFinite(player[name])&&player[name]>=min,'Invalid player '+name,'PLAYER_LIMIT',
      'grove.json#/player/'+name,player[name],min,'Use a finite value of at least '+min+' in the game movement profile.')
  }
  if(player.maxGrade!==undefined)requireValue(Number.isFinite(player.maxGrade)&&player.maxGrade>.01&&player.maxGrade<=4,
    'Set player.maxGrade to a rise/run ratio in (0.01,4]','PLAYER_LIMIT','grove.json#/player/maxGrade',
    player.maxGrade,[.01,4],'Match the motor with a rise/run ratio above 0.01 and at most 4.',{unit:'rise/run'})
  for(const [name,valid,limit,advice] of [
    ['sprintMps',player.sprintMps>=player.walkMps,player.walkMps,'Set sprint speed at least as high as walking speed.'],
    ['radius',player.radius<2,2,'Use a player radius below 2 m.'],
    ['eyeHeight',player.eyeHeight>player.stepHeight,player.stepHeight,'Set eye height above the maximum step.']]){
    requireValue(valid,advice,'PLAYER_LIMIT','grove.json#/player/'+name,player[name],limit,advice)
  }
  const delivery=input.delivery
  requireValue(delivery&&typeof delivery.devices==='object'&&!Array.isArray(delivery.devices)&&Object.keys(delivery.devices||{}).length,
    'Specify target device budgets in grove.json','DEVICE_PROFILE','grove.json#/delivery/devices',null,1,
    'Add at least one target device with mesh, texture and upload allowances.')
  const factors=engine==='thrum'?[2,4]:[2,4,8]
  requireValue(factors.includes(delivery.terrainSamplesPerMetre),'Unsupported ground spacing for '+engine,
    'TERRAIN_RESOLUTION','grove.json#/delivery/terrainSamplesPerMetre',delivery.terrainSamplesPerMetre,factors,
    'Select a supported terrain sample count for '+engine+'.')
  for(const k of ['maxInstances','maxPlacementKiB','maxShapes','qualityCellMetres'])
    requireValue(Number.isInteger(delivery[k])&&delivery[k]>0,'Invalid limit '+k,
      'INVALID_BUDGET','grove.json#/delivery/'+k,delivery[k],1,'Use a positive integer.')
  for(const [id,settings] of Object.entries(delivery.devices))for(const k of ['meshMiB','textureMiB','uploadMiBPerFrame'])
    requireValue(Number.isFinite(settings?.[k])&&settings[k]>0,'Invalid budget '+k,
      'INVALID_BUDGET','grove.json#/delivery/devices/'+id+'/'+k,settings?.[k],0,'Set a positive device allowance in MiB.')
  const worlds={}
  for(const [id,path] of Object.entries(input.worlds)){
    requireValue(/^[a-z][a-z0-9-]+$/.test(id)&&typeof path==='string'&&path.trim(),'Invalid world mapping for '+id,
      'WORLD_MAPPING','grove.json#/worlds',id,null,'Map a lowercase world ID to its relative recipe file.')
    const file=resolve(root,path)
    requireValue(!isAbsolute(path)&&!relative(root,file).startsWith('..'),'World must be in the game',
      'WORLD_PATH','grove.json#/worlds/'+id,path,null,'Use a relative path inside the game.')
    if(verifyWorlds){
      const actual=json(file)?.id
      requireValue(actual===id,'World ID disagrees with '+path,'WORLD_ID',path+'#/id',actual,id,
        'Use the same world ID in the recipe and grove.json.')
    }
    worlds[id]=file
  }
  return {root,worlds,profile:{name:input.game,engine,intent:input.intent,player,delivery,
    ...(input.handling?{handling:input.handling}:{})}}
}
export function gamePlan(root,id,flags={},options){
  const project=game(root,options)
  const keys=id&&id!=='all'?[id]:Object.keys(project.worlds)
  assert(!(flags.trial&&flags.wild),'The authored trial and the trail-free build are separate revisions')
  return keys.map(key=>{
    const file=Object.hasOwn(project.worlds,key)&&project.worlds[key]
    requireValue(file,'No world '+key+' in this game','UNKNOWN_WORLD','grove.json#/worlds',key,Object.keys(project.worlds),
      'Use a listed world ID or add a world recipe to grove.json.')
    const name=flags.trial?key+'-trial':flags.wild?key+'-wild':key
    return {id:name,file,root:project.root,profile:project.profile,trial:!!flags.trial,wild:!!flags.wild}
  })
}

