// Reproduce a game-owned layout on both starters. The CLI must accept it
// from a new directory without changing the shipped recipes or held trees.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {copyFileSync,existsSync,mkdirSync,readdirSync,readFileSync,writeFileSync,unlinkSync} from 'node:fs'
import {join,resolve,basename} from 'node:path'
import {tools,json,save,fileHash} from '../files.mjs'
import {init,doctor} from '../project.mjs'
import {layoutFor} from '../layout.mjs'
import {gamePlan} from '../game.mjs'
import {landscape} from '../build.mjs'
import {sample,survey} from '../survey.mjs'
import {addCrossing} from './crossing.mjs'
import {localGarden} from './local-garden.mjs'
import {perspectiveStudy} from './perspective.mjs'

const [folder,...flags]=process.argv.slice(2)
assert(folder&&flags.every(f=>['--plan','--check','--cold','--metal','--embed','--lines','--lamps','--walls','--terraces','--crossing','--stock','--godot','--local','--craft','--edit','--perspective'].includes(f)),
  'node integration/layout-study.mjs <new directory> [--plan] [--check] [--cold] [--metal] [--embed] [--lines] [--lamps] [--walls] [--terraces] [--crossing] [--stock] [--godot] [--local] [--craft] [--edit] [--perspective]')
const root=resolve(folder),game=join(root,'game'),base=join(game,'build/grove')
assert(!existsSync(root),'Choose a fresh layout study directory')
mkdirSync(game,{recursive:true})
const planning=flags.includes('--plan'),editing=flags.includes('--edit')
assert(!planning||!flags.some(f=>['--check','--cold','--godot','--metal'].includes(f)),
  'Use --plan alone or with a layout. Omit it for a complete build.')
const metal=flags.includes('--metal'),godot=flags.includes('--godot')
assert(!godot||!metal,'Choose a separate game directory for each engine')
init(game,godot?'godot':'thrum','both')
const choices=join(game,'world/grove/river-bend.choices.json'),prior=fileHash(choices)
const report={},proof=join(root,'proof')
mkdirSync(proof)
function retain(from,name){
  copyFileSync(from,join(proof,name))
  return name
}
function cli(...args){
  const rows=execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',game,...args],
    {encoding:'utf8',stdio:['ignore','pipe','inherit'],maxBuffer:16<<20})
  return rows.trim().split('\n').map(s=>JSON.parse(s))
}

// A game supplies one mesh to both maps. Keep it outside the stock palette
// and charge its resources to each receiving device.
const stock=flags.includes('--stock')
const crossing=stock||flags.includes('--crossing'),terraces=crossing||flags.includes('--terraces')
const craft=flags.includes('--craft')
assert(!planning||!craft,'Inspect finished assets in a separate run from --plan')
const extensions=flags.includes('--local')||craft
const lamps=flags.includes('--lamps'),walls=godot||terraces||flags.includes('--walls')
const lines=flags.includes('--lines')||walls||lamps,embed=flags.includes('--embed')||lines||extensions
if(embed&&(!planning||editing||flags.includes('--perspective'))){
  const {catalog}=await import('../catalog.mjs')
  const {makeShelter,makeRails,makeWalls,makeWalkwayTimbers}=await import('./refuge.mjs')
  const [plan]=gamePlan(game,'river-bend')
  const {spec}=landscape(plan.file,plan)
  const kit=await catalog(join(base,'products'),spec,game)
  const props=join(game,'world/props')
  await makeShelter(props,kit.dir)
  retain(join(props,'shelter.glb'),'shelter.glb')
  function fixture(id,name){
    const [kit]=cli('prop',id,'--as',name)
    assert.equal(kit.asset,'../props/'+name+'.glb')
    assert.equal(kit.installed.length,5)
    const levels=[name,...json(join(props,name+'.json')).lods.map(l=>l.id)]
    for(const [i,level] of kit.levels.entries())assert.equal(fileHash(join(props,levels[i]+'.glb')),level.sha256)
    for(const file of [...levels.map(l=>l+'.glb'),name+'.json',name+'.LICENSE.txt'])retain(join(props,file),file)
    retain(kit.report,name+'-product.json')
  }
  if(stock){
    fixture('trail-post','post')
    fixture('trail-rail','rail')
    fixture('waymark','marker')
    fixture('trail-pile','pile')
    for(const [i,finish] of ['','-dark','-pale'].entries())fixture('trail-board'+finish,'board-'+i)
  }else if(lines){
    makeRails(props)
    for(const name of ['post.glb','rail.glb','marker.glb'])retain(join(props,name),name)
  }
  if(lamps)fixture('waylamp','waylamp')
  if(walls){
    await makeWalls(props,kit.dir,terraces?13:10)
    for(const name of ['pier.glb','gatepost.glb','panel.glb','bond.glb','returns.glb'])retain(join(props,name),name)
  }
  if(crossing&&!stock){
    makeWalkwayTimbers(props)
    for(const name of ['board-0','board-1','board-2','board-3','board-4','pile'])retain(join(props,name+'.glb'),name+'.glb')
  }
}
if(extensions){
  localGarden(game)
  const [{inventory}]=cli('doctor')
  for(const kind of ['species','material','biome',...planning?[]:['prop']])
    assert(inventory.extensions.some(row=>row.kind===kind),'Missing local '+kind)
  if(craft){
    const {studio}=await import('./studio.mjs')
    await studio({game,cli,inventory,proof,retain})
  }
}
async function checkShelter(dir,scene,site){
  const {foundationDistance}=await import('../foundation.mjs')
  const {distanceTo}=await import('../../world/habitat.mjs')
  const {stats:{scatter,embeds},textures}=json(join(dir,'projection.json'))
  const {bounds,posts=[],panels=[],abutments=[],decks=[]}=json(join(dir,'walk.json'))
  if(crossing)assert.equal(decks.reduce((n,r)=>n+r.count,0),35)
  assert.equal(embeds.placements,scene.placements)
  if(lines)assert.equal(posts.length,scene.posts)
  if(walls)assert.equal(panels.length,scene.panels)
  const root=join(base,'scatter',scatter.version)
  let scanned=0
  for(const page of json(join(root,'product.json')).layer.pages){
    const raw=readFileSync(join(root,page.hash+'.bin'))
    for(let i=0;i<raw.length;i+=28){
      const x=raw.readFloatLE(i),z=raw.readFloatLE(i+8),r=raw.readFloatLE(i+12)
      assert(foundationDistance(site,x,z)>r-.0001,'Fine cover inside the shelter or apron')
      for(const post of posts)assert(Math.hypot(x-post.x,z-post.z)>r+post.radius-.0001,'Fine cover inside '+post.id)
      for(const panel of panels)assert(distanceTo(panel,x,z)>r-.0001,'Fine cover inside '+panel.id)
      for(const edge of abutments)assert(distanceTo(edge,x,z)>r-.0001,'Fine cover inside '+edge.id)
      scanned++
    }
  }
  assert(scanned>0&&scanned===scatter.total)
  const {navigatorFor}=await import('../ramble.mjs')
  const {draws,shots,lights=[]}=json(join(dir,'probe.json'))
  assert.equal(lights.length,lamps?6:0)
  if(lamps){
    assert.equal(embeds.lights,6)
    assert.equal(draws.filter(d=>d.emissive&&d.energy>1).length,3)
    assert(lights.every(l=>l.candela[0]>l.candela[1]&&l.candela[1]>l.candela[2]&&l.radius>0))
  }
  const fitted=draws.filter(d=>d.ownMaterial)
  assert.equal(fitted.length,embeds.draws,'Every prop primitive must use its imported material')
  const finishes=fitted.filter(d=>d.orm)
  const surfaces=new Set(finishes.map(d=>d.orm))
  assert.equal(surfaces.size,lamps||stock?3:2,'Share a single surface map for each of timber, stone and copper')
  for(const name of surfaces)assert(existsSync(join(dir,'source',name+'.linear.map.png')))
  assert(finishes.some(d=>d.normal&&d.rough===1))
  const first=shots.find(s=>s.name==='Rise')
  const navigate=navigatorFor(join(base,'products'),scene.id,bounds)
  const {points,metres,gap}=navigate(first,scene.visit)
  const [x,z]=points.at(-1)
  assert(Math.hypot(x-site.center[0],z-site.center[1])<.6)
  const approach={scanned,metres,gap,astc:textures.payload,textureBytes:textures.total,
    modelDraws:fitted.length,surfaceDraws:finishes.length,surfaces:surfaces.size}
  if(scene.gate){
    const [u,v]=scene.gate
    approach.gate=Math.min(...points.map(([x,z])=>Math.hypot(x-u,z-v)))
    assert(approach.gate<.65,'The walker missed the opening')
  }
  return approach
}

for(const id of ['river-bend','cinder']){
  const c=id==='cinder',x=c?14:25,pool=c?-22:-24,rim=c?24.7:36.8,stones=c?10.35:20.85
  const terrain=join(game,'world/grove',c?'cinder-terrain.json':'world.json')
  const world=json(terrain)
  const points=c?[[14,-24],[19,-22],[20,-27],[21,-36],[23,-45],[26,-43],[27,-31]]:
    [[25,-24],[30,-22],[33,-26],[35,-35],[39,-41],[42,-38],[40,-24]]
  world.paths=[
    {id:'lookout',width:2.4,points},
    {id:'spur',kind:'road',width:3.4,points:[[x+5,-22],[x+6,-13],[x+4,-5]]}
  ]
  const pond={kind:'pond',id:'oxbow',center:[pool,-4],size:[8.6,13.8],yaw:-19,depth:1.16,feather:4}
  world.features=[
    {id:'shelf',kind:'pad',center:points.at(-1),size:[6,5],yaw:18,feather:5},
    {id:'glade',kind:'meadow',center:[x+6,-11],radius:5},
    {id:'vista',kind:'sightline',points:[points.at(-1),[x-3,-33]],width:3},
    {kind:'boulders',id:'narrows',center:[stones,-14],radius:c?5.5:7.6,scale:1.75,count:7,yaw:78},
    {kind:'ledge',id:'rim',points:[[rim+.8,-18],[rim,-12],[rim+1.3,-4]],width:3.8,face:'right',rise:c?1.8:2.6,feather:5},
    pond,
    {kind:'stream',id:'braid',points:[[-2,-34],[-10,-31],[-17,-28],[-20,-21],[-16,-16],[-6,-12]],width:4.7,depth:.74,feather:3.5}
  ]
  if(embed)world.features[0]={id:'refuge',kind:'embed',asset:'../props/shelter.glb',
    center:c?[27.28,-27.5]:[39.48,-20.4],size:[5.4,4],yaw:c?-5:8,feather:4,
    entry:{side:'-z',width:1.6,depth:2.85}}
  if(terraces)world.features[0].terraces={side:'-x',width:c?1.5:2.05,rise:c?-1.73:-1.35}
  if(lines){
    const outer=c?[[17.8,-25],[18.45,-27.1],[19.4,-36],[21.4,-44.5]]:[[31.28,-26.4],[33.5,-35.4],[37.6,-41.6]]
    const fence={kind:'line',asset:'../props/post.glb',rail:{asset:'../props/rail.glb',heights:[.53,1.005]},spacing:2.35,radius:.16}
    world.features.push({...fence,id:'river-rail',path:'spur',start:2.65,end:14.25,offset:2,gaps:[c?[8.5,10.8]:[8.3,10.75]]},
      {...fence,id:'high-rail',points:outer,gaps:[[5.2,7.6]]},
      {kind:'line',id:'markers',path:'spur',asset:lamps?'../props/waylamp.glb':'../props/marker.glb',
        start:3.14,end:13.9,offset:-2.16,spacing:lamps?5.5:11,radius:.33})
  }
  if(walls){
    const {foundation,worldXZ}=await import('../foundation.mjs')
    const f=foundation(world.features[0],()=>true)
    const bank=c?[[1.27,-3.93],[2.12,-2.08],[2.56,2.4],[2.12,4.96]]:[[1.63,-5.7],[2.95,-2.65],[3.03,1.58],[2.26,4.91]]
    const returns=c?[[1.46,-4.65],[1.98,-3.1],[2.57,-1.47],[3.05,1],[3.29,3.01],[2.62,4.96]]:
      [[1.32,-5.7],[3.19,-3.3],[3.33,-1.7],[3.4,.9],[3.22,2],[3.33,3.57],[1.45,5.25]]
    const stations=terraces?returns:bank
    world.features.push({kind:'line',id:'buttress',points:stations.map(([d,m])=>worldXZ(f,-2.7-d,m)),
      asset:['../props/pier.glb','../props/gatepost.glb'],radius:.405,spacing:2.5,
      wall:{asset:['../props/panel.glb','../props/returns.glb','../props/bond.glb'],height:.31,step:.27,cap:.08,
        ...(terraces?{height:c?.81:.58,maxCourseChange:1}:{})}})
  }
  const traverse=crossing?addCrossing(world,c,stock?[0,1,2,0,2,1,0,1,2,1,0,2,1]:undefined,stock ? .008 : 0):null
  const original=fileHash(terrain)
  let edited
  function apply(){
    if(!editing)return save(terrain,world)
    const file=join(root,id+'-changes.json')
    const change={schema:1,id,paths:world.paths,features:world.features}
    save(file,change)
    const args=['edit',id,'apply',file]
    const [preview]=cli(...args,'--dry-run')
    assert(preview.dryRun&&!preview.saved&&preview.changes.length)
    assert.equal(preview.before,edited?.revision??'new')
    if(!edited)assert(!existsSync(preview.file))
    else assert.deepEqual(preview.changes.map(q=>q.id),['oxbow'])
    const [commit]=cli(...args,'--expect',preview.before)
    assert(commit.saved)
    assert.equal(fileHash(commit.file),preview.after)
    assert.deepEqual(commit.survey,preview.survey)
    assert.deepEqual(json(commit.file),change)
    assert.equal(fileHash(terrain),original)
    assert.equal(fileHash(choices),prior)
    edited={revision:commit.after,changed:commit.changes.map(q=>q.id),survey:commit.survey,
      layout:retain(commit.file,id+'.layout.json')}
  }
  if(flags.includes('--cold')){
    pond.center[1]-=1.5
    apply()
    cli('build',id)
    pond.center[1]+=1.5
  }
  apply()
  const site=layoutFor(world).embeds[0]
  let gate,level
  if(embed&&planning){
    const [plan]=gamePlan(game,id)
    const land=landscape(plan.file,plan)
    level=sample(survey(land.world,land.source),land.world,...site.center)
  }else if(embed){
    const [seated]=cli('embed',id)
    const {assets,placements}=json(seated.manifest)
    assert.equal(Object.keys(assets).length,crossing?10:walls?9:lines?4:1)
    assert(Object.values(assets).every(a=>a.warnings===0))
    assert(placements[0].contact.opening&&placements[0].support.maxError<=.001)
    level=placements[0].level
  }
  if(!godot){
    const {worldXZ}=await import('../foundation.mjs')
    const settings=join(game,'world',id+'.thrum.json'),s=json(settings)
    s.projection.rect=c?[-38,-67,40,22]:[-38,-55,48,33]
    s.projection.views=[
      {name:'Rise',x:x+5,z:-22,yaw:c?12:37,pitch:-8,height:1.65},
      {name:'Spur',x:x+5,z:-20,yaw:174,pitch:-10,height:1.65},
      {name:'Lookout',x:points.at(-1)[0],z:points.at(-1)[1],yaw:-90,pitch:-18,height:1.65},
      {name:'Stones',x:stones+4,z:-8,yaw:-35,pitch:-8,height:1.31},
      {name:'Cliff',x:rim-6,z:-22,yaw:147,pitch:6,height:1.62},
      {name:'Pond',x:pool+2.7,z:3.3,yaw:-20,pitch:-13,height:1.15},
      {name:'Split',x:-13,z:-27.5,yaw:-141,pitch:-6,height:1.56},
      {name:'Bar',x:-21.6,z:-14.8,yaw:32,pitch:-13,height:1.47}
    ]
    s.opening={name:'Rise',pitch:c?2:-3,yaw:c?12:30,fov:64}
    s.visit=points.slice(2).map(([a,b])=>[a,b,1.35])
    delete s.looks
    if(embed){
      function view(name,u,v,height,a,b,pitch){
        const [x,z]=worldXZ(site,u,v)
        const angle=Math.atan2(a-u,v-b)*180/Math.PI+site.yaw
        return {name,x,z,eyeY:level+height,height,yaw:((angle+540)%360)-180,pitch}
      }
      s.projection.views.push(view('Trail head',0,-9,1.65,0,0,0),view('Entrance',-5.3,-7.8,1.83,0,0,0),
        view('Door',0,-4.78,1.59,0,0,0),view('Footing',-1.6,-3.15,.49,-2.36,-1.85,-5),
        view('Sill',-3.78,-1.8,.82,-2.56,.86,-9),view('Inside',.06,1.34,1.63,0,-2,-4),
        view('North wall',-5,5.6,2.6,0,0,-8),view('Context',-7,-11,6.6,0,0,-21))
      s.visit.at(-1)[2]=.44
      s.visit.push([...site.center,.42])
      if(lines){
        const byId=id=>layoutFor(world).lines.find(f=>f.id===id)
        const road=byId('river-rail'),high=byId('high-rail')
        const [a,b]=road.posts[0].center,[m,n]=high.posts[0].center,[r,t]=byId('markers').posts[0].center
        const target=(name,x,z,height,u,v,pitch)=>({name,x,z,height,yaw:Math.atan2(u-x,z-v)*180/Math.PI,pitch})
        s.projection.views.push(target('Pinned timber',a+1.6,b-1.6,.96,a,b+1.3,-4),
          target('Ground contact',a+.94,b-.28,.42,a,b,-19),target('Enamel',r-1.56,t-.86,lamps?1.26:1.54,r,t,0),
          target('Climb',m+2.25,n+2.71,1.61,m+1.74,n-2.91,1),target('Rails and slope',m+1.87,n-5.31,1.62,m+1.88,n-9,-6),
          target('Opening',a+3.86,b+6.97,1.54,a,b+6.97,-7))
        if(lamps){
          const [,[x,y],[u,v]]=byId('markers').posts.map(p=>p.center)
          s.projection.views.push(target('Lens',r-1.1,t-.52,2.035,r,t,-1),
            target('Boot',r-1.42,t+.92,.67,r,t,-14),target('Parting',u-1.61,v+2.52,1.62,x-1.4,y,4),
            target('Lane',r-2.95,t-2.16,1.53,x-1.32,y,1),target('Twilight',r-2.32,t+3.72,1.38,r+.12,t,3))
          const dusk={sun:[c?313:350,-5.15],exposure:.59,weather:{coverage:.42,amount:.48,haze:9470,mist:.59,depth_scale:.33},
            look:{contrast:1.04,saturation:1.1,shadow:[.803,.9,1.14],mid:[.913,.984,1.05],sunlit:[1,.986,.94],roll:.76}}
          Object.assign(s.lighting,{dusk,control:{...dusk,propLights:false}})
        }
        if(walls){
          const bank=(d,m)=>worldXZ(site,-2.7-d,m)
          s.projection.views.push(target('Masonry',...bank(c?5.3:7.9,.12),1.58,...bank(2,0),9),
            target('Mortar',...bank(4.27,-1.7),.86,...bank(2.5,0),9),
            target('Transition',...bank(5.75,-6.84),1.61,...bank(2.73,-2),7),
            target('Coping',...bank(.36,1.12),1.21,...bank(2.4,0),-29))
          if(terraces)s.projection.views.push(target('Pier on a turn',...bank(5.21,3.83),1.34,...bank(2.7,-.82),8),
            target('Embankment',...bank(6.2,.27),1.82,...bank(2.78,1.01),12),
            target('Courses',...bank(4.72,1.47),.84,...bank(3.01,1.36),17))
        }
        const i=road.spans.findIndex(([a],i)=>i!==a)
        gate=road.posts[i].center.map((q,j)=>(q+road.posts[i+1].center[j])/2)
        const [u,v]=gate
        s.opening={name:'Rise',pitch:-5,yaw:176,fov:66}
        s.visit.unshift([u+2,v-.38,.46],[u,v,.42],[u-1.6,v+.34,.44],[u-2.84,v-4.64,.75],
          [x+2.1,-22,.64],[x+5,-22,.54])
      }
    }
    if(crossing)s.projection.views.push(...traverse.views)
    save(settings,s)
    retain(settings,id+'.thrum.json')
  }
  const start=performance.now()
  const bounds=crossing?'--bounds=-30,-34,-9,-10':lines?'--bounds=8,-49,48,-1':'--bounds=-36,-48,48,8'
  const [preview]=cli('blueprint',id,bounds)
  const study=report[id]={previewMs:Math.round(performance.now()-start),map:retain(preview.map,id+'.png'),
    summary:retain(preview.summary,id+'.json'),terrain:retain(terrain,id+'-terrain.json')}
  if(c)retain(preview.schema,'blueprint.schema.json')
  if(flags.includes('--perspective'))study.perspective=perspectiveStudy(game,proof,preview,
    ()=>cli('blueprint',id,bounds,'--perspective')[0])
  const chart=json(preview.summary)
  if(edited){
    study.edit=edited
    assert.equal(edited.survey.heights,chart.heights)
    const [repeat]=cli('edit',id,'apply',join(root,id+'-changes.json'))
    assert(!repeat.saved&&!repeat.changes.length)
    assert.equal(repeat.after,edited.revision)
    assert.equal(fileHash(terrain),original)
  }
  assert.deepEqual(chart.conflicts,[])
  assert.equal(chart.paths.length,crossing?4:3)
  if(crossing){
    const [f]=chart.walkways
    assert(f.depth>.7&&f.boards===35&&f.flights===2&&f.rails===24&&f.guardPosts===14)
    if(stock)assert(f.boardGap===.008&&f.joints===18)
    assert.equal(chart.paths.find(p=>p.id==='braid-path').maxDepth,0)
  }
  assert(chart.paths.every(p=>!p.issues.length)&&chart.water.profiles.every(p=>p.wet))
  assert(chart.earthwork.cutM3>0&&chart.earthwork.fillM3>0)
  if(planning||!flags.length)continue
  const [built,checked]=cli(metal||godot?'deliver':'check',id)
  const result=json(checked.report)
  assert(result.ok&&result.budget.ok&&result.verifiedAllKeys)
  if(extensions){
    const {palette}=built
    assert.deepEqual(palette.admitted,['ashmat'])
    assert(result.counts.ashmat>0)
    const [entry]=json(join(base,'products',built.kit,'inputs.json')).modules
    assert.equal(fileHash(join(game,entry.path)),entry.sha256)
    study.local={palette,plants:result.counts.ashmat,module:entry.sha256}
  }
  assert.equal(result.heights,chart.heights)
  assert.deepEqual(result.earthwork,chart.earthwork)
  assert(result.waterProfiles.length===2&&result.waterProfiles.every(p=>p.wet))
  assert(result.boulders[0].placed===7&&result.boulders[0].talus>0)
  assert(result.paths.length===(crossing?3:2)&&result.paths.every(p=>!p.issues.length))
  if(crossing){
    const [f]=result.walkways
    assert(f.posts===14&&f.minSeat>1&&f.depth>.7&&f.maxError<=.001)
    if(stock)assert(f.boardGap===.008&&f.joints===18)
    assert(f.samples>chart.walkways[0].samples&&f.minClearance>.09)
    study.walkway=f
  }
  if(!c)assert.deepEqual(result.choices.kept.map(p=>p.id),['fir/-6/-8'])
  if(embed){
    const [f]=result.embeds
    assert(f.id==='refuge'&&f.feet>0&&f.opening&&f.maxError<=.001)
    assert(f.collar.tuft>0&&f.collar.rock>0)
    assert(f.skirt.blocks>0&&f.skirt.fragments>0)
    if(terraces){
      const [tier]=f.terraces,[plan]=chart.terraces[0].tiers
      assert.equal(tier.areaM2,plan.areaM2)
      assert(tier.areaM2>=3&&Math.abs(tier.level-plan.level)<=.001)
      assert(tier.samples>plan.samples&&tier.maxError<=.001)
    }
    study.embed=f
    retain(join(built.site,'embeds.json'),id+'-embeds.json')
    if(lamps){
      const {placements}=json(join(built.site,'embeds.json'))
      const lit=placements.filter(p=>p.lights)
      assert.equal(lit.length,3)
      assert(lit.every(p=>p.line==='markers'&&p.kind==='post'&&p.lights.length===2))
      study.lights=lit.flatMap(p=>p.lights.map((light,i)=>{
        const [x,y,z]=light.position
        const u=(i?1:-1)*.077,v=.204
        assert(Math.abs(y-p.at[1]-1.868)<.00001)
        assert(Math.abs(x-p.at[0]-u*p.cooked[0][0]-v*p.cooked[2][0])<.00001)
        assert(Math.abs(z-p.at[2]-u*p.cooked[0][2]-v*p.cooked[2][2])<.00001)
        return {id:p.id,...light}
      }))
    }
  }
  if(lines){
    assert.equal(result.lines.length,walls?4:3)
    for(const line of result.lines){
      const plan=chart.lines.find(f=>f.id===line.id)
      assert.equal(line.posts,plan.posts.length)
      if(line.panels){
        assert.equal(line.panels,plan.spans.length)
        assert(line.minExposure>=.31-1e-6&&line.minSeat>=.009999)
      }else assert.equal(line.rails,plan.spans.length*2)
      assert(line.maxError<=.001&&line.maxBurial>0&&(!line.rails||line.minClearance>0))
    }
    study.lines=result.lines
  }
  Object.assign(study,{check:retain(checked.report,id+'-check.json'),heights:result.heights,paths:result.paths,water:result.waterProfiles,
    earthwork:result.earthwork,boulders:result.boulders,pages:result.pages})
  if(flags.includes('--cold')){
    const {reusedPages,newPages}=built.cache
    assert(reusedPages>0&&newPages>0&&reusedPages+newPages===result.pages)
    const cold=join(root,'cold')
    const [reverse]=cli('build',id,'--reverse','--out',cold)
    for(const kind of ['kit','area','site']){
      const name=basename(built[kind])
      assert.equal(name,basename(reverse[kind]))
      const a=join(base,'products',name),b=join(cold,'products',name)
      assert.deepEqual(readdirSync(a).sort(),readdirSync(b).sort())
      for(const f of readdirSync(a))assert.equal(fileHash(join(a,f)),fileHash(join(b,f)),name+'/'+f)
    }
    study.rebuild={reusedPages,newPages,coldParity:true}
  }
  if(godot){
    const editor=doctor(game).tools.godot
    assert(editor,'Set GODOT_BIN to a Godot 4 executable')
    cli('native',id,'physics')
    const {directory}=json(join(base,'godot',id+'.json'))
    const project=join(base,'godot',directory)
    function readHost(...args){
      const text=execFileSync(editor,['--headless','--path',project,
        '--script',join(tools,'integration/host/footing.gd'),'--fixed-fps','60','--quit-after','2000','--',id,...args],{encoding:'utf8'})
      const summary=text.split('\n').find(line=>line.startsWith('GROVE FOOTING '))
      assert(summary,'Godot did not finish testing the layout')
      return JSON.parse(summary.slice('GROVE FOOTING '.length))
    }
    const check=readHost()
    assert.deepEqual(check.failures,[])
    const total=key=>study.lines.reduce((n,f)=>n+(f[key]??0),0)
    assert.equal(check.panels.joins,total('panels')*2)
    assert.equal(check.panels.hits,total('panels')*6)
    assert.equal(check.rails.joins,total('rails')*2)
    assert.equal(check.rails.hits,total('rails')*3/2)
    assert.equal(check.rails.clear,6)
    assert.deepEqual(check.door,{hits:12,clear:9})
    if(lamps){
      // Run a fresh engine so physical units apply from project startup.
      const override=join(project,'override.cfg')
      writeFileSync(override,'[rendering]\nlights_and_shadows/use_physical_light_units=true\n',{flag:'wx'})
      try{study.photometry=readHost('lamps')}finally{unlinkSync(override)}
      assert(study.photometry.physical)
      assert.equal(study.photometry.lights.length,study.lights.length)
      assert.equal(check.lights.length,study.lights.length)
      for(const [i,p] of study.lights.entries()){
        const l=check.lights[i]
        const {lumens,...physical}=study.photometry.lights[i]
        assert.deepEqual(physical,{...l,energy:1})
        assert(Math.abs(lumens-4*Math.PI*p.intensity)<.0001)
        assert.equal(l.attenuation,2)
        assert(l.position.every((x,j)=>Math.abs(x-p.position[j])<.00001))
        assert(Math.abs(l.range-p.range)<.00001&&Math.abs(l.energy-p.intensity)<.00001)
        assert(l.color.every((c,j)=>Math.abs(c-p.color[j])<.0002))
      }
    }
    if(crossing){
      assert.equal(check.walkway.hits,3*study.walkway.boards)
      assert.equal(check.walkway.journeys,2)
      assert.equal(check.walkway.grounded,check.walkway.ticks)
    }
    study.physics=check
  }
  if(metal){
    const s=json(join(game,'world',id+'.thrum.json'))
    const [capture]=cli('native',id,'stills',...(lamps?['--light','dusk']:c?[]:['--light','golden']))
    study.budget=capture.budget
    assert(capture.summary.images.every(q=>!q.clipped))
    study.stills=capture.summary.images.map(q=>({name:q.name,flow:q.flow,file:retain(join(capture.out,q.file),id+'-'+q.file)}))
    retain(join(capture.out,'receipt.json'),id+'-receipt.json')
    if(lamps){
      const {lamplight}=await import('./lamplight.mjs')
      const [control]=cli('native',id,'stills','--light','control')
      study.lamplight=await lamplight(id,capture,control,retain)
    }
    if(embed){
      const dir=join(base,'exhibit',basename(resolve(capture.out,'..')))
      const posts=(study.lines??[]).reduce((n,f)=>n+f.posts,0)
      const panels=(study.lines??[]).reduce((n,f)=>n+(f.panels??0),0)
      const placements=(crossing?2:1)+posts+panels+(study.lines??[]).reduce((n,f)=>n+f.rails,0)
      study.approach=await checkShelter(dir,{id,visit:s.visit,posts,placements,panels,gate},site)
    }
    if(crossing){
      const {opening,visit,looks}=traverse
      const settings=join(proof,id+'-walk.json')
      save(settings,{...s,opening,visit,looks})
      const [{summary}]=cli('native',id,'physics','--walk','--settings',settings)
      assert(summary.grounded&&!summary.blocked&&!summary.wadedM&&summary.travelM>13)
      assert.equal(summary.leg,summary.knots-1)
      study.traversal=summary
    }
  }
}
assert.equal(fileHash(choices),prior)
save(join(proof,'layout.json'),report)
console.log(JSON.stringify({ok:true,report:join(proof,'layout.json'),worlds:Object.keys(report)}))
