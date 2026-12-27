// Shape a *review* route from an existing, published game. The camera may
// choose to visit a formation. No camera or route is an input to planting.
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {section} from './survey.mjs'
import {read} from './read.mjs'
import {scout} from './scout.mjs'
import {shot} from './exhibit.mjs'
import {json,save} from './files.mjs'
export function shores(products,id,domain,pitch=7.6,fov=44,count=9){
  const source=read(products,id,[0,0,0,0])
  const {world,layout,game}=source.scene
  if(world.river.enabled===false)return []
  const test=scout(world,layout,{height:source.ground,page:source.detail.page},world.seed,game.player)
  const [l,t,r,b]=domain
  const views=[]
  for(let n=0;n<count;n++){
    const z=b-4-(b-t-8)*n/(count-1)
    const {center,stage}=section(world,z)
    for(const side of [-1,1]){
      const aim=section(world,Math.max(world.grid.origin[1],z-66))
      for(let d=0;d<world.river.width*1.1;d+=.25){
        const x=center+side*d
        const rise=source.ground(x,z)-stage
        if(rise<.11||rise>1.3||x<l+1||x>r-1||test.clearance(x,z)<.71)continue
        const yaw=Math.atan2(aim.center-x,66)*180/Math.PI
        const v=test.reframe({name:(side<0?'West':'East')+n,x,z,yaw,pitch,fov,height:game.player.eyeHeight})
        if(v.obstructed||Math.hypot(v.x-x,v.z-z)>2.)continue
        views.push(v)
        break
      }
    }
  }
  return views.map(v=>shot(v,source))
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [products,id,dir,dest]=process.argv.slice(2)
  const views=shores(products,id,json(join(dir,'walk.json')).bounds)
  save(dest,views)
  console.log(views.map(v=>v.name+' '+v.eye.map(n=>n.toFixed(1)).join(' ')).join('\n'))
}

// Find nearby real examples in the game to test for wind, shading and
// contact. These are inspection views, including positions below eye level.
export function closeups(products,id,domain,taxa=['tuft-4','tuft-8','fern-3','flower-0','fir-4','salal-1','sorrel-0'],count=3){
  const [l,t,r,b]=domain
  const source=read(products,id,domain,{rootFilter:()=>false})
  const {world,layout,game}=source.scene
  const test=scout(world,layout,{height:source.ground,page:source.detail.page},world.seed,game.player)
  const inside=(x,z)=>x>l+.8&&x<r-.8&&z>t+.8&&z<b-.8
  const candidates=source.instances.filter(p=>inside(p.x,p.z)&&taxa.includes(p.asset))
  const views=[]
  for(const name of taxa){
    const row=source.registry[name]
    if(!row)continue
    for(let i=0;i<count;i++){
      const target=[(l+r)/2+(.53*(i%2)-.26)*(r-l),t+(.15+.7*i/Math.max(1,count-1))*(b-t)]
      const score=p=>Math.hypot(p.x-target[0],p.z-target[1])
      const ordered=candidates.filter(p=>p.asset===name).sort((a,b)=>score(a)-score(b))
      let good
      for(const p of ordered){
        const h=row.levels[0].bounds[1][1]*p.scale[1]
        const d=row.canopy?Math.max(2.2,h*.67):Math.max(.5,h*1.72)
        for(let turn=0;turn<9;turn++){
          const theta=(i%2?.54:-.88)+turn*2.4
          const x=p.x-Math.sin(theta)*d,z=p.z+Math.cos(theta)*d
          if(!inside(x,z)||test.clearance(x,z)<.49)continue
          const y=source.ground(x,z)+(row.canopy?1.64:Math.max(.2,h*(i%2?.78:1.55)))
          if(y<section(world,z).stage+.13)continue
          const aim=p.y+h*(row.canopy?.46:.49)
          if(y-aim>d*1.31||aim-y>d*1.3)continue
          good={name:name+'-'+i,eye:[x,y,z],at:[p.x,aim,p.z],fov:row.canopy?57:47,subject:p.id}
          break
        }
        if(good)break
      }
      if(good)views.push(good)
    }
  }
  return views
}
