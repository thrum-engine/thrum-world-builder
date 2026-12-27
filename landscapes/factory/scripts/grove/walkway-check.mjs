import {failure,issue,requireValue} from './problems.mjs'
import {deckCorners,deckPoint} from '../world/deck.mjs'
import {clearance,extent} from './support.mjs'
import {traverse} from './path-profile.mjs'

// Inspect the whole board rather than the centreline. A hump under an
// outside corner is enough to break through the finished walking surface.
export function checkWalkway(f,world,ground,player={},resolution=1){
  const {grid,river}=world
  const {stepHeight=.23,maxGrade=1,radius=.24}=player
  const {runs,id,boards,width}=f
  const edge=f.guard?f.guard.inset+f.guard.radius:0
  const freeWidth=width-edge*(f.guard?.side==='both'?2:1)
  const path='features/'+id
  requireValue(width/2-edge>radius+.11,id+' needs room for the player on the deck',
    'WALKWAY_WIDTH',path+'/width',width,2*(edge+radius+.11),'Widen the deck or reduce the guard inset.',{unit:'m'})
  let minClearance=Infinity,depth=0,grade=0,maxStep=0,samples=0,length=0,flights=0
  for(const [index,r] of runs.entries()){
    const height=Math.abs(r.rise)
    if(height)flights++
    length+=r.length
    const pitch=height*r.count/(r.length-r.half*Math.abs(r.leave-r.enter))
    const limit=Math.min(maxGrade,f.maxGrade??Infinity)
    requireValue(height<=stepHeight+1e-6,id+' run '+index+' exceeds the player step height. Add treads or reduce the rise.',
      'WALKWAY_STEP',path+'/levels',height,stepHeight,'Add treads or reduce the rise.',{unit:'m',run:index})
    requireValue(pitch<=limit+1e-6,id+' run '+index+' is too steep on its short side. Lengthen the flight or open the bend.',
      'WALKWAY_GRADE',path,pitch,limit,'Lengthen the flight or open the bend.',{unit:'rise/run',run:index})
    maxStep=Math.max(height,maxStep)
    grade=Math.max(grade,pitch)
    for(let i=0;i<r.count;i++){
      const corners=deckCorners(r,i/r.count,(i+1)/r.count)
      const top=r.level+r.rise*i
      const soil=extent(grid,resolution,corners,(x,z)=>{
        const y=ground(x,z)
        if(river?.enabled!==false&&river){
          const water=(river.datum??0)-z*river.fall
          depth=Math.max(depth,water-y)
          if(top<=water)throw failure(id+' run '+index+' is below the water level at tread '+i,
            issue('WALKWAY_WATER',path,top,water,'Raise the deck above the highest water level.',
              {at:[x,z],unit:'m',run:index,tread:i}))
        }
        return y
      })
      const gap=top-soil.max
      if(gap<.009999)throw failure(id+' run '+index+' tread '+i+' needs '+Math.ceil((.01-gap)*1000)+
        ' mm more clearance. Raise the deck or lower the landing.',
        issue('WALKWAY_CONTACT',path,gap,.01,'Raise the deck or lower the landing.',{unit:'m',run:index,tread:i}))
      samples+=soil.samples
      minClearance=Math.min(gap,minClearance)
    }
  }
  const entries=[runs[0],runs.at(-1)].map((r,end)=>{
    const top=r.level+(end?r.rise*(r.count-1):0)
    let step=0
    traverse(grid,deckPoint(r,end,-radius),deckPoint(r,end,radius),(x,z)=>{
      step=Math.max(step,Math.abs(top-ground(x,z)))
    },resolution)
    requireValue(step<=stepHeight+1e-6,id+' '+(end?'last':'first')+' landing exceeds the player step height. Grade the approach or adjust the level.',
      'WALKWAY_LANDING',path,step,stepHeight,'Grade the approach or adjust the level.',{unit:'m',end:end?'last':'first'})
    return step
  })
  const guards=f.guards?{guardPosts:f.guards.posts.length,rails:f.guards.bodies.length*f.guard.rail.heights.length}:{}
  const drainage=f.boardGap?{boardGap:f.boardGap,joints:runs.reduce((n,r)=>n+(r.rise?0:r.count-1),0)}:{}
  return {id,boards,flights,length,grade,maxStep,entries,minClearance,depth,samples,freeWidth,...guards,...drainage}
}

export function checkPiles(id,piles,grid,ground,resolution=1){
  let minSeat=Infinity,exposed=0
  for(const [i,p] of piles.entries()){
    const bed=clearance(grid,resolution,ground,p.foot)
    const depth=bed.min-p.base
    if(bed.min<p.top)exposed++
    requireValue(depth>=.009999,id+' support '+i+' needs at least '+(Math.ceil(100*(p.top-bed.min+.01))/100)+
      ' m of timber to reach the ground','PILE_CONTACT','features/'+id+'/support',depth,.01,
      'Use longer timber or move the pile onto higher ground.',{unit:'m',support:i})
    minSeat=Math.min(depth,minSeat)
  }
  return {posts:piles.length,exposed,minSeat}
}
