import {walk,collisionRule,keyForStem} from '../../scripts/world/habitat.mjs'
import {section} from '../../scripts/world/terrain.mjs'
import {deckSurface} from '../../scripts/world/deck.mjs'
export function navigation(lib){
  const {pages,scene}=lib
  const ground=deckSurface(lib.decks,lib.ground)
  const {world}=scene
  const player=scene.game?.player??{radius:.24,eyeHeight:1.65,walkMps:1.78,sprintMps:5}
  const {origin:[x0,z0],width,length}=world.grid
  const floor=(x,z)=>world.river.enabled===false?ground(x,z):Math.max(ground(x,z),(world.river.datum??0)-z*world.river.fall)
  const cleared=new Set(),stems=new Map(),fixed=[]
  function sync(){
    stems.clear();fixed.length=0
    const edited=scene.state&&cleared.has('cut/'+scene.state.id)
    if(edited){
      const {id,start,end,radius}=scene.state.log
      fixed.push({id,x:start[0],z:start[1],endX:end[0],endZ:end[1],radius})
    }
    for(const {meta} of pages.cells.values())for(const item of meta.solids){
      if(item.endX!==undefined){fixed.push(item);continue}
      const p=edited&&item.id===scene.state.id?{...item,radius:scene.state.radius}:item
      const margin=p.radius+player.radius+.01
      for(let i=Math.floor((p.x-margin)/4);i<=Math.floor((p.x+margin)/4);i++){
        for(let j=Math.floor((p.z-margin)/4);j<=Math.floor((p.z+margin)/4);j++){
          const key=keyForStem(i*4,j*4)
          if(!stems.has(key))stems.set(key,[])
          stems.get(key).push(p)
        }
      }
    }
  }
  lib.listeners.add(sync);sync()
  const walkable=collisionRule({...world.river,solids:fixed},ground,cleared,stems,player)
  const allowed=(x,z,a,b)=>x>=x0+1&&z>=z0+1&&x<=x0+width-1&&z<=z0+length-1&&
    pages.has(x-2,z-2)&&pages.has(x+2,z+2)&&walkable(x,z,a,b)
  const markPose=({x,z,height,yaw,pitch})=>[x,floor(x,z)+height,z,yaw,pitch]
  function roam(t,reverse=false){
    const {points,metres}=scene.roam
    const travel=reverse?metres-t*player.walkMps:t*player.walkMps
    function at(d){
      d=Math.max(0,Math.min(metres,d))
      // Binary search in an arc-length table. Interpolate only inside a
      // tested segment. Terrain and collisions play no role in the camera yaw.
      let a=0,b=points.length-1
      while(b-a>1){
        const m=(a+b)>>1
        if(points[m][2]<=d)a=m;else b=m
      }
      const [x,z,r]=points[a],[u,v,s]=points[b]
      const f=Math.min(1,(d-r)/(s-r))
      return [x+(u-x)*f,z+(v-z)*f]
    }
    const [x,z]=at(travel),sign=reverse?-1:1
    const [a,b]=at(travel-1.6*sign),[c,d]=at(travel+6*sign)
    const forward=Math.atan2(c-a,(b-d)*sign)*180/Math.PI
    const glance=(-scene.roam.side*sign)*(.32+.26*Math.cos(.32*t+.7))
    const yaw=(reverse?180:0)+forward*sign*.64+glance*76
    // Filter the eye over a stride, keeping the actual footpoint on the floor.
    const soft=(floor(...at(travel-.37))+2*floor(x,z)+floor(...at(travel+.37)))*.25
    return [x,soft+player.eyeHeight+.011*Math.sin(t*10.4),z,yaw,-7.3+4.4*Math.cos(t*.55)+1.4*Math.sin(t*.47)]
  }
  const follow=t=>{
    if(!scene.walk)return roam(t)
    const [a,b]=scene.walk,u=Math.max(0,Math.min(1,t/20)),z=a+(b-a)*u,x=section(world,z).path
    const forward=Math.atan2(section(world,z-2).path-x,2)*180/Math.PI
    const smooth=v=>v*v*(3-2*v)
    const turn=smooth(Math.max(0,(u-.5)*2)),sway=Math.sin(t*Math.PI*1.67)
    const offset=.019*sway
    return [x+offset,ground(x+offset,z)+player.eyeHeight+.014*Math.sin(t*Math.PI*3.34),z,forward*(1.-turn)-(scene.canopy==='fir'?43:53)*turn+.24*sway,-5.5+9.6*turn]
  }
  return {player,cleared,allowed,follow,roam,ground,floor,markPose,walk,sync}
}

