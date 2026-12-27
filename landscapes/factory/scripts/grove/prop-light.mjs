// KHR_lights_punctual point sources. A mesh can be pitched, stretched
// along a span or cut on a mitre. Only the position follows the fit.
// The light's range stays in metres and its intensity in candela.
import assert from 'node:assert/strict'

export const punctual='KHR_lights_punctual'

export function readPoint(node){
  assert(node.isPointLight,'Use point lights on a game prop. Set the sun in the game lighting.')
  const {distance:range,intensity}=node,color=node.color.toArray()
  assert(Number.isFinite(range)&&range>0&&range<=128,'Give each point light a finite range in (0, 128] metres')
  assert(Number.isFinite(intensity)&&intensity>=0&&color.every(c=>c>=0&&c<=1&&c*intensity<=10000),
    'Use a linear light colour in [0, 1] and up to 10000 candela per channel')
  const position=node.matrixWorld.elements.slice(12,15)
  assert(position.every(Number.isFinite),'Invalid point-light transform')
  return {position,color,intensity,range}
}

// Attach to the last placed mesh. A copy of the prop gets its own light
// nodes under the same transform, sharing photometry across all copies.
export function attachPoints(doc,lights){
  if(!lights?.length)return
  const g=doc.g,parent=g.nodes.at(-1)
  assert(parent?.mesh!==undefined,'Place the mesh before attaching lights')
  g.extensionsUsed??=[]
  if(!g.extensionsUsed.includes(punctual))g.extensionsUsed.push(punctual)
  g.extensions??={}
  const library=g.extensions[punctual]??={lights:[]}
  const ids=doc.pointDefinitions??=new Map()
  const children=parent.children??=[]
  for(const {position,color,intensity,range} of lights){
    const key=JSON.stringify([color,intensity,range])
    if(!ids.has(key))ids.set(key,library.lights.push({type:'point',color,intensity,range})-1)
    const extensions={[punctual]:{light:ids.get(key)}}
    children.push(g.nodes.push({translation:position,extensions})-1)
  }
}

export function fittedPoints(lights,cooked){
  if(!lights?.length)return []
  const [a,b,c,t]=cooked
  return lights.map(({position:[x,y,z],color,intensity,range})=>{
    const position=[0,1,2].map(i=>t[i]+x*a[i]+y*b[i]+z*c[i])
    assert(position.every(v=>Number.isFinite(Math.fround(v))),'Invalid fitted point-light position')
    return {position,color,intensity,range}
  })
}
