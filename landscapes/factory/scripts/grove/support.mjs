import assert from 'node:assert/strict'
import {Matrix4} from 'three'
import {traverse} from './path-profile.mjs'

// Extrema of a plane over triangular ground occur at a rectangle corner,
// a grid vertex in the rectangle or an edge crossing (including diagonals).
// The orientation is given by the unit vector u,v. The reference elevation
// may vary linearly along the rectangle's long axis.
export function clearance(grid,resolution,ground,{x,z,u,v,half,width,level=0,grade=0}){
  const corners=[[-half,-width],[half,-width],[half,width],[-half,width]]
    .map(([a,b])=>[x+a*u-b*v,z+a*v+b*u])
  return extent(grid,resolution,corners,(a,b)=>ground(a,b)-(level+((a-x)*u+(b-z)*v)*grade))
}

// Check every extremum on the delivered triangulation independently of
// the grading algorithm. A corner-only check misses crossings at the edge
// and any later displacement on the interior of a refined page.
export function measurePads(footprints,grid,survey,ground=survey,resolution=1){
  return footprints.filter(f=>['pad','terrace','plaza'].includes(f.kind)).map(f=>{
    const [x,z]=f.center,level=f.elevation??survey(x,z)
    const {min,max,samples}=clearance(grid,resolution,ground,{x,z,u:f.cos,v:f.sin,
      half:f.size[0]/2,width:f.size[1]/2,level})
    return {id:f.id,level,areaM2:f.size[0]*f.size[1],samples,maxError:Math.max(Math.abs(min),Math.abs(max))}
  })
}

// Counterclockwise in mathematical XZ coordinates. Includes a skew
// quadrilateral where two runs of a boardwalk turn at a common mitre.
export function extent(grid,resolution,corners,value){
  const [ox,oz]=grid.origin
  const xs=corners.map(p=>p[0]),zs=corners.map(p=>p[1])
  const i0=Math.ceil((Math.min(...xs)-ox)*resolution),i1=Math.floor((Math.max(...xs)-ox)*resolution)
  const j0=Math.ceil((Math.min(...zs)-oz)*resolution),j1=Math.floor((Math.max(...zs)-oz)*resolution)
  const state={min:Infinity,max:-Infinity,samples:0}
  function visit(a,b){
    const d=value(a,b)
    if(d<state.min)state.min=d
    if(d>state.max)state.max=d
    state.samples++
  }
  for(let i=0;i<4;i++)traverse(grid,corners[i],corners[(i+1)%4],visit,resolution)
  for(let j=j0;j<=j1;j++)for(let i=i0;i<=i1;i++){
    const a=ox+i/resolution,b=oz+j/resolution
    if(corners.every(([x,z],k)=>{
      const [u,v]=corners[(k+1)%4]
      return (u-x)*(b-z)>=(v-z)*(a-x)-1e-8
    }))visit(a,b)
  }
  assert(Number.isFinite(state.max)&&Number.isFinite(state.min),'Invalid support surface')
  return state
}

function columns(matrix){
  return [0,4,8,12].map(i=>matrix.elements.slice(i,i+4))
}

// The importer has centred each model on its lowest vertices. Rails use
// the centre of the complete section instead, even with asymmetric bevels.
export function measure(model){
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
  let baseX=0,baseZ=0,radius=0
  for(const {attributes:{POSITION:p},indices} of model.geometry)for(const i of new Set(indices)){
    const x=p[3*i],y=p[3*i+1],z=p[3*i+2]
    radius=Math.max(radius,Math.hypot(x,z))
    if(y<=.0001){
      baseX=Math.max(baseX,Math.abs(x))
      baseZ=Math.max(baseZ,Math.abs(z))
    }
    for(let j=0;j<3;j++){
      lo[j]=Math.min(lo[j],p[3*i+j])
      hi[j]=Math.max(hi[j],p[3*i+j])
    }
  }
  return {radius,baseX,baseZ,size:hi.map((n,i)=>n-lo[i]),centre:hi.map((n,i)=>(n+lo[i])/2)}
}
export function modules(keys,models){
  const series=Array.isArray(keys)?keys:[keys]
  const parts=new Map()
  for(const key of series)if(!parts.has(key)){
    const model=models.get(key)
    parts.set(key,{key,model,shape:measure(model)})
  }
  return i=>parts.get(series[i%series.length])
}
export function pose(id,asset,model,transform){
  const cooked=columns(transform)
  const [x,y,z]=model.pivot
  const matrix=columns(transform.multiply(new Matrix4().makeTranslation(-x,-y,-z)))
  return {id,asset,cooked,matrix,at:cooked[3].slice(0,3)}
}
