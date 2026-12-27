import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {json} from './files.mjs'
import {terrainAccess} from './read.mjs'
import {cellKey} from './pages.mjs'
import {stitched} from '../../viewers/grove/tiles.js'

// Check the complete three-sample overlap, including corner halos and
// diagonal neighbours, in unpacked F32 and byte values. A matching seam
// vertex alone would leave a visible line in slope shading.
export function boundaries(area,world,layout){
  const {page}=terrainAccess(area,world,layout)
  let pairs=0,samples=0
  for(let i=0;i<layout.columns;i++)for(let j=0;j<layout.rows;j++){
    const a=page(cellKey(i,j)),{nx:w,nz:h}=a.meta
    for(const dir of [0,1]){
      const key=cellKey(i+1-dir,j+dir)
      if(!layout.index[key])continue
      const b=page(key)
      pairs++
      for(let u=0;u<(dir?w:h);u++)for(let v=0;v<3;v++){
        const s=dir?(h-3+v)*w+u:u*w+w-3+v,t=dir?v*w+u:u*b.meta.nx+v
        if(a.heights[s]!==b.heights[t]||a.surface[s*4]!==b.surface[t*4]||
          a.surface[s*4+1]!==b.surface[t*4+1]||a.surface[s*4+2]!==b.surface[t*4+2]||
          a.surface[s*4+3]!==b.surface[t*4+3]){
          const A=[a.heights[s],...a.surface.slice(s*4,s*4+4)],B=[b.heights[t],...b.surface.slice(t*4,t*4+4)]
          throw Error('Seam '+a.meta.key+' ↔ '+key+' at '+[u,v]+' '+JSON.stringify({A,B}))
        }
        samples++
      }
    }
  }
  return {pairs,samples}
}

export function stitching(){
  let cases=0,triangles=0
  for(const ratio of [2,4,8])for(const stride of [1,2,4,8]){
    if(stride>ratio)continue
    for(const size of [[1,1],[2,3],[7,4]])for(let sides=0;sides<16;sides++){
      const W=size[0]*ratio,H=size[1]*ratio,w=W+1,h=H+1
      const tri=stitched(w,h,stride,ratio,sides)
      const desc=()=>JSON.stringify({w,h,stride,ratio,sides})
      const seen=new Set(),edge=(a,b)=>{
        const id=a*w*h+b,reverse=b*w*h+a
        if(seen.delete(reverse))return
        if(seen.has(id))throw Error('Repeated directed edge '+desc())
        seen.add(id)
      }
      let area=0
      for(let i=0;i<tri.length;i+=3){
        const a=tri[i],b=tri[i+1],c=tri[i+2]
        const x=a%w,z=Math.floor(a/w)
        const d=(Math.floor(b/w)-z)*(c%w-x)-(Math.floor(c/w)-z)*(b%w-x)
        if(d<=0||Math.max(a,b,c)>=w*h)throw Error('Folded terrain '+desc()+' '+[a,b,c])
        area+=d
        edge(a,b);edge(b,c);edge(c,a)
      }
      assert.equal(area,2*W*H,desc())
      for(let i=0;i<4;i++){
        const width=sides&(1<<i)?ratio:1
        const at=[s=>s*w,s=>(H-s)*w+W,s=>W-s,s=>H*w+s][i]
        for(let k=0;k<(i<2?H:W);k+=width)edge(at(k+width),at(k))
      }
      assert.equal(seen.size,0,'Interior crack or unmatched border '+desc())
      cases++
      triangles+=tri.length/3
    }
  }
  return {cases,triangles}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  console.log(stitching())
  const [out,...ids]=process.argv.slice(2)
  for(const id of ids){
    const src=json(join(out,id+'.json')),scene=json(join(out,src.site,'scene.json'))
    console.log(id,boundaries(join(out,src.area),scene.world,scene.layout))
  }
}
