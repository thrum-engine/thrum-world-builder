// How finely to draw what belongs to an eye. Each mesh keeps a few versions of its triangles in one list, over the same vertices, each with the
// most pixels to a millimetre it is good for. The right one is picked just before it is drawn. Drawings that are not the picture itself, such as
// the skin's own gathering of soft light, take the coarsest.

import * as T from 'three'

const SHADE=5 // no shadow needs more than this many pixels to a millimetre
const P=new T.Vector3(),S=new T.Vector2()

export class Levels{
  constructor(camera,place){Object.assign(this,{camera,place,px:20,fixed:null,pixel:{value:.05}})} // place(v): where the eyes are in the world. fixed: a version for tests, or a function that gives one for a mesh's name
  // Pixels to a millimetre at the eyes, in the picture.
  measure(renderer){
    const c=this.camera,to=renderer.getRenderTarget(),high=to?to.height:renderer.getDrawingBufferSize(S).y
    this.px=high*.5*c.projectionMatrix.elements[5]/Math.max(.02,this.place(P).distanceTo(c.position))/1000
    this.pixel.value=1/Math.max(this.px,.01)
  }
  // levels: [first index, how many, most pixels to a millimetre], finest first.
  hang(mesh,levels,before=null){
    const pick=px=>{let k=levels.length-1;const f=typeof this.fixed==='function'?this.fixed(mesh.name):this.fixed;if(f!==null)k=Math.min(k,f);else while(k>0&&px>levels[k][2])k--;mesh.geometry.setDrawRange(levels[k][0],levels[k][1])}
    mesh.onBeforeRender=(renderer,scene,camera)=>{
      if(camera===this.camera)this.measure(renderer)
      pick(camera===this.camera?this.px:0)
      before?.(renderer,scene,camera)
    }
    mesh.onBeforeShadow=()=>pick(Math.min(this.px,SHADE))
    pick(this.px)
  }
}

// Several versions of a grid of vertices as one list of indices: rows and columns to keep, and what each is good for.
// The grid is stored row after row, `wide` vertices to a row. sheets: lists of rows that do not hang together.
export function grids(wide,list){
  const index=[],levels=[]
  for(const {sheets,columns,px} of list){
    const first=index.length
    for(const rows of sheets)for(let i=1;i<rows.length;i++)for(let k=1;k<columns.length;k++){
      const a=rows[i-1]*wide+columns[k-1],b=rows[i-1]*wide+columns[k],c=rows[i]*wide+columns[k-1],d=rows[i]*wide+columns[k]
      index.push(a,c,d,a,d,b)
    }
    levels.push([first,index.length-first,px])
  }
  return {index,levels}
}
export const every=(n,step)=>{const l=[];for(let i=0;i<n-1;i+=step)l.push(i);l.push(n-1);return l}
