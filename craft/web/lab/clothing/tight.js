// Clothes that lie on the skin and go wherever it goes, such as a sports set. They were stretched over the body when they were sewn, so there is nothing to
// simulate: what moves is the flesh, and it shows through them. Their elastic presses on it.

import {makeFabric} from './fabric.js'
import {makeUnder} from './under.js'

export async function wearTight(stage,own,set){
  const {T,squeeze,uniforms:shown,tier}=stage,file=await own.open(own.plain('outfit')??set.file)
  if(!file)throw new Error(`These clothes have not been made for ${stage.name} yet.`)
  const {head,arrays:A}=file,none=()=>{const t=new T.DataTexture(new Float32Array(4),1,1,T.RGBAFormat,T.FloatType);t.needsUpdate=true;return t},at=none()
  const fabric=makeFabric(T,{renderer:stage.renderer,side:1,tier,at,face:at,crease:null,looks:set.looks,names:Object.keys(head.fabrics)}),worn=makeUnder(stage,fabric,head,A,A.first)
  worn.mesh.visible=false;worn.mesh.castShadow=true
  const cost={page:0,worker:0,late:0}
  return {
    head,arrays:A,support:A.support,cost,base:worn,fabric,uniforms:fabric.uniforms,made:[],on:[],say:{},
    controls:[],
    show(){
      worn.mesh.visible=true
      shown.suit.value=0
      stage.shoulders?.(!!head.bares) // cut to leave the shoulders bare: then the straps of the underwear below are not there
      squeeze.data.set(worn.sink);squeeze.changed()
      const D=own.shade.array;D.fill(0);for(let v=0;v<worn.beside.length;v++)D[4*v+2]=worn.beside[v]
      own.shade.needsUpdate=true;own.shaded.value=0
    },
    step(){const t=performance.now();worn.follow();cost.page+=(performance.now()-t-cost.page)*.06},
    settled:async()=>{},
    dispose(){stage.shoulders?.(false);squeeze.data.fill(0);squeeze.changed();worn.dispose();fabric.dispose();at.dispose()}
  }
}
