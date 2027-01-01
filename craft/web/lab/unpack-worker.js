// Unpacks a character away from the page's own thread, hands it over, and then prepares what touch and water will ask for.
import {Surface} from './surface.js'
import {inflate,openShared,unpack} from './unpack.js'

const known=new Map()
onmessage=async({data:{turn,info,bin,common,name}})=>{
  try{
    if(common&&!known.has(name))known.set(name,openShared(common.info,await inflate(common.bin)))
    const shared=known.get(name),extra={},glb=unpack(info,await inflate(bin),shared,extra),skin=body(info.gltf,glb)
    postMessage({turn,glb,give:shared?.GIVE??null,...extra},[glb,...Object.values(extra.suit??{}).map(a=>a.buffer)])
    const s=new Surface(skin)
    s.shapes=skin.shapes
    const tables=s.prepare()
    postMessage({turn,tables},Object.values(tables).filter(ArrayBuffer.isView).map(a=>a.buffer))
  }catch(e){postMessage({turn,error:String(e?.message??e)})}
}

// Copies of the body's arrays, because the file itself is about to be given away.
function body(doc,glb){
  const p=doc.meshes.find(m=>m.name==='Body').primitives[0],A=p.attributes,base=glb.byteLength-doc.buffers[0].byteLength,KIND={5121:Uint8Array,5125:Uint32Array,5126:Float32Array},WIDE={SCALAR:1,VEC2:2,VEC3:3,VEC4:4}
  const get=i=>{const a=doc.accessors[i];return new KIND[a.componentType](glb,base+doc.bufferViews[a.bufferView].byteOffset,a.count*WIDE[a.type]).slice()}
  return {position:get(A.POSITION),normal:new Float32Array(0),uv:new Float32Array(0),index:get(p.indices),skinIndex:get(A.JOINTS_0),skinWeight:get(A.WEIGHTS_0),shapes:(p.targets??[]).map(t=>get(t.POSITION))}
}
