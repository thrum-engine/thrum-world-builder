// The mouth's working set depends on the shape of the dental cast.
// Join photographed offsets on the persistent body vertex number.
export function applyLipShape(data,shift,warn=console.warn){
  const {vertex,about}=data,shape=data.portrait?.shape
  if(!shape)return 0
  const stale=()=>{
    warn('The photographed lips do not match this mesh. Run mouth_shape for '+about.character+'.')
    return 0
  }
  const {count,unit}=shape
  if(!Number.isInteger(count)||count<=0||!Number.isFinite(unit)||unit<=0)return stale()
  if(shape.vertex===undefined){
    if(count!==vertex.length)return stale()
  }else if(shape.body!==about.vertices||shape.character!==about.character||
           !Array.isArray(shape.vertex)||shape.vertex.length!==count)return stale()
  const src=shape.vertex??vertex
  if(new Set(src).size!==count||src.some(v=>!Number.isInteger(v)||v<0||v>=about.vertices))return stale()
  let bytes
  try{bytes=Uint8Array.from(atob(shape.move),c=>c.charCodeAt(0))}
  catch{return stale()}
  if(bytes.length!==6*count||shift.length<4*about.vertices)return stale()
  const moves=new DataView(bytes.buffer),active=new Set(vertex)
  let used=0
  for(let i=0;i<count;i++){
    const v=src[i]
    if(!active.has(v))continue
    for(let k=0;k<3;k++)shift[4*v+k]+=moves.getInt16(6*i+2*k,true)*unit
    used++
  }
  return used||stale()
}
