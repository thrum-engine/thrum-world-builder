// Thrum rigid draws permit a uniform scale. Bake the longitudinal ratio
// into the member once per distinct float32 shape. Equal spans at either
// height or in different runs share their vertex buffers and materials.
import assert from 'node:assert/strict'

export function rigidProp({kind,cooked,asset}){
  if(kind!=='rail'&&kind!=='panel')return {key:asset,ratio:1,matrix:cooked}
  const [x,y,z,at]=cooked
  const ratio=Math.fround(Math.hypot(...x)/Math.hypot(...y))
  assert(Number.isFinite(ratio)&&ratio>0,'Invalid fitted span ratio')
  if(ratio===1)return {key:asset,ratio,matrix:cooked}
  const bits=Buffer.alloc(4)
  bits.writeFloatLE(ratio)
  return {key:asset+'-'+bits.toString('hex'),ratio,matrix:[x.map(v=>v/ratio),y,z,at]}
}

export function fitAttributes(attributes,ratio){
  if(ratio===1)return attributes
  const p=attributes.POSITION.slice(),n=attributes.NORMAL.slice()
  for(let i=0;i<p.length;i+=3){
    p[i]*=ratio
    // The normal follows the inverse transpose of the stretch.
    n[i]/=ratio
    const length=Math.hypot(n[i],n[i+1],n[i+2])
    if(length)for(let k=0;k<3;k++)n[i+k]/=length
  }
  return {...attributes,POSITION:p,NORMAL:n}
}
