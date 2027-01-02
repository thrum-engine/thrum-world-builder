import test from 'node:test'
import assert from 'node:assert/strict'
import {Cave} from '../web/lab/mouth/cave.js'
import {firm} from '../web/lab/mouth/under.js'

// A fitted arch can sit on either side of the origin. Adjacent minus signs
// would be a decrement token in GLSL, even if the second sign belongs to a number.
for(const axis of [[.000033,.106031],[-.000086,.106098],[0,-.0000001],[-.15,-.02]]){
  test(`mouth reach compiles subtraction with arch centre ${axis}`,()=>{
    const model={axis,base:[1.46,1.44],stepY:.0005,heights:96,span:132,angles:176}
    const {pars,code}=firm(model,14)
    assert.doesNotMatch(pars+code('place'),/--\d/)
    for(const n of axis)assert.ok(pars.includes(n.toFixed(6)))
    assert.doesNotMatch(pars,/NaN|undefined|Infinity/)
  })
}

test('the wet lining blends into the resolved skin before the diffuse sum',()=>{
  const fragment=`#define SKIN_CLOTH vSkinCloth
#include <lights_fragment_end>
reflectedLight.indirectDiffuse=all*part;
vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;`
  const shader=Cave.lining(fragment,'finishLip();\n')
  const once=needle=>{
    const i=shader.indexOf(needle)
    assert.ok(i>=0,needle)
    assert.equal(shader.lastIndexOf(needle),i)
    return i
  }
  assert.equal(once('#define SKIN_CLOTH vSkinCloth'),0)
  const resolved=once('reflectedLight.indirectDiffuse=all*part;')
  const lining=once('#define MOUTH_AMOUNT smoothstep(')
  const final=once('finishLip();')
  const sum=once('vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;')
  assert.ok(resolved<lining&&lining<final&&final<sum)
  assert.ok(shader.includes(Cave.light))
  assert.throws(()=>Cave.lining('#include <lights_fragment_end>',''),/diffuse sum/)
})
