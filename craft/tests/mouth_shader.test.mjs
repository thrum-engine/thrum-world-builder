import test from 'node:test'
import assert from 'node:assert/strict'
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
