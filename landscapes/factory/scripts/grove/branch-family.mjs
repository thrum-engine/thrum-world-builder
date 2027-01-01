// Named forms are plain data. Resolve sparse game overrides against a stock
// habit before any random draws. A detail change must never reseed a tree.
import assert from 'node:assert/strict'
import {random} from './math.mjs'

export function familyForm(spec,variant,stock,controls,limits){
  const form=spec.forms[variant]
  assert(form&&typeof form==='object'&&!Array.isArray(form),'Missing '+spec.id+' form '+variant)
  const role=form.role??stock[variant]?.role
  const preset=stock.find(f=>f.role===role)
  assert(preset,'Unknown '+spec.id+' form '+role+' (choose '+stock.map(f=>f.role).join(', ')+')')
  const family=spec.family??{}
  assert(typeof family==='object'&&!Array.isArray(family),'Expected '+spec.id+' family settings')
  for(const name of Object.keys(family))
    assert(Object.hasOwn(controls,name)||name==='seed','Unknown '+spec.id+' family control '+name)
  for(const name of Object.keys(form))
    assert(Object.hasOwn(limits,name)||name==='role'||name==='seed','Unknown '+spec.id+' form control '+name)
  const resolved={...controls,...preset,...family,...form}
  for(const [name,[low,high,integer]] of Object.entries(limits)){
    const value=resolved[name]
    if(value===undefined&&Object.hasOwn(controls,name)&&controls[name]===undefined)continue
    assert(Number.isFinite(value)&&(!integer||Number.isSafeInteger(value))&&value>=low&&value<=high,
      spec.id+' '+role+' needs '+name+' from '+low+' to '+high)
  }
  // Supplying a member seed makes its identity independent of slot or order.
  for(const seed of [family.seed,form.seed])if(seed!==undefined)
    assert(Number.isSafeInteger(seed)||typeof seed==='string'&&seed.trim(),'Choose a string or integer family seed')
  const seed=JSON.stringify([family.seed??spec.id,role,form.seed??variant])
  return {...resolved,seed,stream:(...keys)=>random(seed,...keys)}
}

// Bound the extra sag of an edge across the widest ring. Keep more
// sides on a thick or short tree than on a thin shaft of the same age.
export function ringSides(sides,radius,allowance,trunk=false){
  const min=trunk?Math.max(5,sides-3):Math.max(3,sides-2)
  const edge=Math.cos(Math.PI/sides)
  let steps=sides
  while(steps>min&&(edge-Math.cos(Math.PI/(steps-1)))*radius<=allowance)steps--
  return steps
}
