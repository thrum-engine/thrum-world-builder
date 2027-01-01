import test from 'node:test'
import assert from 'node:assert/strict'
import {crownTint,incisors} from '../web/lab/mouth/enamel.js'

test('each arch takes its own film reading, including after changing cast',()=>{
  const bare=[.6,.5,.4],above=[.53,.39,.33],below=[.54,.48,.41]
  const cast={enamel:bare,enamel_chart:{},enamel_film:above,enamel_lower_film:below}
  assert.deepEqual(incisors(cast),[above,below])
  delete cast.enamel_lower_film
  assert.deepEqual(incisors(cast),[above,above])
  assert.deepEqual(incisors(cast,{enamel:below}),[below,below])
  delete cast.enamel_film
  assert.deepEqual(incisors(cast),[bare,bare])
  const legacy=bare.map((v,i)=>v*[.7,.61,.55][i])
  assert.deepEqual(incisors({enamel:bare}),[legacy,legacy])
})

test('FDI numbers address colours in the measured cast only',()=>{
  const tone=Uint8Array.of(255,60,98,11,220,16,96,23,255,41,71,26,0,222,10,0)
  const about={enamel:[.5,.4,.25]}
  assert.deepEqual(Array.from(crownTint(tone,about)),new Array(12).fill(0))
  about.enamel_chart={11:about.enamel,23:[.75,.4,.5]}
  assert.deepEqual(Array.from(crownTint(tone,about)),[1,1,1,1.5,1,2,1,1,1,1,1,1])
})
