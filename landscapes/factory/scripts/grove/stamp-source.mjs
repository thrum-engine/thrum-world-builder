import assert from 'node:assert/strict'
import {join} from 'node:path'
import {catalogFiles} from './components.mjs'
import {assembly,familySpec} from './recipe.mjs'
import {fileHash,sha,sourceIndex,tools} from './files.mjs'
import {dependencyHash} from './deps.mjs'
import {reviewAngles} from './outline.mjs'

export const stampKinds=['rock','windthrow']
export const stampRanges={rock:[8,23,68],windthrow:[6.5,18,46]}

export function checkStampCoverage({registry,continuity}){
  for(const [key,{levels,ranges}] of Object.entries(registry)){
    const changes=continuity[key]
    assert.equal(changes.length,levels.length-1)
    for(const [i,t] of changes.entries()){
      assert(t.level===i+1&&t.distance===ranges[i]&&!t.capped&&t.scored===reviewAngles.length&&
        t.minimum>=.95&&t.minimum<=t.mean&&t.mean<=1,key+' loses its silhouette at '+ranges[i]+' m')
    }
  }
}

export function stampSource(kind,variants){
  assert(stampKinds.includes(kind))
  const {inputs}=assembly(familySpec({kind,variants}))
  const stock=Object.fromEntries(Object.entries(sourceIndex(inputs)).map(([id,f])=>[id,f.sha256]))
  const files=[...catalogFiles([kind]),'stamp-maps.mjs','stamp-release.mjs','stamp-review.mjs',
    'prop-coverage.mjs','prop-studio.mjs','macro-inspect.mjs','macro-sheet.mjs'].map(file=>[file,fileHash(join(tools,file))])
  return {stock,generator:sha(JSON.stringify({kind,variants,stock,files,dependencyHash})).slice(0,24)}
}
