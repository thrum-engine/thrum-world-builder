import assert from 'node:assert/strict'
import Ajv from 'ajv'
import {productionSchema} from './schema.mjs'
import {castSchema} from './cast-schema.mjs'

const ajv = new Ajv({strict:true, ownProperties:true, allErrors:true})

function validator(path,schema) {
  const valid=ajv.compile(schema)
  return settings=>{
    if(valid(settings))return
    const messages=valid.errors.map(e=>path+e.instancePath+' '+e.message+
      (e.params.additionalProperty?' "'+e.params.additionalProperty+'"':''))
    assert.fail(messages.slice(0,12).join('\n'))
  }
}

export const validateProduction=validator('world/production.json',productionSchema)
export const validateCast=validator('world/cast.json',castSchema)
