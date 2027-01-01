// Validate against exactly the option schema sent to the agent. Use the same
// pinned Ajv as the destination world compiler, with no request-supplied code.
import {createRequire} from 'node:module'
import {readFileSync} from 'node:fs'
const require=createRequire(process.cwd()+'/package.json')
const Ajv=require('ajv')
const [schema, options]=JSON.parse(readFileSync(0,'utf8'))
const ajv=new Ajv({strict:true,ownProperties:true,allErrors:true})
const validate=ajv.compile(schema)
if(!validate(options)){
  const errors=validate.errors.slice(0,6).map(({instancePath,message,params})=>
    'options'+instancePath+' '+message+' '+JSON.stringify(params))
  process.stderr.write(errors.join('\n'))
  process.exitCode=2
}
