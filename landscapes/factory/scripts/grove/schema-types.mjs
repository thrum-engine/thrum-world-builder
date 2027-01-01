// Shared vocabulary for strict Draft 7 authoring schemas.
const number={type:'number'},bool={type:'boolean'},integer={type:'integer'},text={type:'string',minLength:1}
const positive={...number,exclusiveMinimum:0},natural={...integer,minimum:0},count={...integer,minimum:1}
const nonnegative={...number,minimum:0},range=(minimum,maximum)=>({type:'number',minimum,maximum})
const id={...text,pattern:'^[a-z][a-z0-9-]{0,62}$'},longId={...text,pattern:'^[a-z][a-z0-9-]{1,63}$'}
const hash={...text,pattern:'^[a-f0-9]{64}$'}
const map=(values,keys=id)=>({type:'object',propertyNames:keys,additionalProperties:values})
const list=(items,minItems=0)=>({type:'array',items,minItems})
const tuple=(n,s=number)=>({...list(s,n),maxItems:n})
const record=(...items)=>({type:'array',items,minItems:items.length,maxItems:items.length})
const oneOf=(...choices)=>({oneOf:choices})
const maybe=s=>oneOf(s,{type:'null'})
const object=(properties={},required=[],additionalProperties=false)=>({type:'object',properties,required,additionalProperties})
const fields=(...names)=>object(Object.fromEntries(names.map(k=>[k,{}])),names,true)
const either=(a,b)=>oneOf(fields(a),fields(b))
const sample=(title,schema,...examples)=>({$schema:'http://json-schema.org/draft-07/schema#',title,...schema,examples})
const choice=(...values)=>({enum:values})
const meters={...tuple(2),description:'[x, z] in metres, north toward negative z.'}
const points=list(meters,2)

export {
  number,bool,integer,text,positive,natural,count,nonnegative,range,
  id,longId,hash,map,list,tuple,record,oneOf,maybe,object,fields,either,sample,choice,meters,points
}
