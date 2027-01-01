// A visit is just a trace of a player's controls, with named inspection stops.
// It is portable between Metal and Chrome. No arbitrary MCP requests or edits.
import {bool,count,id,list,map,natural,object,range,sample,text,tuple} from '../schema-types.mjs'

import {meterSchema} from './frame-review.mjs'

const key={...text,pattern:'^[A-Za-z0-9_]+$',maxLength:48}
const stroke=object({
  key:{...list(key,1),maxItems:8,uniqueItems:true}, pad:{...list(key,1),maxItems:8,uniqueItems:true},
  left_stick:tuple(2,range(-1,1)),right_stick:tuple(2,range(-1,1)),
  ticks:{...count,maximum:3600},
  // Shorter render intervals let motion, weather and exposure history build
  // between the named frames, while keeping only the requested evidence.
  renderEvery:{...count,maximum:120}
},['ticks'])
const frame=object({id,title:{...text,maxLength:88},
  play:{...list(stroke),maxItems:64},
  meter:meterSchema,points:{...list(tuple(2,range(0,1))),maxItems:16}
},['id','title'])
const scene=object({
  scene:{...text,pattern:'^[a-zA-Z][a-zA-Z0-9_]*(::[a-zA-Z][a-zA-Z0-9_]*)*$'},
  costs:bool,resources:{...list(key),maxItems:12,uniqueItems:true},
  frames:{...list(frame,1),maxItems:48}
},['scene','frames'])
export const visitsSchema=sample('Replayable public Thrum SDK review',
  object({schema:{const:1},
    size:tuple(2,{...natural,minimum:240,maximum:4096}),visits:map(scene)
  },['schema','visits']),
  {schema:1,visits:{walk:{scene:'Reach',frames:[
    {id:'start',title:'Approach',points:[[.52,.62]]},
    {id:'landing',title:'At the landing',play:[{key:['W'],ticks:90}]}
  ]}}})
