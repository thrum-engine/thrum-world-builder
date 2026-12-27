// Imported generators share their registries. A CLI may be embedded in a
// long-running editor or build two games concurrently in the same process.
// Each game must see its own species, including across asynchronous bakes.
import {AsyncLocalStorage} from 'node:async_hooks'

const active=new AsyncLocalStorage(),tables=[]
const current=stock=>active.getStore()?.get(stock)??stock

export function registry(stock){
  tables.push(stock)
  return new Proxy(stock,{
    get:(t,k)=>current(t)[k],
    has:(t,k)=>k in current(t),
    ownKeys:t=>Reflect.ownKeys(current(t)),
    getOwnPropertyDescriptor:(t,k)=>Object.getOwnPropertyDescriptor(current(t),k),
    set:(t,k,v)=>Reflect.set(current(t),k,v),
    deleteProperty:(t,k)=>Reflect.deleteProperty(current(t),k)
  })
}

export function scoped(run){
  return active.run(new Map(tables.map(t=>[t,{...t}])),run)
}
