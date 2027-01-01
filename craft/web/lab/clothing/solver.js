// The cloth solver (cloth.rs) with names for its buffers. Runs the same in Node and in the browser.

import {inflate} from '../unpack.js'

// name: [number, floats or whole numbers, words an entry]
const ROOMS={
  knobs:[0,'f',1],joints:[1,'f',1],skinRest:[2,'f',4],skinBone:[3,'u',4],skinWeight:[4,'f',4],skinRing:[5,'u',8],skinFace:[6,'u',4],skinMask:[7,'u',1],
  skinSoft:[8,'f',1],skinArea:[9,'f',1],skinMoved:[10,'f',4],skinAt:[11,'f',4],skinFaces:[12,'f',4],skinLoad:[13,'f',4],patch:[14,'u',1],skinSlim:[15,'f',4],
  at:[20,'f',4],speed:[21,'f',4],light:[22,'f',1],wet:[23,'f',1],tag:[24,'u',1],tri:[25,'u',12],fold:[26,'u',12],far:[27,'u',4],stitch:[28,'u',4],
  touch:[29,'u',4],layer:[30,'u',4],clothRing:[31,'u',8],limb:[32,'f',8],grab:[33,'f',4],air:[34,'f',4],faces:[35,'f',4],heft:[36,'f',1],rim:[37,'u',1],pressed:[38,'f',1],taut:[39,'u',16],weigh:[40,'f',1],clothBone:[41,'u',4],clothWeight:[42,'f',4],ownAt:[43,'f',4],ownFaces:[44,'f',4],touchRing:[45,'u',8],grip:[46,'f',1],skinBroad:[47,'f',4],clothDeep:[48,'f',1],veil:[49,'f',1],joints0:[50,'f',1],crease:[51,'f',4],hems:[52,'f',2],strut:[53,'u',4],pin:[54,'u',8],legs:[55,'f',8],web:[56,'u',2],
}
const KNOBS={pace:0,gravity:1,drag:2,rub:3,airPush:4,sew:5,thin:6,cling:7,grabX:8,grabY:9,grabZ:10,grabSoft:11,airX:12,airY:13,airZ:14,airGap:15,airNx:16,airNy:17,airNz:18,calm:19,
  dentRate:20,swell:21,floor:22,topSpeed:23,soak:24,layerRub:25,firm:26,walk:27,meetX:28,meetZ:29,pushX:30,pushZ:31,seat:32,seatFront:33,seatX:34,seatWide:35,seatDeep:36,seatYaw:37}
export const USUAL={pace:10,gravity:9.81,drag:.6,rub:1,airPush:.9,sew:0,thin:0,cling:260,grabSoft:.02,calm:1,dentRate:.22,swell:1.2,floor:0,topSpeed:9,soak:.35,layerRub:.35,firm:3150}

export class Solver{
  static async load(bytes){return new Solver((await WebAssembly.instantiate(bytes,{})).instance.exports)}

  constructor(raw){
    this.raw=raw
    this.held={}
    this.views={}
    this.make('knobs',48)
    this.set(USUAL)
  }

  // Clear room for `count` entries, or fill it from an array of the right kind.
  make(name,what){
    const [id,kind,words]=ROOMS[name],data=typeof what==='number'?null:what
    const count=data?data.length/words:what
    if(!Number.isInteger(count))throw new Error(`${name} needs ${words} words an entry`)
    this.held[name]={at:this.raw.room(id,count),length:count*words,kind}
    const view=this[name]
    // Tables mix whole numbers and floats, so copy bytes, not values.
    if(data)new Uint8Array(view.buffer,view.byteOffset,view.byteLength).set(new Uint8Array(data.buffer,data.byteOffset,data.byteLength))
    return view
  }

  view(name){
    const h=this.held[name]
    if(!h)return null
    const v=this.views[name]
    // Growing the memory detaches every view.
    if(v&&v.buffer===this.raw.memory.buffer&&v.byteOffset===h.at&&v.length===h.length)return v
    return this.views[name]=new(h.kind==='f'?Float32Array:Uint32Array)(this.raw.memory.buffer,h.at,h.length)
  }

  set(knobs){for(const [k,v] of Object.entries(knobs)){if(!(k in KNOBS))throw new Error(`No knob ${k}`);this.knobs[KNOBS[k]]=v}}
  get(knob){return this.knobs[KNOBS[knob]]}

  ready(){this.raw.ready()}
  pose(fresh=false){this.raw.pose(+fresh)}
  walk(most=3){this.raw.walk(most)}
  frame(dt){this.raw.frame(dt)}
  face(){this.raw.face()}
  dress(){this.raw.dress()}
  undress(){this.raw.undress()}
  hide(dt){this.raw.veil(dt)}
  rest(){this.raw.rest()}
  home(){return new Float32Array(this.raw.memory.buffer,this.raw.home(),this.held.ownAt.length)}
  dents(which){const n=this.held.skinRest.length/4;return new Float32Array(this.raw.memory.buffer,which==='wide'?this.raw.swollen():this.raw.dented(),n)}
}
for(const name of Object.keys(ROOMS))Object.defineProperty(Solver.prototype,name,{get(){return this.view(name)}})

const FORMAT=5 // as in thrum_pipeline/sculpt/joint/clothing/pack.py

// Clothes as fetched or read, laid out for `unpack`. The file holds each table one column after the other, partly as steps from the entry before, lowest bytes first, and zipped.
export async function loosen(head,file){
  if(head.format!==FORMAT)throw new Error('These clothes were packed for another version of the page. Sew them once more.')
  const bytes=await inflate(new Uint8Array(file)),out=new ArrayBuffer(head.bytes)
  if(Array.from(bytes.subarray(0,8),b=>b.toString(16).padStart(2,'0')).join('')!==head.stamp)throw new Error('The clothes were sewn again while the page was opening. Load it once more.')
  let from=8
  for(const {type,offset,count:N,wide,steps} of Object.values(head.arrays)){
    const size=+type[1],n=N/wide,to=new({4:Uint32Array,2:Uint16Array,1:Uint8Array})[size](out,offset,N)
    for(let c=0;c<wide;c++)for(let i=0,o=from+c*n,last=0;i<n;i++,o++){
      let z=bytes[o]
      if(size>1)z|=bytes[o+N]<<8
      if(size>2)z|=bytes[o+2*N]<<16|bytes[o+3*N]<<24
      if(steps)z=last=last+(z>>>1^-(z&1))|0
      to[i*wide+c]=z
    }
    from+=N*size
  }
  if(from!==bytes.length)throw new Error('Part of the clothes is missing.')
  return out
}

// One JSON head and one lump of bytes: named tables.
export function unpack(head,buffer){
  const out={}
  for(const [k,a] of Object.entries(head.arrays))out[k]=new({f4:Float32Array,u4:Uint32Array,u2:Uint16Array,u1:Uint8Array})[a.type](buffer,a.offset,a.count)
  return out
}
