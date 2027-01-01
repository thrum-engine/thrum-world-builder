// flesh.rs with names for its tables, and the files thrum_pipeline/sculpt/joint/softbody writes. The same in Node, on the page and in a worker.

export const FORM=5 // of the files. Counts up here and in write.py whenever the tables change
export const reads=form=>form>=2&&form<=FORM // 2 only lacks the tendons, 3 the shoulder blades, 4 how the flesh hangs

// name: [number, f float / u whole / i signed, numbers an entry]
const ROOMS={knobs:[0,'f',1],turn:[1,'f',4],root:[2,'f',4],feet:[3,'f',4],pivot:[4,'f',4],parent:[5,'i',1],limb:[6,'u',20],rest:[7,'f',4],bind_start:[8,'u',1],bind_joint:[9,'u',1],bind_weight:[10,'f',1],
  shape_start:[11,'u',1],shape_point:[12,'u',1],shape_move:[13,'f',1],amount:[14,'f',1],driver:[15,'u',16],driver_data:[16,'f',1],flesh:[20,'f',8],quad:[21,'u',4],muscle:[22,'f',4],work:[23,'f',1],
  load:[24,'f',4],push:[25,'f',1],grip:[26,'f',1],hand:[27,'f',12],along:[28,'f',4],goal:[30,'f',4],point:[31,'f',4],speed:[32,'f',4],spin:[33,'f',4],normal:[34,'f',4],feel:[35,'f',4],soft:[36,'f',1],
  joint:[37,'f',8],place:[38,'f',4],shift:[39,'f',4],report:[40,'f',1],carry:[41,'f',4],face:[42,'f',4],bends:[43,'u',1],stiff:[44,'u',1],moves:[45,'f',4],dents:[46,'f',4],swell:[47,'f',4],part:[48,'u',1],blade:[49,'u',16],blade_point:[50,'u',1],blade_high:[51,'f',1],hang:[52,'f',4],held:[53,'f',1],bench:[54,'f',4],borne:[55,'f',4]}
const KNOBS=['gravity','shapes','roll','live','sweeps','rate','skin','tense','keep','floor','collar','reach','plain','shear','least','meet','loud']
export const USUAL={gravity:9.81,shapes:1,roll:1,live:1,sweeps:2,rate:120,skin:220,tense:12,keep:1,floor:-1000,collar:1,reach:.014,plain:0,shear:1,least:0,meet:1,loud:1}
const BOARDS=2,PARTS=16 // how many things a body may rest on at a time; the parts of a body, from 1 (play.js)
export const ENDS=['LeftFoot','RightFoot','Head','LeftHand','RightHand'] // what stays where the clip has it: rows of `feet`
const KIND={f4:Float32Array,u4:Uint32Array,i4:Int32Array,u2:Uint16Array,i2:Int16Array,u1:Uint8Array},MADE_BY_READY=['face','bends','stiff','moves','dents']

const zipped=b=>b[0]===0x1f&&b[1]===0x8b
/// A file as it comes from the server, unzipped.
export async function loosen(buffer){
  if(!zipped(new Uint8Array(buffer,0,2)))return buffer
  return new Response(new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
}
/// The tables of a file. In Node the buffer may still be zipped; elsewhere `loosen` comes first.
export function unpack(head,buffer){
  if(!reads(head.version))throw new Error(`The soft body of ${head.name??'this character'} was built by ${head.version<FORM?'an older':'a newer'} version. Build it once more, or load the page again.`)
  let bytes=new Uint8Array(buffer)
  if(zipped(bytes))bytes=new Uint8Array(globalThis.process.getBuiltinModule('node:zlib').gunzipSync(bytes))
  const out={}
  for(const [name,{type,count:n,at,columns}] of Object.entries(head.tables)){
    const Kind=KIND[type]
    if(!columns){out[name]=new Kind(bytes.slice(at,at+n*Kind.BYTES_PER_ELEMENT).buffer);continue}
    const wide=columns.length,a=out[name]=new Kind(n*wide)
    columns.forEach(([from,planes,delta,step],c)=>{
      for(let i=0,o=c,last=0;i<n;i++,o+=wide){
        let z=bytes[from+i]
        for(let p=1,f=256;p<planes;p++,f*=256)z+=bytes[from+p*n+i]*f
        z=z%2?-(z+1)/2:z/2
        a[o]=(delta?last+=z:z)*step
      }
    })
  }
  return out
}
/// Rows of three made into rows of four.
export const four=a=>{const n=a.length/3,o=new Float32Array(4*n);for(let i=0;i<n;i++){o[4*i]=a[3*i];o[4*i+1]=a[3*i+1];o[4*i+2]=a[3*i+2]}return o}

// The memory of one flesh.wasm: `fill` holds tables to copy in, `sizes` empty ones.
class Rooms{
  open(raw,fill,sizes,room,before){
    this.raw=raw
    this.rooms={}
    // Everything is sized before anything is filled, because growing the memory moves the views.
    for(const [k,c] of Object.entries(sizes))this.room(k,c)
    for(const [k,v] of Object.entries(fill))this.room(k,v.length/ROOMS[k][2])
    for(const [k,v] of Object.entries(fill))this.view(k).set(v instanceof Float32Array&&ROOMS[k][1]!=='f'?new Uint32Array(v.buffer,v.byteOffset,v.length):v)
    this.set(USUAL)
    before?.()
    raw.spare(room) // later work must not grow the memory either
    for(const k of Object.keys(this.rooms))this[k]=this.view(k)
  }
  room(name,count){this.rooms[name]={at:this.raw.room(ROOMS[name][0],count),length:count*ROOMS[name][2]}}
  view(name){const r=this.rooms[name];return new(ROOMS[name][1]==='f'?Float32Array:ROOMS[name][1]==='u'?Uint32Array:Int32Array)(this.raw.memory.buffer,r.at,r.length)}
  set(knobs){const v=this.view('knobs');for(const [k,x] of Object.entries(knobs)){const i=KNOBS.indexOf(k);if(i<0)throw new Error(`No knob ${k}`);v[i]=x}}
  get(knob){return this.knobs[KNOBS.indexOf(knob)]}
}
const start=async wasm=>(await WebAssembly.instantiate(wasm,{})).instance.exports

export class Solver extends Rooms{
  // tables: from the character's file; body: from the shared one; knobs: any that have to be right from the start
  static async make(wasm,tables,body,knobs={}){return new Solver(await start(wasm),tables,body,knobs)}
  constructor(raw,tables,body,knobs){
    super()
    const n=tables.rest.length/3,j=tables.parent.length,limbs=tables.limb.length/20,shapes=Math.max(0,(tables.shape_start?.length??1)-1)
    Object.assign(this,{count:n,joints:j})
    const own=Object.fromEntries(Object.entries(tables).filter(([k])=>ROOMS[k]))
    this.open(raw,{...own,rest:four(tables.rest),along:four(tables.along),quad:body.quad},
      {bench:3*BOARDS,borne:2*PARTS,knobs:32,turn:j,root:1,feet:ENDS.length,load:n,push:n,grip:n,hand:2,goal:n,point:n,speed:n,spin:n,normal:n,feel:n,soft:n,shift:n,place:j,joint:j+5*limbs,amount:shapes,part:n,report:8,held:n,...own.hang?{}:{hang:n}},48<<20,()=>{this.set(knobs);this.ready()})
  }
  ready(){
    this.raw.ready()
    // `ready` makes these itself. Address and length are its to give.
    for(const k of MADE_BY_READY){this.rooms[k]={at:this.raw.of(ROOMS[k][0]),length:this.raw.count(ROOMS[k][0])*ROOMS[k][2]};this[k]=this.view(k)}
  }
  /// Bones, then where a slow body would be.
  pose(){this.raw.pose();this.raw.goal()}
  live(dt){this.raw.live(dt)}
  finish(){this.raw.finish()}
  /// What `Bones.lay` needs of it, in `moves` and `dents`. After `finish`.
  tell(){this.raw.tell()}
  /// Forget all lag and start from the present pose.
  settle(){this.raw.rest()}
}

/// The page's half: puts what a `Solver` elsewhere last said on the bones as they stand now.
export class Bones extends Rooms{
  static async make(wasm,tables,shapes){return new Bones(await start(wasm),tables,shapes)}
  constructor(raw,tables,shapes){
    super()
    const n=tables.rest.length/4,j=tables.parent.length,b=tables.bends.length,side=Math.ceil(Math.sqrt(n))
    Object.assign(this,{count:n,joints:j,side})
    this.open(raw,tables,{knobs:32,turn:j,root:1,feet:ENDS.length,place:j,joint:j+5*tables.limb.length/20,amount:shapes,point:n,speed:n,normal:n,spin:side*side,carry:side*side,moves:b,dents:b,swell:b,load:n,push:n,grip:n},1<<20)
    for(let i=0;i<b;i++)this.moves[4*i+3]=1024
  }
  pose(){this.raw.pose()}
  lay(dt){this.raw.lay(dt)}
}
/// Which of a solver's tables `Bones` needs.
export const forBones=S=>Object.fromEntries(['pivot','parent','limb','driver','driver_data','rest','face','bind_start','bind_joint','bind_weight','bends','stiff','quad'].filter(k=>S[k]).map(k=>[k,S[k].slice()]))

/// Turns and places of the clip's own skeleton from its skinning matrices, which carry the resting body straight to the world.
export function readBones(joints,about,solver){
  const {turn,root,feet}=solver,J=about.names.length,P=about.pivot
  for(let j=0;j<J;j++){
    const m=16*j,a=joints[m],b=joints[m+5],c=joints[m+10],t=a+b+c
    let x,y,z,w
    if(t>0){const s=2*Math.sqrt(1+t);w=s/4;x=(joints[m+6]-joints[m+9])/s;y=(joints[m+8]-joints[m+2])/s;z=(joints[m+1]-joints[m+4])/s}
    else if(a>b&&a>c){const s=2*Math.sqrt(1+a-b-c);w=(joints[m+6]-joints[m+9])/s;x=s/4;y=(joints[m+4]+joints[m+1])/s;z=(joints[m+8]+joints[m+2])/s}
    else if(b>c){const s=2*Math.sqrt(1+b-a-c);w=(joints[m+8]-joints[m+2])/s;x=(joints[m+4]+joints[m+1])/s;y=s/4;z=(joints[m+9]+joints[m+6])/s}
    else{const s=2*Math.sqrt(1+c-a-b);w=(joints[m+1]-joints[m+4])/s;x=(joints[m+8]+joints[m+2])/s;y=(joints[m+9]+joints[m+6])/s;z=s/4}
    const l=1/Math.hypot(x,y,z,w)
    turn[4*j]=x*l;turn[4*j+1]=y*l;turn[4*j+2]=z*l;turn[4*j+3]=w*l
  }
  const place=(j,out,o)=>{const m=16*j,p=P[j];for(let d=0;d<3;d++)out[o+d]=joints[m+d]*p[0]+joints[m+4+d]*p[1]+joints[m+8+d]*p[2]+joints[m+12+d]}
  place(0,root,0)
  // Feet and hands stay where the clip put them, with nails and whatever they hold, and the head with its eyes and teeth.
  ENDS.forEach((n,i)=>{const j=about.names.indexOf(n);place(j,feet,4*i);feet[4*i+3]=j})
}
