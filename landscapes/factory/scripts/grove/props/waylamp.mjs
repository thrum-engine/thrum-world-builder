// The ridge shelter's trail light. A cast boot protects the end grain,
// a diamond carries the same enamel mark as the door and six stays hold
// a fluted opal lens under the folded copper rain cap.
import {join} from 'node:path'
import sharp from 'sharp'
import {CylinderGeometry,Quaternion,TorusGeometry,Vector3} from 'three'
import {save} from '../files.mjs'
import {arrow,copper,hammered} from './metalwork.mjs'
import {workshop} from './workshop.mjs'
import {propPlan} from './index.mjs'

const tau=Math.PI*2
// Light exits toward the path (+Z) at the lip of the opaque lens. A
// source inside the closed chimney would cast its shadow over the road.
const amber=[1,.421,.137]
const lights=[-1,1].map(s=>({position:[s*.077,1.868,.204],color:amber,intensity:20,range:6.4}))
const plan=propPlan('waylamp')
const levels=['waylamp',...plan.lods.map(l=>l.id)]

// Scalloped ribs catch light around the chimney. Fade behind the two
// crimped collars and concentrate the brightest part at the lower end.
async function lens(dir){
  const width=192,height=64,data=Buffer.alloc(width*height*3)
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const u=(x+.5)/width,v=(y+.5)/height
    const edge=Math.min(1,Math.min(v,1-v)*9)
    const core=Math.exp(-((v-.41)**2)*13)
    const ribs=Math.cos(tau*24*u),band=Math.cos(tau*9*v)
    const value=(.62+.31*core+.06*ribs+.01*band)*(.56+.44*edge)
    const i=3*(y*width+x)
    data[i]=Math.round(255*value)
    data[i+1]=Math.round((216+39*core)*value)
    data[i+2]=Math.round((181+74*core)*value)
  }
  await sharp(data,{raw:{width,height,channels:3}}).png().toFile(join(dir,'opal.png'))
}

function lantern(root,lod){
  const fine=lod===0,near=lod!==2,n=[32,16,8][lod]
  const {paint,doc,box,add,nail,save}=workshop(root,['structural','oxide','iron','brass','patina','opal'])
  paint('patina',null,[.067,.126,.112],.98,.65)
  hammered(doc,['brass','patina'])
  // The lens is a luminous diffuser. Limit reflected light from the
  // nearby fittings so the flutes and the crimped edge remain distinct.
  const glass=paint('opal',null,[.021,.013,.007],.81)
  const glow='KHR_materials_emissive_strength'
  doc.g.extensionsUsed=[glow]
  glass.emissiveTexture=doc.texture('opal.png')
  glass.emissiveFactor=amber
  glass.extensions={[glow]:{emissiveStrength:1.28}}
  function spun(id,lo,hi,r1,r2=r1,sides=n){
    add(id,new CylinderGeometry(r2,r1,hi-lo,sides),[0,(lo+hi)/2,0],null,1)
  }
  function spoke(id,a,r1,y1,r2,y2,wire){
    const start=new Vector3(r1*Math.cos(a),y1,r1*Math.sin(a))
    const end=new Vector3(r2*Math.cos(a),y2,r2*Math.sin(a))
    const axis=end.clone().sub(start)
    const turn=new Quaternion().setFromUnitVectors(new Vector3(0,1,0),axis.clone().normalize())
    add(id,new CylinderGeometry(wire,wire,axis.length(),fine?8:4),start.lerp(end,.5).toArray(),turn,1)
  }
  const bevel=fine?.007:0
  box('iron',0,.141,0,.195,.282,.195,bevel)
  box('structural',0,.88,0,.165,1.52,.165,bevel)
  if(near){
    for(const y of [.054,.265])box('patina',0,y,0,.211,.041,.211,bevel)
    box('brass',0,.29,0,.179,.015,.179,0)
    if(fine)for(const axis of ['x','z'])for(const sign of [-1,1])
      nail(axis==='x'?sign*.097:0,.169,axis==='z'?sign*.097:0,sign,axis,.019,'brass')
  }
  for(const s of [-1,1]){
    box('brass',0,1.238,s*.087,.257,.257,.02,bevel,Math.PI/4)
    box('oxide',0,1.238,s*.102,.235,.235,.018,fine?.004:0,Math.PI/4)
    arrow(add,s,1.238,.108,fine)
    if(fine)for(const y of [1.124,1.35])nail(0,y,s*.109,s,'z',.008,'iron')
  }
  box('iron',0,1.578,0,.184,.131,.184,bevel)
  if(near)for(const y of [1.522,1.624])box('brass',0,y,0,.189,.016,.189,0)
  spun('patina',1.635,1.752,.128,.069)
  if(fine)spun('brass',1.693,1.712,.109,.097)
  spun('iron',1.738,1.838,.069,.18)
  if(near){
    spun('patina',1.781,1.825,.135,.183)
    spun('patina',1.819,1.842,.184)
  }
  spun('opal',1.83,2.139,.126,.145)
  for(let i=0;i<6;i++)spoke('iron',tau*i/6,.155,1.819,.177,2.151,fine?.009:.011)
  if(fine){
    // Two copper bands standing proud of the lens meet all six guards.
    for(const [y,r] of [[1.87,.158],[2.102,.174]]){
      const band=new TorusGeometry(r,.004,6,36)
      // The final sample at 2π must meet the first after rotation.
      // Keep the seam UVs on opposite edges of the texture.
      for(const field of [band.attributes.position,band.attributes.normal])
        for(let j=0;j<=6;j++)for(let i=0;i<=36;i++)
          if(j===6||i===36)field.copyAt(j*37+i,field,j%6*37+i%36)
      const up=new Quaternion().setFromAxisAngle(new Vector3(1,0,0),Math.PI/2)
      add('brass',band,[0,y,0],up,1)
    }
  }
  spun('iron',2.129,2.173,.193,.2)
  spun('patina',2.159,2.305,.245,.066,8)
  if(near){
    spun('patina',2.147,2.166,.247,.245,8)
    spun('iron',2.297,2.329,.078,.073)
  }
  if(fine)for(let i=0;i<8;i++)spoke('brass',tau*i/8,.243,2.157,.068,2.303,.005)
  spun('iron',2.301,2.369,.051,.041,12)
  if(fine)spun('brass',2.342,2.351,.051)
  spun('patina',2.363,2.398,.079,.018,8)
  return save(levels[lod],levels[lod],lights)
}

export async function makeWaylamp(root){
  await lens(root)
  await copper(root)
  const stats=levels.map((_,i)=>lantern(root,i))
  save(join(root,'waylamp.json'),plan)
  return stats
}
