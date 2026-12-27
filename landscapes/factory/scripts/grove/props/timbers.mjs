// One set of trail hardware across guardrails, waymarks and the crossing.
// All sizes in metres. Fasteners and grain belong to the stock piece,
// while the game chooses the run, mitres, levels and support spacing.
import {join} from 'node:path'
import {CylinderGeometry,Quaternion,Vector3} from 'three'
import {save} from '../files.mjs'
import {propPlan,trailProps} from './index.mjs'
import {workshop} from './workshop.mjs'
import {hammered,arrow,copper} from './metalwork.mjs'
import {endGrain,sawn} from './timber-grain.mjs'

const specs={
  waymark:{tone:'structural',dim:[.163,1.86,.152],edge:.012,metal:['iron','brass'],accent:true},
  'trail-post':{tone:'timber',dim:[.171,1.35,.17],edge:.011,metal:['iron','brass','steel'],accent:true},
  'trail-rail':{tone:'heart',dim:[2,.124,.082],edge:.009,metal:['iron','steel']},
  'trail-pile':{tone:'structural',dim:[.164,3.2,.164],edge:.008,metal:[]}
}

// A dark washer below the turned head gives the fastening a seat on both
// faces. Projecting fasteners stay off every walkable surface.
function bolt(shop,x,y,z,r,metal,simple=false){
  for(const s of [-1,1]){
    const axis=new Quaternion().setFromUnitVectors(new Vector3(0,1,0),new Vector3(0,0,s))
    if(!simple){
      const washer=new CylinderGeometry(r*1.35,r*1.45,.006,12)
      shop.add('iron',washer,[x,y,s*(z+.0005)],axis,1)
    }
    const head=new CylinderGeometry(r*.81,r,simple?.016:.012,simple?4:6)
    shop.add(metal,head,[x,y,s*(z+(simple?.005:.007))],axis,1)
  }
}

function waymark(shop,lod){
  const {box,add}=shop,near=lod!==2,fine=!lod
  box('iron',0,1.853,0,.185,.054,.179,fine?.006:0)
  box('iron',0,.17,0,.177,.093,.166,fine?.006:0)
  if(near){
    box('brass',0,1.825,0,.175,.017,.168,0)
    box('brass',0,.217,0,.17,.011,.161,0)
  }
  for(const s of [-1,1]){
    box('brass',0,1.516,s*.094,.387,.387,.051,near?.011:0,Math.PI/4)
    box('oxide',0,1.516,s*.126,.353,.353,.028,fine?.007:0,Math.PI/4)
    arrow(add,s,1.516,.136,fine,1.4)
  }
  if(fine){
    for(const y of [1.328,1.705])bolt(shop,0,y,.14,.01,'iron')
    bolt(shop,0,.17,.083,.013,'brass')
  }
}

function post(shop,lod){
  const {box}=shop,fine=!lod
  box('iron',0,1.332,0,.192,.053,.192,fine?.006:0)
  box('oxide',0,1.303,0,.177,.024,.177,fine?.003:0)
  box('iron',0,.183,0,.181,.085,.181,fine?.004:0)
  if(lod<2){
    box('brass',0,1.319,0,.194,.009,.194,0)
    box('brass',0,.221,0,.184,.007,.184,0)
    bolt(shop,0,1.209,.085,.016,'brass')
  }
  bolt(shop,0,.182,.0905,.013,'steel',!fine)
}

function rail(shop,lod){
  for(const s of [-1,1]){
    shop.box('iron',s*.851,.062,0,.049,.131,.091,lod?0:.004)
    bolt(shop,s*.851,.062,.0455,.012,'steel',lod===2)
  }
}

function board(shop,lod){
  if(lod===2)return
  for(const z of [-.64,.64])for(const x of [-.082,.082]){
    // Flush iron dogs with a shallow rim, at most half a millimetre proud.
    const u=x+shop.r()*.011-.0055,v=z+shop.r()*.016-.008
    if(!lod)shop.add('iron',new CylinderGeometry(.015,.016,.006,12),[u,.08318,v])
    const spike=new CylinderGeometry(.009,.013,.014,lod?5:7)
    shop.add('steel',spike,[u,.0795,v])
  }
}

export async function makeTimber(root,id){
  const plan=propPlan(id),data=trailProps[id]
  const {tone,dim,edge,metal,accent}=specs[id]??{tone:data.tone,dim:[.32,.086,1.76],edge:.007,metal:['iron','steel']}
  const hardware={waymark,'trail-post':post,'trail-rail':rail}[id]??(data.tone?board:null)
  await endGrain(root)
  if(metal.length)await copper(root)
  for(const [lod,name] of [id,...plan.lods.map(l=>l.id)].entries()){
    const paints=[tone,'cut',...metal]
    if(accent)paints.push('oxide')
    const shop=workshop(root,paints,data.seed,{iron:8,brass:4,oxide:1.75})
    shop.paint('steel',null,[.22,.215,.185],.62,.76)
    hammered(shop.doc,metal)
    sawn(shop,tone,dim,[0,dim[1]/2,0],edge,[2,1,0][lod])
    hardware?.(shop,lod)
    shop.save(name)
  }
  save(join(root,id+'.json'),plan)
}
