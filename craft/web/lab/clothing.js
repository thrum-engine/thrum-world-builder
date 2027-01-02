// Clothes for a character: flat pieces of cloth, cut to this body's own measurements and sewn by thrum_pipeline/sculpt/joint/clothing. What somebody owns is
// listed in /lab/clothing/<id>/wardrobe.json. One set is worn at a time, and only that one is loaded: clothing/loose.js is for clothes that hang and swing,
// clothing/tight.js for those that lie on the skin. `&wear=<set>` in the address, or the panel, chooses. The plan is in workspace/studies/clothing/PLAN.md

import {hemShade} from './clothing/fabric.js'
import {wearLoose} from './clothing/loose.js'
import {HEM} from './clothing/play.js'
import {unpack,loosen} from './clothing/solver.js'
import {wearTight} from './clothing/tight.js'

const json=async url=>{const r=await fetch(url,{cache:'no-cache'});return r.ok&&!/text\/html/.test(r.headers.get('content-type')??'')?r.json():null}
const bytes=async url=>{const r=await fetch(url,{cache:'no-cache'});if(!r.ok)throw new Error(`Part of the clothes is missing (${r.status}).`);return r.arrayBuffer()}
const USUAL={id:'casual',name:'T-shirt and shorts',file:'outfit',light:'light',under:'under'}

export const longest=90000 // its shaders are built on arrival, which a card that is busy with other work takes a minute for
import {animationRoot} from './animation.js'
export async function attach(stage){
  const {T,id,name,body,tier}=stage,G=body.geometry.attributes,asked=new URLSearchParams(location.search),plain=k=>/^[\w-]+$/.test(asked.get(k)??'')?asked.get(k):null
  const sets=(await json(`${animationRoot(id)}/lab/clothing/${id}/wardrobe.json`))?.sets??[USUAL]

  // One file of clothes, unpacked. What was made for another body is not put on.
  async function open(file){
    const at=`${animationRoot(id)}/lab/clothing/${id}/${file}`,head=await json(at+'.json')
    if(!head)return null
    if(!stage.madeFor(head.sha256))throw new Error(`${name} was sculpted again after these clothes were sewn. Sew them once more.`)
    if(head.vertices!==G.position.count||16*head.joints!==stage.joints.length)throw new Error(`These clothes were made for another body than ${name}'s.`)
    const buffer=await loosen(head,await bytes(at+'.bin'))
    return {head,buffer,arrays:unpack(head,buffer)}
  }

  // A hem takes light from the skin beside it. For each vertex: how far off the hem is, how high it stands, the same for a hem that lies on the skin, and how surely
  // cloth covers the place.
  const shade=new T.BufferAttribute(new Uint8Array(4*G.position.count),4,true).setUsage(T.DynamicDrawUsage),shaded={value:1}
  body.geometry.setAttribute('clothHem',shade)
  const unshade=stage.patch(body,'clothing',hemShade(shaded,HEM)),own={open,bytes,shade,shaded,plain,asked}

  // The share of its swing that each point of skin loses to what holds it (clothing/hold.py). The soft body looks at it a few times a second.
  let flesh=null
  function hold(){
    const h=(flesh=stage.others?.softbody??null)?.hold,S=now?.support
    if(h)for(let i=0;i<h.length;i++)h[i]=(S?.[i]??0)/255
  }

  let now=null,turn=0,gone=false
  const part={
    replaces:['suit'],sets,wears:null,
    step(dt){if((stage.others?.softbody??null)!==flesh)hold();now?.step(dt)},
    touch:at=>now?.touch?.(at)??null,
    async wear(which){
      const mine=++turn,set=sets.find(s=>s.id===which)??sets[0],next=await(set.kind==='tight'?wearTight:wearLoose)(stage,own,set)
      if(gone||mine!==turn){next.dispose();return} // somebody chose again before it was ready
      now?.dispose()
      now=next
      now.show();hold()
      const {step,touch,show,dispose,controls,...rest}=now
      for(const k in part)if(!KEPT.has(k))delete part[k]
      Object.assign(part,rest,{wears:set.id,controls:[...(sets.length>1?[{name:'Wears',kind:'pick',main:true,options:sets.map(s=>({id:s.id,label:s.name})),value:set.id,set:choose}]:[]),...controls]})
      stage.redraw?.()
    },
    dispose(){
      gone=true
      now?.dispose();now=null;hold()
      unshade();body.geometry.deleteAttribute('clothHem')
    }
  }
  const KEPT=new Set([...Object.keys(part),'controls'])
  const choose=which=>{if(which!==part.wears)part.wear(which).catch(e=>{console.error('these clothes did not come',e);stage.caption(String(e.message??e).split('\n')[0],4)})}
  try{await part.wear(plain('wear')??sets[0].id)}catch(e){part.dispose();throw e}
  return part
}
