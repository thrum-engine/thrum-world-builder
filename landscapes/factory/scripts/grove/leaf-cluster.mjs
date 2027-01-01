// A 2×2 pack of individual blades supplies three leafy branchlets in the same
// texture. Keep the original cells at full resolution for the outermost flush.
import {rawImage} from './materials.mjs'
import {cell,compoundSheet,step} from './pinnate-atlas.mjs'
import {random} from './math.mjs'

const pad=10
export function singleBlade(slot){
  const u=.5+(slot%2)*.25,v=.5+Math.floor(slot/2)*.25
  const g=pad/1024
  return [u+g,v+g,u+.25-g,v+.25-g]
}

function sprig(blades,seed,k,{paired=false,blade=.115,stalk=[132,97,65]}){
  const c=cell(),r=random(seed,'sprig',k)
  // Fit every blade in the cell, including the lateral tips. A thickened
  // junction extends the petiole into the midrib of its blade.
  function flush(p,a,t,side){
    const len=blade*r(.81,1.14)*(1-.16*t**5)
    const w=len*r(.49,.99)
    const turn=a+side*r(.58,1.75)
    const root=step(p,turn,.19*len)
    const reach=step(root,turn,len)
    const scale=Math.min(1,...p.flatMap((x,i)=>{
      const lo=Math.min(root[i],reach[i])-.5*w,hi=Math.max(root[i],reach[i])+.5*w
      return [(x-.008)/Math.max(x-lo,.001),(.992-x)/Math.max(hi-x,.001)]
    }))
    if(scale<.37)return
    const base=step(p,turn,.19*len*scale)
    c.line(p,step(base,turn,.115*len*scale),.00195,.0013,[143,136,82])
    const idx=t>.84&&r()<.55?1:Math.floor(r(0,blades.length))
    c.stamp(blades[idx],base,turn,len*scale,w*scale,r(.76,1.24)*(.93+.19*t))
  }
  function twig(p,a,len,n,order){
    const bend=r(-.39,.39)
    for(let i=1;i<=n;i++){
      const t=i/n,bearing=a+bend*t+r(-.16,.16)
      const q=step(p,bearing,len/n)
      // A branchlet occupies only a few dozen pixels at tree scale.
      // Keep the main and secondary axes visible after mip filtering.
      const rad=[.0124,.00548,.0026][order]
      c.line(p,q,rad*(1-.64*(t-1/n)),rad*(1-.64*t),stalk)
      const sign=(i+k)%2?1:-1
      if(!order&&i<n-1){
        const dist=r(.23,.36)*(1-.47*t**4)
        twig(q,bearing+sign*r(.61,1.18),dist,paired?4:7,1)
        if(paired||i===3||i===7)twig(q,bearing-sign*r(.55,.95),dist*.8,paired?3:6,1)
      }else if(order===1&&i===3&&r()<.71){
        twig(q,bearing-sign*r(.57,1.27),len*.51,3,2)
      }
      if(order||i>=n-2){
        flush(q,bearing,t,sign)
        if(paired)flush(q,bearing,t,-sign)
      }
      p=q
    }
  }
  twig([.5,0],[.09,-.13,.14][k],.85,paired?7:11,0)
  return c.data
}

export async function spraySheet(dir,file,buffer,options={}){
  const blades=await Promise.all([0,1,2,3].map(i=>rawImage(buffer,512,4)
    .extract({left:(i%2)*256+pad,top:Math.floor(i/2)*256+pad,width:256-2*pad,height:256-2*pad})
    .raw().toBuffer({resolveWithObject:true})))
  const sprays=[0,1,2].map(k=>sprig(blades,file,k,options))
  return compoundSheet(dir,file,[...sprays,buffer])
}
