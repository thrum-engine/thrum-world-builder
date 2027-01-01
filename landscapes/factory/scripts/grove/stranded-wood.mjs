// Seek crests across the entire connected shore. A radius around a river
// centre misses side channels, broad tidal flats and shores with no river.
// A row has its own rise, so changing one bar cannot reseed the next.
import {mix,ramp,random} from './math.mjs'

const pitch=3.45

export function *strandSites(history,ground,seed,[west,north,east,south]) {
  const crests=[history.high,history.surge]
  for(let level=0;level<2;level++){
    const stage=crests[level]
    // Traverse both axes. With a fixed scan along X only, a shore running
    // almost east-west would receive almost no logs, however long it was.
    for(const across of [0,1]){
      const [left,top,right,bottom]=across?[north,west,south,east]:[west,north,east,south]
      for(let j=Math.floor(top/pitch);j*pitch<bottom;j++){
        const key='wash/'+level+'/'+across+'/'+j
        const r=random(seed,key),v=(j+r(.12,.88))*pitch
        if(v<top+1||v>=bottom-1)continue
        const draft=r(.025,.19)
        const distance=u=>across?ground(v,u)-stage(v,u)+draft:ground(u,v)-stage(u,v)+draft
        let a=distance(left)
        for(let i=left+1;i<=right;i++){
          const b=distance(i)
          if((a<0)!==(b<0)){
            const u=i-1+a/(a-b)
            const x=across?v:u,z=across?u:v
            const dx=ground(x+.5,z)-ground(x-.5,z)-(stage(x+.5,z)-stage(x-.5,z))
            const dz=ground(x,z+.5)-ground(x,z-.5)-(stage(x,z+.5)-stage(x,z-.5))
            // Let the better axis own each crossing, including diagonal ties.
            if((Math.abs(dx)<Math.abs(dz))===Boolean(across)
                &&history.threshold(x,z)<=stage(x,z)&&ground(x,z)<=stage(x,z)){
              yield {id:key+'/'+i,x,z,level,stage,bearing:Math.atan2(dx,-dz)}
            }
          }
          a=b
        }
      }
    }
  }
}

export function strandWood({history,seed,ground,bank,nearest,allowed,assets,density,put,bounds}) {
  for(const {id,x,z,level,stage,bearing} of strandSites(history,ground,seed,bounds)){
    const site=bank(x,z)
    if(site.slope>.54||site.clearance<.71||nearest(x,z)<.31)continue
    const chance=(.22+1.6*history.drift(x,z))*(1-.68*ramp(.19,.52,site.slope))
    const r=random(seed,id)
    if(r()>=density(x,z)*pitch*13.9*chance*(level?.48:.76))continue
    const {asset,bole}=assets[Math.floor(r()*assets.length)]
    const s=r(.71,1.21),span=bole.length*s*.5,radius=s*bole.radius
    const angle=bearing+(r()<.5?Math.PI:0)
    // A stranded trunk can turn in a pocket, but it cannot balance on one
    // point or cut through a standing tree. Settle the successful pose later
    // with the same bearing probes as ordinary fallen timber.
    for(const variation of [r(-.36,.36),0,-.17,.17]){
      const yaw=angle+variation,u=Math.cos(yaw)*span,v=Math.sin(yaw)*span
      const A=ground(x-u,z-v),B=ground(x+u,z+v)
      if(Math.abs(A-B)>span*.63)continue
      let free=true
      for(let j=0;j<=16;j++){
        const t=j/16,px=x+u*(2*t-1),pz=z+v*(2*t-1)
        const zone=radius*(bole.fan&&j<3?2.54:1.18)+.096
        const local=bank(px,pz),height=local.y-stage(px,pz)
        if(!allowed(px,pz,zone)||nearest(px,pz)<zone||local.clearance<zone+.19||
          height<-.51||height>.34||Math.abs(local.y-mix(A,B,t))>.29){free=false;break}
      }
      if(!free)continue
      put({id,asset,x,z,s,yaw:-yaw,tone:r(.61,.93),u,v,radius})
      break
    }
  }
}
