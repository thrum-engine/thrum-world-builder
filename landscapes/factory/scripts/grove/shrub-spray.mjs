// Reuse the fourth cell for a leafy side shoot. Composite at twice the
// output resolution so narrow petioles still meet the shoot after filtering.
// The original four blade scans supply the leaves on the short branches.
import {bleed,rawImage} from './materials.mjs'
import {cell,step} from './pinnate-atlas.mjs'

async function sideShoot(chart,size,paint){
  const samples=[]
  for(let i=0;i<4;i++){
    const image=rawImage(chart,size*2,4).extract({left:(i%2)*size,top:(i>>1)*size,width:size,height:size})
    const data=await image.raw().toBuffer()
    // Start the blade at the centre of its actual petiole. Photographic
    // stems can sit a few texels either side of the centre of their cell.
    let top=size,bottom=0,base=0
    for(let y=0;y<size;y++){
      let left=size,right=-1
      for(let x=0;x<size;x++)if(data[(y*size+x)*4+3]>127){left=Math.min(left,x);right=x}
      if(right<left)continue
      top=Math.min(y,top)
      bottom=y
      base=Math.round((left+right+1)*.5)
    }
    const half=Math.min(base,size-base)
    samples.push(await rawImage(data,size,4)
      .extract({left:base-half,top,width:half*2,height:bottom-top+1}).raw().toBuffer({resolveWithObject:true}))
  }
  const tile=cell()
  paint(tile,samples)
  const data=await rawImage(tile.data,512,4).resize(size,size).raw().toBuffer()
  const bled=bleed(data,size,7)
  for(let j=0;j<size;j++)bled.copy(chart,4*size*(2*(j+size)+1),4*j*size,4*(j+1)*size)
}

// Cornus has opposite pairs. Foreshorten the second pair, which
// emerges in the plane perpendicular to the first and third.
export function oppositeShoot(chart,size){
  return sideShoot(chart,size,({line,stamp},scans)=>{
    let from=[.5,0]
    const wood=[159,66,48],green=[166,150,79]
    for(const [i,p] of [[.512,.125],[.479,.341],[.506,.59]].entries()){
      line(from,p,.011-.002*i,.009-.002*i,wood)
      for(const sign of [-1,1]){
        const a=sign*([1.13,1.31,.84][i]+sign*.15)
        const petiole=step(p,a,.057)
        const len=[.39,.272,.362][i]+sign*.017
        line(p,petiole,.006,.003,green)
        stamp(scans[(i+(sign===1?2:0))%4],petiole,a,len,len*1.14,.94+i*.038)
      }
      from=p
    }
    const bud=[.488,.692]
    line(from,bud,.006,.004,green)
    stamp(scans[1],bud,.13,.294,.31,1.05)
  })
}

// Rubus alternates trifoliate leaves. Stagger the outer leaflets so
// gaps survive mipmapping, retaining an unbroken vein from the root.
export function compoundShoot(chart,size){
  return sideShoot(chart,size,({line,stamp},scans)=>{
    let from=[.5,0]
    for(const [i,[p,a,len]] of [
      [[.511,.089],1.03,.333],[[.47,.294],-1.11,.322],[[.527,.543],.19,.334]
    ].entries()){
      line(from,p,.012-.002*i,.01-.002*i,[125,112,68])
      const hub=step(p,a,.109)
      line(p,hub,.007,.004,[162,158,76])
      for(const sign of [-1,1]){
        const heading=a+sign*(1.07-.065*i)
        stamp(scans[(i+(sign===1?2:0))%4],hub,heading,len*.746,len*.85,.94+i*.041)
      }
      stamp(scans[(i+3)%4],hub,a,len,len*1.09,1+i*.025)
      from=p
    }
  })
}
