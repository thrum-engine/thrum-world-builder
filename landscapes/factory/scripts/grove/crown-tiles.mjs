import assert from 'node:assert/strict'

// Give a tall crown more texels than a seedling that only switches once
// it is tiny on screen. Base the projection on every sightline the player
// could take. The active camera and the review walk have no influence.
function demand(views,model,pivot,pixels){
  assert(Number.isFinite(pixels)&&pixels>0,'Missing crown switch height')
  const axes=views.map(({right,up})=>[right,up])
  const spans=axes.map(([u,v])=>{
    let x=0,y=0
    for(const {attributes:{POSITION:p}} of model.parts)for(let k=0;k<p.length;k+=3){
      const a=p[k]-pivot[0],b=p[k+1]-pivot[1],c=p[k+2]-pivot[2]
      x=Math.max(x,Math.abs(a*u[0]+b*u[1]+c*u[2]))
      y=Math.max(y,Math.abs(a*v[0]+b*v[1]+c*v[2]))
    }
    return [x,y]
  })
  const height=Math.max(...spans.map(s=>s[1]))
  assert(height>0,'Empty crown')
  return spans.map(([x,y],i)=>{
    const density=(views[i].direction[1]===0?1:.48)*pixels/height
    return [x*density,y*density]
  })
}

// Allocate 4x4 blocks. Use a one-block gap between neighbouring
// interiors to keep antialiasing and edge dilation inside the tile.
function pack(requests,width,height,scale,min){
  const jobs=requests.map(([x,y],key)=>({key,
    w:1+Math.ceil(Math.max(min,x*scale)/4),h:1+Math.ceil(Math.max(min,y*scale)/4)}))
  jobs.sort((a,b)=>b.h-a.h||b.w-a.w||a.key-b.key)
  const top=new Uint16Array(width/4),tiles=[]
  for(const {w,h,key} of jobs){
    let x=-1,low=height/4-h+1
    for(let i=0;i+w<=top.length;i++){
      let row=0
      for(let j=i;j<i+w;j++){
        row=Math.max(row,top[j])
        if(row>=low){i=j;break}
      }
      if(row<low){low=row;x=i}
      if(!low)break
    }
    if(x===-1)return
    top.fill(low+h,x,x+w)
    tiles[key]=[x*4+2,low*4+2,w*4-4,h*4-4]
  }
  return tiles
}

export function crownTiles(views,plans,width,height,side){
  assert(width%4===0&&height%4===0)
  const requests=plans.flatMap(({model,pivot,pixels})=>demand(views,model,pivot,pixels))
  // Keep the smallest seedling legible even beside a veteran tree.
  const floor=Math.max(16,Math.round(side*.06)*4)
  let best=pack(requests,width,height,0,floor)
  assert(best,'No room for the minimum crown views')
  let lo=0,hi=Math.min(width,height)/Math.max(...requests.flat())*2
  for(let n=0;n<16;n++){
    const mid=(lo+hi)/2,tiles=pack(requests,width,height,mid,floor)
    if(tiles){best=tiles;lo=mid}
    else hi=mid
  }
  return best
}
