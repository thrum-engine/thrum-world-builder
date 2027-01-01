// The terrain's gravel signal is an artistic blend. Streets, pavements,
// forecourts and door approaches need a separate, full-strength occupancy
// field, or the renderer is entitled to grow grass through their surface.
import assert from 'node:assert/strict'

export function paving(grid,{world,spec},{verge=0.25,feather=0.5}={},underDeck) {
  assert(Number.isFinite(verge)&&verge>=0&&verge<=24,'Invalid paving verge')
  assert(Number.isFinite(feather)&&feather>0&&feather<=12,'Invalid paving feather')
  const {width:n,cell,side} = grid
  const x0=grid.x-side/2,z0=grid.z-side/2
  const fields={paving:Buffer.alloc(n*n),road:Buffer.alloc(n*n),yard:Buffer.alloc(n*n)}
  const clip = i=>Math.min(n-1,Math.max(0,i))
  function draw(key,x,z,radius,dist) {
    radius+=feather
    const a=clip(Math.floor((x-radius-x0)/cell)),b=clip(Math.ceil((x+radius-x0)/cell))
    const c=clip(Math.floor((z-radius-z0)/cell)),d=clip(Math.ceil((z+radius-z0)/cell))
    for (let j=c;j<=d;j++) for(let i=a;i<=b;i++) {
      const distance=dist(x0+i*cell-x,z0+j*cell-z)
      if(distance>=feather) continue
      const k=j*n+i
      const v=Math.round(255*Math.min(1,1-distance/feather))
      fields[key][k]=Math.max(fields[key][k],v)
      fields.paving[k]=Math.max(fields.paving[k],v)
    }
  }
  function line(key,points,half) {
    for(let i=1;i<points.length;i++){
      const [x,z]=points[i-1],[u,v]=points[i]
      const a=u-x,b=v-z,len=Math.hypot(a,b)
      if(!len) continue
      draw(key,(x+u)/2,(z+v)/2,len/2+half,(dx,dz)=>{
        const t=Math.max(-0.5,Math.min(0.5,(dx*a+dz*b)/(len*len)))
        return Math.hypot(dx-t*a,dz-t*b)-half
      })
    }
  }
  // Grass in the runtime grows from the soil itself. Reserve the entire
  // width up to the first high tread, including a half texel for filtering.
  // High spans leave the river bed and its natural materials undisturbed.
  for(const {points,width,levels} of underDeck?.decks??[]) {
    for(let i=1;i<points.length;i++){
      const [x,z]=points[i-1],[u,v]=points[i]
      const a=u-x,b=v-z,len=Math.hypot(a,b)
      if(!len)continue
      const half=width/2+cell*.52
      draw('yard',(x+u)/2,(z+v)/2,len/2+half,(dx,dz)=>{
        const t=Math.max(-.5,Math.min(.5,(dx*a+dz*b)/(len*len)))
        const y=levels[i-1]+(t+.5)*(levels[i]-levels[i-1])
        const gap=y-underDeck.height((x+u)/2+dx,(z+v)/2+dz)
        return Math.max(Math.hypot(dx-t*a,dz-t*b)-half,gap-.65)
      })
    }
  }
  for(const path of world.paths??[]) {
    if(path.deck || path.crossing==='bridge') continue
    line(path.kind==='road'?'road':'paving',path.points,path.width/2+verge)
  }
  for(const f of world.features??[]) {
    if(!['plaza','pad','embed'].includes(f.kind)||!f.size||!f.center) continue
    const [x,z]=f.center,[w,d]=f.size
    const a=(f.yaw??0)*Math.PI/180,c=Math.cos(a),s=Math.sin(a)
    draw('yard',x,z,Math.hypot(w,d)/2+verge,(dx,dz)=>
      Math.max(Math.abs(dx*c+dz*s)-w/2,Math.abs(dz*c-dx*s)-d/2)-verge)
  }
  for(const lot of spec.settlementReport?.lots??[]) {
    line('yard',[lot.entry,lot.approach],lot.access.width/2+verge)
  }
  return {fields,at:(x,z)=>fields.paving[clip(Math.round((z-z0)/cell))*n+clip(Math.round((x-x0)/cell))]}
}
