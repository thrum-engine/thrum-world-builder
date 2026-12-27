// Headless survey rasterizer. Camera passes use positive inverse depth.
// The shadow pass interpolates height in an orthographic light frame.
// Both accept either winding and sample at pixel centres.
import {clamp,ramp} from './math.mjs'

const near=.05
export function target(width,height,shadow=false){
  const n=width*height
  const depth=new Float32Array(n)
  const gx=shadow?new Float32Array(n):null,gy=shadow?new Float32Array(n):null
  const values=shadow?null:new Float32Array(n)
  const owner=shadow?null:new Uint32Array(n)
  if(shadow)depth.fill(-Infinity)
  function triangle(a,b,c,id){
    const l=Math.max(0,Math.ceil(Math.min(a.x,b.x,c.x))),r=Math.min(width-1,Math.floor(Math.max(a.x,b.x,c.x)))
    if(l>r)return
    const t=Math.max(0,Math.ceil(Math.min(a.y,b.y,c.y))),d=Math.min(height-1,Math.floor(Math.max(a.y,b.y,c.y)))
    if(t>d)return
    const dx=b.x-a.x,dy=b.y-a.y,ex=c.x-a.x,ey=c.y-a.y,det=dx*ey-dy*ex
    if(Math.abs(det)<1e-10)return
    const inv=1/det
    const sx=shadow?((b.q-a.q)*ey-(c.q-a.q)*dy)*inv:0
    const sy=shadow?((c.q-a.q)*dx-(b.q-a.q)*ex)*inv:0
    // Clip long spans against all three edge half-planes. A single
    // oblique plank or shore triangle can cover almost the entire screen
    // in bounds while only touching a narrow diagonal of actual pixels.
    const uStep=ey*inv,vStep=-dy*inv,wStep=(dy-ey)*inv
    for(let j=t;j<=d;j++){
      let from=l,to=r
      if(r-l>16){
        const u=(a.y-j)*ex*inv,v=(j-a.y)*dx*inv
        // Round outward and leave the final inclusion test unchanged.
        if(uStep>0)from=Math.max(from,Math.floor(a.x-(u+1e-8)/uStep))
        if(uStep<0)to=Math.min(to,Math.ceil(a.x-(u+1e-8)/uStep))
        if(vStep>0)from=Math.max(from,Math.floor(a.x-(v+1e-8)/vStep))
        if(vStep<0)to=Math.min(to,Math.ceil(a.x-(v+1e-8)/vStep))
        if(wStep>0)from=Math.max(from,Math.floor(a.x-(1-u-v+1e-8)/wStep))
        if(wStep<0)to=Math.min(to,Math.ceil(a.x-(1-u-v+1e-8)/wStep))
      }
      for(let i=from;i<=to;i++){
        const u=((i-a.x)*ey-(j-a.y)*ex)*inv,v=((j-a.y)*dx-(i-a.x)*dy)*inv,w=1-u-v
        if(u< -1e-8||v< -1e-8||w< -1e-8)continue
        const k=i+j*width,q=w*a.q+u*b.q+v*c.q
        if(q<=depth[k])continue
        if(shadow){
          gx[k]=sx;gy[k]=sy
        }else{
          values[k]=(w*a.light+u*b.light+v*c.light)/q
          owner[k]=id
        }
        depth[k]=q
      }
    }
  }
  return {width,height,triangle,depth,owner,values,gx,gy}
}

function vertex(){
  return {u:0,v:0,z:0,x:0,y:0,q:0,shade:0,light:0}
}

// Clip in eye space. A path at the player's feet often crosses the near
// plane. Dropping whole triangles there would cut holes into the ground.
export function lens(screen,{eye,at,fov}){
  const {width,height,triangle}=screen
  const [ex,ey,ez]=eye
  const dx=at[0]-ex,dy=at[1]-ey,dz=at[2]-ez
  const length=Math.hypot(dx,dy,dz),flat=Math.hypot(dx,dz)
  const sa=dx/flat,ca=-dz/flat,sb=dy/length,cb=flat/length
  const f=.5*height/Math.tan(fov*Math.PI/360)
  const cx=.5*(width-1),cy=.5*(height-1)
  function project(p){
    p.q=1/p.z
    p.x=cx+p.u*f*p.q
    p.y=cy-p.v*f*p.q
    p.light=p.shade*p.q
    return p
  }
  function place(p,x,y,z,shade){
    x-=ex;y-=ey;z-=ez
    const front=sa*x-ca*z
    p.u=ca*x+sa*z
    p.v=cb*y-sb*front
    p.z=cb*front+sb*y
    p.shade=shade
    if(p.z>=near)project(p)
  }
  function clip(a,b){
    const t=(near-a.z)/(b.z-a.z)
    const p=vertex()
    p.u=a.u+t*(b.u-a.u);p.v=a.v+t*(b.v-a.v)
    p.shade=a.shade+t*(b.shade-a.shade)
    p.z=near
    return project(p)
  }
  function draw(a,b,c,id){
    if(a.z>=near&&b.z>=near&&c.z>=near)return triangle(a,b,c,id)
    if(a.z<near&&b.z<near&&c.z<near)return
    let last=c
    const polygon=[]
    for(const p of [a,b,c]){
      if((p.z>=near)!==(last.z>=near))polygon.push(clip(last,p))
      if(p.z>=near)polygon.push(p)
      last=p
    }
    triangle(polygon[0],polygon[1],polygon[2],id)
    if(polygon.length===4)triangle(polygon[0],polygon[2],polygon[3],id)
  }
  // Recover the visible surface in metres for the layout overlay.
  function point(out,i,j,q){
    const h=(cy-j)/f,w=(i-cx)/f,forward=cb-sb*h
    out[0]=ex+(ca*w+sa*forward)/q
    out[1]=ey+(cb*h+sb)/q
    out[2]=ez+(sa*w-ca*forward)/q
    return out
  }
  return {place,draw,point,f}
}

// A fixed light keeps changes in the terrain legible between revisions.
const slope=1.46,mag=Math.sqrt(2+slope*slope)
export function illumination(x,y,z){
  const length=Math.sqrt(x*x+y*y+z*z)||1
  const diffuse=(x+slope*y-z)/(mag*length)
  return .34+.12*y/length+.54*clamp(diffuse)
}

export function terrainLight({h,nx,nz}){
  const light=new Float32Array(h.length)
  for(let j=0,k=0;j<nz;j++)for(let i=0;i<nx;i++,k++){
    const l=i?1:0,r=i<nx-1?1:0,t=j?1:0,b=j<nz-1?1:0
    const dx=(h[k-l]-h[k+r])/(l+r),dz=(h[k-t*nx]-h[k+b*nx])/(t+b)
    let cover=0
    for(let v=-1;v<=1;v++)for(let u=-1;u<=1;u++){
      if(!u&&!v)continue
      const at=u+v*nx,limit=Math.min(u<0?i:u>0?nx-1-i:nx,v<0?j:v>0?nz-1-j:nz)
      let rise=0
      for(let d=2;d<=limit&&d<=32;d*=4)rise=Math.max(rise,(h[k+at*d]-h[k])/d)
      cover+=rise/Math.sqrt(u*u+v*v+rise*rise)
    }
    light[k]=illumination(dx,1,dz)*(1-.066*cover)
  }
  return light
}

// Carry two rows at a time even for a four-million-sample survey.
// Follow the same 00–11 diagonal as the player controller.
export function terrainPass({world,data,light},camera,water=false){
  const {nx,nz,h,rows}=data,{origin:[x,z]}=world.grid
  const {place,draw}=camera,cols=water?2:nx
  let row=Array.from({length:cols},vertex),last=Array.from({length:cols},vertex)
  for(let j=0;j<nz;j++){
    for(let i=0;i<cols;i++){
      const k=j*nx+i
      if(water)place(row[i],x+i*(nx-1),rows[j].stage,z+j,1)
      else place(row[i],x+i,h[k],z+j,light[k])
    }
    if(j)for(let i=1;i<cols;i++){
      draw(last[i-1],row[i-1],row[i],water?2:1)
      draw(last[i-1],row[i],last[i],water?2:1)
    }
    const tmp=row;row=last;last=tmp
  }
}

// Mesh positions are relative to the bearing pivot. The cooked matrix
// seats that pivot, including the pitch of rails and skewed bridge parts.
export function propPass({models,placements},{place,draw}){
  const a=vertex(),b=vertex(),c=vertex()
  for(let j=0;j<placements.length;j++){
    const {asset,cooked:m}=placements[j]
    const transform=(p,u,i)=>{
      const x=u[i],y=u[i+1],z=u[i+2]
      p[0]=m[0][0]*x+m[1][0]*y+m[2][0]*z+m[3][0]
      p[1]=m[0][1]*x+m[1][1]*y+m[2][1]*z+m[3][1]
      p[2]=m[0][2]*x+m[1][2]*y+m[2][2]*z+m[3][2]
    }
    const p=[0,0,0],q=p.slice(),r=p.slice()
    for(const {attributes:{POSITION:u},indices:s} of models.get(asset).geometry){
      for(let k=0;k<s.length;k+=3){
        transform(p,u,3*s[k]);transform(q,u,3*s[k+1]);transform(r,u,3*s[k+2])
        const x=q[0]-p[0],y=q[1]-p[1],z=q[2]-p[2]
        const i=r[0]-p[0],v=r[1]-p[1],w=r[2]-p[2]
        const face=illumination(y*w-z*v,z*i-x*w,x*v-y*i)
        place(a,p[0],p[1],p[2],face)
        place(b,q[0],q[1],q[2],face)
        place(c,r[0],r[1],r[2],face)
        draw(a,b,c,j+3)
      }
    }
  }
}

// Orthographic projection along the light. The same samples shade the
// survey, the water and every placement in every camera.
function shadowMap(u,v,w,h,base,density,render){
  const scale=Math.min(density,2048/Math.max(w,h))
  const width=Math.ceil(w*scale),height=Math.ceil(h*scale)
  const {depth,triangle,gx,gy}=target(width,height,true)
  const frame={place:(p,x,y,z)=>{
    p.x=(x-y/slope-u)*scale
    p.y=(z+y/slope-v)*scale
    // Keep the 32-bit height field local even for high surveyed datums.
    p.q=y-base
  },draw:triangle}
  render(frame)
  const bias=.16/scale
  return (x,y,z)=>{
    const a=(x-y/slope-u)*scale,c=(z+y/slope-v)*scale
    const i=Math.round(a),j=Math.round(c)
    if(i<1||j<1||i>=width-1||j>=height-1)return 0
    let occlusion=0,total=0
    for(let row=j-1;row<=j+1;row++)for(let col=i-1;col<=i+1;col++){
      const weight=(1.5-Math.abs(a-col))*(1.5-Math.abs(c-row))
      total+=weight
      // Each tap's receiver lies on a different part of a steep face.
      // Compare heights at the ray itself, not at the texel centre.
      const k=row*width+col
      const receiver=depth[k]+(a-col)*gx[k]+(c-row)*gy[k]
      occlusion+=weight*ramp(bias,bias*4,receiver-(y-base))
    }
    return occlusion/total
  }
}
// Fit a second light frame tightly around the built pieces. A handrail
// may be much narrower than a single shadow sample of a whole watershed.
export function shadows(scene){
  const [l,t,r,b]=scene.summary.bounds,[min,max]=scene.summary.elevation
  const pad=4+(max-min)/slope
  const terrain=shadowMap(l-max/slope-2,t+min/slope-2,r-l+pad,b-t+pad,min,6,frame=>terrainPass(scene,frame))
  if(!scene.placements.length)return terrain
  let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity
  propPass(scene,{place(_,x,y,z){
    const u=x-y/slope,v=z+y/slope
    left=Math.min(left,u);top=Math.min(top,v)
    right=Math.max(right,u);bottom=Math.max(bottom,v)
  },draw(){}})
  const local=shadowMap(left-2,top-2,right-left+4,bottom-top+4,min,48,frame=>propPass(scene,frame))
  return (x,y,z)=>Math.max(terrain(x,y,z),local(x,y,z))
}
