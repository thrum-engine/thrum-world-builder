// Bake individual florets onto one convex disc. They would be smaller
// than a pixel at arm's length. Geometry carries relief at the rim.
import {clamp,random,noise,TAU,plus,scale,blend,point} from './math.mjs'

export function pollen(data,n){
  const pitch=n/2,ring=.45*pitch,count=184
  const shade=new Float32Array(pitch*pitch)
  const colour=(i,r,g,b)=>{
    data[3*i]=clamp(Math.round(r),0,255)
    data[3*i+1]=clamp(Math.round(g),0,255)
    data[3*i+2]=clamp(Math.round(b),0,255)
  }
  for(let y=0;y<pitch;y++)for(let x=0;x<pitch;x++){
    const i=(pitch+y)*n+pitch+x
    const d=Math.hypot(x-pitch*.5,y-pitch*.5)/ring
    const age=clamp(d**3)*.65+.35*noise(x*.1,y*.1,1)
    colour(i,184+41*age,97+53*age,9+16*age)
  }
  for(let k=0;k<count;k++){
    const f=random('pollen',k),d=Math.sqrt((k+.24)/count),a=2.39996323*k+f(-.009,.009)
    const radius=ring/Math.sqrt(count)*f(.96,1.27)
    const x0=pitch*.5+d*.975*ring*Math.cos(a),y0=pitch*.5+d*.975*ring*Math.sin(a)
    const age=clamp(d+f(-.33,.16)),phase=f(0,TAU)
    for(let y=Math.max(0,Math.floor(y0-radius));y<=Math.min(pitch-1,y0+radius);y++){
      for(let x=Math.max(0,Math.floor(x0-radius));x<=Math.min(pitch-1,x0+radius);x++){
        const X=(x+.5-x0)/radius,Y=(y+.5-y0)/radius,t=Math.atan2(Y,X)
        const r=Math.hypot(X,Y),lobes=.5+.5*Math.cos(t*5+phase)
        const profile=.8+.24*lobes
        if(r>profile)continue
        const local=y*pitch+x,v=1-r/profile
        const petal=Math.exp(-((r-.52*profile)**2)/.049)*(.57+.43*lobes)
        const core=clamp(1.05-r*4)*age
        const h=.55*v+petal+core*.48
        if(h<=shade[local])continue
        shade[local]=h
        const grain=noise(x*.81,y*.81,18)-.45
        const tone=petal*.82+v*.39+core*.43+grain*.39
        colour((y+pitch)*n+pitch+x,197+tone*66+12*age,99+tone*87+age*38,4+10*tone+33*core+18*petal)
      }
    }
  }
}

export function flowerDisc(m,p,N,at,radius,wind,level,id){
  const count=[26,10,6][level],rings=[5,2,1][level]
  const ink=[1,.98,.89]
  const hub=m.vertex(plus(p,N,.00215),N,.75,.75,ink,wind)
  let previous
  const rim=[]
  for(let row=1;row<=rings;row++){
    const amplitude=row/rings,begin=m.count
    const outer=amplitude===1
    for(let k=0;k<count;k++){
      const angle=k*TAU/count
      const axis=at(angle),r=amplitude*radius
      const wave=outer?1+.022*Math.sin(7*angle+id):1
      const height=.00215-.00169*amplitude**3
      const ripple=level?0:.000135*Math.sin(13*angle+row*2.7+id)
      const location=plus(plus(p,N,height+ripple),axis,r*wave)
      if(outer)rim.push(location)
      const normal=plus(N,axis,3*.00169/radius*amplitude**2).normalize()
      const pigment=scale(ink,1-.21*amplitude**6)
      m.vertex(location,normal,.75+.225*amplitude*Math.cos(angle),.75-.225*amplitude*Math.sin(angle),pigment,wind)
      const j=(k+1)%count
      if(row===1)m.i.push(hub,begin+k,begin+j)
      else m.quad(previous+k,begin+k,begin+j,previous+j)
    }
    previous=begin
  }
  // The cup and disc share the same scalloped rim, including movement.
  // Leave the central column out. It can otherwise show as a green halo.
  const stations=level===2?[[-.00573,.183], [0,1]]:[[-.00573,.192],[-.0034,.706],[0,1]]
  const start=m.count,segments=stations.length-1
  for(const [row,[depth,r]] of stations.entries()){
    for(let i=0;i<=count;i++){
      const index=i%count,t=index/count,axis=at(TAU*t)
      const v=row/segments
      const pos=row===segments?rim[index]:plus(plus(p,N,depth),axis,r*radius)
      const normal=plus(axis,N,-1.16+.86*v).normalize()
      const pigment=blend([.39,.54,.31],[.877,.971,.55],v)
      const k=m.vertex(pos,normal,.52+i/count*.46,.438-.234*v,pigment,wind)
      if(i&&row)m.quad(k-count-2,k-count-1,k,k-1)
    }
  }
  // Close the socket inside the green stalk. UVs form a shallow arc.
  const ring=m.count
  for(let i=0;i<count;i++){
    const a=TAU*i/count
    const location=point().fromArray(m.p,(start+i)*3)
    m.vertex(location,N.clone().negate(),.75+.117*Math.cos(a),.31+.118*Math.sin(a),[.56,.64,.41],wind)
    if(i>1)m.i.push(ring,ring+i,ring+i-1)
  }
}
