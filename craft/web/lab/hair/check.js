// Does hair pass through the body? Plays head movements and wind frame by frame and measures every guide point and every drawn clump
// against the skin as it is posed at that moment. In the console: await study.check()

import * as T from 'three'

// Let the page breathe. A timer waits a whole second in a tab nobody looks at; a message does not.
export const rest_=()=>new Promise(r=>{const c=new MessageChannel();c.port1.onmessage=()=>{c.port1.close();r()};c.port2.postMessage(0)})

// Nearest of a set of moving points, by cells of one size.
class Near{
  constructor(count,cell){this.at=new Float32Array(3*count);this.up=new Float32Array(3*count);this.count=count;this.cell=cell}
  key(x,y,z){return ((x+512)*1048576+(y+512)*1024+(z+512))}
  sort(){
    const g=this.grid=new Map(),{at,cell}=this
    for(let i=0;i<this.count;i++){const k=this.key(Math.floor(at[3*i]/cell),Math.floor(at[3*i+1]/cell),Math.floor(at[3*i+2]/cell)),l=g.get(k);l?l.push(i):g.set(k,[i])}
  }
  // How far under the skin, or null if there is no skin within a cell's length. `slip` is how far to the side the skin point may lie.
  under(x,y,z,slip){
    const {at,up,cell}=this,a=Math.floor(x/cell),b=Math.floor(y/cell),c=Math.floor(z/cell)
    let best=cell*cell,k=-1
    for(let i=-1;i<2;i++)for(let j=-1;j<2;j++)for(let l=-1;l<2;l++)for(const q of this.grid.get(this.key(a+i,b+j,c+l))??[]){
      const e=(at[3*q]-x)**2+(at[3*q+1]-y)**2+(at[3*q+2]-z)**2
      if(e<best){best=e;k=q}
    }
    if(k<0)return null
    const d=(x-at[3*k])*up[3*k]+(y-at[3*k+1])*up[3*k+1]+(z-at[3*k+2])*up[3*k+2]
    return best-d*d<slip*slip?Math.max(0,-d):0
  }
}

export async function check(study,{seconds=4,every=6,plays=null}={}){
  const {stage,hair}=study,{surface}=stage,{guides,long}=hair,R=stage.renderer,head=guides.bones[0]
  study.pause(true)
  // Skin that hair can reach, by its place on the resting body: all of it for what lies close, a third for what lies deep.
  const rest=surface.position,y0=new T.Vector3().setFromMatrixPosition(new T.Matrix4().copy(head.unbind).invert()).y-.42,near=[]
  for(let v=0;v<surface.count;v++)if(rest[3*v+1]>y0&&Math.abs(rest[3*v])<.3)near.push(v)
  const fine=new Near(near.length,.014),wide=new Near(Math.floor(near.length/3),.05),n3=[0,0,0]
  const K=long.size.points,{width,height}=long.shape,drawn=new Float32Array(4*width*height),clumps=long.uniforms.clumps.value
  const take=()=>{
    near.forEach((v,i)=>{
      const o=surface.pose(v);surface.facing(v,n3)
      const h=guides.suit.at[v]*guides.suit.worn // what is worn counts as skin
      for(let c=0;c<3;c++){fine.at[3*i+c]=surface.p[o+c]+h*n3[c];fine.up[3*i+c]=n3[c]}
      if(i%3===0&&i/3<wide.count)for(let c=0;c<3;c++){wide.at[i+c]=fine.at[3*i+c];wide.up[i+c]=n3[c]}
    })
    fine.sort();wide.sort()
  }
  const worn=new Set(hair.data.arrays['strand.clump']) // a clump without hairs is not drawn
  const depth=(x,y,z)=>fine.under(x,y,z,.0065)??wide.under(x,y,z,.02)??0
  plays??=[['Still',0,0],['Turn',0,0],['Snap',0,0],['Nod',0,0],['Tilt',0,0],['Shake',0,0],['Around',0,0],['Still',1,-60],['Still',1,180],['Still',1,0],['Around',1,120],['Around',0,0,true]] // the last one without easing into it: a cut
  const torn=()=>guides.raw.torn?.()??0,step=[...Array(guides.count)].map((_,g)=>hair.data.arrays['guide.look'][2*g])
  // How much guide points shake: the change of their speed from one frame to the next, as the head sees them, millimetres a frame. Smooth
  // movement changes speed little; what trembles or jumps changes it all the time.
  const seen=n=>new Float32Array(3*n),now=seen(guides.count*guides.points),m1=seen(now.length/3),m2=seen(now.length/3)
  const shake=()=>{
    const o=guides.view('out'),e=back.copy(guides.head).invert().elements,all=[]
    m2.set(m1);m1.set(now)
    for(let i=0,a=0,b=0;a<now.length;i++,a+=3,b+=4){
      const x=o[b],y=o[b+1],z=o[b+2]
      now[a]=e[0]*x+e[4]*y+e[8]*z+e[12];now[a+1]=e[1]*x+e[5]*y+e[9]*z+e[13];now[a+2]=e[2]*x+e[6]*y+e[10]*z+e[14]
      if(i%guides.points>1&&i%3===0)all.push(Math.hypot(now[a]-2*m1[a]+m2[a],now[a+1]-2*m1[a+1]+m2[a+1],now[a+2]-2*m1[a+2]+m2[a+2]))
    }
    return all
  }
  const out={},wind=[stage.wind.level,stage.wind.heading],worst=[],back=new T.Matrix4(),q=new T.Vector3()
  for(const [move,level,heading,jump] of plays){
    study.turn(move,jump);stage.wind.level=level;stage.wind.heading=heading
    const g={points:0,over1:0,deepest:0,long:0,torn:torn(),led:guides.raw.led_out?.()??0},c={points:0,over1:0,over3:0,deepest:0}
    let deep=null,shakes=[]
    for(let f=0;f<seconds*60;f++){
      const look=f%every===every-1
      study.advance(1/60,false)
      const s=shake()
      if(f>30)for(let i=f%7;i<s.length;i+=7)shakes.push(s[i])
      if(!look)continue
      take()
      const p=guides.view('out'),P=guides.points
      // Segments pulled past one and a half times their length: a strand hooked through something.
      for(let i=0;i<guides.count;i++)for(let k=1;k<P-1;k++){const o=4*(i*P+k);if(Math.hypot(p[o+4]-p[o],p[o+5]-p[o+1],p[o+6]-p[o+2])>1.5*step[i])g.long++}
      for(let i=0;i<guides.count*P;i++)if(i%P>1){const d=depth(p[4*i],p[4*i+1],p[4*i+2]);g.points++;if(d>.001)g.over1++;if(d>g.deepest)g.deepest=d}
      R.readRenderTargetPixels(long.shape,0,0,width,height,drawn)
      for(let i=0;i<clumps;i++)if(worn.has(i))for(let k=5;k<K;k+=2){
        const o=4*((i%2048)*width+K*Math.floor(i/2048)+k),d=depth(drawn[o],drawn[o+1],drawn[o+2])
        c.points++;if(d>.001)c.over1++;if(d>.003)c.over3++
        if(d>c.deepest){c.deepest=d;q.set(drawn[o],drawn[o+1],drawn[o+2]).applyMatrix4(back.copy(guides.head).invert());deep={clump:i,point:k,resting_mm:q.toArray().map(v=>Math.round(1000*v))}}
      }
      await rest_()
    }
    const pc=(a,b)=>+(100*a/b).toFixed(3),mm=d=>+(1000*d).toFixed(2),name=`${move}${level?`, wind from ${heading}`:''}${jump?' after a cut':''}`
    shakes.sort((a,b)=>a-b)
    const at=q=>mm(shakes[Math.floor(q*(shakes.length-1))]??0)
    out[name]={overlong:g.long,lost:torn()-g.torn,led:(guides.raw.led_out?.()??0)-g.led,shake_mm:[at(.5),at(.95),at(.995)],guides_over_1mm_pc:pc(g.over1,g.points),guides_deepest_mm:mm(g.deepest),clumps_over_1mm_pc:pc(c.over1,c.points),clumps_over_3mm_pc:pc(c.over3,c.points),clumps_deepest_mm:mm(c.deepest)}
    if(deep)worst.push([name,mm(c.deepest),deep])
  }
  ;[stage.wind.level,stage.wind.heading]=wind
  study.turn('Still')
  study.pause(false)
  return {table:Object.entries(out).map(([k,v])=>`${k}: guides ${v.guides_over_1mm_pc}% over 1 mm, deepest ${v.guides_deepest_mm}; drawn ${v.clumps_over_1mm_pc}% over 1, ${v.clumps_over_3mm_pc}% over 3, deepest ${v.clumps_deepest_mm}; overlong ${v.overlong}, lost ${v.lost}, led out ${v.led}, shake ${v.shake_mm.join(' / ')} mm`),worst:worst.map(w=>JSON.stringify(w))}
}
