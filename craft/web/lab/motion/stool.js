// What she sits on: a wooden stool that stands on the ground. It is there when a clip needs it, stays when she gets up, and is left behind when she walks on,
// because the ground carries it away under her. `clear` puts it away as soon as nobody needs it. With `&seat=1` in the address it has stood there from the beginning.

import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'

const TOP=.036,LEG=.034,IN=.03,FAR=4,SIZE=1.3 // metres: the board, a leg, how far the legs stand in, where nobody sees it any more, the shade on the ground

// Oiled oak: long fibres, a few darker rings, pores as short strokes.
function wood(T){
  const w=256,h=1024,c=Object.assign(document.createElement('canvas'),{width:w,height:h}),x=c.getContext('2d'),d=x.createImageData(w,h)
  let r=9;const next=()=>(r=r*48271%2147483647)/2147483647,line=n=>{const a=Float32Array.from({length:n+1},next);return u=>{const f=u*n,i=Math.min(n-1,Math.floor(f)),t=f-i;return a[i]+(a[i+1]-a[i])*t*t*(3-2*t)}}
  const ring=line(9),fibre=line(90),fine=line(256),bend=line(5)
  for(let j=0;j<h;j++){const off=.05*bend(j/h);for(let i=0;i<w;i++){
    const u=Math.min(1,Math.max(0,i/w*.94+off)),v=.93+.1*(ring(u)-.5)+.09*(fibre(u)-.5)+.05*(fine(u)-.5)+.02*(next()-.5),o=4*(j*w+i)
    d.data[o]=186*v;d.data[o+1]=163*v*v;d.data[o+2]=137*v*v*v;d.data[o+3]=255
  }}
  x.putImageData(d,0,0);x.lineWidth=1
  for(let n=0;n<700;n++){x.strokeStyle=`rgba(92,60,34,${.08+.16*next()})`;const a=w*next(),b=h*next();x.beginPath();x.moveTo(a,b);x.lineTo(a+.6*(next()-.5),b+6+18*next());x.stroke()}
  const t=new T.CanvasTexture(c);t.colorSpace=T.SRGBColorSpace;t.wrapS=t.wrapT=T.RepeatWrapping;t.anisotropy=8
  return t
}

// How much light the board and the legs take from the ground around them.
function shade(T,wide,deep,high,legs){
  const n=128,c=Object.assign(document.createElement('canvas'),{width:n,height:n}),x=c.getContext('2d'),d=x.createImageData(n,n)
  for(let j=0;j<n;j++)for(let i=0;i<n;i++){
    const px=((i+.5)/n-.5)*SIZE,pz=((j+.5)/n-.5)*SIZE;let closed=0
    for(let a=0;a<8;a++)for(let b=0;b<8;b++){const q=(px-((a+.5)/8-.5)*wide)**2+(pz-((b+.5)/8-.5)*deep)**2+high*high;closed+=wide*deep/64*high*high/(Math.PI*q*q)}
    let open=1-.8*closed
    for(const [lx,lz] of legs){const far=Math.max(0,Math.hypot(Math.max(0,Math.abs(px-lx)-LEG/2),Math.max(0,Math.abs(pz-lz)-LEG/2)));open*=1-.55*Math.exp(-far/.018)-.12*Math.exp(-far/.07)}
    const rim=Math.min(1,(.5*SIZE-Math.max(Math.abs(px),Math.abs(pz)))/.12)
    d.data[4*(j*n+i)+3]=255*(1-open)*rim
  }
  x.putImageData(d,0,0)
  return new T.CanvasTexture(c)
}

export class Stool{
  constructor(T,scene){Object.assign(this,{T,scene,is:null,group:null,way:[0,0],show:0,leaves:false})}
  clear(){this.leaves=!!this.is}
  build(seat){
    const {T}=this,g=this.group=new T.Group(),wide=Math.min(seat.wide,.44),deep=Math.min(seat.deep,.35),high=seat.high
    this.wood=wood(T);this.stuff=new T.MeshStandardMaterial({map:this.wood,roughness:.58})
    const add=(w,h,d,x,y,z,round=.004,along=0)=>{ // along: which way the fibres run
      const geo=new RoundedBoxGeometry(w,h,d,4,round),p=geo.attributes.position,uv=geo.attributes.uv,at=[p.array[0],0,0],o=.37*g.children.length
      const n=geo.attributes.normal,side=[0,0,0]
      for(let i=0;i<p.count;i++){
        at[0]=p.getX(i);at[1]=p.getY(i);at[2]=p.getZ(i);side[0]=n.getX(i);side[1]=n.getY(i);side[2]=n.getZ(i)
        if(Math.abs(side[along])>.8)uv.setXY(i,o+(1.6*at[1]+.2*at[along===2?0:2])/.3,o+at[along===2?0:2]/1.2) // sawn across: the rings
        else uv.setXY(i,o+(at[(along+1)%3]+at[(along+2)%3])/.3,o+at[along]/1.2)
      }
      const m=new T.Mesh(geo,this.stuff);m.position.set(x,y,z);m.castShadow=m.receiveShadow=true;g.add(m);return m
    }
    add(wide,TOP,deep,0,high-TOP/2,0,.011)
    const a=wide/2-IN-LEG/2,b=deep/2-IN-LEG/2,legs=[[-a,-b],[a,-b],[-a,b],[a,b]],long=high-TOP
    for(const [x,z] of legs)add(LEG,long,LEG,x,long/2,z,.005,1)
    for(const x of [-a,a]){add(.018,.045,2*b-LEG,x,long-.0225,0,.003,2);add(.016,.024,2*b-LEG,x,.15,0,.003,2)}
    for(const z of [-b,b])add(2*a-LEG,.045,.018,0,long-.0225,z,.003)
    add(2*a-.016,.024,.016,0,.15,0,.003)
    this.dark=new T.MeshBasicMaterial({map:shade(T,wide,deep,high,legs),color:0x120d0a,transparent:true,depthWrite:false})
    const s=new T.Mesh(new T.PlaneGeometry(SIZE,SIZE),this.dark);s.rotation.x=-Math.PI/2;s.position.y=.0006;s.renderOrder=-.5;g.add(s)
    this.deep=deep;this.scene.add(g)
  }
  // seat: what the clip asks for, or null; way: how far the ground has gone by
  step(dt,seat,way,at_once=false){
    if(seat){
      const gone=this.is?Math.hypot(this.is.x-(way[0]-this.way[0])-seat.x,this.is.front-(way[1]-this.way[1])-seat.front):9
      if(gone>.02||seat.yaw!==this.is?.yaw){if(!this.group)this.build(seat);this.is=seat;this.way=[...way];this.show=0}
    }
    if(!this.is)return
    const g=this.group,x=this.is.x-(way[0]-this.way[0]),z=this.is.front-(way[1]-this.way[1])
    if(!seat&&Math.hypot(x,z)>FAR){this.is=null;g.visible=false;return}
    const goes=this.leaves&&!seat
    this.show=at_once?1:Math.min(1,Math.max(0,this.show+(goes?-dt:dt)/.3))
    if(goes&&!this.show){this.is=null;this.leaves=g.visible=false;return}
    g.rotation.y=this.is.yaw??0
    g.position.set(x-this.deep/2*Math.sin(g.rotation.y),0,z-this.deep/2*Math.cos(g.rotation.y));g.visible=this.show>0
    this.stuff.transparent=this.show<1;this.stuff.opacity=this.dark.opacity=this.show*this.show*(3-2*this.show)
  }
  end(){
    if(!this.group)return
    this.scene.remove(this.group);this.group.traverse(o=>o.geometry?.dispose());this.wood.dispose();this.stuff.dispose();this.dark.map.dispose();this.dark.dispose()
  }
}
