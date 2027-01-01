// Puts the page's camera where a photograph's was, so that the two can be laid side by side. Works on the playground and on the skin page.
//   const {match}=await import('/lab/skin/match.js'); const canvas=await match(play,{eyes:[[819,977],[1210,973]],size:[2048,2048],light:'Window'})
// eyes: where the middle of each iris lies in the photograph, the one on the picture's left first. fov: how much the photograph's lens took in from
// top to bottom, in degrees; portraits are mostly taken with 10 to 20.

export async function match(page,{eyes,size,fov=16,yaw=0,pitch=0,light,turn,frames=24,still=true}){
  const s=page.stage,R=s.renderer,c=s.camera,rig=page.rig,T=page.T,u=s.uniforms,[w,h]=size
  if(!(u.suitKept.value>0||u.suit.value>0))throw Error('nobody is pictured unclothed')
  const was={ratio:R.getPixelRatio(),size:R.getSize(new T.Vector2()),fov:c.fov,inset:rig.inset,goal:{...rig.goal,at:rig.goal.at.clone()}}
  const run=page.advance?n=>page.advance(n/60):n=>page.run(n)
  page.hold(true)
  R.setPixelRatio(1);R.setSize(w,h,false);c.fov=fov;rig.size(w,h,{left:0,right:0,top:0,bottom:0})
  if(light&&s.light?.use&&s.light.name!==light)s.light.use(light)
  if(turn!=null){s.light.angle=turn[0];s.light.height=turn[1];s.light.place(true)}
  if(still)s.play?.('Still')
  const L=new T.Vector3(),M=new T.Vector3(),mid=new T.Vector3(),apart=Math.hypot(eyes[0][0]-eyes[1][0],eyes[0][1]-eyes[1][1]),want=[(eyes[0][0]+eyes[1][0])/2,(eyes[0][1]+eyes[1][1])/2]
  const set=(at,dist)=>{for(const g of [rig.goal,rig.now]){g.at.copy(at);g.yaw=yaw;g.pitch=pitch;g.dist=dist}}
  run(2)
  for(let i=0;i<8;i++){ // where the eyes are now, then closer or further and sideways until they lie where they should
    s.bone('EyeLeft').getWorldPosition(L);s.bone('EyeRight').getWorldPosition(M);mid.addVectors(L,M).multiplyScalar(.5)
    const tan=Math.tan(fov*Math.PI/360),dist=i?rig.now.dist:h*L.distanceTo(M)/(2*tan*apart)
    if(!i){set(mid,dist);run(1);continue}
    const a=L.clone().project(c),b=M.clone().project(c),px=v=>[(v.x+1)/2*w,(1-v.y)/2*h],p=px(a),q=px(b),now=Math.hypot(p[0]-q[0],p[1]-q[1]),k=2*tan*dist/h
    const at=rig.now.at.clone(),e=c.matrixWorld.elements
    at.addScaledVector(new T.Vector3(e[0],e[1],e[2]),((p[0]+q[0])/2-want[0])*k).addScaledVector(new T.Vector3(e[4],e[5],e[6]),(want[1]-(p[1]+q[1])/2)*k)
    set(at,dist*now/apart);run(1)
  }
  run(frames)
  const out=document.createElement('canvas');out.width=w;out.height=h
  out.getContext('2d',{willReadFrequently:true}).drawImage(R.domElement,0,0)
  const spots={}
  for(const n of ['EyeLeft','EyeRight'])spots[n]=s.bone(n).getWorldPosition(new T.Vector3()).project(c).toArray().slice(0,2).map((v,i)=>i?(1-v)/2*h:(v+1)/2*w)
  R.setPixelRatio(was.ratio);R.setSize(was.size.x,was.size.y,false);c.fov=was.fov;rig.size(was.size.x,was.size.y,was.inset);Object.assign(rig.goal,was.goal)
  page.hold(false)
  out.spots=spots
  return out
}
// For stills: sends a canvas to a receiver on this machine.
export async function send(canvas,name){
  const b=await (await fetch(canvas.toDataURL('image/jpeg',.95))).blob()
  await fetch(`http://127.0.0.1:5987/${name}.jpg`,{method:'POST',mode:'no-cors',body:b})
  return `${name} ${canvas.width}x${canvas.height}`
}
// A camera on another part of the body for beside.html, which keeps its cameras in the space of the head. Afterwards beside.show(name) takes it.
//   part(beside,'arm',{at:[bone,bone,share],from:[1,0,.4],tall:.26,aspect:.8})   at: a place between two bones; from: where the camera stands, in the room
export function part(beside,name,{at,from,tall,aspect=.8,fov=12,shift=[0,0,0]}){
  const s=beside.stage,V=beside.T.Vector3,shot=beside.book.head??Object.values(beside.book)[0]
  const [a,b,k=0]=at,p=s.bone(a).getWorldPosition(new V()).lerp(s.bone(b??a).getWorldPosition(new V()),k).add(new V(...shift))
  const back=new V(...from).normalize(),right=new V(0,1,0).cross(back).normalize(),up=back.clone().cross(right),far=tall/2/Math.tan(fov*Math.PI/360)
  const o=s.follow('Head',[0,0,0]).clone(),axes=[[1,0,0],[0,1,0],[0,0,1]].map(v=>s.follow('Head',v).clone().sub(o)),local=v=>axes.map(e=>e.dot(v))
  beside.book[name]={...shot,camera:{...shot.camera,position:local(p.clone().addScaledVector(back,far).sub(o)),right:local(right),up:local(up),back:local(back),fov_y_deg:fov,aspect,metres_away:far}}
  return beside.book[name].camera
}
// Takes a picture of such a part, never of a body without its underwear. The light's own angle can be turned.
export async function limb(beside,name,q,{light='Studio',angle,height,file=name,high=1792}={}){
  const u=beside.stage.uniforms
  if(!(u.suitKept?.value>0||u.suit?.value>0))throw Error('nobody is pictured unclothed')
  part(beside,name,q);await beside.show(name,{light,angle,height})
  return send(beside.pair(high).ours,file)
}
