// A sphere tracked in the same coordinates and at the same rate as a gesture.
export function centreAt(track,frame,p){
  const {centre}=track,f=Math.max(0,Math.min(frame,centre.length-1))
  const i=Math.floor(f),a=centre[i],b=centre[Math.min(i+1,centre.length-1)],t=f-i
  return p.set(a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),a[2]+t*(b[2]-a[2]))
}

export class Ball{
  constructor(T,scene,skeleton){
    this.T=T;this.scene=scene;this.mesh=null
    this.show=0
    this.palms=['Left','Right'].map(side=>({
      bone:skeleton.bones.find(b=>b.name===side+'Hand'),chain:[],local:new T.Vector3(),weight:0
    }))
    for(const h of this.palms)for(let b=h.bone;b;b=b.parent){
      h.chain.unshift(b)
      if(b.name==='Hips')break
    }
    this.p=new T.Vector3()
    this.at=new T.Vector3()
    this.q=new T.Quaternion()
    this.noTilt=new T.Vector3()
  }
  // The mixer has already been overlaid with breathing and shoulder
  // motion. Recover the local grip from the recorded rotations alone.
  filmed(h,sampler,time){
    sampler.hips(time,this.p)
    h.local.copy(this.at).sub(this.p)
    for(const bone of h.chain){
      if(bone.name!=='Hips')h.local.sub(bone.position)
      if(sampler.bone(bone.name,time,this.q))h.local.applyQuaternion(this.q.invert())
    }
  }
  fade(dt,on){
    this.show=Math.max(0,Math.min(1,this.show+(on?1:-1)*dt/.3))
    const m=this.mesh,s=this.show
    m.visible=s>0
    m.material.transparent=s<1
    m.material.opacity=s*s*(3-2*s)
  }
  step(dt,clip){
    const t=clip?.row.ball
    if(!t){if(this.mesh)this.fade(dt,false);return}
    const {T}=this
    if(!this.mesh){
      const shape=new T.SphereGeometry(1,48,32)
      const material=new T.MeshStandardMaterial({roughness:.58,metalness:0})
      const mesh=this.mesh=new T.Mesh(shape,material)
      mesh.castShadow=mesh.receiveShadow=true
      mesh.name='Ball'
      this.scene.add(mesh)
    }
    const m=this.mesh
    this.fade(dt,true)
    m.material.color.set(t.colour)
    m.scale.setScalar(t.radius)
    const frame=clip.action.time*clip.row.fps
    centreAt(t,frame,m.position)
    this.at.copy(m.position)
    // Keep the weight on the floor until the lift.
    const lift=Math.max(0,Math.min(1,(m.position.y-t.radius)/t.radius))
    const i=Math.floor(Math.min(frame,t.centre.length-1)),j=Math.min(i+1,t.centre.length-1)
    this.palms.forEach((h,k)=>{
      h.grip=h.bone&&t.grip?t.grip[i][k]+(t.grip[j][k]-t.grip[i][k])*(frame-i):0
      h.weight=lift*h.grip
      const d=t.clearance
      h.free=d?d[i][k]+(d[j][k]-d[i][k])*(frame-i):Infinity
      if(h.grip)this.filmed(h,clip.sampler,clip.action.time)
    })
  }
  carry(hands){
    const m=this.mesh
    if(!m?.visible)return
    const total=Math.max(1,this.palms[0].weight+this.palms[1].weight)
    m.position.copy(this.at)
    for(const h of this.palms)if(h.weight)
      m.position.addScaledVector(h.bone.localToWorld(this.p.copy(h.local)).sub(this.at),h.weight/total)
    m.position.y=Math.max(m.scale.y,m.position.y)
    // On the floor the arms have to reach. With two hands on the ball,
    // share the difference between where their respective grips lead.
    for(const h of this.palms)if(h.grip){
      const arm=hands.sides.find(side=>side.hand===h.bone)
      if(!arm)continue
      const off=h.bone.localToWorld(this.p.copy(h.local)).sub(m.position)
      const distance=off.length()
      if(distance<=1e-5)continue
      // The weight of the object transfers gradually. Solid contact
      // starts sooner. Only the space left between the fitted fingers
      // and the ball is available for the extra motion of a live pose.
      const remaining=Math.min(distance*(1-h.grip),h.free)
      off.multiplyScalar(remaining/distance-1)
      if(off.lengthSq()>1e-10)hands.carry({...arm,off,tilt:this.noTilt},true)
    }
  }
  end(){
    if(!this.mesh)return
    this.scene.remove(this.mesh)
    this.mesh.geometry.dispose()
    this.mesh.material.dispose()
    this.mesh=null
  }
}
