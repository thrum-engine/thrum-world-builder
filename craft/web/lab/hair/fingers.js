// What takes hold of her hair: a finger's way that was laid out for her own head (hang.json, made by hair_hang.ways), or the visitor's own comb. The hair itself is worked out in hair.rs and stays where it is
// put.

import * as T from 'three'

const TEETH=3,APART=.016,THICK=.007,BEFORE=.03,BEHIND=.08 // a comb: how many teeth, how far apart, how thick, and how far each reaches towards the eye and into the hair, metres
const PAUSE=.2 // seconds between two strokes, in which the hair falls
const A=new T.Vector3(),B=new T.Vector3(),M=new T.Matrix4()
const begun=stroke=>({stroke,far:stroke.points.reduce((far,p,k,all)=>(far.push(k?far[k-1]+Math.hypot(...p.map((v,c)=>v-all[k-1][c])):0),far),[])})
export class Fingers{
  constructor(guides,ways){Object.assign(this,{guides,ways,running:[],comb:null})}

  // Behind an ear or back over a shoulder, one hand for each name, and one stroke after the other. Settles once the last one has left.
  play(...names){
    this.stop()
    return Promise.all(names.filter(n=>this.ways[n]).map((name,i)=>new Promise(done=>{this.running[i]={way:this.ways[name],...begun(this.ways[name].strokes[0]),nth:0,t:0,done}})))
  }
  stop(){this.running.forEach((f,i)=>{if(f){this.guides.touch(i,null);f.done()}});this.running=[]}
  step(dt){
    this.running.forEach((f,i)=>{
      if(!f)return
      f.t+=dt
      if(f.t<=0)return
      const {way:{axis,neck,strokes},stroke:{points,half,radius,cling,seconds,waits},far}=f
      if(f.t>seconds+waits){
        this.guides.touch(i,null)
        if(++f.nth<strokes.length)Object.assign(f,begun(strokes[f.nth]),{t:-PAUSE})
        else{this.running[i]=null;f.done()}
        return
      }
      let u=Math.min(1,f.t/seconds),k=1;u=u*u*(3-2*u)*far.at(-1)
      while(k<far.length-1&&far[k]<u)k++
      const s=(u-far[k-1])/(far[k]-far[k-1]||1),at=points[k].map((v,c)=>points[k-1][c]+(v-points[k-1][c])*s),{bone,unbind}=this.guides.bones[neck?1:0]
      M.multiplyMatrices(bone.matrixWorld,unbind)
      const end=(e,out)=>out.set(...at.map((v,c)=>v+e*half*axis[c])).applyMatrix4(M)
      this.guides.touch(i,{from:end(-1,A),to:end(1,B),radius,cling})
    })
  }

  // The comb goes into the hair that lies nearest beneath the pointer, or says that there is none.
  take(ray,near=.016){
    const {guides}=this,x=guides.view('out'),n=4*guides.count*guides.points,o=ray.origin,d=ray.direction
    let best=1e9
    for(let i=0;i<n;i+=4){
      const a=x[i]-o.x,b=x[i+1]-o.y,c=x[i+2]-o.z,t=a*d.x+b*d.y+c*d.z
      if(t<best&&t>0&&a*a+b*b+c*c-t*t<near*near)best=t
    }
    if(best>1e8)return false
    this.stop();this.comb={far:best,was:null,across:new T.Vector3(0,1,0)}
    return true
  }
  drag(ray){
    const c=this.comb
    if(!c)return
    const d=ray.direction,at=ray.origin.clone().addScaledVector(d,c.far)
    // Its teeth stand in a row square to where it goes.
    if(c.was){A.crossVectors(d,B.subVectors(at,c.was));const l=A.length();if(l>2e-4){A.divideScalar(l);if(A.dot(c.across)<0)A.negate();c.across.lerp(A,.2).normalize()}}
    c.was=at
    for(let i=0;i<TEETH;i++){
      const p=at.clone().addScaledVector(c.across,(i-(TEETH-1)/2)*APART)
      this.guides.touch(i,{from:A.copy(p).addScaledVector(d,-BEFORE),to:B.copy(p).addScaledVector(d,BEHIND),radius:THICK,cling:.45})
    }
  }
  drop(){if(this.comb)for(let i=0;i<TEETH;i++)this.guides.touch(i,null);this.comb=null}

  // As she came from the hairdresser.
  style(){this.stop();this.drop();this.guides.restyle()}
}
