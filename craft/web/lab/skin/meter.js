// A colour meter for rendered skin: even white light from all around, a reading eight degrees off square with the shine included, averaged over
// a disc of skin. That is how the instruments behind the published numbers work, so the two can be set side by side.

import * as T from 'three'

// Mean and spread of L*, a*, b* at forehead, cheek, back of hand and inner arm. 960 people, spectrophotometer (Xiao 2017, CC BY).
const PEOPLE={
  'Caucasian, 188 to 960 people':{Forehead:[59.2,11.6,15.1,5.1,2.8,2.3],Cheek:[59.6,11.8,14.6,5.5,3.1,2.6],'Back of hand':[60.1,7.4,14.7,5.5,1.9,2.4],'Inner arm':[63,5.6,14,5.5,1.9,2.9]},
  Chinese:{Forehead:[56.4,11.7,16.3,3.2,2.1,1.4],Cheek:[58.9,11.4,14.2,3.1,2.1,1.5],'Back of hand':[57.9,9.3,16.1,3.5,1.9,1.6],'Inner arm':[60.9,7,15,3.4,1.7,1.8]},
  Kurdish:{Forehead:[56.1,11.3,16.4,4.5,2.1,2.2],Cheek:[58,11.7,15.8,4.4,2.3,2.1],'Back of hand':[57.3,8.6,16.5,5.5,1.9,1.9],'Inner arm':[60.6,6.5,16.4,4.8,1.6,2.3]},
  Thai:{Forehead:[56.8,11.6,17.7,4.1,2.2,1.8],Cheek:[60.7,10.5,17.2,4,2.3,2.1],'Back of hand':[57.6,9.4,19,4.5,1.7,1.8],'Inner arm':[61.9,7.1,17.4,3.7,1.7,2]}
}
// Lowest and highest face averages found in ten people of African descent (Wang, Leeds and Liverpool).
const AFRICAN={L:[28.9,49],C:[9.8,24.4],h:[49,57.5]}

const M=[[.4124564,.3575761,.1804375],[.2126729,.7151522,.072175],[.0193339,.119192,.9503041]],W=[.95047,1,1.08883]
export function lab(rgb){
  const f=M.map((r,i)=>{const t=(r[0]*rgb[0]+r[1]*rgb[1]+r[2]*rgb[2])/W[i];return t>216/24389?Math.cbrt(t):(24389/27*t+16)/116})
  const L=116*f[1]-16,a=500*(f[0]-f[1]),b=200*(f[1]-f[2])
  return {L,a,b,C:Math.hypot(a,b),h:Math.atan2(b,a)*180/Math.PI}
}
const band=([L,a,b,sl,sa,sb])=>{const C=Math.hypot(a,b),h=Math.atan2(b,a)*180/Math.PI,sc=Math.hypot(a*sa,b*sb)/C,sh=Math.hypot(b*sa,a*sb)/C/C*180/Math.PI;return {L:[L-2*sl,L+2*sl],C:[C-2*sc,C+2*sc],h:[h-2*sh,h+2*sh]}}

export class Meter{
  constructor(stage,part,lights){
    Object.assign(this,{stage,part,lights})
    this.eye=new T.PerspectiveCamera(9,1,.01,2)
    this.target=new T.WebGLRenderTarget(48,48,{type:T.FloatType})
    this.sites=this.find()
  }

  // The same places on everybody, found from the skeleton and the skin rather than by number.
  find(){
    const {stage}=this,{surface:S,skeleton}=stage,names=skeleton.bones.map(b=>b.name),n=S.count,at=k=>new T.Vector3().setFromMatrixPosition(new T.Matrix4().copy(skeleton.boneInverses[names.indexOf(k)]).invert())
    const lead=v=>{let b=0;for(let i=1;i<4;i++)if(S.skinWeight[4*v+i]>S.skinWeight[4*v+b])b=i;return names[S.skinIndex[4*v+b]]}
    const wrist=at('LeftHand'),a=at('LeftHandIndex1').sub(wrist),b=at('LeftHandPinky1').sub(wrist),up=new T.Vector3().crossVectors(a,b).normalize()
    const thumb=at('LeftHandThumb3').sub(wrist) // the thumb lies on the palm's side of the other fingers
    const palm=up.multiplyScalar(Math.sign(thumb.dot(up))),elbow=at('LeftForeArm'),bone=wrist.clone().sub(elbow),mid=at('LeftHandMiddle1').add(wrist).multiplyScalar(.5)
    const p=new T.Vector3(),q=new T.Vector3(),best={}
    const offer=(k,v,cost)=>{if(cost<(best[k]?.cost??1e9))best[k]={v,cost}}
    const eye=at('EyeLeft'),eyes=(eye.y+at('EyeRight').y)/2
    for(let v=0;v<n;v++){
      p.fromArray(S.position,3*v);q.fromArray(S.normal,3*v)
      const b=lead(v)
      if(b==='LeftForeArm'){const t=p.clone().sub(elbow).dot(bone)/bone.lengthSq();if(q.dot(palm)>.8)offer('Inner arm',v,Math.abs(t-.5)+.4*(1-q.dot(palm)))}
      else if(/^LeftHand/.test(b)){if(q.dot(palm)<-.9)offer('Back of hand',v,p.distanceTo(mid));if(q.dot(palm)>.9)offer('Palm',v,p.distanceTo(mid))}
      else if(/^(Head|Jaw)$/.test(b)&&q.z>.35){offer('Forehead',v,Math.hypot(p.x-eye.x*.4,p.y-eyes-.045));offer('Cheek',v,Math.hypot(p.x-eye.x*1.15,p.y-eyes+.036))}
    }
    return Object.fromEntries(['Forehead','Cheek','Back of hand','Inner arm','Palm'].filter(k=>best[k]).map(k=>[k,best[k].v]))
  }

  one(vertex,which){
    const {stage,part,lights,eye,target}=this,{renderer,scene,body}=stage,p=new T.Vector3(),n=new T.Vector3()
    stage.posed(vertex,p,n)
    const side=new T.Vector3(0,1,0).cross(n).normalize(),dir=n.clone().multiplyScalar(Math.cos(.14)).addScaledVector(side,Math.sin(.14))
    eye.position.copy(p).addScaledVector(dir,.11);eye.up.set(0,1,.001);eye.lookAt(p);eye.updateMatrixWorld()
    lights.side(which)
    const kept=body.material
    body.material=which==='new'?part.material:part.old
    renderer.setRenderTarget(target);renderer.render(scene,eye)
    body.material=kept
    const a=new Float32Array(4*48*48)
    renderer.readRenderTargetPixels(target,0,0,48,48,a)
    renderer.setRenderTarget(null)
    let c=[0,0,0],k=0
    for(let y=8;y<40;y++)for(let x=8;x<40;x++){const o=4*(48*y+x);if(Math.hypot(x-23.5,y-23.5)<16){c[0]+=a[o];c[1]+=a[o+1];c[2]+=a[o+2];k++}}
    return lab(c.map(v=>v/k))
  }

  read(known=true){
    const {stage,part,lights}=this,was=lights.name,ready=part.uniforms.skinReady,kept=ready.value
    lights.use('Even')
    ready.value=0 // held against the skin, the meter shades itself from nothing
    const rows=Object.entries(this.sites).map(([name,v])=>({name,old:this.one(v,'old'),now:this.one(v,'new')}))
    ready.value=kept
    if(was)lights.use(was)
    part.redo()
    // Set beside whichever measured group is nearest in colour. Very dark skin has only face ranges to go by.
    const face=rows.filter(r=>/Forehead|Cheek/.test(r.name)),L=face.reduce((s,r)=>s+r.now.L,0)/face.length
    let group='ten people of African descent, faces only'
    if(L>50){
      let best=1e9
      for(const [g,sites] of Object.entries(PEOPLE)){let e=0;for(const r of rows)if(sites[r.name]){const [l,a,b]=sites[r.name];e+=Math.hypot(r.now.L-l,r.now.a-a,r.now.b-b)}if(e<best){best=e;group=g}}
      for(const r of rows)if(PEOPLE[group][r.name])r.people=band(PEOPLE[group][r.name])
      group=`${group.split(',')[0]} skin, middle 95% of people`
    }else for(const r of face)r.people=AFRICAN
    return {rows,group,known}
  }
}
