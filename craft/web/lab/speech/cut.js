// Draws the mouth cut open from front to back: lips, teeth and the edge the lower lip should reach. For finding out why a contact misses.
//     const {cuts}=await import('/lab/speech/cut.js'); await cuts(talk,[{take:'boxes-moira',t:.85,x:0}])

import {Gauge} from './measure.js'

export async function cuts(talk,shots,{k=18,w=430,h=430}={}){
  const {stage,part}=talk,{T,joints,skeleton}=stage,G=new Gauge(stage,await (await fetch('/lab/speech/lips.json')).json(),stage.others.expressions.face.space.about.places)
  const cv=document.getElementById('cuts')??document.body.appendChild(Object.assign(document.createElement('canvas'),{id:'cuts'})),c=cv.getContext('2d'),out=[]
  cv.width=w*shots.length;cv.height=h
  cv.style.cssText=`position:fixed;left:0;top:0;z-index:99;opacity:1;transition:none;width:${w*shots.length/2}px;height:auto`
  c.fillStyle='#111';c.fillRect(0,0,cv.width,h)
  talk.hold(true)
  shots.forEach(({take:name,t,x=0},i)=>{
    const take=part.takes.find(q=>q.file===name+'.wav')
    part.show(take,t);talk.advance(.2);const m=G.read(3),head=new T.Matrix4().fromArray(joints,16*G.head).invert(),e=G.edge(x),seen=new Map()
    c.save();c.beginPath();c.rect(i*w,0,w,h);c.clip()
    const Z=z=>i*w+w*.42+(z-e[1])*k,Y=y=>h*.5-(y-e[0])*k
    const line=(cut,colour)=>{c.strokeStyle=colour;c.lineWidth=2;c.beginPath();for(const [a,b] of cut){c.moveTo(Z(a[1]),Y(a[0]));c.lineTo(Z(b[1]),Y(b[0]))}c.stroke()}
    for(const [n,b,colour] of [['UpperTeethGums','Head','#fff'],['LowerTeethGums','Jaw','#9d9']]){
      const g=stage.meshes[n].geometry,P=g.attributes.position,I=g.index.array,M=new T.Matrix4().fromArray(joints,16*skeleton.bones.findIndex(q=>q.name===b)).premultiply(head),v=new T.Vector3(),cut=[]
      const at=q=>{v.fromBufferAttribute(P,q).applyMatrix4(M);return [1000*v.x,1000*v.y,1000*v.z]}
      for(let q=0;q<I.length;q+=3){const p=[at(I[q]),at(I[q+1]),at(I[q+2])],hit=[];for(let r=0;r<3;r++){const A=p[r],B=p[(r+1)%3];if((A[0]<x)!==(B[0]<x)){const f=(x-A[0])/(B[0]-A[0]);hit.push([A[1]+f*(B[1]-A[1]),A[2]+f*(B[2]-A[2])])}}if(hit.length===2)cut.push(hit)}
      line(cut,colour)
    }
    line(G.cut(G.up,x,seen),'#e88');line(G.cut(G.low,x,seen),'#8ce')
    c.fillStyle='#fd4';c.beginPath();c.arc(Z(e[1]),Y(e[0]),5,0,7);c.fill()
    c.strokeStyle='#666';c.beginPath();c.moveTo(i*w+20,h-20);c.lineTo(i*w+20+5*k,h-20);c.stroke()
    c.fillStyle='#fff';c.font='20px sans-serif';c.fillText(`${take.sounds.find(s=>t>=s[1]&&t<s[2])?.[0]??''} ${t} s, x ${x}`,i*w+12,26);c.fillText('5 mm',i*w+20,h-28)
    c.restore()
    out.push({gap:+m.gap.toFixed(2),tooth:m.tooth.map(v=>+v.toFixed(2))})
  })
  part.show(null)
  return out
}
