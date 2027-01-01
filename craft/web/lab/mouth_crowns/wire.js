// Triangles near one corner of the mouth as the card has placed them, seen from the front: for the console of my own page.
window.wire=(name,{side=-1,wide=.022,tall=.03,h=900,from=[0,0]}={})=>{
  const {stage}=play,{T}=stage,m=stage.others.mouth,{lips,jaw,face}=m,W=512,H=lips.high,R=face.rest,buf=new Float32Array(4*W*H)
  stage.renderer.readRenderTargetPixels(lips.target,0,0,W,H,buf)
  const A=new T.Matrix3(),p=new T.Vector3(),e=jaw.turn.elements,P=new Map(),c=lips.now[0][side<0?0:32]
  const pos=v=>{let q=P.get(v);if(q)return q;const o=4*v,w=R[o+3];for(let k=0;k<9;k++)A.elements[k]=w*e[k]+(k%4?0:1-w);p.set(R[o]+buf[o],R[o+1]+buf[o+1],R[o+2]+buf[o+2]).applyMatrix3(A).addScaledVector(jaw.move,w);q=[p.x,p.y,p.z];P.set(v,q);return q}
  const ix=stage.body.geometry.index.array,tris=[],x0=c.x+from[0],y0=c.y+from[1]
  for(let t=0;t<ix.length;t+=3){const a=ix[t];if(Math.abs(R[4*a]-c.x)>.05||Math.abs(R[4*a+1]-c.y)>.05||R[4*a+2]<.08)continue
    const q=[0,1,2].map(k=>pos(ix[t+k]));if(q.every(v=>Math.abs(v[0]-x0)>wide/2||Math.abs(v[1]-y0)>tall/2))continue
    tris.push([q,[0,1,2].map(k=>ix[t+k]),(q[0][2]+q[1][2]+q[2][2])/3])}
  tris.sort((a,b)=>a[2]-b[2])
  const s=h/tall,cv=document.createElement('canvas');cv.width=Math.round(wide*s);cv.height=h;const g=cv.getContext('2d');g.fillStyle='#fff';g.fillRect(0,0,cv.width,h);g.lineWidth=1
  for(const [q,v] of tris){
    const X=q.map(p=>[(p[0]-x0)*s+cv.width/2,h/2-(p[1]-y0)*s]),area=(X[1][0]-X[0][0])*(X[2][1]-X[0][1])-(X[2][0]-X[0][0])*(X[1][1]-X[0][1])
    const inkd=v.filter(k=>lips.ink[4*k]>0).length,up=v.reduce((t,k)=>t+lips.follow[4*k+1]-lips.follow[4*k+2],0)/3,back=area>0
    g.beginPath();g.moveTo(...X[0]);g.lineTo(...X[1]);g.lineTo(...X[2]);g.closePath()
    g.fillStyle=inkd===3?(up>0?'#a33':'#36a'):inkd?(up>0?'#e88':'#8ae'):(up>0?'#fc9':'#cf9');if(back)g.fillStyle='#777';g.globalAlpha=.93;g.fill();g.globalAlpha=1;g.strokeStyle='#0006';g.stroke()
  }
  for(const l of [0,1])lips.now[l].forEach((q,i)=>{const X=(q.x-x0)*s+cv.width/2,Y=h/2-(q.y-y0)*s;g.fillStyle=l?'#00f':'#f00';g.fillRect(X-3,Y-3,6,6)})
  return C.send(cv,name)
}
