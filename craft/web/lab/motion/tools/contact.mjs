// The page's surface includes knuckle shapes, posture and moving flesh.
// A prop can agree with the recorded wrist and still cut through a hand.
// Keep this function self-contained. trace.mjs runs it in the viewer.
export function contactProbe(stage,T){
  const {skinIndex:J,skinWeight:W,position}=stage.surface
  const bones=stage.skeleton.bones
  const index=['LeftHand','RightHand'].map(side=>bones.map(b=>b.name.startsWith(side)))
  const hands=[[],[]],p=new T.Vector3()
  for(let i=0;i<position.length/3;i++){
    let k=4*i
    for(let j=1;j<4;j++)if(W[4*i+j]>W[k])k=4*i+j
    for(let a=0;a<2;a++)if(index[a][J[k]])hands[a].push(i)
  }
  const mm=x=>Math.round(x*1e6)/1000
  return (frame,clip,at)=>{
    const {grip,radius}=clip.row.ball
    if(!at||!(radius>0)||!grip?.length)throw Error('Missing prop or grip')
    const t=Math.max(0,Math.min(grip.length-1,clip.action.time*clip.row.fps))
    const i=Math.floor(t),j=Math.min(i+1,grip.length-1)
    const row=[frame]
    for(let a=0;a<2;a++){
      let nearest=Infinity,floor=Infinity
      for(const v of hands[a]){
        stage.posed(v,p)
        nearest=Math.min(nearest,p.distanceToSquared(at))
        floor=Math.min(floor,p.y)
      }
      const weight=grip[i][a]+(grip[j][a]-grip[i][a])*(t-i)
      row.push(weight,mm(Math.sqrt(nearest)-radius),mm(floor))
    }
    if(!row.every(Number.isFinite))throw Error('Invalid hand measurement')
    return row
  }
}
