// An action with alternating support can leave the actor at a new place
// and heading. A lean, a gesture or a single jump cannot establish that
// by itself. Use the contacts, independent of how the clip was named.
export function replants(row){
  if(row.loop||row.speed||row.pace||row.ball||row.seat||row.hidden||!row.contacts?.length)return false
  let both=false,left=false,right=false,prior=0
  for(let i=0;i<row.samples;i++){
    const t=i/row.fps
    let support=0
    for(const c of row.contacts)if(c.start<=t&&t<c.end)
      support|=c.part.startsWith('Left')?1:c.part.startsWith('Right')?2:0
    // A one-sample discrepancy between heel and toe is not a step.
    if(support===prior){
      if(support===3)both=true
      if(support===1)left=true
      if(support===2)right=true
    }
    prior=support
  }
  return left&&right&&both
}

// The recording may begin part way through a swing. From a standing
// start, prepare that first pose on both old feet. Only then let the
// unweighted foot leave, ending its correction at the measured landing.
export function openingStep(row,at){
  if(at!==0||!replants(row))return null
  const first=['Left','Right'].map(side=>Math.min(...row.contacts
    .filter(c=>c.part.startsWith(side)).map(c=>c.start)))
  return first.filter(t=>t===0).length===1?first:null
}

export function remainingFoot(time,landing){
  const u=Math.max(0,Math.min(1,time/landing))
  return 1-u*u*u*(10+u*(6*u-15))
}

// The return stroke retraces the recorded reach. Once the hand has
// released the object it stays visible on the floor, out of her grasp.
export function followsProp(row,time,returning){
  return !!row?.ball&&(!returning||time>=row.ball.reach)
}

// The seat is located by the midpoint of its front edge.
export function seatOnFloor(seat,frame){
  if(!seat||!frame)return seat
  const {spin,origin}=frame
  const p=origin.clone().set(seat.x,0,seat.front).applyQuaternion(spin).add(origin)
  return {...seat,x:p.x,front:p.z,yaw:2*Math.atan2(spin.y,spin.w)}
}

// The mixer and the contact solver sample the same take independently.
// Change only root tracks, using the original keys every time. The mixer
// caches its interpolants, so keep the backing arrays and the loop seam.
export function placeTake(T,take,frame){
  if((take.floor??null)===frame)return
  const {sampler:s,clip}=take,b=s.at.get('Hips')
  const track=name=>clip.tracks.find(t=>t.name==='Hips.'+name).values
  const positions=track('position'),turns=track('quaternion')
  const base=take.original??={row:take.row,positions:positions.slice(),turns:turns.slice(),speeds:s.speeds?.slice()}
  const spin=frame?.spin??new T.Quaternion(),origin=frame?.origin??new T.Vector3()
  const v=new T.Vector3(),q=new T.Quaternion()
  const point=(a,i=0)=>v.fromArray(a,i).applyQuaternion(spin).add(origin)
  const speed=(a,i=0)=>v.set(a[i],0,a[i+1]).applyQuaternion(spin)
  for(let i=0;i<positions.length/3;i++){
    point(base.positions,3*i).toArray(positions,3*i)
    q.fromArray(base.turns,4*i).premultiply(spin).toArray(turns,4*i)
    if(i===s.n)continue
    v.toArray(s.place,3*i)
    q.toArray(s.turn,4*(s.m*i+b))
    if(base.speeds){
      speed(base.speeds,2*i)
      s.speeds[2*i]=v.x;s.speeds[2*i+1]=v.z
    }
  }
  const {ground,ball}=base.row
  const row={...base.row}
  if(ground){speed(ground);row.ground=[v.x,v.z]}
  if(ball)row.ball={...ball,centre:ball.centre.map(p=>point(p).toArray())}
  take.row=s.row=frame?row:base.row
  take.floor=frame
}
