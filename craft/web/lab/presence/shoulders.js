// The same exposure times as the lips. Displacements are expressed in
// shoulder widths, rotations in radians, relative to the original slate.
// Mix before scaling to the rig so a closing shot can fade into the next.
export function addShoulders(rows,t,weight,out){
  if(!rows?.length||!(weight>0))return
  let i=0,j=rows.length-1
  while(j-i>1){
    const k=(i+j)>>1
    if(rows[k][0]<t)i=k
    else j=k
  }
  const a=rows[i],b=rows[j]
  const f=b[0]>a[0]?Math.min(1,Math.max(0,(t-a[0])/(b[0]-a[0]))):0
  out[0]+=weight
  for(let k=1;k<=5;k++)out[k]+=weight*(a[k]+f*(b[k]-a[k]))
}

export function shoulders(said,breadth,out={}){
  const row=said?.shoulder
  if(!row||!(row[0]>0))return null
  out.source=row
  out.mix=Math.min(1,row[0])
  out.x=breadth*row[1]/row[0]
  out.y=breadth*row[2]/row[0]
  out.z=breadth*row[3]/row[0]
  out.yaw=row[4]/row[0]
  out.roll=row[5]/row[0]
  return out
}

// A portrait take does not establish a gesture outside its frame. Even
// if tracking the shoulder line fails, never add a guessed emphatic beat.
export const recordedPosture=take=>!!take?.face?.shoulders?.length||take?.face?.capture?.clock==='camera'

// Chest shots own the visible upper arms.
// Finish the return from an unrequested idle pose even when the incoming
// film has zero weight on this tick. Explicit hand poses keep their owner.
export function releaseIdleArms(said,hands,arms,ctx){
  if(hands||!(recordedPosture(said?.take)||said?.shoulder?.[0]>0))return false
  if(arms.kind!=='hang')arms.go('hang',ctx)
  return true
}


