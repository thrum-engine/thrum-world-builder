// Lay whole irregular courses on a torus, then erode the perimeter of
// each sett. One continuous grit bed shows between every pair of stones.
import {arr,blend,clamp,mix,random,ramp,scale} from '../math.mjs'
import {coat,field,pixel,side,wrap} from './field.mjs'

const read=(pixels,i)=>[pixels[i*3],pixels[i*3+1],pixels[i*3+2]]

function intervals(count,deviation,dice){
  const lengths=arr(count,()=>dice(1-deviation,1+deviation))
  const total=lengths.reduce((sum,n)=>sum+n)
  let start=0
  return lengths.map(length=>{
    const a=start
    start+=length/total
    return {start:a,end:start}
  })
}

function coursePlan({seed,rows,wear}){
  const dice=random('coursing',seed)
  return intervals(rows,.14,dice).map(row=>{
    const count=Math.round(rows*dice(.52,.77))
    const stones=intervals(count,.30,dice).map(span=>({
      ...span,
      round:dice(8,24)+wear*dice(0,14),
      shiftX:Math.floor(dice(0,side)),shiftY:Math.floor(dice(0,side)),
      grain:dice(.1,.9),lift:dice(7,13),lean:dice(-3,3),tone:dice(.8,1.22),
      tint:dice(-6,10),fracture:dice()<.21*wear,slope:dice(-.75,.75),split:dice(-.26,.26)
    }))
    return {...row,offset:dice(),stones}
  })
}

function at(intervals,x){
  for(const item of intervals)if(x<item.end)return item
  return intervals.at(-1)
}

// Signed distance to a rounded rectangle. The radius is chosen per sett.
function margin(a,b,r){
  const x=r-a,y=r-b
  return r-Math.hypot(Math.max(0,x),Math.max(0,y))-Math.min(0,Math.max(x,y))
}

function paint(sheet,plan,{basalt,riverstone,moss,tread}){
  const {seed,wear,damp,repeat_m,joint_mm}=plan
  const rows=coursePlan(plan),mm=repeat_m*1000
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const i=pixel(x,y),u=x/side,v=y/side
    const wrinkle=field(u,v,67,75,seed+7)-.5
    const grit=field(u,v,263,259,seed+8)-.5
    const stain=field(u,v,6,9,seed+9)
    const warp=(a,b)=>field(u,v,a,b,seed+a)-.5
    const yy=wrap(v+.083+(14*warp(5,11)+6*warp(25,37)+4*wrinkle)/mm)
    const row=at(rows,yy)
    const xx=wrap(u+row.offset+(17*warp(13,9)+7*warp(27,30)+5*wrinkle)/mm)
    const stone=at(row.stones,xx)
    const a=Math.min(xx-stone.start,stone.end-xx)*mm
    const b=Math.min(yy-row.start,row.end-yy)*mm
    const j=pixel(x+stone.shiftX,y+stone.shiftY)
    const block=blend(read(basalt,j),read(riverstone,j),stone.grain)
    const fleck=(block[1]-113)/45
    const chipped=wear*(10*wrinkle+5*grit-2.8*fleck)
    const edge=margin(a,b,stone.round)-.5*joint_mm-chipped
    const cover=ramp(-1.6,1.6,edge)
    const rise=ramp(-4,14+9*wear,edge)
    const localX=(xx-(stone.start+stone.end)*.5)*mm
    const localY=(yy-(row.start+row.end)*.5)*mm
    const crack=stone.fracture?1-ramp(.3,2.1,Math.abs(localX-stone.slope*localY-
      stone.split*(stone.end-stone.start)*mm+12*wrinkle+8*warp(26,41)+3*grit)):0
    const stainStrength=ramp(.47,.80,stain+.30*wrinkle+.22*grit)
    const green=clamp(stainStrength*(1-ramp(0,22,edge))*damp*2.2)
    const chip=ramp(1,7,edge)*(1-rise)
    const dirt=read(tread,i)
    const dry=scale([block[0]+stone.tint,block[1]+stone.tint*.3,block[2]-stone.tint*.35],
      stone.tone*(1.07+.08*chip-.31*crack)*(1-.18*stainStrength*damp))
    const bed=blend(scale(dirt,.77),dry,cover)
    const colour=blend(bed,read(moss,i),green)
    const base=7+.026*(dirt[1]-88)+grit
    const surface=7+stone.lift*rise+1.6*fleck+grit+stone.lean*localY*.009-3.1*crack
    const height=mix(base,surface,cover)+green*2
    const wet=stainStrength*damp
    coat(sheet,i,colour,height,.91-.19*rise-.18*wet+.08*grit-.035*fleck,1,.75+.25*rise)
  }
  return {courses:rows.length,setts:rows.reduce((n,r)=>n+r.stones.length,0)}
}

export const courses={
  inputs:['basalt','riverstone','moss','tread'],
  controls:{rows:[8,24,true],wear:[0,1],joint_mm:[4,16]},
  paint
}
