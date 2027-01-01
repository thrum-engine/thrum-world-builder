// Narrow electric dray. A sprung chassis, slatted tailboard and open
// driving seat all share the wheelbase and the axle contact datum.
import {LatheGeometry,Vector2} from 'three'
import {arr,mix,TAU} from '../math.mjs'
import {assembly,both} from './assembly.mjs'

const radius=.29,restHeight=.50,track=1.24,wheelbase=1.96
const axle=radius-restHeight,half=track/2

// Model once along +Y so the same hub serves all four corners. Tyre
// section, rolled rim and patterned steel disc share the axis exactly.
function makeWheel(root,options){
  const {lod}=options,m=assembly(root,options)
  const {rod,ring,add,save}=m
  const n=lod?20:36
  const profile=[[.172,-.05],[.209,-.071],[.252,-.066],[.274,-.055],[radius,-.034],[radius,.034],
    [.274,.055],[.252,.066],[.209,.071],[.172,.05],[.172,-.05]]
  add('boot',new LatheGeometry(profile.map(p=>new Vector2(...p)),n))
  rod('iron',[0,-.061,0],[0,.056,0],.184,n)
  rod('steel',[0,.046,0],[0,.078,0],.166,n,.112)
  ring('ivory',[0,.061,0],.183,.009,[Math.PI/2,0,0],n)
  rod('enamel',[0,.074,0],[0,.091,0],.096,n,.087)
  rod('brass',[0,.085,0],[0,.105,0],.05,n,.039)
  if(lod<2){
    for(let i=0;i<10;i++){
      const t=TAU*i/10,x=Math.sin(t),z=Math.cos(t)
      rod('iron',[.134*x,.051,.134*z],[.134*x,.077,.134*z],.016,9,.013)
      if(!(i%2))rod('steel',[.071*x,.087,.071*z],[.071*x,.098,.071*z],.007,6)
    }
    if(!lod)ring('boot',[0,.068,0],.238,.003,[Math.PI/2,0,0],n)
  }
  save('wheel',{bearing:[0,0,0],hub:[0,.105,0]})
}

function frame({rod,bar,strake,box},lod){
  // Axle, spring hangers, battery carrier and a low step between the
  // wheels. The battery slides out laterally past the socketed handles.
  for(const z of [-wheelbase/2,wheelbase/2]){
    rod('iron',[-half,axle,z],[half,axle,z],.044,10)
    rod('boot',[-.118,axle,z],[.118,axle,z],.083,10)
    for(const s of both){
      const x=.322*s
      rod('steel',[x,axle,z],[x,-.045,z],.044,8)
      if(lod<2)for(const d of both)bar('iron',[x,axle,z],[x,-.07,z+d*.304],.043,.022)
      const arch=arr((lod?10:20)+1,i=>{
        const t=mix(-1.69,1.69,i/(lod?10:20))
        return (a,b)=>[s*a,axle+b*Math.cos(t),z+b*Math.sin(t)]
      })
      strake('enamel',arch.map(p=>[p(.393,.349),p(.727,.349),p(.727,.327),p(.393,.327)]))
      strake('ivory',arch.map(p=>[p(.718,.346),p(.735,.346),p(.735,.308),p(.718,.308)]))
      bar('iron',[x,-.081,z],[s*.447,.127,z],.033,.036)
    }
  }
  box('boot',[0,-.151,0],[1.121,.254,1.06],.043)
  for(const s of both){
    box('iron',[s*.322,-.047,.015],[.092,.1,2.944])
    box('enamel',[s*.566,-.153,0],[.045,.234,1.046],.013)
    box('steel',[s*.625,-.041,-.263],[.231,.043,.675],.017)
    for(const z of [-.439,.439])box('iron',[s*.562,-.144,z],[.065,.257,.038])
    bar('brass',[s*.609,-.158,-.104],[s*.609,-.158,.104],.021,.022,.006)
    for(const z of [-.101,.101])rod('brass',[s*.576,-.158,z],[s*.613,-.158,z],.012,8)
    if(lod<2)for(let i=0;i<7;i++)box('boot',[s*.661,-.017,-.53+i*.085],[.137,.01,.024])
  }
  for(const s of both){
    box('steel',[0,-.048,s*1.478],[1.31,.108,.084],.027)
    for(const x of [-.469,.469])box('iron',[x,-.035,s*1.477],[.071,.156,.085],.018)
  }
}

function cabin({box,bar,rod,ring,bulb,strake},lod){
  box('pitch',[0,.024,-.432],[1.157,.041,1.084])
  box('enamel',[0,.145,-.299],[1.064,.235,.418],.024)
  for(const s of both){
    box('hide',[s*.274,.297,-.323],[.539,.106,.423],.038)
    box('hide',[s*.274,.527,-.084],[.543,.411,.096],.034,[.113,0,0])
    bar('brass',[s*.476,.199,-.074],[s*.476,.676,-.009],.039,.044)
    if(lod<2)for(const x of [.167,.368]){
      rod('pitch',[s*x,.526,-.124],[s*x,.526,-.14],.015,8)
    }
  }
  // Taper the nose so the front wheels can steer under the wings.
  box('enamel',[0,.232,-1.176],[.781,.491,.496],.048)
  box('enamel',[0,.357,-1.141],[1.168,.39,.572],.064)
  box('ivory',[0,.433,-1.14],[1.19,.088,.583],.032)
  box('enamel',[0,.542,-1.132],[1.185,.084,.576],.037)
  box('cedar',[0,.463,-.851],[1.048,.207,.041],.011)
  for(const s of both){
    const x=s*.452
    rod('brass',[x,.308,-1.388],[x,.308,-1.473],.109,lod?12:24,.098)
    bulb('lamp',[x,.308,-1.464],[.157,.157,.064],null,lod?8:16)
    rod('brass',[s*.568,.335,-1.047],[s*.568,1.337,-.898],.022)
    rod('enamel',[s*.568,.369,.052],[s*.568,1.337,.052],.026)
    if(lod<2){
      bar('brass',[s*.568,1.338,-.295],[s*.568,.993,.052],.031,.027)
      bar('enamel',[s*.568,.722,-.983],[s*.677,.875,-1.042],.017,.017)
      bulb('steel',[s*.68,.872,-1.041],[.111,.166,.035],[0,-s*.426,0])
    }
  }
  box('iron',[0,.199,-1.422],[.552,.212,.026],.012)
  for(let i=-6;i<=6;i++)box('steel',[i*.039,.209,-1.441],[.014,.181,.019])
  box('brass',[0,.384,-1.438],[.096,.096,.033],.014,[0,0,Math.PI/4])
  // Three spokes lie in the same inclined plane as the steering wheel.
  const tilt=-.91,steering=[-.29,.645,-.681]
  rod('iron',[-.29,.223,-1.009],steering,.023)
  rod('brass',[-.29,.594,-.721],[-.29,.658,-.671],.043)
  ring('pitch',steering,.165,.016,[tilt,0,0],lod?14:28)
  for(let i=0;i<3;i++){
    const t=i*TAU/3,y=.165*Math.cos(t)
    rod('steel',steering,[steering[0]+.165*Math.sin(t),steering[1]+y*Math.cos(tilt),steering[2]+y*Math.sin(tilt)],.009,8)
  }
  if(lod<2){
    for(const x of [-.056,.057,.171]){
      rod('brass',[x,.468,-.863],[x,.468,-.818],.045,14)
      rod('boot',[x,.468,-.828],[x,.468,-.811],.036,14)
      bar('ivory',[x,.468,-.816],[x+.017,.482,-.806],.005,.006)
    }
    rod('steel',[.031,.035,-.633],[.042,.382,-.578],.013)
    bulb('pitch',[.042,.382,-.578],[.067,.062,.067])
  }
  // Crown the canvas and roll a welt around its leading edge.
  const roof=arr((lod?6:14)+1,i=>{
    const t=2*i/(lod?6:14)-1
    return (y,z)=>[.721*t,1.45-.092*t*t-y,z]
  })
  strake('linen',roof.map(p=>[p(0,-1.284),p(0,.264),p(.064,.264),p(.064,-1.284)]))
  strake('enamel',roof.map(p=>[p(.056,-1.29),p(.056,-1.221),p(.126,-1.221),p(.126,-1.29)]))
  for(const s of both)box('ivory',[s*.709,1.317,-.514],[.038,.052,1.576],.017)
  for(const z of [-.896,.052])box('oak',[0,1.315,z],[1.401,.062,.061],.006)
}

function cargo({box,rod,bar},lod){
  for(const z of [.11,.494,1.365])box('iron',[0,.08,z],[1.13,.155,.069])
  for(let i=-4;i<=4;i++)box(i%2?'cedar':'oak',[i*.132,.177,.776],[.13,.051,1.343])
  for(const s of both){
    const x=s*.622
    for(const z of [.117,.728,1.408]){
      box('enamel',[x,.382,z],[.056,.557,.061],.008)
      if(lod<2)for(const y of [.293,.548])rod('brass',[x,y,z],[x+s*.037,y,z],.014,8)
    }
    box('enamel',[s*.589,.165,.765],[.064,.087,1.386])
    for(let i=0;i<3;i++){
      const timber=i%2?'oak':'cedar',y=.296+i*.129
      box(timber,[s*.576,y,.764],[.043,.113,1.322],.007)
      box(timber,[0,y,.766+s*.686],[1.21,.113,.048],.007)
    }
    box('teal',[x,.647,.771],[.071,.059,1.404],.011)
    box('teal',[0,.639,.766+s*.686],[1.226,.075,.062],.008)
    box('umber',[0,.221,.766+s*.667],[1.208,.073,.041])
    box('iron',[s*.399,.33,1.475],[.061,.312,.032],.006)
    rod('brass',[s*.399-.082,.216,1.482],[s*.399+.082,.216,1.482],.023,8)
    box('iron',[s*.503,.085,1.412],[.146,.115,.076],.021)
    rod('red',[s*.503,.085,1.436],[s*.503,.085,1.469],.044,14)
    if(lod<2)bar('brass',[s*.62,.551,1.394],[s*.517,.578,1.494],.027,.023)
  }
}

export function deliveryCart(root,options){
  const id='delivery-cart',m=assembly(root,options)
  const sockets={'seat-driver':[-.29,.35,-.32],'seat-passenger':[.29,.35,-.32],
    steering:[-.29,.645,-.681],cargo:[0,.2025,.768],step:[-.638,-.019,-.267]}
  const parts=[]
  for(const s of both)for(const e of both){
    const socket=(e<0?'front-':'rear-')+(s<0?'left':'right')
    sockets[socket]=[half*s,axle,wheelbase/2*e]
    parts.push({model:'wheel.glb',socket,rotation:[0,0,-s*Math.SQRT1_2,Math.SQRT1_2],axis:[s,0,0],steer:e<0,drive:e>0})
  }
  makeWheel(root,options)
  frame(m,options.lod)
  cabin(m,options.lod)
  cargo(m,options.lod)
  m.save(id,sockets)
  return {id,label:'Harbour electric dray',kind:'vehicle',
    semantics:{type:'car',body:id+'.glb',forward:'-Z',sockets,parts,seats:['seat-driver','seat-passenger'],
      footprint:[[-.74,-1.52],[-.74,1.52],[.74,1.52],[.74,-1.52]],
      physics:{wheelbase,track,radius,restHeight,massKg:550,capacityKg:365,centerOfMass:[0,.01,.19],
        suspensionTravel:.144,maxSteer:.56,maxSpeed:7.8,groundClearance:.20,propulsion:'electric'}},
    views:[
      [[-4.25,2.42,-4.23],[0,.43,-.023],3.89],[[5.9,.669,.3],[0,.456,0],3.79],
      [[-3.57,2.94,4.31],[0,.53,.098],4.21],[[.488,1.123,.012],[-.243,.585,-.751],1.09],
      [[-1.855,.032,-1.29],[-.634,-.183,-.989],1.024],[[1.136,1.149,2.165],[.317,.341,1.28],1.15]]}
}
