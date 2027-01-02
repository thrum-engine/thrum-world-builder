import test from 'node:test'
import assert from 'node:assert/strict'
import {Track} from '../web/lab/speech/sounds.js'

// A pause, a brief /t/ followed by a labial stop, an open vowel, and
// another stop. The first closure leads the guide by two exposures and
// the second one is synchronous. The lip gap is a calibrated distance.
function line() {
  const mouth=Array.from({length:41},(_,i)=>{
    const row=Array(104).fill(0)
    row[0]=i/25
    row[3]=1
    row[25]=row[26]=row[27]=[10,11,12,24,25,26].includes(i)?0:12
    return row
  })
  return {sounds:[['.',0,.32],['IH',.32,.42],['T',.42,.51],['B',.51,.58],['AE',.58,.82],['D',.82,.94],['P',.94,1.06],['IY',1.06,1.32],['.',1.32,1.6]],
    shut:[{sounds:[3,3],shut:.46,open:.58},{sounds:[6,6],shut:.94,open:1.06}],
    seconds:1.6,face:{mouth,capture:{clock:'camera',detail:true}}}
}

test('with filmed speech the tip releases before the vowel following a visible stop',()=>{
  const take=line(),copy=JSON.stringify(take)
  const filmed=new Track(take),plain=new Track({...line(),face:{}})
  assert.ok(plain.at(.54).TongueUp>.5)
  assert.ok(filmed.at(.54).TongueUp<.01)
  assert.ok(filmed.at(.42).TongueUp>.95)
  assert.deepEqual(filmed.at(.96),plain.at(.96))
  for(let i=0;i<80;i++){
    const a=filmed.at(i/50),b=plain.at(i/50)
    for(const k in a)if(!k.startsWith('Tongue'))assert.equal(a[k],b[k],k)
  }
  assert.equal(JSON.stringify(take),copy)
})

test('fallback for saved voice tracks, quick previews and missing or contradictory measurements',()=>{
  const baseline=new Track({...line(),face:{}})
  for(const name of ['old','no rows','no contacts','quick','exposed','unsorted','ambiguous']){
    const take=line(),face=take.face
    if(name==='old')delete face.capture
    if(name==='no rows')delete face.mouth
    if(name==='no contacts')take.shut=[]
    if(name==='quick')face.capture.detail=false
    if(name==='exposed')for(const row of face.mouth)row[7]=1
    if(name==='unsorted')face.mouth.reverse()
    if(name==='ambiguous'){
      // Two equally likely observations for one contact. Neither one
      // licenses moving the consonant; keep the original timing.
      take.shut.pop()
      for(const row of face.mouth)row[25]=row[26]=row[27]=[.44,.60].includes(row[0])?0:12
    }
    const track=new Track(take)
    for(let i=0;i<81;i++)assert.equal(track.at(i/50).TongueUp,baseline.at(i/50).TongueUp,name)
  }
})

test('a contact at rest cannot pull a gesture through a silence',()=>{
  const take=line()
  for(let i=0;i<10;i++)take.face.mouth[i].fill(0,25,28)
  const track=new Track(take)
  assert.equal(track.at(.5).TongueUp,1)
  assert.equal(track.at(.0).TongueUp,0)
})

test('while the lower blade is visible, tip gestures wait and other channels continue',()=>{
  const take=line()
  take.shut=[]
  take.face.tongueLow=[[.46,.60]]
  const plain=new Track({...take,face:{}})
  const measured=new Track(take)
  assert.ok(plain.at(.47).TongueUp>.99)
  assert.equal(measured.at(.47).TongueUp,0)
  assert.equal(measured.at(.56).TongueUp,0)
  assert.equal(measured.at(.88).TongueUp,plain.at(.88).TongueUp)
  for(const t of [.4,.46,.54,.60,.69]){
    const a=measured.at(t),b=plain.at(t)
    for(const k in a)if(k!=='TongueTeeth'&&k!=='TongueUp')assert.equal(a[k],b[k],k)
  }
  for(const a of [.46,.60])assert.ok(Math.abs(measured.at(a+.001).TongueUp-measured.at(a-.001).TongueUp)<.01)
})

test('filmed stops keep tongue time ordered and an unrelated pause clears the displacement',()=>{
  const take=line()
  take.sounds=[['.',0,.3],['T',.3,.46],['P',.46,.58],['IY',.58,.65],['.',.65,.85],['B',.94,1.06],['IY',1.06,1.32],['.',1.32,1.6]]
  const track=new Track(take)
  let earlier=-1
  for(let i=0;i<1600;i++){
    const u=track.articulation(i/1000)
    assert.ok(u>earlier)
    earlier=u
  }
  assert.equal(track.articulation(.75),.75)
})

test('a narrow clear strip suppresses tip contact but never pulls the blade down',()=>{
  const take=line()
  take.shut=[]
  take.face.tongueClear=[[.46,.60]]
  const plain=new Track({...take,face:{}})
  const measured=new Track(take)
  assert.ok(plain.at(.47).TongueUp>.99)
  assert.equal(measured.at(.47).TongueUp,0)
  assert.equal(measured.tipLimit,null)
  assert.equal(measured.blade,null)
  assert.equal(measured.at(.89).TongueUp,plain.at(.89).TongueUp)
  take.face.capture.detail=false
  assert.equal(new Track(take).at(.47).TongueUp,plain.at(.47).TongueUp)
})

test('height is sampled in exposure time and held when an observation fades',()=>{
  const take=line()
  take.face.tongueLow=[[.40,.48],[.96,1.04]]
  take.face.tongueBlade=[[.40,.3],[.44,.45],[.48,.5],[.96,.2],[1.04,.4]]
  const track=new Track(take)
  assert.ok(Math.abs(track.blade(.42)-.375)<1e-8)
  assert.equal(track.blade(.54),.5)
  assert.equal(track.blade(.90),.2)
  assert.equal(track.blade(1.04),.4)
  assert.equal(track.tipLimit(.44),0)
  assert.equal(track.tipLimit(.80),1)
  take.face.tongueLow=[[.40,.48],[.56,.60]]
  take.face.tongueBlade=[[.40,.3],[.48,.4],[.56,.6],[.60,.7]]
  assert.ok(Math.abs(new Track(take).blade(.52)-.5)<1e-8)
})

test('incomplete or unsynchronised height tracks cannot move a tongue',()=>{
  for(const rows of [[[.2,.7],[.3,.4]],[[.2,.4],[.4,1.2]],[[.2,.4],[.2,.5],[.4,.4]],
                     [[.2,.4],null],[[.2,.7],[.4,.3],[.6,.6]]]){
    const take=line()
    take.face.tongueLow=[[.2,.4]]
    take.face.tongueBlade=rows
    assert.equal(new Track(take).blade,null)
  }
})
