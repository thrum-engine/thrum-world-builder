// What a visitor can see of her, chapter by chapter: the words, and what each choice does. main.js hands in `p`, the page, and draws the buttons.
// A chapter: {id, name, say, open(p) → the choice it begins with, options, close(p)}. An option: {id, name, say, go(p), on(p)}; {title} begins a group; {name, min, max,
// value(p), set(p,v)} is a slider. Nothing here is drawn or worked out: the parts of her do that (web/lab/<part>.js).

const POSES={Calm:'Neutral',Smile:'Soft smile',SmileTeeth:'Open smile',Laugh:'Laugh',Surprise:'Surprise',Sad:'Sadness',Worry:'Worry',Anger:'Anger',Disgust:'Disgust',Doubt:'Doubt',Smirk:'Smirk',Kiss:'Pucker'}
const FEELINGS=[['Warmth'],['Joy'],['Laughter'],['Polite smile','Politeness'],['Holding back a laugh','Holding a laugh'],['Interest'],['Surprise'],['Doubt'],['Embarrassment'],['Worry'],['Sadness'],['Fear'],['Anger'],['Disgust'],['Contempt'],['Tiredness']]
const TOLD={
  Warmth:'The eyes smile first and the mouth joins in.',Joy:'A smile that is meant takes about three quarters of a second to come, and is the same on both sides.',
  'Polite smile':'Quicker than a real one, a little uneven, and switched off rather than fading.',Surprise:'Over within a second, as in people. Then it turns into something else.',
  Embarrassment:'Eyes down, lips pressed, then a smile, then the head turns away: always in that order, over about five seconds.',Laughter:'The shoulders shake with it, and the breath runs out.',
  Fear:'The face turns pale within a second or two.'
}

// Older speech packages have no list. New casts supply both the identifiers and words.
const legacyLines=[['back','You came back!'],['touch','Put it back, please'],['help','Maybe we can help'],['letters','Honestly, I’m fine'],['brother','I phoned my brother every Friday']].map(([id,text])=>({id,text}))
const lines=p=>p.part('speech')?.lines??legacyLines
function voiceChoices(p){
  const speech=p.part?.('speech')
  if(!(speech?.voices?.length>1))return []
  return [{voices:speech.voices.map(voice=>({
    name:speech.names[voice],
    on:()=>speech.voice===voice,
    go(p){
      const line=p.reference?.held?.id??speech.now?.line??p.lastLine??speech.lines?.[0]?.id??'back'
      speech.voice=voice
      return p.speak(speech.lineFor?.(voice,line)??line)
    }
  }))}]
}

const MOVES=[
  ['Wave','Wave'],['Turn','Turn in place'],['PickUp','Pick up ball'],['Idle','Rest'],
  ['Walk','Walk'],['Jog','Jog'],['Run','Run'],['Jump','Jump'],
  ['Hops','Hop'],['Jacks','Jumping jacks'],['Sit','Sit down'],['Stand','Stand']
]

function movements(p){
  const choices=MOVES.filter(([id])=>p.stage?.clips?.includes(id)??!['Wave','Turn','PickUp'].includes(id)).map(([id,name])=>({
    id,name,go(p){p.reference?.resume?.(id);p.move(id)},on:p=>p.stage.clip===id,
    say:p=>p.stage.motion?.clip==='PickUp'&&id!=='PickUp'?'She’ll put the ball down first.':''
  }))
  if(p.reference?.motionAvailable)choices.push({
    id:'reference',name:'Compare with film',
    go:p=>p.reference.watch(!p.reference.watching),on:p=>p.reference.watching
  })
  return choices
}

export const chapters=p=>[
  {id:'close',name:'Look closely',say:`Drag to turn the view, ${p.touchy?'pinch':'scroll'} to zoom. This is no film: every frame is drawn as you watch.`,open:()=>'face',options:[
    {id:'face',name:'Face',say:'Breathing, blinking, swallowing and small shifts of weight go on by themselves, and the eyes follow the camera.',go:p=>p.shoot('face')},
    {id:'skin',name:'Skin',say:'Pores, fine lines and freckles come from her photographs. Light goes a little way into the skin and comes out redder, as it does in real skin.',go:p=>p.shoot('skin')},
    {id:'eyes',name:'Eyes',say:'A clear dome over the iris bends the light. The pupil opens and closes with the brightness of the room.',go:p=>p.shoot('eyes')},
    {id:'mouth',name:'Mouth and teeth',say:'Teeth, gums and tongue are modelled one by one. In a smile the lips rest on the teeth and move over them.',go(p){p.shoot('mouth');p.part('expressions')?.hold({SmileTeeth:.9})}},
    {id:'hair',name:'Hair',say:p=>p.facts.hair,go:p=>p.shoot('hair')},
    {id:'hands',name:'Hands',say:'Creases over the knuckles, nails, freckles down to the wrist. Every joint is a hinge that folds the skin on its inner side.',go:p=>p.shoot('hands')},
    {id:'whole',name:'Full figure',say:'She keeps her own balance: the weight goes from one leg to the other, and the soles press flat where they carry it.',go:p=>p.shoot('whole')}
  ]},
  {id:'photo',name:'Beside her photograph',say:'An image model took these pictures of somebody who does not exist, and she was made from them. Same camera, same lens, same light. Drag the line and compare.',
    open:()=>p.portraits[0]?.id,pictures:true,options:()=>p.portraits.map(({id,name})=>({id,name,picture:p.pictureOf(id),go:p=>p.beside(id),on:p=>p.sits===id})),close:p=>p.unsit()},
  {id:'pose',name:'Photo expressions',many:true,say:'Choose a photograph to hold the same expression on the live face. Drag the model to see the profile.',
    open(p){p.shoot('face');return 'Calm'},
    options:()=>['Calm',...p.part('expressions')?.own??[]].map(id=>({
      id,name:POSES[id]??id,go(p){p.part('expressions')?.hold(id==='Calm'?{}:{[id]:1})}
    })),close:p=>p.part('expressions')?.hold(null)},
  {id:'feel',name:'Feelings',say:'Play an expression in motion. Watch the eyes, head and breath change with it.',open(p){p.shoot('face');return null},many:true,options:[
    {title:'Expressions'},
    ...FEELINGS.map(([id,name=id])=>({id,name,say:TOLD[id]??'',go:p=>p.feel(id),on:p=>p.feeling===id})),
    {title:'Blood and breath'},
    ...[['Blushing','Blushing','Cheeks and ears first, in patches, full after about fifteen seconds.'],['Out of breath','After a run','The whole face turns red, except for the lips, and begins to sweat.'],['Cold','In the cold','Nose, ears and cheeks turn red, the rest paler, the lips bluish.'],['Hot','In the heat','Blood comes to the surface to cool, and the skin starts to shine.'],['In tears','Close to tears','The edges of the lids and the tip of the nose turn red.'],['Calm','Calm again','']].map(([id,name,say])=>({id:'body '+id,name,say,go:p=>p.body(id),on:p=>p.state===id&&id!=='Calm'})),
    {name:'How strongly',min:.2,max:1,value:p=>p.strength,set:(p,v)=>p.strongly(v)}
  ],close:p=>{p.feel(null);p.body('Calm')}},
  {id:'voice',name:'Voice',say:'Pick a line to hear it. Drag to see her speak from the side.',open(p){p.shoot('face');return null},options:p=>[
    ...voiceChoices(p),
    ...lines(p).map(({id,text})=>({id,name:`“${text}”`,say:'',go:p=>p.speak(id),on:p=>!p.talking&&(p.reference?.held?.id??p.part('speech')?.now?.line)===id})),
    ...(p.part('presence')?.converse&&p.hasPartner?[{id:'talk',name:'A conversation',say:'Listen to the exchange and watch the pauses before each reply.',go:p=>p.converse(),on:p=>p.talking}]:[]),
    {title:'View'},
    ...[['face','Face'],['mouth','Mouth and teeth'],['half','Face and hands']].map(([shot,name])=>({id:'voice '+shot,name,go:p=>p.shoot(shot),on:p=>p.shot===shot})),
    ...(p.reference?.available?[{id:'reference',name:'Compare with film',go(p){
      p.reference.set(!p.reference.enabled)
      if(p.reference.enabled&&(!p.part('speech')?.now?.line||p.talking))return p.speak(p.lastLine??lines(p)[0]?.id)
    },on:p=>p.reference.enabled}]:[])
  ],close:p=>{p.reference?.set(false);p.quiet()}},
  {id:'move',name:'Movement',say:'Choose a movement and drag to turn the view. Pick another to see the transition.',many:true,open(p){p.shoot('move');return p.stage.clips.includes('Walk')?'Walk':movements(p)[0]?.id},options:movements,close:p=>{p.reference?.watch?.(false);p.move('Idle')}},
  {id:'touch',name:'Skin response',say:'Press and drag on the face, a forearm or a hand to test the skin. It gives way, turns pale under pressure and recovers when you let go. Dragging anywhere else turns the view.',tool:'touch',open:()=>'cheek',options:[
    {id:'cheek',name:'Cheek',go:p=>p.poke('cheek')},{id:'nose',name:'Nose',go:p=>p.poke('nose')},{id:'arm',name:'Forearm',go:p=>p.poke('arm')}
  ]},
  {id:'hair',name:'Her hair',say:'Drag through her hair to push it about. It stays where you put it, until it is styled again. Dragging beside it turns the view.',tool:'comb',open(p){p.shoot('comb');return null},options:[
    {id:'tuck',name:'Tuck behind her ears',go(p){p.shoot('comb');p.part('hair')?.fingers?.play('tuck_left','tuck_right')},on:()=>false},
    {id:'left',name:'Over her left shoulder',go(p){p.shoot('comb');p.part('hair')?.fingers?.play('back_left')},on:()=>false},
    {id:'right',name:'Over her right shoulder',go(p){p.shoot('comb');p.part('hair')?.fingers?.play('back_right')},on:()=>false},
    {id:'style',name:'Style it again',go:p=>p.part('hair')?.fingers?.style(),on:()=>false},
    {name:'Wind',min:0,max:1,value:p=>p.stage.wind.level,set:(p,v)=>{p.stage.wind.level=v}}
  ],close(p){p.stage.wind.level=p.air}},
  {id:'water',name:'Water and wind',say:'Hold the pointer to pour water or blow air. Try adjusting the wind as the hair dries.',open(p){p.shoot('bust');return 'pour'},options:[
    {id:'pour',name:'Pour water',say:'Hold the pointer where the water should fall.',go(p){p.use('water');p.shoot('bust');p.pour()},on:p=>p.tool==='water'},
    {id:'blow',name:'Hair dryer',say:'Hold the pointer on the hair.',go(p){p.use('air');p.shoot('bust');p.blow()},on:p=>p.tool==='air'},
    {id:'dry',name:'Dry at once',go:p=>{p.stage.water.dry();const h=p.part('hair')?.shared?.wet;if(h)h.value=0},on:()=>false},
    {name:'Wind',min:0,max:1,value:p=>p.stage.wind.level,set:(p,v)=>{p.stage.wind.level=v}}
  ],close(p){p.stage.water.stop(true);p.stage.water.dry();p.stage.wind.level=p.air}},
  {id:'wear',name:'Clothes',say:'Choose an outfit. Return to Movement to see how it folds and stretches.',open(p){p.shoot('whole');return null},options:[
    ...[['portrait','Grey T-shirt','A short-sleeved cotton top.'],['casual','T-shirt and shorts','Loose cotton jersey.'],['dress','Sun dress','Light cloth with a wide skirt that moves with every step.'],['sport','Sports set','Close-fitting stretch fabric that moves with the body.']].map(([id,name,say])=>({id,name,say,go:p=>p.wear(id),on:p=>p.clothes===id})),
    {id:'turn',name:'Seen from all sides',go:p=>p.turnRound(),on:()=>false}
  ]},
  {id:'light',name:'Light',say:'Each place is a photograph taken all around. It lights her, stands behind her and is mirrored in her eyes.',open(p){p.shoot('bust');return null},options:()=>[
    {id:'photo',name:'Her photograph’s',say:'The white studio paper of her photographs. The lamp stays beside the camera, as it did there.',go:p=>p.light('photo'),on:p=>p.place==='photo'},
    ...['Window','Door','Shade','Sun','Evening','Studio','Daylight'].filter(n=>n in p.stage.light.places).map(id=>({id,name:id,say:p=>p.place===id?`${p.stage.light.now.about}.${p.stage.light.now.photo?'':' This place is painted, not photographed.'}`:'',go:p=>p.light(id),on:p=>p.place===id})),
    {name:'Turn the light',min:-180,max:180,value:p=>p.place==='photo'?p.aside:p.stage.light.angle,set(p,v){if(p.place==='photo')p.aside=v;else{p.stage.light.angle=v;p.stage.light.place()}}}
  ]},
  {id:'inside',name:'What she is made of',say:'How she is built, one layer at a time.',open(p){p.shoot('bust');return 'clay'},options:()=>p.layers.list.map(l=>({...l,go:p=>p.layer(l.id),on:p=>p.layers.now===l.id})),close:p=>p.layer(null)}
]
