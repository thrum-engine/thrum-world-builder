// The generated starter is regular, game-owned Rust. One typed scene per
// survey. A build regenerates the data adapter, never these controls.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {decimal,symbol} from './syntax.mjs'
import {soundscapeScreen} from './soundscape.mjs'

const pascal=id=>id.split('-').map(part=>part[0].toUpperCase()+part.slice(1)).join('')
const bindTab='    #[bind(Key::Tab, Pad::NORTH, Touch::button("Next"))]\n    pub next: Button,'
const stage=`
fn stage(input: Inputs<Walk>, people: Query<&Player>, mut water: ResMut<world::WaterCycle>) {
    for player in &people {
        let control = input.of(*player);
        if control.rain.pressed && control.run.held {
            water.advance();
            break;
        }
    }
}
`

function scene({id,tide,cast},index,worlds){
  const name=symbol(id),type=pascal(id)
  // A single destination is always resident. Multi-world starters can contain
  // millions of trees. Only prepare the other scenes up front by explicit choice.
  const prepare=worlds.length===1
  const next=worlds.length>1?pascal(worlds[(index+1)%worlds.length].id):null
  return [
    '#[derive(Scene'+(index?'':', Default')+')]',
    'pub struct '+type+';',
    '',
    'pub fn visit_'+name+'(scene: &mut Scene<'+type+'>) {',
    '    scene.ground(world::'+name+'::terrain().on(GROUND));',
    ...(prepare?['    scene.landscape(|level| world::'+name+'::install(level, TREES));']:[]),
    ...(tide?['    world::'+name+'::tides(scene);','    scene.rules(stage);']:[]),
    ...(cast?['    world::activities(scene);']:[]),
    '    scene.on_enter(build_'+name+');',
    '    travel(scene, world::'+name+'::GUST);',
    '    if world::'+name+'::SHORE_SOUND {',
    '        scene.rules(hear_water);',
    '    }',
    ...(next?['    scene.rules(after_'+name+');']:[]),
    '}',
    '',
    'fn build_'+name+'(mut level: LevelMut3d, mut entities: Entities) {',
    ...(prepare?[]:['    world::'+name+'::install(&mut level, TREES);']),
    '    world::'+name+'::furnish(&mut level, &mut entities, GROUND'+(cast?', TREES':'')+');',
    '}',
    ...(next?[
      '',
      'fn after_'+name+'(input: Inputs<Walk>, people: Query<&Player>, mut scenes: Scenes) {',
      '    for player in &people {',
      '        if input.of(*player).next.pressed {',
      '            scenes.go_to('+next+');',
      '            break;',
      '        }',
      '    }',
      '}'
    ]:[])
  ].join('\n')
}

export function starter({name,player},worlds) {
  const {eyeHeight,radius}=player
  const p={...player,height:Math.max(radius*2+.05,eyeHeight+.15),float:eyeHeight*.68}
  const typed=worlds.map(w=>pascal(w.id))
  assert.equal(new Set(typed).size,typed.length,'Each scene needs a distinct Rust name')
  const template=readFileSync(new URL('./walk.rs.in',import.meta.url),'utf8')
  const walk=template.replace('@bindings@',worlds.length>1?bindTab:'').replace('\n\n}', '\n}')
    .replace(/@([a-zA-Z]+)@/g,(_,key)=>decimal(p[key]))
  const rules=[walk.trimEnd(),...(worlds.some(w=>w.tide)?[stage.trim()]:[]),...worlds.map(scene)].join('\n\n')+'\n'
  const scenes=worlds.map(w=>'        .scene((rules::visit_'+symbol(w.id)+', screen))')
  const title=JSON.stringify(name.replace(/[\x00-\x1f]/g,' '))
  const lib=`//! Walk with WASD, look with the mouse, use E at a door. R toggles rain.
//! Shift + R cycles the water gauge on surveyed waterways. Tab changes scene.
use thrum::prelude::*;
mod art;
mod rules;

pub fn game() -> Game {
    Game::new(${title})
        .look(Look::standard().exposure(0.55))
        .add(rules_module!(crate::rules))
${scenes.join('\n')}
}

fn screen<S: thrum::SceneType>(scene: &mut Scene<S>) {
    scene.sky(Sky::clear().sun(32.0, 237.0).haze(0.42));
    scene.camera(
        Camera3d::eyes_of_my_character()
            .look(rules::Walk::LOOK)
            .height(${decimal(eyeHeight)})
            .fov(65.0),
    );
    scene.lens(Lens::clean());
    scene.acoustics(Acoustics::open());
    scene.each_frame((adapt, soundscape));
    scene.pause_menu(PauseMenu::new());
}

fn adapt(me: Me, walkers: Query<&rules::Walker>, mut lens: Screen<Lens>) {
    if let Some(walker) = walkers.get(me.character()) {
        lens.exposure = 2.3 * walker.shade.f32();
    }
}

${soundscapeScreen()}
`
  return {lib,rules,visits:waterVisits(worlds)}
}

export function waterVisits(worlds){
  const visits=Object.fromEntries(worlds.map(({id,name,tide})=>{
    const route={scene:pascal(id),costs:false,frames:[{id:'start',title:name.slice(0,88)}]}
    if(tide) {
      route.resources=['Tide']
      const advance=[{key:['Shift','R'],ticks:1},{ticks:245}]
      route.frames.push({id:'high',title:'High water',play:advance},
        {id:'crest',title:'Flood crest',play:advance},
        {id:'ebb',title:'Low water',play:advance})
    }
    return [id,route]
  }))
  return {schema:1,size:[960,540],visits}
}
