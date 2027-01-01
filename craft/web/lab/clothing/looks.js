// What each fabric looks like. The pipeline names them, and how they hang and stretch is in its patterns/fabrics.json.
//   dye: the colour of the cloth, seen from so far that its threads run together. weave: its picture in weave.js, size: how large that is drawn, pitch: how far apart its threads then lie, in metres
//   steep: how strongly the threads stand out. mottled: how unevenly the yarn took the dye. ripples: how far from flat it lies
//   sheen: the bloom on loose fibres where light grazes them. rough: 1 is chalk. passes: how much of the light behind it one layer lets through
//   drawn: how much seams and hems pull and stand up; fabric that is worn stretched is flatter. folds: how strongly it wrinkles finer than its points lie, 0 to 1
//   rows: stitches, as distances in metres: two along a hem from where it is turned over, one from the edge of a neckband, one beside every seam; 0 is none
//   gives: the share of its length it can lose before it wrinkles at all. Woven cloth folds at once, in a knit the loops slide together first
//   coarse: how large those wrinkles are, against the finest a thin cloth makes. Thick cloth bends in wider ones
//   print: what is printed on it, in weave.js. taut: how much lighter and smoother it gets where it is stretched most, 0 to 1
//   lived: the share of its length that hanging cloth keeps in long shallow creases from being worn, for nothing lies quite flat again
//   flat: half the width of a flat seam, which has its two edges side by side under a zigzag of thread
export const LOOKS={
  jersey:{dye:'#6a7a66',weave:'knit',size:1,pitch:.00068,steep:.62,mottled:.30,ripples:1,sheen:.42,rough:.88,passes:1,drawn:1,folds:.9,gives:.02,coarse:1.3,rows:[.007,.002,.0045,0]},
  rib:{dye:'#5e6b5b',weave:'rib',size:1,pitch:.00135,steep:1,mottled:.25,ripples:.5,sheen:.3,rough:.88,passes:.25,drawn:1},
  // Fitted T-shirt: a plain, slightly heavier cotton knit, dyed after knitting, so of one colour.
  interlock:{dye:'#49554d',weave:'knit',size:1,pitch:.00068,steep:.55,mottled:.05,ripples:.7,sheen:.34,rough:.92,passes:.6,drawn:.8,folds:.7,gives:.02,coarse:1.7,rows:[.007,.002,.0030,0]},
  // The same knit for a T-shirt without darts: matt, washed often, so that its threads differ a little.
  cotton:{dye:'#49554d',weave:'knit',size:1,pitch:.00068,steep:.6,mottled:.14,ripples:1,sheen:.20,rough:1,passes:.8,drawn:.6,folds:.9,gives:.02,coarse:1.3,lived:.005,rows:[.007,.002,.0030,0]},
  cotton_rib:{dye:'#47534b',weave:'rib',size:.9,pitch:.0012,steep:.9,mottled:.14,ripples:.4,sheen:.18,rough:1,passes:.2,drawn:.6},
  binding:{dye:'#455048',weave:'rib',size:.8,pitch:.00108,steep:.8,mottled:.05,ripples:.4,sheen:.26,rough:.90,passes:.2,drawn:.8},
  // The same shirt in grey marl, light and dark fibres spun into one yarn, as in the portraits: columns .9 mm apart, and the rib of the neckband 1.4 mm.
  marl:{dye:'#828282',weave:'marl',size:1,pitch:.0013,steep:.7,mottled:.25,ripples:.8,sheen:.30,rough:.95,passes:1,drawn:1,folds:.8,gives:.02,coarse:1.3,lived:.004,rows:[.007,.002,.0030,0]},
  marl_rib:{dye:'#828282',weave:'rib',size:.81,pitch:.0011,steep:.8,mottled:.22,ripples:.4,sheen:.26,rough:.90,passes:.3,drawn:.5},
  twill:{dye:'#363e49',weave:'twill',size:1,pitch:.0008,steep:1,mottled:.10,ripples:.5,sheen:.10,rough:.88,passes:.15,drawn:1,folds:.8,gives:.01,coarse:1.8,rows:[0,.002,.0045,.0028]},
  // Tailored shorts: a cotton twill of one colour, and the same cloth doubled for the waistband.
  chino:{dye:'#424a55',weave:'twill',size:1,pitch:.0007,steep:.9,mottled:.12,ripples:.7,sheen:.08,rough:1,passes:.12,drawn:.7,folds:.6,gives:.01,coarse:1.8,lived:.004,rows:[0,.002,.0045,0]},
  waistband:{dye:'#404853',weave:'twill',size:1,pitch:.0007,steep:.9,mottled:.05,ripples:.2,sheen:.10,rough:.88,drawn:.6},
  elastic:{dye:'#23262b',weave:'cords',size:1,pitch:.0026,steep:1,mottled:.10,ripples:.5,sheen:.10,rough:.70,drawn:1},
  // Underwear: finer knits. As mottled as in the photograph of a heather jersey, which is 3% at 1 mm.
  soft:{dye:'#837f7a',weave:'knit',size:1.1,pitch:.00075,steep:.62,mottled:.55,ripples:.3,sheen:.42,rough:.88,drawn:.4,rows:[.0052,.002,.0045,0]},
  trim:{dye:'#78736f',weave:'cords',size:.6,pitch:.0016,steep:1,mottled:.25,ripples:.3,sheen:.10,rough:.70,drawn:.4},
  // Sun dress: cotton lawn, a plain weave with some 35 threads to the centimetre.
  lawn:{dye:'#526483',print:'sprig',weave:'plain',size:1,pitch:.00028,steep:.8,mottled:.05,ripples:.7,sheen:.10,rough:.92,passes:1.6,drawn:1.8,folds:1,rows:[0,.002,.0030,0]},
  // Sports set.
  sleek:{dye:'#4d6477',weave:'tricot',size:1.35,pitch:.0006,steep:1.2,mottled:.05,ripples:.2,sheen:.14,rough:.62,taut:.22,drawn:.3,folds:.8,flat:.0027},
  airy:{dye:'#516b7d',weave:'eyelet',size:1,pitch:.0022,steep:1.1,mottled:.05,ripples:.2,sheen:.14,rough:.64,taut:.22,drawn:.3,folds:.8,flat:.0027},
  grip:{dye:'#374750',weave:'cords',size:.42,pitch:.0011,steep:.8,mottled:.04,ripples:.15,sheen:.14,rough:.66,drawn:.3,rows:[0,0,0,.0016]},
  bind:{dye:'#374750',weave:'cords',size:.24,pitch:.0006,steep:.7,mottled:.04,ripples:.15,sheen:.12,rough:.58,drawn:.3,rows:[0,0,0,.0012]},
}

// How a fabric looks in one set of clothes. `as`: the name of another look, or {as, dye, …} to change some of it; without it a fabric looks like itself.
export const lookOf=(name,as)=>typeof as==='string'?LOOKS[as]:as?{...LOOKS[as.as??name],...as}:LOOKS[name]

// The same as tables for the card, for the looks one set of clothes has.
export function tables(T,of,weaves,tile){
  const four=f=>({value:of.map(l=>new T.Vector4(...f(l)))})
  return {
    dye:{value:of.map(l=>new T.Color(l.dye))},
    clothWove:four(l=>[weaves.indexOf(l.weave),1/(tile*l.size),l.pitch,l.steep]),
    clothLook:four(l=>[l.mottled,l.ripples,l.sheen,l.rough]),
    clothMade:four(l=>[l.passes??0,l.drawn,l.flat??0,l.folds??0]),
    clothRows:four(l=>l.rows??[0,0,0,0]),
    clothInk:four(l=>[l.print?weaves.indexOf(l.print):-1,1/(l.coarse??1),l.taut??l.lived??0,l.gives??.007])
  }
}
