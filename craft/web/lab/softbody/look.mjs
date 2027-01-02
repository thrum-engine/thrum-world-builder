// Soft-body comparisons replay the same random choices on every run.
import {browse as visit,open as playground} from '../motion/tools/look.mjs'
export {OUT} from '../motion/tools/look.mjs'
export const browse=options=>visit({seeded:true,...options})
export const open=options=>playground({light:'Daylight',seeded:true,...options})
