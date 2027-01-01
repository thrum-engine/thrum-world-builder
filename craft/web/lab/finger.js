// The same contact drives the local skin, the soft body and the pressure
// marks. Force is in N, grip stiffness in N/m and the contact radius in m.
// Use a light probing force for a normal click. Programmatic tests can
// ask for an explicit load. Lateral motion must never switch the normal
// load discontinuously from a heavy press to a light pull.
export const PRESS=1.6,GRAB=1.2,GRIP=420
export const forceOf=h=>Math.max(0,h.newtons??PRESS)*(-Math.expm1(-h.held/.22))
// The pad flattens less as pressure increases: radius 7.5 mm at 4 N.
export const radiusAt=force=>.0075*(Math.max(force,.3)/4)**.2
