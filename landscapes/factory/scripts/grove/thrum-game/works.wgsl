    // Structural paints in this projection have distinct roughnesses.
    // The host can replace this look without recooking or changing grades.
    let repeat = at.uv / vec2(2.98, 5.6);
    let divisions = at.uv / vec2(2.32, 3.54);
    let pane = abs(fract(divisions+.5)-.5);
    let width = max(fwidth(divisions),vec2(.0001));
    let frame = (vec2(1.)-smoothstep(vec2(.018),vec2(.018)+width,pane))*
                (vec2(1.)-smoothstep(vec2(.14),vec2(.55),width));
    if abs(rough-.27)<.0001 && surface.metalness>.61 {
        let office = mineral_cell(floor(divisions)+floor(at.normal.xz*9.));
        let ink = max(frame.x,frame.y);
        let blur = smoothstep(.1,.72,length(width));
        let lights = mix(smoothstep(.81,.985,office)*smoothstep(.10,.29,fract(divisions.y)),.06,blur);
        let spectrum = mix(vec3(1.,.51,.19),vec3(.45,.87,.94),step(.94,office));
        out.emissive = (vec3(3.2,8.6,14.)+spectrum*lights*321.)*(1.-ink);
        out.base_colour = vec4(mix(surface.base_colour.rgb*(.64+.44*office),vec3(.201,.186,.17),ink),1.);
        out.roughness=mix(.245,.411,ink);
    }
    let slabs = vec2(1.)-smoothstep(vec2(.004),vec2(.004)+fwidth(repeat)+.0001,abs(fract(repeat+.5)-.5));
    if abs(rough-.63)<.0001 && surface.metalness>.13 {
        let joint=max(slabs.x,slabs.y);
        let track=1.-smoothstep(.64,1.4,abs(abs(at.uv.x)-2.87));
        let rain=mineral_sample(at.uv*.58);
        let cut=1.-.33*joint-.145*track+.17*rain;
        out.base_colour=vec4(out.base_colour.rgb*cut,1.);
        out.roughness=.61-.11*track+.16*rain;
    }
    if abs(rough-.97)<.0001 {
        let slope=mineral_sample(at.world.xy*.29)+mineral_sample(at.world.zy*.37);
        let bed=mineral_sample(at.world.xz+vec2(.13,2.4)*at.world.y+vec2(2.6,.88)*slope);
        let rind=mineral_sample(at.world.xz*5.87+bed);
        out.base_colour=vec4(out.base_colour.rgb*(1.+.42*bed+.41*slope+.25*rind),1.);
    }
    if abs(rough-.32)<.0001 { out.emissive=vec3(1380.,356.,42.); }
    if abs(rough-.34)<.0001 { out.emissive=vec3(163.,876.,1240.); }
    if abs(rough-.52)<.0001 {
        let froth=mineral_sample(at.world.xz*1.73+.67*mineral_sample(at.world.xz*3.48));
        let flood=1.-smoothstep(.26,1.,dot(at.uv,at.uv)+froth*.61);
        let wet=mix(vec3(.029,.125,.139),vec3(.72,.79,.78),flood*(.73+.45*froth));
        out.base_colour=vec4(wet,1.);
        out.roughness=.38+.21*flood;
    }
    if abs(rough-.25)<.0001 {
        let band=at.uv*vec2(3.56,.63);
        let water=mineral_sample(band);
        let foam=smoothstep(-.37,.38,water+mineral_sample(band*2.7)*.42);
        out.base_colour=vec4(mix(vec3(.061,.191,.184),vec3(.721,.82,.84),foam),1.);
    }
