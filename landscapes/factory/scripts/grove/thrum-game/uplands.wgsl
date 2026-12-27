// The survey chart stores broad albedo. Project finer erosion in
    // metres on the standing face, continuously across the apron weld.
    // The longest world derivative bounds detail even on glancing rays.
    const chart = vec4<f32>(CHART_FRAME);
    const interval = max(.5,chart.w);
    if (soil || abs(rough-.926)<.0001) && at.normal.y<.947 && step_world<2.8 && bank>.21 {
        let xz = at.world.xz;
        let h = at.world.y;
        let along = dot(xz,chart.xy);
        let across = dot(xz.yx,chart.xy*vec2(1.,-1.));
        let level = h + across*chart.z;
        let plane = level/interval;
        let mid = 1.-smoothstep(.24,.91,step_world);
        let grit = 1.-smoothstep(.036,.235,step_world);
        let nick = 1.-smoothstep(.011,.081,step_world);
        let strain = mineral_sample(vec2(along+.37*h,across-.21*h)*.067);
        // Independent, oblique cuts across the beds. Never look straight
        // down onto a vertical wall, even in an unstratified formation.
        let u = vec2(.93*along-.4*across+.21*h,.81*level-.14*along+.1*across);
        let v = vec2(.38*along+.93*across-.26*h,.83*h+.21*along+.32*across);
        let slip = mineral_sample(.32*v+.13*u+strain*.68);
        let flutes = mineral_sample(.73*u+.14*v+slip*.52);
        let wash = mineral_sample(vec2(.17*across+along*.36-.04*h,plane*4.29)+.29*slip+.21*flutes);
        let pit = mineral_sample(1.93*v-.69*u+.37*flutes);
        let flecks = mineral_sample(6.34*u-.81*v+.86*pit);
        let chip = .48*mid*flutes+.63*grit*pit+.58*nick*flecks;
        let stain = strain+.54*slip+.22*chip;
        let bulb = max(0.,-.43*strain-.74*wash-.21*chip);
        let drift = .132*strain+.046*slip+.037*chip;
        let bed = plane+drift;
        let beds_strength = CHART_BANDS*smoothstep(CHART_ABOVE,CHART_ABOVE+1.3*interval,h);
        let lamina = mineral_sample(vec2(.047*along-.062*across,bed*12.7));
        let parting = mineral_sample(vec2(.27*along-.21*across,bed*45.9));
        let thin = .59*mid*lamina+.54*grit*parting;
        // Intermittent joints weather at different rates on each stratum.
        // Do not outline every bed or trace a lattice through the hillside.
        let fault = mineral_sample(.26*u-.117*v+.074*chip);
        let flaw = mineral_sample(1.28*u+.41*v+.27*chip);
        let edge = fault-.121*slip+.21*flaw;
        let split = 1.-smoothstep(.002,.074,abs(edge));
        let trace = smoothstep(-.34,.29,-.61*wash+.47*flutes-.52*slip+.63*chip);
        let divide = mid*split*trace*min(1.35,CHART_FRACTURE);
        let flake = smoothstep(-.19,.18,flaw-.14*flutes)-.5;
        let grit_line = .31-abs(fract(bed+.19)-.5);
        let cap = smoothstep(.18,.27,grit_line)*smoothstep(-.37,.19,slip+.6*lamina);
        let shadow = .3*bulb+1.04*divide+.32*cap*beds_strength;
        let weather = .39*strain+.41*slip+mid*(.45*wash+.23*flutes+.45*flake)+.87*chip;
        let tone = clamp(1.04+weather+beds_strength*thin-shadow,.22,1.97);
        let warm = smoothstep(-.48,.46,stain-.63*wash);
        let tint = mix(vec3(.884,.967,1.073),vec3(1.128,1.,.86),warm);
        let soil_loss = 1.-smoothstep(.48,.905,at.normal.y-.103*stain);
        let shade = soil_loss*smoothstep(.21,1.16,bank)*(1.-smoothstep(1.02,2.8,step_world));
        out.base_colour = vec4(out.base_colour.rgb*mix(vec3(1.),tone*tint,shade),out.base_colour.a);
    }
