    if soil && scale<0.043 {
        let detail = mineral_sample(coords*53.)*(1.-smoothstep(.007,.032,scale));
        let grain = mineral_sample(coords*188.)*(1.-smoothstep(.002,.008,scale));
        let flecks = mineral_sample(coords*411.)*(1.-smoothstep(.0012,.0046,scale));
        let broad = (.52*detail+.76*grain+.59*flecks);
        let tint = vec3(1.+broad)+vec3(.17,-.017,-.09)*grain;
        out.base_colour = vec4(out.base_colour.rgb*tint,surface.base_colour.a);
        out.roughness = clamp(out.roughness-.15*grain+.11*detail,.32,.99);
    }

