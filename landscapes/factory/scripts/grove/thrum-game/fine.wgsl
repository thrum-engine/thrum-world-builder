    // A continuous surface tag in the coarse plate selects material at
    // metre scale. Keep detail anchored across plate edges and LODs. The
    // short axis has periodic gutters in each half of the linear texture.
    if soil && scale < .105 {
        let plain_colour = out.base_colour.rgb;
        let q = at.world.xz*vec2(1.,-1.)/1.32;
        let tilt = mat2x2<f32>(vec2(.75,-.66),vec2(.66,.75));
        let local = mineral_sample(at.world.xz*.78);
        let turn = .796*tilt;
        let warp = vec2(local,mineral_sample(at.world.xz*.94+15.));
        let pitch = 1.17;
        let uv = q*pitch+.056*warp;
        let tex_dx = pitch*fine_dx;
        let tex_dy = pitch*fine_dy;
        let a = vec2(uv.x,fract(uv.y*(64./30.))*(30./64.)+1./64.);
        let rot = turn*uv;
        let b = vec2(rot.x,fract(rot.y*(64./30.))*(30./64.)+1./64.);
        let lower = textureSampleGrad(normal_textures, material_sampler, a, 0, tex_dx, tex_dy).ba-vec2(.5);
        // The extra gutter in a mineral plate keeps needle litter and
        // moss at the same physical size after squeezing the long edge.
        let pack = select(vec2(1.),vec2(46./64.,1.),strata_plate);
        // The fall study spans 65 cm. Match its scale to the loose,
        // curved needles in the stream. Stone shelves retain their own pitch.
        let mat_scale=select(1.71,1.,shelf);
        let mat=uv*mat_scale;
        let mat_rot=turn*mat;
        let moss_a=vec2(select(mat.x,(1.+46.*fract(mat.x))/64.,strata_plate),
                        fract(mat.y*(64./30.))*(30./64.)+33./64.);
        let moss_b=vec2(select(mat_rot.x,(1.+46.*fract(mat_rot.x))/64.,strata_plate),
                        fract(mat_rot.y*(64./30.))*(30./64.)+33./64.);
        let upper=textureSampleGrad(normal_textures,material_sampler,moss_a,0,
                                    pack*mat_scale*tex_dx,pack*mat_scale*tex_dy).ba-vec2(.5);
        let lower2 = textureSampleGrad(normal_textures, material_sampler, b, 0, turn*tex_dx, turn*tex_dy).ba-vec2(.5);
        let upper2=textureSampleGrad(normal_textures,material_sampler,moss_b,0,
                                     pack*mat_scale*(turn*tex_dx),pack*mat_scale*(turn*tex_dy)).ba-vec2(.5);
        let cover = textureSampleGrad(base_textures, material_sampler, at.uv, 0, tile_dx, tile_dy).a;
        let scatter = smoothstep(-.16,.14,local+.34*mineral_sample(at.world.xz*4.8));
        let layers = mix(vec4(lower,upper),vec4(lower2,upper2),scatter);
        let imprint = mineral_sample(at.world.xz*vec2(2.24,1.34)+.41*warp);
        let channel = cover+.131*imprint+.09*warp.y+.048*layers.x;
        let bed = smoothstep(.562,.831,channel+.083*local+.031*layers.y);
        let compressed = smoothstep(.304,.486,channel-.128*layers.z);
        let moss = 1.-smoothstep(.015,.218,channel-.164*layers.z-.034*layers.w+.14*imprint);
        let needles = (1.-compressed)*(1.-moss);
        let ground = mix(mix(layers.z,layers.w,moss)+.16*layers.z*moss,layers.x,compressed);
        // On the volcanic shelf a worn path is fine ash threaded with
        // small clasts. Save the broad fracture chart for upright faces.
        let ash = .22*layers.x+.52*layers.z+.24*layers.y;
        let fines = mix(ground,ash,compressed);
        let earth = mix(select(ground,fines,shelf),layers.y,bed);
        let coarse = 1.-smoothstep(.011,.069,scale);
        let fine = 1.-smoothstep(.003,.026,scale);
        let grain = mineral_sample(coords*153.);
        let scuff = (.24*imprint+.29*local)*(1.-bed);
        // Below walking height the gaps between large fibres resolve.
        // Let fine grit follow the same world coordinates in every tile.
        var grit=0.;
        let grain_weight=1.-smoothstep(.0007,.003,scale);
        if grain_weight>0. {
            let dirt=3.79*rot+vec2(.13,.21);
            let dirt_uv=vec2(dirt.x,fract(dirt.y*(64./30.))*(30./64.)+1./64.);
            let grains=textureSampleGrad(normal_textures,material_sampler,dirt_uv,0,
                              3.79*(turn*tex_dx),3.79*(turn*tex_dy)).ba-vec2(.5);
            let grit_pitch=1.-smoothstep(.00016,.00096,scale);
            grit=grain_weight*(1.71*mix(grains.x,grains.y,bed)+.43*grit_pitch*mineral_sample(coords*972.));
        }
        let crease = (.44*grain-.045)*fine+scuff+grit;
        let crag = select(0.,1.-smoothstep(.55,.89,at.normal.y),shelf);
        let layer = clamp(((4.21-.49*needles)*earth+1.04*max(0.,earth)+crease)*coarse*(1.-.53*crag),-.75,1.61);
        let base = mix(vec3(1.09,1.,.88),vec3(.92,.98,1.1),bed);
        let amber = needles*coarse;
        let straw = vec3(1.13,1.02,.92)*amber;
        let olive = vec3(.89,1.22,.7)*moss*coarse;
        let pigment = base*(1.-(moss+needles)*coarse)+straw+olive;
        let glint = smoothstep(.09,.41,earth)*fine;
        let bed_colour = (1.+.306*coarse*(1.-bed))*max(vec3(.135),vec3(1.026)+layer*pigment);
        let patina = 1.+(vec3(.142,.017,-.057)*amber+vec3(-.092,.15,-.15)*moss*coarse)*1.12;
        out.base_colour = vec4(out.base_colour.rgb*bed_colour*patina,surface.base_colour.a);
        out.roughness=clamp(out.roughness-.161*glint-.18*earth*coarse,.34,.97);

        // Debris settles on benches. Reveal stone through the bank as the
        // face steepens. Project mineral detail on the two upright planes
        // without stretching the overhead litter all the way up a cliff.
        // A thin bed can crop out below the mountain snow and well before
        // a slope becomes a cliff. In the mineral chart the gravel code on
        // a dry, inclined face is the exposed rock from the soil survey.
        let reveal = smoothstep(.51,.89,cover+.089*imprint)*smoothstep(.38,1.07,bank);
        let buried = select(0.,reveal*(1.-smoothstep(.73,.918,at.normal.y)),strata_plate);
        let wall = max(1.-smoothstep(.425,.824,at.normal.y),buried);
        if wall>0. && coarse>0. {
            let face_dx = relief_dx*.809;
            let face_dy = relief_dy*.809;
            let footprint = max(dot(face_dx,face_dx),dot(face_dy,face_dy));
            let facing = at.normal.xz*at.normal.xz;
            let weight = facing*facing;
            let share = weight/max(.0001,weight.x+weight.y);
            let strata = vec2(at.world.x+at.world.z*.41,at.world.y+.096*at.world.z);
            let fault = mineral_sample(strata*vec2(.31,1.3));
            var residue:vec2<f32>;
            if strata_plate {
                // Both charts use the oblique axes of the same rock.
                // At the internal wrap, B continues into A and back again.
                let stone = mat2x2<f32>(vec2(.47,.13),vec2(-.13,.47));
                let shift = vec2(.021*fault,.018*warp.y);
                let p = stone*at.world.zy+shift;
                let s = tilt*stone*at.world.xy-shift;
                let u = (vec2(49.,33.)+fract(p*vec2(2.,1.))*vec2(14.,30.))/64.;
                let v = (vec2(49.,33.)+fract(s*vec2(2.,1.))*vec2(14.,30.))/64.;
                let charts = vec2(28.,30.)/64.;
                let pu = textureSampleGrad(normal_textures, material_sampler, u, 0,
                        charts*(stone*relief_dx.zy),charts*(stone*relief_dy.zy)).ba;
                let sv = textureSampleGrad(normal_textures, material_sampler, v, 0,
                        charts*(tilt*stone*relief_dx.xy),charts*(tilt*stone*relief_dy.xy)).ba;
                let stone_luma = vec2(select(pu.x,pu.y,fract(p.x)>.5),select(sv.x,sv.y,fract(s.x)>.5));
                residue = vec2(dot(share,stone_luma)-128./255.,0.);
            } else if shelf {
                // A large joint may continue across several metres. Keep
                // both faces aligned to the same strike and the same bed
                // height. Their upright projection has 30/64 usable rows.
                let a0 = mat2x2<f32>(vec2(.309,.069),vec2(-.047,.204));
                let b0 = mat2x2<f32>(vec2(-.258,-.036),vec2(.032,.196));
                let split = vec2(.051*fault,.018*warp.y+.016*local);
                let p = a0*at.world.zy+split;
                let s = b0*at.world.xy+split+.158;
                let u = vec2(p.x,fract(p.y*(64./30.))*(30./64.)+1./64.);
                let v = vec2(s.x,fract(s.y*(64./30.))*(30./64.)+1./64.);
                let xfield = textureSampleGrad(normal_textures, material_sampler, u, 0, a0*relief_dx.zy, a0*relief_dy.zy).ba;
                let zfield = textureSampleGrad(normal_textures, material_sampler, v, 0, b0*relief_dx.xy, b0*relief_dy.xy).ba;
                residue = xfield*share.x+zfield*share.y-vec2(128./255.);
            } else {
                let rock_uv = at.world*.809;
                let p = rock_uv.zy+vec2(.051*fault,.017*warp.y);
                let s = tilt*rock_uv.xy+vec2(.047*warp.x,.019*fault);
                let u = vec2(p.x,fract(p.y*(64./30.))*(30./64.)+1./64.);
                let v = vec2(s.x,fract(s.y*(64./30.))*(30./64.)+1./64.);
                let xfield = textureSampleGrad(normal_textures, material_sampler, u, 0, face_dx.zy, face_dy.zy).ba;
                let zfield = textureSampleGrad(normal_textures, material_sampler, v, 0, tilt*face_dx.xy, tilt*face_dy.xy).ba;
                residue = xfield*share.x+zfield*share.y-vec2(.5);
            }
            let mineral = select(3.34,2.34,strata_plate)*residue.x+.46*fault;
            let wear = mineral_sample(strata*vec2(1.3,5.3)+vec2(fault));
            let oxide = smoothstep(.18,.48,.67*fault+.31*wear+.52*residue.x);
            let dry = mix(vec3(.79,.81,.86),vec3(.99,.829,.687),oxide);
            let luma = dot(plain_colour,vec3(.29,.62,.09));
            let exposed = mix(plain_colour,luma*dry,select(.44,.19,shelf));
            let fresh = 1.-smoothstep(.000048,.0021,footprint*select(1.-.56*buried,.28,shelf));
            let etched = max(.26,1.+(.39*wear+mineral)*fresh);
            let granite = mix(vec3(.71,.81,1.04),vec3(1.09,.94,.84),smoothstep(-.35,.27,fault+.29*wear));
            let shale = mix(vec3(.8,.96,1.14),vec3(1.19,1.,.78),smoothstep(-.23,.37,fault+.29*wear));
            let patina_wall = select(select(vec3(1.),granite,strata_plate),shale,shelf);
            let surface_colour = exposed*etched*patina_wall;
            out.base_colour = vec4(mix(out.base_colour.rgb,surface_colour,wall*coarse),surface.base_colour.a);
            out.roughness = mix(out.roughness,clamp(.843-.14*mineral,.57,.97),wall*coarse);
        }
    }
