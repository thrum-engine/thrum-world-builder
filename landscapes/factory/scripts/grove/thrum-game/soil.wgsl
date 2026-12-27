// Fine-scale mineral and organic response beneath the resident splat colour.
// Coarse pattern, placement contact and drainage are in the surface tiles.
// Derivative fading lets subpixel detail tend to the mean at walking speed.
fn mineral_cell(k: vec2<f32>) -> f32 {
    var p = fract(vec3(k.xyx) * vec3(0.1031,0.1030,0.0973));
    p += dot(p,p.yzx+vec3(33.33));
    return fract((p.x+p.y)*p.z);
}
fn mineral_sample(uv: vec2<f32>) -> f32 {
    let a = floor(uv);
    let b = fract(uv);
    let f = b*b*(3.-2.*b);
    return mix(mix(mineral_cell(a), mineral_cell(a+vec2(1.,0.)),f.x),
               mix(mineral_cell(a+vec2(0.,1.)), mineral_cell(a+vec2(1.)),f.x),f.y)-0.5;
}
// The survey, its distant continuation and the close ground meet in
// metres. Follow the same strike and dip as the sculpted beds. A crack
// terminates at the next joint, weather and soil interrupt its trace.
// Fade each scale against the longest *world* derivative before it
// becomes a moving one-pixel stripe on a foreshortened face.
fn grove_outcrop(colour: vec3<f32>, p: vec3<f32>, up: f32, bank: f32,
                 footprint: f32, frame: vec4<f32>) -> vec3<f32> {
    let a = dot(p.xz,frame.xy);
    let b = dot(p.zx,frame.xy*vec2(1.,-1.));
    let h = p.y;
    let u = (h + b*frame.z)/max(.01,frame.w);
    let ridge = vec2(a-.13*h,b+.16*h);
    let fold = mineral_sample(vec2(a,b)*vec2(.064,.088));
    let seep = mineral_sample(ridge*vec2(.29,.37)+fold);
    let scale = 1.-smoothstep(.19,.62,footprint);
    let grit = scale*mineral_sample(vec2(.76*a+.17*h,1.15*b-.36*h)+.24*seep);
    let plane = u+1.24*fold+.18*seep+.061*grit;
    let split = (a+.18*b-.13*h)*.316+1.4*fold+.46*seep+.056*grit;
    let secondary = (b-.42*a+.23*h)*.192-.68*fold+.27*seep+.046*grit;
    let seam = abs(fract(plane+.19)-.5);
    let joint = min(abs(fract(split)-.5),1.35*abs(fract(secondary)-.5));
    let wash = mineral_sample(vec2(a-.4*b,plane)*vec2(.33,1.7)+.11*grit);
    let broken = smoothstep(-.19,.13,fold+.87*wash+.73*grit);
    let bed = 1.-smoothstep(.008,.123,seam);
    let crack = 1.-smoothstep(.007,.088,joint);
    let cut = max(bed*(.27+.73*broken),crack*(1.-.84*broken));
    let erosion = .38*seep+.42*wash+.22*grit;
    let surface = clamp(1.+erosion+.49*fold+.38*grit-.61*scale*cut,.36,1.69);
    let soil_loss = 1.-smoothstep(.61,.973,up-.24*erosion-.081*grit);
    let stone = mix(vec3(.69,.75,.83),vec3(1.05,.94,.78),
                    smoothstep(-.24,.31,fold+wash+.43*grit));
    let hue = mix(vec3(.62,.85,.55),stone,smoothstep(.22,.74,soil_loss+erosion));
    let opening = mix(colour,dot(colour,vec3(.29,.62,.09))*hue,.64);
    let weight = soil_loss*smoothstep(.25,1.55,bank)*(1.-smoothstep(1.03,2.4,footprint));
    return mix(colour,opening*surface,weight);
}
fn cooked_surface(surface: CookedSurface, at: CookedSurfacePoint) -> CookedSurface {
    var out = surface;
    let relief_dx=dpdx(at.world);
    let relief_dy=dpdy(at.world);
    let coords=at.world.xz+at.world.y*vec2(0.238,-0.421);
    let tile_dx=dpdx(at.uv);
    let tile_dy=dpdy(at.uv);
    let fine_dx=dpdx(at.world.xz)*vec2(1.,-1.)/1.32;
    let fine_dy=dpdy(at.world.xz)*vec2(1.,-1.)/1.32;
    let dx=dpdx(coords);
    let dy=dpdy(coords);
    let scale=sqrt(max(dot(dx,dx),dot(dy,dy)));
    let bank = at.world.y - (GAME_DATUM - at.world.z * GAME_FALL);
    let rough = surface.roughness;
    let slab = abs(rough-.773)<.0001;
    let ledge = abs(rough-.774)<.0001;
    let rock = abs(rough-.768)<.0001 || slab;
    let shelf = abs(rough-.912)<.0001;
    let strata_plate = abs(rough-.913)<.0001;
    let soil = abs(rough-.91)<.0001 || shelf || strata_plate;
    if rock || soil {
        let stain = mineral_sample(coords*6.4);
        let wet = 1.-smoothstep(.007,.163, bank+.045*stain);
        let lift = select(.22,.31,rock);
        out.base_colour = vec4(out.base_colour.rgb*mix(vec3(1.),vec3(.95,.97,1.)*(1.-lift),wet),out.base_colour.a);
        out.roughness = mix(rough,select(.53,.34,rock),wet);
        if rock {
            let up = smoothstep(.16,.88,at.normal.y);
            let broad = mineral_sample(coords*.42);
            let grain = mineral_sample(coords*36.6)*(1.-smoothstep(.012,.036,scale));
            let patina = smoothstep(.18,.48,.83*stain+.48*broad+grain*.36)*up*smoothstep(.19,.51,bank);
            let chip = mineral_sample(coords*4.2+.63*vec2(stain,grain));
            let warmth = smoothstep(-.3,.19,broad+.72*chip+.21*stain);
            let shift = mix(vec3(.61,.72,.83),vec3(1.17,.9,.61),warmth);
            let mineral = mix(shift,vec3(.74,1.08,.56),patina);
            // Calcite follows a broken lamina. It runs into fissures and
            // fades out rather than printing parallel stripes on every stone.
            let section = (at.world.y-.19*coords.y+.33*coords.x+.036*stain+.011*grain)*6.73;
            let part = fract(section);
            let strata = abs(part-.5);
            let chip_edge=smoothstep(.04,.087,abs(chip+.22*grain+.31*stain));
            let spot = smoothstep(-.123,.174,broad+.81*stain-.38*chip);
            let quartz=(1.-smoothstep(.021,.083,strata))*spot*(1.-smoothstep(.009,.028,scale));
            let scar=.27*(1.-chip_edge)*smoothstep(.08,.27,abs(stain));
            let tone = 1.03+.63*grain+.31*stain+.63*broad+.37*chip+.51*quartz-scar;
            let wrap = .57+.43*smoothstep(-.18,.88,at.normal.y);
            let albedo = mineral*tone*wrap;
            out.base_colour = vec4(out.base_colour.rgb*albedo,out.base_colour.a);
        }
    }
    // The alpha plane contains signed mineral contrasts, centred on 128.
    // Match the three charts in Thrum's detail normal on steep faces.
    if ledge || slab {
        let footprint = max(dot(relief_dx,relief_dx),dot(relief_dy,relief_dy));
        let repeat_m = select(.71,1.28,ledge);
        let fade = 1.-smoothstep(.000069,.0024,footprint/(repeat_m*repeat_m));
        if fade>0. {
            let axis = at.normal*at.normal;
            let smooth_axis = axis*axis;
            let weights = smooth_axis / dot(smooth_axis,vec3(1.));
            let signs = select(vec3(-1.),vec3(1.),at.normal>=vec3(0.));
            let p = at.world/repeat_m;
            let du = relief_dx/repeat_m;
            let dv = relief_dy/repeat_m;
            let a = vec2(-signs.x,1.);
            let b = vec2(1.,-signs.y);
            let c = vec2(signs.z,1.);
            let gx = textureSampleGrad(normal_textures,material_sampler,p.zy*a,0,du.zy*a,dv.zy*a).a;
            let gy = textureSampleGrad(normal_textures,material_sampler,p.xz*b,0,du.xz*b,dv.xz*b).a;
            let gz = textureSampleGrad(normal_textures,material_sampler,p.xy*c,0,du.xy*c,dv.xy*c).a;
            let grain = dot(weights,vec3(gx,gy,gz)-vec3(128./255.));
            // More contrast in the middle mips. Ease to a restrained
            // close-up response as individual mineral grains resolve.
            let middle = smoothstep(.000002,.000083,footprint);
            let fleck = smoothstep(.081,.29,grain);
            let ratio = select(mix(1.43,3.54,middle),2.16,ledge);
            let mineral = clamp(1.+ratio*grain,.32,1.72);
            let factor = vec3(mineral)+vec3(.48,.419,.377)*fleck;
            out.base_colour = vec4(out.base_colour.rgb*mix(vec3(1.),factor,fade),surface.base_colour.a);
            out.roughness=clamp(out.roughness-fade*(grain*.27+fleck*.084),.26,.98);
        }
    }
    if abs(rough-.932)<.0001 {
        let steep = 1.-smoothstep(.46,.79,at.normal.y);
        let bed = mineral_sample(coords*.051);
        let debris = mineral_sample(coords*.58);
        let cover = smoothstep(.27,.96,steep+.46*bed+.32*debris);
        let landslip = mix(vec3(.46,.64,.41),vec3(1.08,.88,.79),cover);
        out.base_colour = vec4(out.base_colour.rgb*landslip*(1.+bed*.88+debris*.51),out.base_colour.a);
    }
    if abs(rough-.937)<.0001 || abs(rough-.936)<.0001 {
        let chasm = mineral_sample(coords*.018);
        let rib = mineral_sample(coords*.082);
        let noise = mineral_sample(coords*.32);
        let up = at.normal.y;
        let level = at.world.y + 13.*at.normal.z + 24.*rib + 39.*chasm;
        let cover = smoothstep(.34,.83,up+.17*noise+.21*rib);
        let snow = smoothstep(SNOW_HEIGHT-26.,SNOW_HEIGHT+37.,level)*cover;
        let root = vec3(.022,.038,.036);
        let face = vec3(.129,.128,.156);
        let stone = smoothstep(.18,.84,1.14-up+rib*.31+chasm*.29) + .42*smoothstep(150.,285.,level);
        let moraine = mix(root,face,clamp(stone,.04,1.))*(.84+.51*chasm+.36*rib+.24*noise);
        let firn = vec3(.76,.818,.923)*(.94+.12*noise);
        // Carry exposed rock, shore wash and understory into the coarse
        // survey. Above treeline the same mineral breaks through the snow.
        let grit = mineral_sample(coords*1.72 + vec2(noise, rib));
        let terrace = mineral_sample(at.world.xz*.19 + vec2(chasm, rib));
        let ledge = smoothstep(.18,.72,1.-up+.32*noise+.38*terrace+.19*chasm);
        let moss = mix(vec3(.29,.5,.31),vec3(.67,.58,.41),smoothstep(-.28,.25,noise+rib+.31*grit));
        let talus = mix(moss,vec3(1.,.96,.89),ledge);
        let channel = 1.-smoothstep(.19,1.37,bank+.57*grit+.84*noise);
        let stonewash = mix(vec3(.31,.38,.43),vec3(.9,.76,.62),smoothstep(-.07,.26,bank+.12*grit));
        let variation = clamp(.88+.72*chasm+.36*rib+.52*noise+.93*terrace+.31*grit,.32,1.5);
        let valley = out.base_colour.rgb*mix(talus,stonewash,channel)*variation;
        let material = select(moraine, mix(valley,moraine,smoothstep(62.,153.,level)), abs(rough-.936)<.0001);
        out.base_colour = vec4(mix(material,firn,snow),1.);
        out.roughness=.91-.16*snow;
    }
    if abs(rough-.892)<.0001 {
        let stain = mineral_sample(coords*6.4);
        let wet = 1.-smoothstep(.049,.221,bank+.053*stain);
        let worn = smoothstep(-.35,.61,at.normal.y);
        let soak = mix(vec3(1.),vec3(.39,.32,.28),wet);
        out.base_colour = vec4(out.base_colour.rgb*soak*(.42+.69*worn+.17*stain),out.base_colour.a);
        out.roughness = mix(.84,.37,wet);
    }
    if abs(rough-.897)<.0001 {
        let grain = mineral_sample(coords*1.1+at.world.y*.83);
        let lichen = smoothstep(.34,.54,grain+.39*mineral_sample(coords*9.7)+.21*at.normal.x);
        out.base_colour = vec4(out.base_colour.rgb*mix(vec3(.99,.88,.78),vec3(1.22,1.68,.74),lichen),out.base_colour.a);
    }
    if rough>=.81 && rough<=.84 {
        let age = mineral_sample(coords*.84);
        let young = smoothstep(.04,.44,age+.18*at.normal.y);
        let pigments = mix(vec3(.83,.85,1.),vec3(1.36,1.13,.73),young);
        out.base_colour = vec4(out.base_colour.rgb*pigments*(1.12+.32*age),out.base_colour.a);
    }
    // GROVE_CLOSE
    // The finer debris is already in place. The rock structure crosses
    // both the coarse survey and the material tiles on the walkable side.
    let beds = vec4<f32>(GAME_BEDS);
    let range = abs(rough-.937)<.0001 || abs(rough-.936)<.0001;
    let step_world = sqrt(max(dot(relief_dx,relief_dx),dot(relief_dy,relief_dy)));
    // GROVE_UPLANDS
    if beds.w>0. && (soil || range) && at.normal.y<.994 && bank>.25 && step_world<2.4 {
        let surface_rock = grove_outcrop(out.base_colour.rgb,at.world,at.normal.y,bank,step_world,beds);
        let bare = select(1.,1.-smoothstep(SNOW_HEIGHT-64.,SNOW_HEIGHT+2.,at.world.y),range);
        out.base_colour = vec4(mix(out.base_colour.rgb,surface_rock,bare),out.base_colour.a);
    }
    return out;
}
