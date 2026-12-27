shader_type spatial;
render_mode cull_disabled, diffuse_burley;

uniform sampler2D pigment : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D grain : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D finish_map : hint_default_white, filter_linear_mipmap_anisotropic;
uniform sampler2D emission_map : source_color, hint_default_white, filter_linear_mipmap_anisotropic;
uniform vec3 radiance = vec3(0.0);
uniform vec3 tint;
uniform float rough;
uniform float metal;
uniform float strength;
uniform float wetness;
uniform float snow;

void fragment() {
    float exposed = smoothstep(0.45, 0.94, (INV_VIEW_MATRIX * vec4(NORMAL, 0.0)).y);
    vec3 base = texture(pigment, UV).rgb * tint;
    ALBEDO = mix(base * (1.0 - 0.14 * wetness), vec3(0.73, 0.79, 0.86), exposed * snow);
    vec3 surface = texture(finish_map, UV).rgb;
    AO = surface.r;
    METALLIC = metal * surface.b * (1.0 - exposed * snow);
    ROUGHNESS = mix(max(0.04, rough * surface.g * (1.0 - wetness * 0.41)), 0.88, exposed * snow);
    EMISSION = texture(emission_map, UV).rgb * radiance * (1.0 - exposed * snow);
    if (strength > 0.0) {
        NORMAL_MAP = texture(grain, UV).rgb;
        NORMAL_MAP_DEPTH = strength;
    }
}
