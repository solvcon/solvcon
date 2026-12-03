#version 440

layout(location = 0) in float v_across;

layout(std140, binding = 0) uniform buf
{
    mat4 mvp;
    vec4 color;
    vec4 line; // xy: viewport in pixels, z: half width in pixels, w: depth nudge
} ubuf;

layout(location = 0) out vec4 fragColor;

void main()
{
    // Full color within the half width, fading to none over the last pixel,
    // so the edge of the line is smooth without multisampling.
    float coverage = clamp(ubuf.line.z + 0.5 - abs(v_across), 0.0, 1.0);
    fragColor = vec4(ubuf.color.rgb, ubuf.color.a * coverage);
}
