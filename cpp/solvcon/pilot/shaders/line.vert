#version 440

// A segment widened on screen: each of its four corners carries its own end,
// the other end, and which side and end of the segment it sits on, and is
// pushed out sideways and past its end by half the width in pixels. The width
// so holds at any zoom, and the overshoot past the ends fills the corner where
// two segments meet.

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 other;
layout(location = 2) in float side;

layout(std140, binding = 0) uniform buf
{
    mat4 mvp;
    vec4 color;
    vec4 line; // xy: viewport in pixels, z: half width in pixels, w: depth nudge
} ubuf;

layout(location = 0) out float v_across;

void main()
{
    vec4 here = ubuf.mvp * vec4(position, 1.0);
    vec4 there = ubuf.mvp * vec4(other, 1.0);
    vec2 half_viewport = 0.5 * ubuf.line.xy;
    // An end behind the eye has no place on screen; keep the corner where it
    // is rather than send it across the view.
    float w_here = max(here.w, 1.0e-6);
    float w_there = max(there.w, 1.0e-6);
    vec2 delta = (there.xy / w_there - here.xy / w_here) * half_viewport;
    float length_px = length(delta);
    vec2 along = (length_px > 1.0e-6) ? delta / length_px : vec2(1.0, 0.0);
    vec2 across = vec2(-along.y, along.x);
    // One more pixel than the half width leaves room for the soft edge.
    float reach = ubuf.line.z + 1.0;
    // The sign of the side pushes the corner out from its own end; a doubled
    // side marks the far end, whose push runs against the near end's.
    float push = sign(side);
    vec2 offset = across * push * reach - along * reach;
    here.xy += offset / half_viewport * here.w;
    here.z -= ubuf.line.w * here.w;
    v_across = ((abs(side) > 1.5) ? -push : push) * reach;
    gl_Position = here;
}
