#version 440
// The banner's five lines, drawn by the graphics card on Qt Quick's render thread.
// The same lines as uvr6/ui/widgets/banner.py (_line_arrays, _above_subtitle, _paint_lines): two sines per line
// under an envelope that fades toward both ends, each line on its own drifting level, the swing over the logo
// lifted and narrowed so it stops short of the subtitle, a 1.6 pixel antialiased stroke, and the pen's gradient
// (clear at both ends, the first colour to the second between 30 % and 70 % of the width).
//
// The clock: "time" is a UniformAnimator that runs one second a second for ever (it is never stopped: on the
// threaded render loop an animator started after the first frame stands still, Qt 6.11). How fast the lines move
// is a speed that eases between two values from an anchor (banner_gpu.clock_at, the same sum in Python), so
// standing still, gathering speed and slowing down all happen here, with no Python on this thread.
// Compile: pyside6-qsb --glsl "100 es,120,150" --hlsl 50 --msl 12 -o banner_lines.frag.qsb banner_lines.frag
layout(location = 0) in vec2 qt_TexCoord0;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform buf {
    mat4 qt_Matrix;
    float qt_Opacity;
    float time;         // the render thread's clock in seconds (0 to 3600, then again)
    float anchorT;      // the clock's anchor on that time
    float anchorC;      // the lines' clock at the anchor, in seconds of motion
    float speedFrom;    // the speed at the anchor (and before it)
    float speedTo;      // the speed it eases to
    float speedEase;    // over this many seconds
    float riseT;        // the height's anchor on the render thread's time
    float riseFrom;     // _rise() at the anchor
    float riseTo;       // _rise() it eases to
    float riseEase;     // over this many seconds
    float wpx;          // the item's width in logical pixels (the whole banner)
    float hpx;          // the item's height in logical pixels
    float dpr;          // device pixels per logical pixel (the stroke's soft edge is one device pixel)
    float waveLeft;     // wave_left(): where the lines start, in logical pixels
    float waveWidth;    // wave_width(): how far they run
    float waveAlpha;    // the theme's banner_wave_alpha
    float logoLeft;     // logo_rect() in logical pixels, for _above_subtitle
    float logoRight;
    float floorY;       // the subtitle's top less LINE_FLOOR_GAP and half the pen
    float logoOn;       // 1 with a logo, 0 without
    vec4 colorA;        // line_colors()[0]
    vec4 colorB;        // line_colors()[1]
};

const float PI = 3.14159265359;
const float TAU = 6.28318530718;
const float PACE = 0.2736;          // LINE_PACE
const float LINE_MIDDLE = 0.56;
const float LINE_SPREAD = 0.075;
const float LINE_DRIFT = 0.45;
const float LINE_REACH = 0.0118;
const float LINE_PEN = 1.6;
const float LINE_LAYER_GAIN = 0.665;
const float LINE_FLOOR_LIFT = 0.16;
const float LINE_FLOOR_EASE = 0.65;
const float PERIOD = 3600.0;        // the animator's span

// seconds since an anchor on the render thread's time, across the animator's wrap
float since(float anchor) {
    float d = time - anchor;
    if (d < -0.5 * PERIOD) d += PERIOD;
    if (d > 0.5 * PERIOD) d -= PERIOD;
    return d;
}

// the lines' clock: before the anchor the old speed, then a smoothstep from one speed to the other
// (banner_gpu.clock_at)
float clockNow() {
    float d = since(anchorT);
    float e = max(speedEase, 1e-4);
    if (d <= 0.0) return anchorC + speedFrom * d;
    if (d < e) {
        float u = d / e;
        return anchorC + speedFrom * d + (speedTo - speedFrom) * e * (u * u * u - 0.5 * u * u * u * u);
    }
    return anchorC + speedFrom * d + (speedTo - speedFrom) * (0.5 * e + (d - e));
}

// the height of the swing: a smoothstep from one value to the other (banner_gpu.rise_at)
float riseNow() {
    float d = since(riseT);
    float u = clamp(d / max(riseEase, 1e-4), 0.0, 1.0);
    return mix(riseFrom, riseTo, u * u * (3.0 - 2.0 * u));
}

// y of one line at banner x (logical pixels), as banner.py computes it
float lineY(float bx, float t, float rise, float amp, float len, float speed, float phase, float lev, float drift) {
    float u = clamp((bx - waveLeft) / max(1.0, waveWidth), 0.0, 1.0);
    float env = pow(max(sin(PI * u), 0.0), 1.4);
    float reach = hpx * LINE_REACH * amp * rise;
    float angle = u * TAU * len;
    float level = lev + LINE_DRIFT * sin(t * drift + phase * 1.7);
    float middle = hpx * (LINE_MIDDLE + LINE_SPREAD * level * rise);
    float ys = middle + (0.72 * reach) * env * (sin(angle + (phase + t * speed * 2.2)) + 0.35 * sin(angle * 2.3 - t * speed * 1.4));
    if (logoOn < 0.5) {
        return ys;
    }
    // _above_subtitle: over the logo the middle rises and the swing narrows just enough that the deepest dip
    // ends at the floor
    float deepest = max(1e-6, 0.72 * reach * 1.35 * env);
    float ease = max(1.0, (logoRight - logoLeft) * LINE_FLOOR_EASE);
    float inside = clamp(min(bx - (logoLeft - ease), (logoRight + ease) - bx) / ease, 0.0, 1.0);
    float weight = inside * inside * (3.0 - 2.0 * inside);
    float centre = middle - weight * (hpx * LINE_FLOOR_LIFT);
    float room = max(1.0, floorY - centre);
    float fit = pow(1.0 + pow(deepest / room, 6.0), -1.0 / 6.0);
    float scale = 1.0 - weight * (1.0 - fit);
    return centre + scale * (ys - middle);
}

// how much of this pixel one line's stroke covers (an antialiased 1.6 pixel pen)
float cover(float bx, float by, float t, float rise, float amp, float len, float speed, float phase, float lev, float drift) {
    float h = 0.5;
    float y0 = lineY(bx, t, rise, amp, len, speed, phase, lev, drift);
    float ya = lineY(bx - h, t, rise, amp, len, speed, phase, lev, drift);
    float yb = lineY(bx + h, t, rise, amp, len, speed, phase, lev, drift);
    float slope = (yb - ya) / (2.0 * h);
    float dist = abs(by - y0) / sqrt(1.0 + slope * slope);
    return clamp((LINE_PEN * 0.5 - dist) * dpr + 0.5, 0.0, 1.0);
}

void main() {
    float bx = qt_TexCoord0.x * wpx;
    float by = qt_TexCoord0.y * hpx;
    float u = (bx - waveLeft) / max(1.0, waveWidth);
    if (u <= 0.0 || u >= 1.0) {
        fragColor = vec4(0.0);
        return;
    }
    float t = clockNow() * PACE;
    float rise = riseNow();
    // the pen's gradient (a QLinearGradient with stops 0, 0.3, 0.7, 1): the colour, and how much of each
    // line's opacity is left toward the ends
    vec3 tint = mix(colorA.rgb, colorB.rgb, clamp((u - 0.3) / 0.4, 0.0, 1.0));
    float ends = clamp(u / 0.3, 0.0, 1.0) * clamp((1.0 - u) / 0.3, 0.0, 1.0);
    float k = waveAlpha * LINE_LAYER_GAIN * ends;
    // LINE_WAVES (amplitude, wavelength, speed, phase, opacity), LINE_LEVELS and LINE_DRIFT_SPEEDS, one line each
    float a0 = cover(bx, by, t, rise, 26.0, 1.15, 0.55, 0.0, 0.0, 0.83) * min(1.0, 0.85 * k);
    float a1 = cover(bx, by, t, rise, 20.0, 1.7, -0.4, 1.3, -1.0, 1.07) * min(1.0, 0.55 * k);
    float a2 = cover(bx, by, t, rise, 32.0, 0.8, 0.3, 2.6, 0.5, 0.71) * min(1.0, 0.35 * k);
    float a3 = cover(bx, by, t, rise, 14.0, 2.3, 0.75, 4.0, 1.0, 0.97) * min(1.0, 0.45 * k);
    float a4 = cover(bx, by, t, rise, 24.0, 1.4, -0.6, 5.2, -0.5, 0.89) * min(1.0, 0.25 * k);
    // the five strokes laid over one another (source over): one colour at this x, so only the coverage adds up
    float alpha = 1.0 - (1.0 - a0) * (1.0 - a1) * (1.0 - a2) * (1.0 - a3) * (1.0 - a4);
    fragColor = vec4(tint * alpha, alpha) * qt_Opacity;
}
