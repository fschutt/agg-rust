//! Arc vertex generator.
//!
//! Port of `agg_arc.h` / `agg_arc.cpp` — generates vertices along an
//! elliptical arc, suitable for use as a VertexSource in the rendering
//! pipeline.

use crate::basics::{is_stop, VertexSource, PATH_CMD_LINE_TO, PATH_CMD_MOVE_TO, PATH_CMD_STOP, PI};

/// The most steps a round shape (an arc, an ellipse, a round cap or join) is
/// divided into. The step angle shrinks with the radius, and once
/// `ra / (ra + 0.125)` rounds to 1 it is 0: the count would be infinite. A
/// radius of 1e9 already takes about 200 000 steps per turn.
pub(crate) const ARC_MAX_STEPS: u32 = 1 << 18;

/// How many whole turns `normalize` adds one by one, as AGG does, before it
/// computes the result directly (an angle of 1e300 would never get there).
const MAX_TURNS_STEPPED: u32 = 64;

/// Arc vertex generator.
///
/// Generates vertices along an elliptical arc defined by center, radii,
/// start angle, end angle, and direction (CW/CCW).
///
/// Port of C++ `agg::arc`.
pub struct Arc {
    x: f64,
    y: f64,
    rx: f64,
    ry: f64,
    angle: f64,
    start: f64,
    end: f64,
    scale: f64,
    da: f64,
    ccw: bool,
    initialized: bool,
    path_cmd: u32,
    /// A centre, radius or angle is not finite: the arc has no vertices.
    empty: bool,
    /// Steps emitted since `rewind`, so the walk ends even when adding the
    /// step no longer changes the angle.
    steps: u32,
}

impl Arc {
    /// Create a new arc.
    #[allow(clippy::too_many_arguments)]
    pub fn new(x: f64, y: f64, rx: f64, ry: f64, a1: f64, a2: f64, ccw: bool) -> Self {
        let mut arc = Self {
            x,
            y,
            rx,
            ry,
            angle: 0.0,
            start: 0.0,
            end: 0.0,
            scale: 1.0,
            da: 0.0,
            ccw: false,
            initialized: false,
            path_cmd: PATH_CMD_STOP,
            empty: false,
            steps: 0,
        };
        arc.normalize(a1, a2, ccw);
        arc
    }

    /// Create a default (uninitialized) arc.
    pub fn default_new() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            rx: 0.0,
            ry: 0.0,
            angle: 0.0,
            start: 0.0,
            end: 0.0,
            scale: 1.0,
            da: 0.0,
            ccw: false,
            initialized: false,
            path_cmd: PATH_CMD_STOP,
            empty: false,
            steps: 0,
        }
    }

    /// Re-initialize with new parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn init(&mut self, x: f64, y: f64, rx: f64, ry: f64, a1: f64, a2: f64, ccw: bool) {
        self.x = x;
        self.y = y;
        self.rx = rx;
        self.ry = ry;
        self.normalize(a1, a2, ccw);
    }

    /// Set approximation scale (affects step size).
    pub fn set_approximation_scale(&mut self, s: f64) {
        self.scale = s;
        if self.initialized {
            self.normalize(self.start, self.end, self.ccw);
        }
    }

    /// Get current approximation scale.
    pub fn approximation_scale(&self) -> f64 {
        self.scale
    }

    /// Normalize angles and compute step size.
    fn normalize(&mut self, a1: f64, a2: f64, ccw: bool) {
        let ra = (self.rx.abs() + self.ry.abs()) / 2.0;
        self.da = (ra / (ra + 0.125 / self.scale)).acos() * 2.0;

        let mut a1 = a1;
        let mut a2 = a2;

        if ccw {
            a2 = turn_past(a2, a1);
        } else {
            a1 = turn_past(a1, a2);
        }

        // At most ARC_MAX_STEPS steps over the sweep: a step angle of 0 (a
        // huge radius) or NaN, or a sweep of many turns, gets a coarser one.
        let sweep = (a2 - a1).abs();
        let steps = sweep / self.da;
        if steps.is_nan() || steps > f64::from(ARC_MAX_STEPS) {
            self.da = sweep / f64::from(ARC_MAX_STEPS);
        }
        if self.da == 0.0 {
            // No sweep at all: any step reaches the end at once.
            self.da = 1.0;
        }
        if !ccw {
            self.da = -self.da;
        }

        self.ccw = ccw;
        self.start = a1;
        self.end = a2;
        self.empty = ![self.x, self.y, self.rx, self.ry, a1, a2, self.da]
            .iter()
            .all(|v| v.is_finite());
        self.initialized = true;
    }
}

/// `angle` turned forward by whole turns until it is at least `limit`, as
/// AGG's `while (angle < limit) angle += 2 * pi`, but in bounded time.
fn turn_past(angle: f64, limit: f64) -> f64 {
    let mut angle = angle;
    for _ in 0..MAX_TURNS_STEPPED {
        if angle >= limit {
            return angle;
        }
        angle += PI * 2.0;
    }
    if angle >= limit {
        angle
    } else {
        // `limit` plus the remainder: the same angle modulo a turn, and no
        // more than one turn past `limit`. NaN for an infinite input.
        limit + (angle - limit).rem_euclid(PI * 2.0)
    }
}

impl VertexSource for Arc {
    fn rewind(&mut self, _path_id: u32) {
        self.path_cmd = if self.empty {
            PATH_CMD_STOP
        } else {
            PATH_CMD_MOVE_TO
        };
        self.angle = self.start;
        self.steps = 0;
    }

    fn vertex(&mut self, x: &mut f64, y: &mut f64) -> u32 {
        if is_stop(self.path_cmd) {
            return PATH_CMD_STOP;
        }

        self.steps += 1;
        if (self.angle < self.end - self.da / 4.0) != self.ccw || self.steps > ARC_MAX_STEPS + 1 {
            *x = self.x + self.end.cos() * self.rx;
            *y = self.y + self.end.sin() * self.ry;
            self.path_cmd = PATH_CMD_STOP;
            return PATH_CMD_LINE_TO;
        }

        *x = self.x + self.angle.cos() * self.rx;
        *y = self.y + self.angle.sin() * self.ry;

        self.angle += self.da;

        let pf = self.path_cmd;
        self.path_cmd = PATH_CMD_LINE_TO;
        pf
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arc_full_circle_ccw() {
        let mut arc = Arc::new(0.0, 0.0, 10.0, 10.0, 0.0, PI * 2.0, true);
        arc.rewind(0);
        let mut x = 0.0;
        let mut y = 0.0;

        // First vertex should be move_to
        let cmd = arc.vertex(&mut x, &mut y);
        assert_eq!(cmd, PATH_CMD_MOVE_TO);
        assert!((x - 10.0).abs() < 1e-6);
        assert!(y.abs() < 1e-6);

        // Subsequent vertices should be line_to
        let mut count = 1;
        loop {
            let cmd = arc.vertex(&mut x, &mut y);
            if is_stop(cmd) {
                break;
            }
            assert_eq!(cmd, PATH_CMD_LINE_TO);
            count += 1;
        }
        // Full circle should generate multiple vertices
        assert!(count > 4);
    }

    #[test]
    fn test_arc_quarter_circle() {
        let mut arc = Arc::new(0.0, 0.0, 10.0, 10.0, 0.0, PI / 2.0, true);
        arc.rewind(0);
        let mut x = 0.0;
        let mut y = 0.0;

        // First vertex at angle 0
        let cmd = arc.vertex(&mut x, &mut y);
        assert_eq!(cmd, PATH_CMD_MOVE_TO);
        assert!((x - 10.0).abs() < 1e-6);
        assert!(y.abs() < 1e-6);

        // Collect last vertex (should be near angle PI/2)
        let mut last_x = x;
        let mut last_y = y;
        loop {
            let cmd = arc.vertex(&mut x, &mut y);
            if is_stop(cmd) {
                break;
            }
            last_x = x;
            last_y = y;
        }
        // Last vertex should be at (0, 10) approximately
        assert!(last_x.abs() < 1e-6);
        assert!((last_y - 10.0).abs() < 1e-6);
    }

    #[test]
    fn test_arc_cw_direction() {
        let mut arc = Arc::new(0.0, 0.0, 10.0, 10.0, PI / 2.0, 0.0, false);
        arc.rewind(0);
        let mut x = 0.0;
        let mut y = 0.0;

        // First vertex should be at angle PI/2 (= 0, 10)
        let cmd = arc.vertex(&mut x, &mut y);
        assert_eq!(cmd, PATH_CMD_MOVE_TO);
        assert!(x.abs() < 1e-6);
        assert!((y - 10.0).abs() < 1e-6);

        // Collect all vertices, last should be near (10, 0)
        let mut last_x = x;
        let mut last_y = y;
        loop {
            let cmd = arc.vertex(&mut x, &mut y);
            if is_stop(cmd) {
                break;
            }
            last_x = x;
            last_y = y;
        }
        assert!((last_x - 10.0).abs() < 1e-6);
        assert!(last_y.abs() < 1e-6);
    }

    #[test]
    fn test_arc_elliptical() {
        let mut arc = Arc::new(5.0, 5.0, 20.0, 10.0, 0.0, PI / 2.0, true);
        arc.rewind(0);
        let mut x = 0.0;
        let mut y = 0.0;

        // First vertex at center + (rx, 0)
        let cmd = arc.vertex(&mut x, &mut y);
        assert_eq!(cmd, PATH_CMD_MOVE_TO);
        assert!((x - 25.0).abs() < 1e-6); // 5 + 20
        assert!((y - 5.0).abs() < 1e-6);

        // Last vertex at center + (0, ry)
        let mut last_x = x;
        let mut last_y = y;
        loop {
            let cmd = arc.vertex(&mut x, &mut y);
            if is_stop(cmd) {
                break;
            }
            last_x = x;
            last_y = y;
        }
        assert!((last_x - 5.0).abs() < 1e-6); // center x
        assert!((last_y - 15.0).abs() < 1e-6); // 5 + 10
    }

    #[test]
    fn test_arc_rewind_restarts() {
        let mut arc = Arc::new(0.0, 0.0, 10.0, 10.0, 0.0, PI, true);
        let mut x = 0.0;
        let mut y = 0.0;

        // Consume all vertices
        arc.rewind(0);
        while !is_stop(arc.vertex(&mut x, &mut y)) {}

        // After rewind, should start over
        arc.rewind(0);
        let cmd = arc.vertex(&mut x, &mut y);
        assert_eq!(cmd, PATH_CMD_MOVE_TO);
    }

    #[test]
    fn test_arc_approximation_scale() {
        let mut arc = Arc::new(0.0, 0.0, 100.0, 100.0, 0.0, PI * 2.0, true);
        arc.rewind(0);
        let mut x = 0.0;
        let mut y = 0.0;
        let mut count1 = 0;
        while !is_stop(arc.vertex(&mut x, &mut y)) {
            count1 += 1;
        }

        // Higher scale = more vertices
        arc.set_approximation_scale(4.0);
        arc.rewind(0);
        let mut count2 = 0;
        while !is_stop(arc.vertex(&mut x, &mut y)) {
            count2 += 1;
        }
        assert!(count2 > count1);
    }

    #[test]
    fn test_arc_default_new() {
        let arc = Arc::default_new();
        assert_eq!(arc.approximation_scale(), 1.0);
        assert!(!arc.initialized);
    }

    // --- non-finite and huge input ---

    /// Vertices until STOP, giving up at `cap` (a generator that never stops).
    fn count_vertices(vs: &mut dyn VertexSource, cap: usize) -> usize {
        vs.rewind(0);
        let (mut x, mut y) = (0.0, 0.0);
        let mut n = 0;
        while n < cap && !is_stop(vs.vertex(&mut x, &mut y)) {
            n += 1;
        }
        n
    }

    // A radius so large that `ra / (ra + 0.125)` rounds to 1 makes the step
    // angle 0: unguarded, the arc never reaches its end.
    #[test]
    fn a_huge_arc_has_a_bounded_vertex_count() {
        for ccw in [true, false] {
            let mut arc = Arc::new(0.0, 0.0, 1e17, 1e17, 0.0, PI, ccw);
            let n = count_vertices(&mut arc, 10_000_000);
            assert!(n <= ARC_MAX_STEPS as usize + 3, "{n} vertices (ccw {ccw})");
            assert!(n > 3, "a half turn still has its steps");
        }
    }

    // A NaN radius makes the step angle NaN, and a clockwise arc's end test
    // is false for NaN: unguarded, it never stops either.
    #[test]
    fn an_arc_with_a_non_finite_parameter_is_empty() {
        let counts = crate::test_support::finishes_within(10, || {
            let mut counts = Vec::new();
            for ccw in [true, false] {
                for mut arc in [
                    Arc::new(0.0, 0.0, f64::NAN, f64::NAN, 0.0, PI, ccw),
                    Arc::new(f64::NAN, 0.0, 10.0, 10.0, 0.0, PI, ccw),
                    Arc::new(0.0, 0.0, 10.0, f64::INFINITY, 0.0, PI, ccw),
                    Arc::new(0.0, 0.0, 10.0, 10.0, f64::NEG_INFINITY, PI, ccw),
                ] {
                    counts.push(count_vertices(&mut arc, 10_000_000));
                }
            }
            counts
        });
        assert_eq!(counts, vec![0; 8]);
    }

    // `normalize` turns an angle by whole turns until it passes the other,
    // one turn per iteration: at -1e300 the addition is absorbed, so a plain
    // loop never ends.
    #[test]
    fn an_arc_with_a_huge_angle_normalizes_in_bounded_time() {
        let n = crate::test_support::finishes_within(10, || {
            let mut cw = Arc::new(0.0, 0.0, 10.0, 10.0, -1e300, 0.0, false);
            let mut ccw = Arc::new(0.0, 0.0, 10.0, 10.0, 1e300, 0.0, true);
            (count_vertices(&mut cw, 10_000_000), count_vertices(&mut ccw, 10_000_000))
        });
        assert!(n.0 <= ARC_MAX_STEPS as usize + 3 && n.1 <= ARC_MAX_STEPS as usize + 3, "{n:?}");
    }

    // The guards change nothing for ordinary arcs: a full circle of radius 10
    // still takes the steps AGG gives it.
    #[test]
    fn an_ordinary_arc_keeps_its_step_count() {
        let mut arc = Arc::new(0.0, 0.0, 10.0, 10.0, 0.0, PI * 2.0, true);
        let ra: f64 = 10.0;
        let da = (ra / (ra + 0.125)).acos() * 2.0;
        let expected = (PI * 2.0 / da).ceil() as usize + 1;
        let n = count_vertices(&mut arc, 10_000);
        assert!(n.abs_diff(expected) <= 1, "{n} vertices, expected about {expected}");
    }
}
