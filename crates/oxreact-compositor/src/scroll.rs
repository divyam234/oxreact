// SPDX-License-Identifier: MIT

use std::{
    collections::BTreeMap,
    sync::Mutex,
    time::{Duration, Instant},
};

use oxreact_paint::{HitSnapshot, PropertyTrees, ScrollNode};
use oxreact_types::{
    DocumentNode, Point, ScrollOffset, fragment::OverscrollBehavior, host::DeltaMode,
};

const LINE_SCROLL_PX: f64 = 100.0;
const PAGE_SCROLL_FACTOR: f64 = 0.875;
const SMOOTH_TAU_SECS: f64 = 0.055;
const SMOOTH_EPSILON_PX: f32 = 0.25;
const FIRST_STEP_DT: Duration = Duration::from_millis(12);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Offset {
    point: Point,
    generation: u64,
}

impl From<&ScrollNode> for Offset {
    fn from(node: &ScrollNode) -> Self {
        Self {
            point: node.initial_offset,
            generation: node.generation,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SmoothScroll {
    current: Point,
    target: Point,
    generation: u64,
    last_step: Option<Instant>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScrollLatch {
    pub changed: bool,
    pub animating: bool,
}

#[derive(Debug, Default)]
struct State {
    current: BTreeMap<DocumentNode, Offset>,
    presented: BTreeMap<DocumentNode, Offset>,
    animations: BTreeMap<DocumentNode, SmoothScroll>,
    echo: Vec<ScrollOffset>,
}

/// Wheel updates are staged until the render latch. Only presented offsets are
/// visible to document hit testing or sent back through ScrollSync.
#[derive(Debug, Default)]
pub struct ScrollOffsets(Mutex<State>);

impl ScrollOffsets {
    pub fn wheel(
        &self,
        snapshot: &HitSnapshot,
        chain: &[DocumentNode],
        delta: [f64; 2],
        mode: DeltaMode,
    ) -> bool {
        self.wheel_at(snapshot, chain, delta, mode, Instant::now())
    }

    pub fn wheel_at(
        &self,
        snapshot: &HitSnapshot,
        chain: &[DocumentNode],
        delta: [f64; 2],
        mode: DeltaMode,
        now: Instant,
    ) -> bool {
        let mut state = self.0.lock().unwrap();
        let mut changed = false;
        let mut remainder = delta;
        for &owner in chain {
            let Some(node) = snapshot
                .scrolls
                .iter()
                .skip(1)
                .find(|node| node.owner == owner)
            else {
                continue;
            };
            match mode {
                DeltaMode::Pixel => {
                    let state = &mut *state;
                    if wheel_node(node, &mut state.current, &mut remainder, mode) {
                        state.animations.remove(&owner);
                        changed = true;
                    }
                }
                DeltaMode::Line | DeltaMode::Page => {
                    let state = &mut *state;
                    changed |= wheel_smooth_node(
                        node,
                        &mut state.current,
                        &mut state.animations,
                        &mut remainder,
                        mode,
                        now,
                    );
                }
            }
            if remainder == [0.0; 2] {
                break;
            }
        }
        changed
    }

    /// Stage an absolute drag or relative step against the newest generation.
    /// Preserve pending input on the other axis until the shared presentation echo.
    pub fn scrollbar(
        &self,
        node: &ScrollNode,
        axis: oxreact_paint::ScrollAxis,
        value: f32,
        relative: bool,
    ) -> bool {
        let mut state = self.0.lock().unwrap();
        let saved = state
            .current
            .get(&node.owner)
            .copied()
            .filter(|o| o.generation >= node.generation)
            .unwrap_or_else(|| Offset::from(node));
        let mut point = clamped(node, saved.point);
        let position = match axis {
            oxreact_paint::ScrollAxis::Horizontal => &mut point.x,
            oxreact_paint::ScrollAxis::Vertical => &mut point.y,
        };
        let [min, max] = node.offset_limits()[axis as usize];
        let next = (if relative { *position + value } else { value }).clamp(min, max);
        if !node.axes[axis as usize]
            || !next.is_finite()
            || next == *position
            || saved.generation == u64::MAX
        {
            return false;
        }
        *position = next;
        state.animations.remove(&node.owner);
        state.current.insert(
            node.owner,
            Offset {
                point,
                generation: saved.generation + 1,
            },
        );
        true
    }

    pub fn is_animating(&self) -> bool {
        !self.0.lock().unwrap().animations.is_empty()
    }

    pub(crate) fn latch(&self, scrolls: &mut [ScrollNode]) -> bool {
        self.latch_at(scrolls, Instant::now()).changed
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn latch_at(&self, scrolls: &mut [ScrollNode], now: Instant) -> ScrollLatch {
        self.latch_at_scale(scrolls, now, 1.0)
    }

    pub(crate) fn latch_at_scale(
        &self,
        scrolls: &mut [ScrollNode],
        now: Instant,
        scale: f64,
    ) -> ScrollLatch {
        let mut state = self.0.lock().unwrap();
        let mut changed = false;
        let mut animating = false;
        let inv_scale = if scale.is_finite() && scale > 0.0 {
            1.0 / scale
        } else {
            1.0
        };
        let eff_scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        for scroll in scrolls.iter_mut().skip(1) {
            let document = Offset::from(&*scroll);
            if let Some(mut anim) = state.animations.get(&scroll.owner).copied() {
                if document.generation > anim.generation {
                    state.animations.remove(&scroll.owner);
                } else {
                    let old_cur = clamped(scroll, anim.current);
                    let target = clamped(scroll, anim.target);
                    let dt = match anim.last_step {
                        None => FIRST_STEP_DT,
                        Some(prev) => now
                            .saturating_duration_since(prev)
                            .clamp(Duration::from_millis(1), Duration::from_millis(50)),
                    };
                    let alpha = (1.0 - (-dt.as_secs_f64() / SMOOTH_TAU_SECS).exp()) as f32;
                    let step_axis = |cur: f32, dst: f32| {
                        let diff = dst - cur;
                        if diff.abs() <= SMOOTH_EPSILON_PX {
                            return dst;
                        }
                        let raw = cur + diff * alpha;
                        if (dst - raw).abs() <= SMOOTH_EPSILON_PX {
                            return dst;
                        }
                        let mut snapped = ((f64::from(raw) * eff_scale).round() * inv_scale) as f32;
                        if snapped == cur {
                            let step = inv_scale as f32;
                            snapped = if diff > 0.0 {
                                (cur + step).min(dst)
                            } else {
                                (cur - step).max(dst)
                            };
                        } else if (diff > 0.0 && snapped > dst) || (diff < 0.0 && snapped < dst) {
                            snapped = dst;
                        }
                        if (dst - snapped).abs() <= SMOOTH_EPSILON_PX {
                            dst
                        } else {
                            snapped
                        }
                    };
                    let next = clamped(
                        scroll,
                        Point {
                            x: step_axis(old_cur.x, target.x),
                            y: step_axis(old_cur.y, target.y),
                        },
                    );
                    anim.current = next;
                    anim.target = target;
                    anim.last_step = Some(now);
                    if next != old_cur {
                        anim.generation = anim.generation.saturating_add(1);
                        state.current.insert(
                            scroll.owner,
                            Offset {
                                point: next,
                                generation: anim.generation,
                            },
                        );
                    }
                    if next == target {
                        state.animations.remove(&scroll.owner);
                    } else {
                        state.animations.insert(scroll.owner, anim);
                        animating = true;
                    }
                }
            }
            if let Some(&offset) = state.current.get(&scroll.owner)
                && offset.generation >= document.generation
            {
                let point = clamped(scroll, offset.point);
                let conflict =
                    offset.generation == document.generation && offset.point != document.point;
                scroll.initial_offset = point;
                // A simultaneous document edit can reuse the user generation.
                // Keep the compositor's offset and echo it under a newer generation.
                scroll.generation = offset
                    .generation
                    .saturating_add(u64::from(conflict || point != offset.point));
            }
            let resolved = Offset::from(&*scroll);
            if resolved != Offset::default() {
                state.current.insert(scroll.owner, resolved);
            }
            changed |= document != resolved;
        }
        ScrollLatch { changed, animating }
    }

    pub(crate) fn presented_offset(&self, owner: DocumentNode, generation: u64) -> Option<Point> {
        let state = self.0.lock().unwrap();
        state
            .presented
            .get(&owner)
            .filter(|offset| offset.generation >= generation)
            .map(|offset| offset.point)
    }

    pub(crate) fn apply_presented(&self, properties: &mut PropertyTrees) {
        let state = self.0.lock().unwrap();
        for scroll in properties.scrolls.iter_mut().skip(1) {
            if let Some(offset) = state.presented.get(&scroll.owner)
                && offset.generation >= scroll.generation
            {
                scroll.initial_offset = clamped(scroll, offset.point);
                scroll.generation = offset.generation;
            }
        }
    }

    pub(crate) fn presented(&self, scrolls: &[ScrollNode]) {
        let mut state = self.0.lock().unwrap();
        let next: BTreeMap<_, _> = scrolls
            .iter()
            .skip(1)
            .map(|node| (node.owner, Offset::from(node)))
            .collect();
        let changes: Vec<_> = next
            .iter()
            .filter_map(|(&owner, &offset)| {
                (state.presented.get(&owner).copied().unwrap_or_default() != offset).then_some(
                    ScrollOffset {
                        owner,
                        offset: offset.point,
                        generation: offset.generation,
                    },
                )
            })
            .collect();
        state.echo.extend(changes);
        state.presented = next;
    }

    pub(crate) fn take_echo(&self) -> Vec<ScrollOffset> {
        std::mem::take(&mut self.0.lock().unwrap().echo)
    }
}

fn clamped(node: &ScrollNode, offset: Point) -> Point {
    let [[min_x, max_x], [min_y, max_y]] = node.offset_limits();
    Point {
        x: if node.axes[0] {
            offset.x.clamp(min_x, max_x)
        } else {
            0.0
        },
        y: if node.axes[1] {
            offset.y.clamp(min_y, max_y)
        } else {
            0.0
        },
    }
}

fn wheel_node(
    node: &ScrollNode,
    offsets: &mut BTreeMap<DocumentNode, Offset>,
    remaining: &mut [f64; 2],
    mode: DeltaMode,
) -> bool {
    let saved = offsets
        .get(&node.owner)
        .copied()
        .filter(|offset| offset.generation >= node.generation)
        .unwrap_or_else(|| Offset::from(node));
    let before = clamped(node, saved.point);
    let mut after = [before.x, before.y];
    let limit = node.offset_limits();
    let units = match mode {
        DeltaMode::Pixel => [1.0; 2],
        DeltaMode::Line => [LINE_SCROLL_PX; 2],
        DeltaMode::Page => [
            (f64::from(node.scrollport.size.width) * PAGE_SCROLL_FACTOR).max(1.0),
            (f64::from(node.scrollport.size.height) * PAGE_SCROLL_FACTOR).max(1.0),
        ],
    };
    for axis in 0..2 {
        if !node.axes[axis] || remaining[axis] == 0.0 {
            continue;
        }
        if !node.wheel_axes[axis] {
            if node.overscroll[axis] != OverscrollBehavior::Auto {
                remaining[axis] = 0.0;
            }
            continue;
        }
        let target = f64::from(after[axis]) + remaining[axis] * units[axis];
        let [min, max] = limit[axis].map(f64::from);
        let position = target.clamp(min, max);
        after[axis] = position as f32;
        remaining[axis] = if node.overscroll[axis] == OverscrollBehavior::Auto {
            (target - position) / units[axis]
        } else {
            0.0
        };
    }
    let after = Point {
        x: after[0],
        y: after[1],
    };
    if before == after || saved.generation == u64::MAX {
        return false;
    }
    offsets.insert(
        node.owner,
        Offset {
            point: after,
            generation: saved.generation + 1,
        },
    );
    true
}

fn wheel_smooth_node(
    node: &ScrollNode,
    offsets: &mut BTreeMap<DocumentNode, Offset>,
    animations: &mut BTreeMap<DocumentNode, SmoothScroll>,
    remaining: &mut [f64; 2],
    mode: DeltaMode,
    _now: Instant,
) -> bool {
    let existing_anim = animations
        .get(&node.owner)
        .copied()
        .filter(|anim| anim.generation >= node.generation);
    let saved = offsets
        .get(&node.owner)
        .copied()
        .filter(|offset| offset.generation >= node.generation)
        .unwrap_or_else(|| Offset::from(node));
    let cur = clamped(node, existing_anim.map_or(saved.point, |anim| anim.current));
    let base_gen = existing_anim.map_or(saved.generation, |anim| anim.generation.max(saved.generation));
    let mut target = clamped(node, existing_anim.map_or(cur, |anim| anim.target));
    let limit = node.offset_limits();
    let units = match mode {
        DeltaMode::Pixel => [1.0; 2],
        DeltaMode::Line => [LINE_SCROLL_PX; 2],
        DeltaMode::Page => [
            (f64::from(node.scrollport.size.width) * PAGE_SCROLL_FACTOR).max(1.0),
            (f64::from(node.scrollport.size.height) * PAGE_SCROLL_FACTOR).max(1.0),
        ],
    };
    let cur_arr = [cur.x, cur.y];
    let mut target_arr = [target.x, target.y];
    let mut target_changed = false;
    for axis in 0..2 {
        if !node.axes[axis] || remaining[axis] == 0.0 {
            continue;
        }
        if !node.wheel_axes[axis] {
            if node.overscroll[axis] != OverscrollBehavior::Auto {
                remaining[axis] = 0.0;
            }
            continue;
        }
        let delta_px = remaining[axis] * units[axis];
        let base = if f64::from(target_arr[axis] - cur_arr[axis]) * delta_px < 0.0 {
            f64::from(cur_arr[axis])
        } else {
            f64::from(target_arr[axis])
        };
        let desired = base + delta_px;
        let [min, max] = limit[axis].map(f64::from);
        let next = desired.clamp(min, max);
        if next as f32 != target_arr[axis] {
            target_arr[axis] = next as f32;
            target_changed = true;
        }
        remaining[axis] = if node.overscroll[axis] == OverscrollBehavior::Auto {
            (desired - next) / units[axis]
        } else {
            0.0
        };
    }
    target = Point {
        x: target_arr[0],
        y: target_arr[1],
    };
    if !target_changed || base_gen == u64::MAX {
        return false;
    }
    if target == cur {
        animations.remove(&node.owner);
        return false;
    }
    let next_gen = base_gen + 1;
    animations.insert(
        node.owner,
        SmoothScroll {
            current: cur,
            target,
            generation: next_gen,
            last_step: existing_anim.and_then(|anim| anim.last_step),
        },
    );
    offsets.insert(
        node.owner,
        Offset {
            point: cur,
            generation: next_gen,
        },
    );
    true
}

#[cfg(test)]
mod tests {
    use oxreact_paint::{ScrollId, TransformId};
    use oxreact_types::Rect;

    use super::*;

    fn scroll_node_for_test(owner: u32, extent: f32) -> ScrollNode {
        ScrollNode {
            parent: ScrollId(0),
            owner: oxreact_types::DocumentId::ROOT.node(oxreact_types::NodeId::from_raw(owner)),
            space: TransformId(0),
            scrollport: Rect::new(0.0, 0.0, 40.0, 20.0),
            overflow: Rect::new(0.0, 0.0, 40.0, extent),
            initial_offset: Point::default(),
            generation: 0,
            axes: [false, true],
            overlay_scrollbars: false,
            scrollbar_interaction: Default::default(),
            wheel_axes: [false, true],
            overscroll: [OverscrollBehavior::Auto; 2],
        }
    }

    #[test]
    fn wheel_clamps_and_chains_the_unused_delta() {
        let inner = scroll_node_for_test(2, 25.0);
        let outer = scroll_node_for_test(3, 60.0);
        let mut offsets = BTreeMap::new();
        let mut delta = [0.0, 20.0];
        assert!(wheel_node(
            &inner,
            &mut offsets,
            &mut delta,
            DeltaMode::Pixel
        ));
        assert_eq!(offsets[&inner.owner].point.y, 5.0);
        assert_eq!(delta, [0.0, 15.0]);
        assert!(wheel_node(
            &outer,
            &mut offsets,
            &mut delta,
            DeltaMode::Pixel
        ));
        assert_eq!(offsets[&outer.owner].point.y, 15.0);
        assert_eq!(delta, [0.0, 0.0]);
    }

    #[test]
    fn nested_documents_chain_and_echo_independent_offsets_for_the_same_node() {
        let root = scroll_node_for_test(1, 60.0);
        let mut child = scroll_node_for_test(1, 25.0);
        child.owner = oxreact_types::DocumentId(4).node(root.owner.node);
        let mut nodes = [scroll_node_for_test(0, 20.0), root, child];
        let offsets = ScrollOffsets::default();
        let mut delta = [0.0, 20.0];
        {
            let mut state = offsets.0.lock().unwrap();
            for node in nodes[1..].iter().rev() {
                wheel_node(node, &mut state.current, &mut delta, DeltaMode::Pixel);
            }
        }
        assert_eq!(delta, [0.0; 2]);
        assert!(offsets.latch(&mut nodes));
        offsets.presented(&nodes);
        let echoes = offsets.take_echo();
        assert_eq!(echoes.len(), 2);
        for (sample, (node, y)) in echoes.iter().zip([(&nodes[1], 15.0), (&nodes[2], 5.0)]) {
            assert_eq!(sample.owner, node.owner);
            assert_eq!(sample.offset.y, y);
            assert_eq!(sample.generation, 1);
        }
    }

    #[test]
    fn contain_stops_chaining_and_hidden_overflow_does_not_wheel_scroll() {
        let mut node = scroll_node_for_test(2, 25.0);
        node.overscroll[1] = OverscrollBehavior::Contain;
        let mut offsets = BTreeMap::new();
        let mut delta = [0.0, 20.0];
        assert!(wheel_node(
            &node,
            &mut offsets,
            &mut delta,
            DeltaMode::Pixel
        ));
        assert_eq!(delta, [0.0, 0.0]);
        assert_eq!(offsets[&node.owner].point.y, 5.0);
        node.wheel_axes[1] = false;
        let mut delta = [0.0, -10.0];
        assert!(!wheel_node(
            &node,
            &mut offsets,
            &mut delta,
            DeltaMode::Pixel
        ));
        assert_eq!(delta, [0.0, 0.0]);
        node.overscroll[1] = OverscrollBehavior::Auto;
        let mut delta = [0.0, -10.0];
        assert!(!wheel_node(
            &node,
            &mut offsets,
            &mut delta,
            DeltaMode::Pixel
        ));
        assert_eq!(delta, [0.0, -10.0]);
        assert_eq!(offsets[&node.owner].point.y, 5.0);
    }

    #[test]
    fn wheel_and_document_scrolls_share_one_generation_per_owner() {
        let scroll = ScrollOffsets::default();
        let mut nodes = [
            scroll_node_for_test(0, 20.0),
            scroll_node_for_test(1, 50.0),
            scroll_node_for_test(2, 60.0),
        ];
        let owner = nodes[1].owner;
        nodes[1].initial_offset.y = 5.0;
        nodes[1].generation = 7;
        assert!(!scroll.latch(&mut nodes));
        scroll.presented(&nodes);
        assert_eq!(
            scroll.take_echo(),
            [ScrollOffset {
                owner,
                offset: nodes[1].initial_offset,
                generation: 7,
            }]
        );

        let mut delta = [0.0, 9.0];
        {
            let mut state = scroll.0.lock().unwrap();
            assert!(wheel_node(
                &nodes[1],
                &mut state.current,
                &mut delta,
                DeltaMode::Pixel
            ));
            assert_eq!(state.current[&owner].generation, 8);
            assert!(!state.current.contains_key(&nodes[2].owner));
        }
        assert!(scroll.latch(&mut nodes));
        assert_eq!(nodes[1].initial_offset.y, 14.0);
        scroll.presented(&nodes);
        assert_eq!(scroll.take_echo()[0].generation, 8);

        nodes[1].initial_offset.y = 22.0;
        nodes[1].generation = 9;
        assert!(!scroll.latch(&mut nodes));
        assert!(scroll.take_echo().is_empty());
        scroll.presented(&nodes);
        assert_eq!(
            scroll.take_echo(),
            [ScrollOffset {
                owner,
                offset: nodes[1].initial_offset,
                generation: 9,
            }]
        );
        scroll.presented(&nodes);
        assert!(scroll.take_echo().is_empty());
    }

    #[test]
    fn conflicting_document_offset_keeps_user_scroll_with_a_new_generation() {
        let scroll = ScrollOffsets::default();
        let mut nodes = [scroll_node_for_test(0, 20.0), scroll_node_for_test(1, 50.0)];
        let node = &mut nodes[1];
        assert!(wheel_node(
            node,
            &mut scroll.0.lock().unwrap().current,
            &mut [0.0, 9.0],
            DeltaMode::Pixel
        ));
        node.initial_offset.y = 12.0;
        node.generation = 1;

        assert!(scroll.latch(&mut nodes));
        scroll.presented(&nodes);
        assert_eq!(
            scroll.take_echo(),
            [ScrollOffset {
                owner: nodes[1].owner,
                offset: Point { x: 0.0, y: 9.0 },
                generation: 2,
            }]
        );
    }

    #[test]
    fn line_wheel_animates_smoothly_and_settles_at_100px() {
        let scroll = ScrollOffsets::default();
        let mut nodes = [scroll_node_for_test(0, 20.0), scroll_node_for_test(1, 520.0)];
        let start = Instant::now();
        {
            let mut guard = scroll.0.lock().unwrap();
            let state = &mut *guard;
            assert!(wheel_smooth_node(
                &nodes[1],
                &mut state.current,
                &mut state.animations,
                &mut [0.0, 1.0],
                DeltaMode::Line,
                start,
            ));
        }

        let mut now = start;
        let first = scroll.latch_at(&mut nodes, now);
        assert!(first.changed && first.animating);
        assert!(nodes[1].initial_offset.y > 0.0 && nodes[1].initial_offset.y < 100.0);

        let mut prev_y = nodes[1].initial_offset.y;
        let mut settled = false;
        for _ in 0..60 {
            now += Duration::from_millis(13);
            let step = scroll.latch_at(&mut nodes, now);
            assert!(nodes[1].initial_offset.y >= prev_y);
            prev_y = nodes[1].initial_offset.y;
            if !step.animating {
                settled = true;
                break;
            }
        }
        assert!(settled);
        assert_eq!(nodes[1].initial_offset.y, 100.0);
    }

    #[test]
    fn smooth_wheel_accumulates_and_reverses_from_current_offset() {
        let scroll = ScrollOffsets::default();
        let mut nodes = [scroll_node_for_test(0, 20.0), scroll_node_for_test(1, 520.0)];
        let mut now = Instant::now();
        {
            let mut guard = scroll.0.lock().unwrap();
            let state = &mut *guard;
            assert!(wheel_smooth_node(
                &nodes[1],
                &mut state.current,
                &mut state.animations,
                &mut [0.0, 1.0],
                DeltaMode::Line,
                now,
            ));
            assert!(wheel_smooth_node(
                &nodes[1],
                &mut state.current,
                &mut state.animations,
                &mut [0.0, 1.0],
                DeltaMode::Line,
                now,
            ));
            assert_eq!(state.animations[&nodes[1].owner].target.y, 200.0);
        }
        let step = scroll.latch_at(&mut nodes, now);
        assert!(step.changed && step.animating);
        let mid_y = nodes[1].initial_offset.y;
        assert!(mid_y > 0.0 && mid_y < 100.0);

        now += Duration::from_millis(13);
        {
            let mut guard = scroll.0.lock().unwrap();
            let state = &mut *guard;
            assert!(wheel_smooth_node(
                &nodes[1],
                &mut state.current,
                &mut state.animations,
                &mut [0.0, -1.0],
                DeltaMode::Line,
                now,
            ));
            assert_eq!(state.animations[&nodes[1].owner].target.y, 0.0);
        }
        let rev = scroll.latch_at(&mut nodes, now);
        assert!(rev.changed);
        assert!(nodes[1].initial_offset.y < mid_y);
    }

    #[test]
    fn programmatic_scroll_and_scrollbar_cancel_smooth_animation() {
        let scroll = ScrollOffsets::default();
        let mut nodes = [scroll_node_for_test(0, 20.0), scroll_node_for_test(1, 520.0)];
        let start = Instant::now();
        {
            let mut guard = scroll.0.lock().unwrap();
            let state = &mut *guard;
            assert!(wheel_smooth_node(
                &nodes[1],
                &mut state.current,
                &mut state.animations,
                &mut [0.0, 1.0],
                DeltaMode::Line,
                start,
            ));
        }
        let step = scroll.latch_at(&mut nodes, start);
        assert!(step.animating);
        nodes[1].initial_offset.y = 300.0;
        nodes[1].generation += 1;
        let canceled = scroll.latch_at(&mut nodes, start + Duration::from_millis(13));
        assert!(!canceled.animating);
        assert_eq!(nodes[1].initial_offset.y, 300.0);

        {
            let mut guard = scroll.0.lock().unwrap();
            let state = &mut *guard;
            assert!(wheel_smooth_node(
                &nodes[1],
                &mut state.current,
                &mut state.animations,
                &mut [0.0, 1.0],
                DeltaMode::Line,
                start,
            ));
        }
        assert!(scroll.scrollbar(
            &nodes[1],
            oxreact_paint::ScrollAxis::Vertical,
            50.0,
            false,
        ));
        let dragged = scroll.latch_at(&mut nodes, start + Duration::from_millis(26));
        assert!(!dragged.animating);
        assert_eq!(nodes[1].initial_offset.y, 50.0);
    }
}
