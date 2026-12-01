//! The house's thermal model, learned from the cycles the house itself runs.
//!
//! Two coefficients, both auto-learned (never typed by a person):
//!
//! - `heat` (°C/h): the heating power of the house's system, as it shows up
//!   in the rooms' sensors — how fast the house warms while it heats, before
//!   the losses.
//! - `loss` (1/h): how fast the house leaks the gap to the outside — how
//!   fast it cools once the valves are shut.
//!
//! While the house heats, its temperature follows `dT/dt = heat −
//! loss·(Tin − Tout)`; once it stops, it cools with `−loss·(Tin − Tout)`.
//! The closed form of that first-order curve is the time a comfort step
//! needs ([`time_to_target`]) — which is what the anticipation spends, so
//! the house is at comfort when the step's hour comes.
//!
//! A [`Segment`] is a stretch of the house's temperature curve between two
//! flips of the house's heat demand: what the rooms ask, or, with
//! `[heating_house] demand_from`, what the house was really doing. Heating
//! segments teach `heat`, cooling segments teach `loss`. A segment only counts
//! when it ran long enough, moved far enough, and the outside temperature —
//! the house's `outdoor` point — was known while it ran.

use std::time::Duration;

/// The learned coefficients stay within these bounds: a house heats and
/// leaks slower than a kettle and faster than a glacier.
pub const HEAT_RANGE: (f64, f64) = (0.1, 8.0);
pub const LOSS_RANGE: (f64, f64) = (0.0, 0.5);

/// A segment shorter than this is sensor noise, not a cycle.
pub const MIN_SEGMENT: Duration = Duration::from_secs(10 * 60);

/// A segment that moves the house's temperature by less than this (°C) is
/// noise: it teaches nothing.
pub const MIN_DELTA: f64 = 0.3;

/// A quiet house longer than this voids the segment in flight.
pub const MAX_GAP: Duration = Duration::from_secs(5 * 60);

/// The forgetting of the exponential average: the newest segment's weight.
pub const ALPHA: f64 = 0.3;

/// A loss below this (1/h) is treated as zero for the closed form.
pub const LOSS_EPS: f64 = 1e-4;

/// Segments learned before the house may anticipate anything.
pub const MIN_HEAT_SEGMENTS: u32 = 3;
pub const MIN_LOSS_SEGMENTS: u32 = 2;

/// A stretch of the house's temperature curve between two flips of the
/// house's heat demand, as the [`SegmentTracker`] closes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    /// The house's demand while it ran (true: the house heated).
    pub heating: bool,
    pub from_ms: u64,
    pub to_ms: u64,
    /// The house's temperature at the segment's start and end (°C).
    pub t_start: f64,
    pub t_end: f64,
    /// The outside's average over it (°C); `None`: it was not known.
    pub t_out_avg: Option<f64>,
}

impl Segment {
    /// How long it ran (0 when the stamps are out of order: it counts for nothing).
    #[must_use]
    pub fn duration(self) -> Duration {
        Duration::from_millis(self.to_ms.saturating_sub(self.from_ms))
    }

    /// Its temperature move (°C), up positive.
    #[must_use]
    pub fn delta(self) -> f64 {
        self.t_end - self.t_start
    }

    /// The house's average temperature over it (°C).
    #[must_use]
    pub fn t_in_avg(self) -> f64 {
        f64::midpoint(self.t_start, self.t_end)
    }

    /// A heating segment worth learning `heat` from: it heated, it ran long
    /// enough, it moved the house up far enough, and the outside was known.
    #[must_use]
    pub fn valid_heating(self, min_segment: Duration, min_delta: f64) -> bool {
        self.heating
            && self.duration() >= min_segment
            && self.delta() >= min_delta
            && self.t_out_avg.is_some()
    }

    /// A cooling segment worth learning `loss` from: the house cooled far
    /// enough over a long enough stretch, warmer than the outside all
    /// along (a house colder than the outside teaches nothing).
    #[must_use]
    pub fn valid_cooling(self, min_segment: Duration, min_delta: f64) -> bool {
        !self.heating
            && self.duration() >= min_segment
            && -self.delta() >= min_delta
            && self.t_out_avg.is_some_and(|out| self.t_in_avg() > out)
    }
}

/// The house's temperature sampled at every tick, split into [`Segment`]s
/// at each flip of the house's heat demand.
#[derive(Clone, Debug, Default)]
pub struct SegmentTracker {
    /// The house's demand as last seen (`None`: no sample yet).
    demand: Option<bool>,
    /// The stretch in flight: its start, its temperature, the outside's
    /// running average over it.
    start_ms: Option<u64>,
    t_start: Option<f64>,
    out_sum: f64,
    out_n: u32,
    /// The last fresh sample, whatever the demand was.
    last_ms: Option<u64>,
    max_gap: Duration,
}

impl SegmentTracker {
    #[must_use]
    pub fn new(max_gap: Duration) -> Self {
        Self {
            demand: None,
            start_ms: None,
            t_start: None,
            out_sum: 0.0,
            out_n: 0,
            last_ms: None,
            max_gap,
        }
    }

    /// A house sample: its temperature, the outside's, and the house's
    /// demand. When a flip of the demand closes a stretch, that stretch
    /// comes back, to be learned (or not: [`Segment::valid_heating`],
    /// [`Segment::valid_cooling`]). A quiet house for longer than
    /// `max_gap` voids the stretch in flight, whatever it was.
    #[must_use]
    pub fn sample(
        &mut self,
        now_ms: u64,
        house_t: Option<f64>,
        t_out: Option<f64>,
        demand: bool,
    ) -> Option<Segment> {
        if let Some(last) = self.last_ms
            && u128::from(now_ms.saturating_sub(last)) > self.max_gap.as_millis()
        {
            self.demand = None;
            self.start_ms = None;
            self.t_start = None;
            self.out_sum = 0.0;
            self.out_n = 0;
        }
        let t = house_t.filter(|v| v.is_finite())?;
        let mut closed: Option<Segment> = None;
        if self.demand == Some(demand) {
            if let Some(out) = t_out.filter(|o| o.is_finite()) {
                self.out_sum += out;
                self.out_n += 1;
            }
        } else {
            closed = self.demand.map(|heating| Segment {
                heating,
                from_ms: self.start_ms.unwrap_or(now_ms),
                to_ms: now_ms,
                t_start: self.t_start.unwrap_or(t),
                t_end: t,
                t_out_avg: (self.out_n > 0).then_some(self.out_sum / f64::from(self.out_n)),
            });
            self.start_ms = Some(now_ms);
            self.t_start = Some(t);
            self.out_sum = 0.0;
            self.out_n = 0;
        }
        self.demand = Some(demand);
        self.last_ms = Some(now_ms);
        closed
    }
}

/// The house's learned thermal state: two coefficients, and how many valid
/// segments fed each one.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ThermalModel {
    heat: f64,
    loss: f64,
    heat_samples: u32,
    loss_samples: u32,
}

impl ThermalModel {
    /// The model as kept from before a restart: the values are re-bounded
    /// (`0.0` stays « not learned »), the sample counts kept.
    #[must_use]
    pub fn restore(heat: f64, loss: f64, heat_samples: u32, loss_samples: u32) -> Self {
        Self {
            heat: bounded(heat, HEAT_RANGE),
            loss: bounded(loss, LOSS_RANGE),
            heat_samples,
            loss_samples,
        }
    }

    #[must_use]
    pub fn heat(self) -> f64 {
        self.heat
    }

    #[must_use]
    pub fn loss(self) -> f64 {
        self.loss
    }

    #[must_use]
    pub fn heat_samples(self) -> u32 {
        self.heat_samples
    }

    #[must_use]
    pub fn loss_samples(self) -> u32 {
        self.loss_samples
    }

    /// Whether the model says anything at all: enough segments of both
    /// kinds, so the anticipation may act on it.
    #[must_use]
    pub fn ready(self) -> bool {
        self.heat_samples >= MIN_HEAT_SEGMENTS && self.loss_samples >= MIN_LOSS_SEGMENTS
    }

    /// A closed segment: heating teaches `heat`, cooling teaches `loss`.
    /// Whether anything was learned.
    #[must_use]
    pub fn absorb(&mut self, segment: Segment, min_segment: Duration, min_delta: f64) -> bool {
        if segment.valid_heating(min_segment, min_delta) {
            let Some(hours) = hours_of(segment) else {
                return false;
            };
            let t_out = segment.t_out_avg.unwrap_or(0.0);
            // The observed rise is the power minus the losses of the mean
            // gap: `heat = dT/dt + loss·(Tin − Tout)`.
            let observed = (segment.delta() / hours + self.loss * (segment.t_in_avg() - t_out))
                .clamp(HEAT_RANGE.0, HEAT_RANGE.1);
            self.heat = ema(self.heat, observed, self.heat_samples == 0);
            self.heat_samples = self.heat_samples.saturating_add(1);
            return true;
        }
        if segment.valid_cooling(min_segment, min_delta) {
            let Some(hours) = hours_of(segment) else {
                return false;
            };
            let gap = segment.t_in_avg() - segment.t_out_avg.unwrap_or(0.0);
            if gap <= 0.0 {
                return false;
            }
            // The observed cooling is the losses of the mean gap:
            // `loss = (−dT/dt) / (Tin − Tout)`.
            let observed = ((-segment.delta()) / hours / gap).clamp(LOSS_RANGE.0, LOSS_RANGE.1);
            self.loss = ema(self.loss, observed, self.loss_samples == 0);
            self.loss_samples = self.loss_samples.saturating_add(1);
            return true;
        }
        false
    }

    /// The lead (whole minutes) a comfort step at `target` deserves from
    /// this state against the `t_out` outside, capped at `cap_minutes`;
    /// `None` when the model is not ready or the target is out of reach.
    #[must_use]
    pub fn lead_minutes(
        &self,
        t_in: f64,
        t_out: f64,
        target: f64,
        cap_minutes: u32,
    ) -> Option<u32> {
        if !self.ready() || cap_minutes == 0 {
            return None;
        }
        let hours = time_to_target(self.heat, self.loss, t_in, t_out, target)?;
        // Rounding up: a lead a fraction of a minute short arrives late.
        let minutes = (hours * 60.0).ceil().clamp(0.0, f64::from(cap_minutes));
        #[allow(clippy::cast_possible_truncation)] // whole minutes, clamped to `cap_minutes`
        let lead = u32::try_from(minutes.round() as i64).ok();
        lead
    }
}

fn hours_of(segment: Segment) -> Option<f64> {
    let hours = segment.duration().as_secs_f64() / 3600.0;
    (hours.is_finite() && hours > 0.0).then_some(hours)
}

/// The exponential average: `observed` as is when nothing was learned yet,
/// then its `ALPHA` weight against the running value.
fn ema(current: f64, observed: f64, first: bool) -> f64 {
    if first {
        return observed;
    }
    ALPHA * observed + (1.0 - ALPHA) * current
}

/// A value kept as its coefficient, or `0.0` (not learned, not usable)
/// when it is not finite or not above zero.
fn bounded(value: f64, range: (f64, f64)) -> f64 {
    if !value.is_finite() || value <= 0.0 {
        return 0.0;
    }
    value.clamp(range.0, range.1)
}

/// The time (h) a house at `t_in`, heating with `heat`/`loss` against a
/// `t_out` outside, needs to reach `target`:
///
/// - already there (or over): `0.0`;
/// - no measurable loss: linear, `(target − t_in) / heat`;
/// - else the first-order closed form
///   `(1/loss)·ln((heat − loss·θ₀) / (heat − loss·θₜ))`, with
///   `θ = T − t_out`;
///
/// and `None` when the target is out of reach at that outside temperature
/// (the steady state `heat/loss` stays under it), or when `heat` is not
/// learned.
#[must_use]
pub fn time_to_target(heat: f64, loss: f64, t_in: f64, t_out: f64, target: f64) -> Option<f64> {
    let theta0 = t_in - t_out;
    let theta_t = target - t_out;
    if theta0 >= theta_t - 1e-9 {
        return Some(0.0);
    }
    if !heat.is_finite() || heat <= 0.0 {
        return None;
    }
    if loss <= LOSS_EPS {
        return Some((theta_t - theta0) / heat);
    }
    let numerator = heat - loss * theta0;
    let denominator = heat - loss * theta_t;
    if denominator <= 0.0 || numerator <= 0.0 {
        // The steady state `heat / loss` stays under the target: it is out
        // of reach at that outside temperature, early or not.
        return None;
    }
    let hours = (numerator / denominator).ln() / loss;
    hours.is_finite().then_some(hours).filter(|h| *h >= 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(
        heating: bool,
        minutes: u64,
        t_start: f64,
        t_end: f64,
        t_out: Option<f64>,
    ) -> Segment {
        Segment {
            heating,
            from_ms: 0,
            to_ms: minutes * 60_000,
            t_start,
            t_end,
            t_out_avg: t_out,
        }
    }

    #[test]
    fn the_linear_fallback_is_a_plain_division() {
        let h = time_to_target(2.0, 0.0, 16.0, 5.0, 20.0);
        assert!((h.unwrap() - 2.0).abs() < 1e-9, "{h:?}");
    }

    #[test]
    fn the_closed_form_beats_the_linear_one_when_the_loss_is_known() {
        // heat 2 °C/h, loss 0.1 1/h, in 16, out 5, to 20: the room chases a
        // steady state 20 above the outside, 5 above where it stands.
        let h = time_to_target(2.0, 0.1, 16.0, 5.0, 20.0).unwrap();
        let expected = (0.9_f64 / 0.5).ln() / 0.1;
        assert!((h - expected).abs() < 1e-9, "{h:?}");
        assert!(h > 2.0, "the losses slow it down, {h:?}");
    }

    #[test]
    fn a_house_already_at_its_target_needs_no_time() {
        assert_eq!(time_to_target(2.0, 0.1, 20.0, 5.0, 20.0), Some(0.0));
        assert_eq!(
            time_to_target(2.0, 0.1, 21.0, 5.0, 20.0),
            Some(0.0),
            "over it"
        );
    }

    #[test]
    fn an_out_of_reach_target_is_never_promised() {
        // Steady state 0.5/0.2 = 2.5 °C above the outside: a target 16 above
        // it is unreachable, whatever the start.
        assert_eq!(time_to_target(0.5, 0.2, 16.0, 5.0, 21.0), None);
        // No power at all: nothing is learned, nothing is promised.
        assert_eq!(time_to_target(0.0, 0.1, 16.0, 5.0, 20.0), None);
        // Colder at the start than the steady state allows at that target.
        assert_eq!(time_to_target(4.0, 0.1, 16.0, 5.0, 45.0), None);
    }

    #[test]
    fn the_tracker_splits_the_house_at_each_flip_of_its_demand() {
        let mut tracker = SegmentTracker::new(MAX_GAP);
        let now = 0u64;
        // First sample: the baseline, nothing closed.
        assert_eq!(tracker.sample(now, Some(21.0), Some(5.0), false), None);
        // Same state: the outside accumulates, nothing closed.
        assert_eq!(
            tracker.sample(now + 60_000, Some(20.5), Some(5.0), false),
            None
        );
        // The flip closes the cooling stretch: 21 → 20 over two minutes.
        let cooling = tracker
            .sample(now + 120_000, Some(20.0), Some(5.0), true)
            .unwrap();
        assert!(!cooling.heating);
        assert_eq!(cooling.t_start, 21.0);
        assert_eq!(cooling.t_end, 20.0);
        assert_eq!(cooling.t_out_avg, Some(5.0));
        // The flip back closes the heating stretch.
        let heating = tracker
            .sample(now + 180_000, Some(21.0), Some(5.0), false)
            .unwrap();
        assert!(heating.heating);
        assert_eq!(heating.t_start, 20.0);
        assert_eq!(heating.t_end, 21.0);
    }

    #[test]
    fn a_quiet_house_voids_the_segment_in_flight() {
        let mut tracker = SegmentTracker::new(MAX_GAP);
        assert_eq!(tracker.sample(0, Some(21.0), Some(5.0), false), None);
        // Six minutes of quiet: the stretch in flight (started at t0) is
        // void; the flip starts a fresh stretch at the new stamp.
        assert_eq!(
            tracker.sample(6 * 60_000, Some(20.0), Some(5.0), true),
            None
        );
        // The flip back closes only what ran since the quiet: a 30-second
        // stretch, never the phantom spanning the gap.
        let seg = tracker
            .sample(6 * 60_000 + 30_000, Some(20.5), Some(5.0), false)
            .unwrap();
        assert!(seg.heating);
        assert!(
            seg.duration() < MIN_SEGMENT,
            "the gap voids the stretch's length"
        );
    }

    #[test]
    fn an_unknown_outside_keeps_the_segment_open_without_an_average() {
        let mut tracker = SegmentTracker::new(MAX_GAP);
        assert_eq!(tracker.sample(0, Some(21.0), None, false), None);
        let seg = tracker.sample(60_000, Some(20.0), None, true).unwrap();
        assert_eq!(seg.t_out_avg, None);
    }

    #[test]
    fn a_segment_counts_when_it_ran_long_moved_far_and_the_outside_was_known() {
        let good = segment(true, 30, 16.0, 18.0, Some(5.0));
        assert!(good.valid_heating(MIN_SEGMENT, MIN_DELTA));
        let short = segment(true, 5, 16.0, 18.0, Some(5.0));
        assert!(!short.valid_heating(MIN_SEGMENT, MIN_DELTA), "too short");
        let flat = segment(true, 30, 16.0, 16.2, Some(5.0));
        assert!(!flat.valid_heating(MIN_SEGMENT, MIN_DELTA), "too flat");
        let blind = segment(true, 30, 16.0, 18.0, None);
        assert!(
            !blind.valid_heating(MIN_SEGMENT, MIN_DELTA),
            "outside unknown"
        );
        let cooled = segment(false, 30, 18.0, 16.0, Some(5.0));
        assert!(cooled.valid_cooling(MIN_SEGMENT, MIN_DELTA));
        assert!(!cooled.valid_heating(MIN_SEGMENT, MIN_DELTA));
        // Colder than the outside: nothing cooled, nothing learned.
        let warm_outside = segment(false, 30, 8.0, 7.0, Some(10.0));
        assert!(!warm_outside.valid_cooling(MIN_SEGMENT, MIN_DELTA));
    }

    #[test]
    fn the_first_observation_seeds_the_coefficient_the_next_smooths() {
        let mut model = ThermalModel::default();
        // A heating segment: up 1.5 °C in a half hour, against a 10 °C gap,
        // no loss learned yet: heat = 3 °C/h + 0.
        assert!(model.absorb(
            segment(true, 30, 16.0, 17.5, Some(5.0)),
            MIN_SEGMENT,
            MIN_DELTA
        ));
        assert_eq!(model.heat_samples(), 1);
        assert!((model.heat() - 3.0).abs() < 1e-9, "{}", model.heat());
        // A second, weaker one: the average, not the latest, rules.
        assert!(model.absorb(
            segment(true, 30, 16.0, 17.0, Some(5.0)),
            MIN_SEGMENT,
            MIN_DELTA
        ));
        let expected = ALPHA * 2.0 + (1.0 - ALPHA) * 3.0;
        assert!((model.heat() - expected).abs() < 1e-9, "{}", model.heat());
    }

    #[test]
    fn a_cooling_segment_teaches_the_loss() {
        let mut model = ThermalModel::default();
        // Down 1.0 °C in a half hour, mean house 18.5 against a 5 °C
        // outside (gap 13.5): loss = (2 °C/h) / 13.5.
        assert!(model.absorb(
            segment(false, 30, 19.0, 18.0, Some(5.0)),
            MIN_SEGMENT,
            MIN_DELTA
        ));
        assert_eq!(model.loss_samples(), 1);
        let expected = 2.0 / 13.5;
        assert!((model.loss() - expected).abs() < 1e-9, "{}", model.loss());
    }

    #[test]
    fn the_coefficients_are_bounded_and_a_short_segment_teaches_nothing() {
        let mut model = ThermalModel::default();
        // Down 6 °C in a minute against a 7 °C gap: the bound says 0.5.
        assert!(model.absorb(
            segment(false, 1, 20.0, 14.0, Some(10.0)),
            Duration::ZERO,
            0.0
        ));
        assert_eq!(model.loss(), LOSS_RANGE.1);
        // Five minutes, however valid it looks: too short for the default.
        assert!(!model.absorb(
            segment(true, 5, 16.0, 20.0, Some(5.0)),
            MIN_SEGMENT,
            MIN_DELTA
        ));
        assert_eq!(model.heat_samples(), 0);
    }

    #[test]
    fn the_model_is_ready_only_when_both_kinds_were_learned_enough() {
        let mut model = ThermalModel::default();
        assert!(!model.ready());
        for _ in 0..MIN_HEAT_SEGMENTS {
            let _ = model.absorb(
                segment(true, 30, 16.0, 17.5, Some(5.0)),
                MIN_SEGMENT,
                MIN_DELTA,
            );
        }
        assert!(!model.ready(), "cooling missing");
        for _ in 0..MIN_LOSS_SEGMENTS {
            let _ = model.absorb(
                segment(false, 30, 19.0, 18.0, Some(5.0)),
                MIN_SEGMENT,
                MIN_DELTA,
            );
        }
        assert!(model.ready());
    }

    #[test]
    fn the_lead_is_capped_and_never_promised_before_readiness() {
        let mut model = ThermalModel::default();
        assert_eq!(model.lead_minutes(16.0, 5.0, 20.0, 120), None);
        for _ in 0..MIN_HEAT_SEGMENTS {
            let _ = model.absorb(
                segment(true, 30, 16.0, 17.5, Some(5.0)),
                MIN_SEGMENT,
                MIN_DELTA,
            );
        }
        for _ in 0..MIN_LOSS_SEGMENTS {
            let _ = model.absorb(
                segment(false, 30, 19.0, 18.0, Some(5.0)),
                MIN_SEGMENT,
                MIN_DELTA,
            );
        }
        // A long needed lead is capped at the house's maximum.
        assert_eq!(model.lead_minutes(15.0, 5.0, 20.0, 120), Some(120));
        // A short one is kept as it is.
        assert!(
            model
                .lead_minutes(19.8, 5.0, 20.0, 120)
                .is_some_and(|m| m < 120)
        );
        // Out of reach: nothing.
        assert_eq!(model.lead_minutes(16.0, 5.0, 40.0, 120), None);
        // A zero cap switches the anticipation off.
        assert_eq!(model.lead_minutes(16.0, 5.0, 20.0, 0), None);
    }

    #[test]
    fn a_kept_model_comes_back_bounded_and_unlearned_stays_zero() {
        let model = ThermalModel::restore(3.0, 0.2, 4, 2);
        assert!((model.heat() - 3.0).abs() < 1e-9);
        assert!((model.loss() - 0.2).abs() < 1e-9);
        assert!(model.ready());
        let unlearned = ThermalModel::restore(0.0, f64::NAN, 0, 0);
        assert_eq!(unlearned.heat(), 0.0);
        assert_eq!(unlearned.loss(), 0.0);
        assert!(!unlearned.ready());
        let over = ThermalModel::restore(99.0, 9.0, 4, 4);
        assert_eq!(over.heat(), HEAT_RANGE.1);
        assert_eq!(over.loss(), LOSS_RANGE.1);
    }

    #[test]
    fn the_closed_form_honours_the_unit_of_the_coefficients() {
        // A house that gains 4 °C/h at a zero gap and loses 0.1 of its gap
        // per hour: steady state 40 above the outside, so 20 °C against a
        // 5 °C outside is reachable.
        let h = time_to_target(4.0, 0.1, 16.0, 5.0, 20.0).unwrap();
        let expected = ((4.0_f64 - 0.1 * 11.0) / (4.0 - 0.1 * 15.0)).ln() / 0.1;
        assert!((h - expected).abs() < 1e-9, "{h:?}");
        // A bigger gap to the target takes longer.
        let h_far = time_to_target(4.0, 0.1, 16.0, 5.0, 22.0).unwrap();
        assert!(h_far > h);
        // The steady state (40 above the outside) is never reached: a
        // target at 45 °C against 5 °C outside is out of reach.
        assert_eq!(time_to_target(4.0, 0.1, 38.0, 5.0, 45.0), None);
    }
}
