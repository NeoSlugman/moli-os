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
//!
//! What is learned is the slope of the [`Fit`] — the line fitted to all the
//! stretch's samples — never the difference between its two ends. The house's
//! temperature usually comes from a sensor shared by a whole floor, and such a
//! sensor steps: one member goes quiet, drops out of the average, and half a
//! degree is gone in four minutes. Two endpoints let that step alone set the
//! slope of an evening; a fitted line makes it one sample among the hour's
//! worth the stretch holds, and says for itself whether a line explains the
//! samples at all.

use std::time::Duration;

/// The learned coefficients stay within these bounds: a house heats and
/// leaks slower than a kettle and faster than a glacier.
pub const HEAT_RANGE: (f64, f64) = (0.1, 8.0);
pub const LOSS_RANGE: (f64, f64) = (0.0, 0.5);

/// A segment shorter than this is sensor noise, not a cycle.
/// A cycle lasts this long, at least. A house's heating is an hour-scale
/// affair — the good cycles watched in a real house ran from one to four and a
/// half hours — while a sensor that steps does it in a quarter of an hour.
/// Below half an hour a stretch is an episode, not a cycle: it teaches
/// nothing, and it is too short to be allowed to seed a coefficient.
pub const MIN_SEGMENT: Duration = Duration::from_secs(30 * 60);

/// A segment that moves the house's temperature by less than this (°C) is
/// noise: it teaches nothing.
pub const MIN_DELTA: f64 = 0.3;

/// A quiet house longer than this voids the segment in flight.
pub const MAX_GAP: Duration = Duration::from_secs(5 * 60);

/// The share of a segment's variance its fitted line must explain for the
/// segment to teach anything. Below it the stretch is noise, not a curve.
pub const MIN_FIT: f64 = 0.7;

/// Samples a segment must hold to be a curve: two points take any slope,
/// three begin to say what the house did between them.
pub const MIN_FIT_SAMPLES: u32 = 4;

/// A house's temperature does not move faster than this (°C/h) between two
/// consecutive samples. A house does not lose half a degree in a quarter of
/// an hour: when the sensor it learns on jumps that far, it stepped — a member
/// of the average went quiet — rather than the house having moved. The floor
/// of [`MIN_DELTA`] keeps a sensor's own rounding out of the count.
pub const MAX_JUMP_RATE: f64 = 2.0;

/// The share of a segment's move allowed to arrive in jumps above
/// [`MAX_JUMP_RATE`]. Over it, the step made the segment, not the cycle.
pub const MAX_JUMP_SHARE: f64 = 0.5;

/// A house's average does not rise faster than this (°C/h). Underfloor heating
/// coming back from its setback has been seen at 2.4 °C/h in a real house; a
/// fitted line steeper than this is a sensor having moved, not a house
/// warming — the steps a shared average makes ran at 6 to 7 °C/h.
pub const MAX_RISE: f64 = 4.0;

/// The loss rate (1/h) past which a stretch is not a house cooling. At
/// 0.2 /h a 15 °C gap empties the house of its heat at 3 °C/h; a real house
/// watched in conditions measured 0.026 and 0.034 over its own nights, and a
/// 15-minute fluke of a stepped sensor offered 0.28 to 0.38.
pub const MAX_LOSS: f64 = 0.2;

/// The least the model remembers, and the most.
///
/// The floor ([`MEMORY_HOURS`]) is what keeps a short cycle from having the
/// last word before the house has said much: a half-hour stretch moves a
/// coefficient by a fifth of the way, not all the way. The ceiling
/// ([`MAX_MEMORY_HOURS`]) is what keeps a model that has watched a winter from
/// going deaf: past two days of watched cycles, a night still moves it nearly
/// a tenth, so a heat pump that ages or a window left open is learned again.
pub const MEMORY_HOURS: f64 = 2.0;
pub const MAX_MEMORY_HOURS: f64 = 48.0;

/// A loss below this (1/h) is treated as zero for the closed form.
pub const LOSS_EPS: f64 = 1e-4;

/// Segments learned before the house may anticipate anything.
pub const MIN_HEAT_SEGMENTS: u32 = 3;
pub const MIN_LOSS_SEGMENTS: u32 = 2;

/// What a closed segment must show before it teaches the model anything.
/// The driver keeps one; a test that learns in seconds relaxes the floors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// Shorter than this, the stretch is sensor chatter, not a cycle.
    pub min_segment: Duration,
    /// Moving less than this (°C) along its fitted line: noise.
    pub min_delta: f64,
    /// The least R² ([`Fit::r2`]) worth learning from.
    pub min_fit: f64,
    /// Fewer samples than this: not a curve, two points.
    pub min_fit_samples: u32,
    /// The rate (°C/h) past which a sample-to-sample jump is the sensor
    /// stepping. [`f64::INFINITY`] lets every jump through.
    pub max_jump_rate: f64,
    /// The fastest a house's average rises (°C/h). Steeper, the fitted line is
    /// a sensor that moved, not a house that warmed.
    pub max_rise: f64,
    /// The loss rate (1/h) past which a stretch is not a house cooling.
    pub max_loss: f64,
    /// The least the model remembers whatever it has watched: the floor of the
    /// memory a cycle is weighed against. `0.0` lets every cycle have the last
    /// word; a larger value makes the model slower to learn before it has seen
    /// much. The hours it has actually watched count too, up to
    /// [`MAX_MEMORY_HOURS`].
    pub memory_hours: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            min_segment: MIN_SEGMENT,
            min_delta: MIN_DELTA,
            min_fit: MIN_FIT,
            min_fit_samples: MIN_FIT_SAMPLES,
            max_jump_rate: MAX_JUMP_RATE,
            max_rise: MAX_RISE,
            max_loss: MAX_LOSS,
            memory_hours: MEMORY_HOURS,
        }
    }
}

/// A straight line fitted to a segment's samples, kept in the memory of a few
/// sums — what the least-squares fit needs, updated as each sample arrives.
///
/// Three things come out of it, and the model spends all three: the slope
/// ([`Fit::slope`], °C/h), which is what `heat` and `loss` are learned from;
/// the house's average temperature over the stretch ([`Fit::mean`]); and how
/// far the samples stray from the line ([`Fit::r2`], [`Fit::jumps`]), which is
/// what keeps a sensor that steps, or that chatter, from teaching the house a
/// curve it never ran.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fit {
    n: u32,
    /// Hours since the segment's start and the house's temperature then: the
    /// sums of x, y, x², xy and y² the normal equations read.
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    syy: f64,
    /// The move (°C) that arrived in jumps no house makes: consecutive samples
    /// further apart in time than [`MAX_JUMP_RATE`] allows, and further in
    /// temperature than [`MIN_DELTA`] — under that, the sensor's rounding.
    jumps: f64,
    /// The sample before this one, to weigh the jump between the two.
    last: Option<(f64, f64)>,
}

impl Fit {
    /// A sample: the hours since the segment's start, the house's temperature
    /// then, and the rate a jump between two samples may reach.
    pub fn push(&mut self, hours: f64, t: f64, max_jump_rate: f64) {
        if !hours.is_finite() || !t.is_finite() {
            return;
        }
        if let Some((at, was)) = self.last {
            let span = hours - at;
            let step = t - was;
            if span > 0.0 && step.abs() >= MIN_DELTA && (step / span).abs() > max_jump_rate {
                self.jumps += step.abs();
            }
        }
        self.n = self.n.saturating_add(1);
        self.sx += hours;
        self.sy += t;
        self.sxx += hours * hours;
        self.sxy += hours * t;
        self.syy += t * t;
        self.last = Some((hours, t));
    }

    /// The samples it holds.
    #[must_use]
    pub fn samples(self) -> u32 {
        self.n
    }

    /// The move (°C) that arrived in jumps no house makes.
    #[must_use]
    pub fn jumps(self) -> f64 {
        self.jumps
    }

    /// The line's slope (°C/h): `None` under two samples, or over two samples
    /// taken at the same hour.
    #[must_use]
    pub fn slope(self) -> Option<f64> {
        let (n, span) = self.variance_of_time()?;
        let slope = (n * self.sxy - self.sx * self.sy) / span;
        slope.is_finite().then_some(slope)
    }

    /// The house's average temperature over the stretch (°C).
    #[must_use]
    pub fn mean(self) -> Option<f64> {
        (self.n > 0)
            .then(|| self.sy / f64::from(self.n))
            .filter(|v| v.is_finite())
    }

    /// The share of the samples' variance the line explains (0.0 to 1.0).
    /// `None` when the samples never moved in temperature: a flat stretch
    /// proves nothing either way, and teaches nothing.
    #[must_use]
    pub fn r2(self) -> Option<f64> {
        let (n, span) = self.variance_of_time()?;
        let spread = n * self.syy - self.sy * self.sy;
        if span <= f64::EPSILON || spread <= f64::EPSILON {
            return None;
        }
        let cross = n * self.sxy - self.sx * self.sy;
        let r2 = (cross * cross) / (span * spread);
        r2.is_finite().then_some(r2.clamp(0.0, 1.0))
    }

    /// `n` and the denominator of the slope: `None` under two samples, or
    /// when none of them is separated in time.
    fn variance_of_time(self) -> Option<(f64, f64)> {
        (self.n >= 2).then(|| {
            let n = f64::from(self.n);
            (n, n * self.sxx - self.sx * self.sx)
        })
    }
}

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
    /// The line fitted to its samples; `None` for a segment no tracker ran —
    /// the two ends then carry the lesson between them, on their own.
    pub fit: Option<Fit>,
}

impl Segment {
    /// How long it ran (0 when the stamps are out of order: it counts for nothing).
    #[must_use]
    pub fn duration(self) -> Duration {
        Duration::from_millis(self.to_ms.saturating_sub(self.from_ms))
    }

    /// Its temperature move (°C), up positive — between its two ends, which is
    /// how much a single step of a shared sensor can make it look like the
    /// house moved. The model learns on [`Self::drift`].
    #[must_use]
    pub fn delta(self) -> f64 {
        self.t_end - self.t_start
    }

    /// How fast the house moved along the fitted line (°C/h). A segment
    /// without a fit falls back on its two ends.
    #[must_use]
    pub fn slope(self) -> Option<f64> {
        if let Some(fit) = self.fit {
            return fit.slope();
        }
        hours_of(self).map(|hours| self.delta() / hours)
    }

    /// The move (°C) the line says the house made while the segment ran: the
    /// slope spent over its length, which a step at its far end does not
    /// inflate the way [`Self::delta`] does.
    #[must_use]
    pub fn drift(self) -> f64 {
        self.slope()
            .and_then(|slope| hours_of(self).map(|hours| slope * hours))
            .unwrap_or_else(|| self.delta())
    }

    /// The house's average temperature over it (°C): the mean of its samples,
    /// the midpoint of its ends when it has none.
    #[must_use]
    pub fn t_in_avg(self) -> f64 {
        self.fit
            .and_then(Fit::mean)
            .unwrap_or_else(|| f64::midpoint(self.t_start, self.t_end))
    }

    /// Whether the line fitted to the samples is one worth learning from:
    /// enough of them to be a curve, a slope they agree on, and the move
    /// arriving as drift rather than as a sensor stepping. What the samples
    /// cannot say (a stretch that never moved has no variance to explain)
    /// disqualifies nothing — [`Thresholds::min_delta`] is what refuses a
    /// stretch that moved too little. A segment no tracker ran has nothing to
    /// answer for.
    #[must_use]
    pub fn well_fitted(self, over: &Thresholds) -> bool {
        let Some(fit) = self.fit else {
            return true;
        };
        fit.samples() >= over.min_fit_samples
            && self.slope().is_some()
            && fit.r2().is_none_or(|r2| r2 >= over.min_fit)
            && fit.jumps() <= self.drift().abs() * MAX_JUMP_SHARE
    }

    /// Whether the stretch has the shape of a cycle the model would learn
    /// from: long enough, the outside known, and the line through its samples
    /// moving the way the demand says it should. Whether those samples make a
    /// line at all is [`Segment::well_fitted`] — the other half of
    /// [`Segment::valid_heating`] and [`Segment::valid_cooling`], and the one
    /// worth saying out loud when a stretch is refused: a house too short or
    /// too still to teach anything is the house being itself, not a filtered
    /// cycle.
    /// The shape of a cycle the model learns from, before its samples are
    /// asked whether they make a line and whether the move is one a house
    /// makes: long enough, the outside known, and moving the way the demand
    /// says it should.
    fn shares_shape(self, over: &Thresholds) -> bool {
        let moves = if self.heating {
            self.drift()
        } else {
            -self.drift()
        };
        moves >= over.min_delta && self.duration() >= over.min_segment && self.t_out_avg.is_some()
    }

    /// Whether the stretch has the shape of a cycle and a move a house is
    /// capable of. Whether its samples make a line at all is
    /// [`Segment::well_fitted`] — the other half of [`Segment::valid_heating`]
    /// and [`Segment::valid_cooling`], and the one worth saying out loud when
    /// a stretch is refused: a house too short or too still to teach anything
    /// is the house being itself, not a filtered cycle.
    #[must_use]
    pub fn is_candidate(self, over: &Thresholds) -> bool {
        self.shares_shape(over) && self.moves_like_a_house(over)
    }

    /// Whether the line the samples made is one a house makes: rising no
    /// faster than [`Thresholds::max_rise`], falling no faster than its loss
    /// rate allows. A sensor that stepped makes a line steeper than any
    /// building, and it is the one thing no amount of fitting forgives. A
    /// stretch whose line says nothing is the fit's business, not this one's.
    #[must_use]
    pub fn moves_like_a_house(self, over: &Thresholds) -> bool {
        let Some(slope) = self.slope() else {
            return true;
        };
        if self.heating {
            return slope <= over.max_rise;
        }
        match self.t_out_avg {
            // A house colder than the outside is not losing heat to it; that
            // stretch is refused elsewhere, not here.
            Some(out) if self.t_in_avg() > out => -slope / (self.t_in_avg() - out) <= over.max_loss,
            _ => true,
        }
    }

    /// Why a refused stretch is worth saying out loud: only when it had the
    /// shape of a cycle and its own samples condemned it — they did not make
    /// a line, or the line they made is one no house makes. A stretch that
    /// never had that shape — too short, too still, the outside unknown — is
    /// the house being itself, and says nothing about the model. `None`:
    /// nothing to report.
    #[must_use]
    pub fn why_refused(self, over: &Thresholds) -> Option<&'static str> {
        if !self.shares_shape(over) {
            return None;
        }
        if let Some(fit) = self.fit {
            if fit.samples() < over.min_fit_samples {
                return Some("too few samples to be a curve");
            }
            if self.slope().is_none() {
                return Some("its samples share no instant");
            }
            if fit.r2().is_some_and(|r2| r2 < over.min_fit) {
                return Some("a line explains little of it");
            }
            if fit.jumps() > self.drift().abs() * MAX_JUMP_SHARE {
                return Some("the move arrived in jumps");
            }
        }
        if self.moves_like_a_house(over) {
            None
        } else {
            Some("no house moves that fast")
        }
    }

    /// A heating segment worth learning `heat` from: it heated, it ran long
    /// enough, the line through its samples rose far enough, the outside was
    /// known, and that line is one worth learning from.
    #[must_use]
    pub fn valid_heating(self, over: &Thresholds) -> bool {
        self.heating && self.is_candidate(over) && self.well_fitted(over)
    }

    /// A cooling segment worth learning `loss` from: the house cooled far
    /// enough over a long enough stretch, warmer than the outside all
    /// along (a house colder than the outside teaches nothing), and its
    /// samples made a line.
    #[must_use]
    pub fn valid_cooling(self, over: &Thresholds) -> bool {
        !self.heating
            && self.is_candidate(over)
            && self.t_out_avg.is_some_and(|out| self.t_in_avg() > out)
            && self.well_fitted(over)
    }
}

/// The house's temperature sampled at every tick, split into [`Segment`]s
/// at each flip of the house's heat demand.
#[derive(Clone, Debug, Default)]
pub struct SegmentTracker {
    /// The house's demand as last seen (`None`: no sample yet).
    demand: Option<bool>,
    /// The stretch in flight: its start, its temperature, the outside's
    /// running average over it, the line fitted to its samples.
    start_ms: Option<u64>,
    t_start: Option<f64>,
    out_sum: f64,
    out_n: u32,
    fit: Fit,
    /// The last fresh sample, whatever the demand was.
    last_ms: Option<u64>,
    max_gap: Duration,
    max_jump_rate: f64,
}

impl SegmentTracker {
    #[must_use]
    pub fn new(max_gap: Duration, max_jump_rate: f64) -> Self {
        Self {
            demand: None,
            start_ms: None,
            t_start: None,
            out_sum: 0.0,
            out_n: 0,
            fit: Fit::default(),
            last_ms: None,
            max_gap,
            max_jump_rate,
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
            self.fit = Fit::default();
        }
        let t = house_t.filter(|v| v.is_finite())?;
        let mut closed: Option<Segment> = None;
        if self.demand == Some(demand) {
            if let Some(out) = t_out.filter(|o| o.is_finite()) {
                self.out_sum += out;
                self.out_n += 1;
            }
            let hours = hours_since(self.start_ms.unwrap_or(now_ms), now_ms);
            self.fit.push(hours, t, self.max_jump_rate);
        } else {
            closed = self.demand.map(|heating| {
                // The sample that flips the demand belongs to both stretches,
                // as its two ends are: it closes the one, it opens the other.
                let from = self.start_ms.unwrap_or(now_ms);
                let mut fit = self.fit;
                fit.push(hours_since(from, now_ms), t, self.max_jump_rate);
                Segment {
                    heating,
                    from_ms: from,
                    to_ms: now_ms,
                    t_start: self.t_start.unwrap_or(t),
                    t_end: t,
                    t_out_avg: (self.out_n > 0).then_some(self.out_sum / f64::from(self.out_n)),
                    fit: (fit.samples() > 0).then_some(fit),
                }
            });
            self.start_ms = Some(now_ms);
            self.t_start = Some(t);
            self.out_sum = 0.0;
            self.out_n = 0;
            self.fit = Fit::default();
            self.fit.push(0.0, t, self.max_jump_rate);
        }
        self.demand = Some(demand);
        self.last_ms = Some(now_ms);
        closed
    }
}

/// The stretch's length in hours, the x axis a [`Fit`] is fitted along. A
/// stretch of more than four billion milliseconds is not a cycle: it is the
/// clock having gone away, and it is read as long as it can be.
#[must_use]
fn hours_since(from_ms: u64, to_ms: u64) -> f64 {
    let span = u32::try_from(to_ms.saturating_sub(from_ms)).unwrap_or(u32::MAX);
    f64::from(span) / 3_600_000.0
}

/// The house's learned thermal state: two coefficients, and how many valid
/// segments fed each one.
///
/// The hours watched alongside them are not persisted: a restart starts the
/// counting over at [`Thresholds::memory_hours`], which lets a fresh cycle be
/// heard again rather than burying the coefficients under everything the
/// house ever taught. The coefficients themselves survive, in the house's
/// two points.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ThermalModel {
    heat: f64,
    loss: f64,
    heat_samples: u32,
    loss_samples: u32,
    /// The hours of heating the model has watched this run, `heat`'s memory.
    heat_hours: f64,
    /// The hours of rest it has watched, `loss`'s memory.
    loss_hours: f64,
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
            // The hours start over: the coefficients are kept, the ear is
            // reopened.
            heat_hours: 0.0,
            loss_hours: 0.0,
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

    /// The hours of heating watched this run: what the next cycle's lesson is
    /// weighed against, before the floor and the ceiling of
    /// [`Thresholds::memory_hours`] and [`MAX_MEMORY_HOURS`].
    #[must_use]
    pub fn heat_hours(self) -> f64 {
        self.heat_hours
    }

    /// The hours of rest watched this run.
    #[must_use]
    pub fn loss_hours(self) -> f64 {
        self.loss_hours
    }

    /// A closed segment: heating teaches `heat`, cooling teaches `loss`.
    /// Whether anything was learned.
    #[must_use]
    pub fn absorb(&mut self, segment: Segment, over: &Thresholds) -> bool {
        if segment.valid_heating(over) {
            let Some(slope) = segment.slope() else {
                return false;
            };
            let t_out = segment.t_out_avg.unwrap_or(0.0);
            // The observed rise is the power minus the losses of the mean
            // gap: `heat = dT/dt + loss·(Tin − Tout)`, dT/dt being the fitted
            // slope rather than the two ends' difference.
            let observed = (slope + self.loss * (segment.t_in_avg() - t_out))
                .clamp(HEAT_RANGE.0, HEAT_RANGE.1);
            let hours = hours_of(segment);
            self.heat = blend(
                self.heat,
                observed,
                hours,
                self.heat_hours.max(over.memory_hours).min(MAX_MEMORY_HOURS),
                self.heat_samples == 0,
            );
            self.heat_hours += hours.unwrap_or(0.0);
            self.heat_samples = self.heat_samples.saturating_add(1);
            return true;
        }
        if segment.valid_cooling(over) {
            let Some(slope) = segment.slope() else {
                return false;
            };
            let gap = segment.t_in_avg() - segment.t_out_avg.unwrap_or(0.0);
            if gap <= 0.0 {
                return false;
            }
            // The observed cooling is the losses of the mean gap:
            // `loss = (−dT/dt) / (Tin − Tout)`.
            let observed = ((-slope) / gap).clamp(LOSS_RANGE.0, LOSS_RANGE.1);
            let hours = hours_of(segment);
            self.loss = blend(
                self.loss,
                observed,
                hours,
                self.loss_hours.max(over.memory_hours).min(MAX_MEMORY_HOURS),
                self.loss_samples == 0,
            );
            self.loss_hours += hours.unwrap_or(0.0);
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

/// The weight of a cycle's lesson, against how much of the house the model
/// has already watched (`memory`): as much as everything known at that many
/// hours, a quarter of it at a third of that, a tenth at a tenth.
#[must_use]
fn weight(hours: Option<f64>, memory: f64) -> f64 {
    match hours {
        Some(hours) if hours.is_finite() && hours > 0.0 && memory.is_finite() => {
            hours / (hours + memory.max(0.0))
        }
        // A cycle with no length taught nothing: a hair of it survives, the
        // way a sensor that reports only once still moves the average.
        _ => 0.01,
    }
}

/// The running average: `observed` as is when nothing was learned yet, then
/// its cycle's [`weight`] against the value so far — a cycle as long as what
/// the model has watched carries the model, one a sensor takes to step barely
/// moves it.
#[must_use]
fn blend(current: f64, observed: f64, hours: Option<f64>, memory: f64, first: bool) -> f64 {
    if first {
        return observed;
    }
    let share = weight(hours, memory);
    share * observed + (1.0 - share) * current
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
            fit: None,
        }
    }

    /// A stretch as a tracker would hand it over: from the samples it gathered
    /// (minutes since its start, the house's temperature then), with the line
    /// fitted through them.
    fn stretched(heating: bool, samples: &[(u64, f64)], t_out: Option<f64>) -> Segment {
        let (from, t_start) = samples[0];
        let (to, t_end) = samples[samples.len() - 1];
        let mut fit = Fit::default();
        for (minute, t) in samples {
            let hours = f64::from(u32::try_from(*minute).unwrap_or(u32::MAX)) / 60.0;
            fit.push(hours, *t, MAX_JUMP_RATE);
        }
        Segment {
            heating,
            from_ms: from * 60_000,
            to_ms: to * 60_000,
            t_start,
            t_end,
            t_out_avg: t_out,
            fit: (fit.samples() > 0).then_some(fit),
        }
    }

    /// A house cooling 0.45 °C/h for three hours against a 4 °C outside: the
    /// twelve samples of a stretch whose curve a line does explain.
    fn an_easy_evening() -> Vec<(u64, f64)> {
        (0u64..12)
            .map(|i| {
                (
                    i * 15,
                    18.875 - f64::from(u32::try_from(i).unwrap_or(u32::MAX)) * 0.1125,
                )
            })
            .collect()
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
        let mut tracker = SegmentTracker::new(MAX_GAP, MAX_JUMP_RATE);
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
        let mut tracker = SegmentTracker::new(MAX_GAP, MAX_JUMP_RATE);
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
        let mut tracker = SegmentTracker::new(MAX_GAP, MAX_JUMP_RATE);
        assert_eq!(tracker.sample(0, Some(21.0), None, false), None);
        let seg = tracker.sample(60_000, Some(20.0), None, true).unwrap();
        assert_eq!(seg.t_out_avg, None);
    }

    #[test]
    fn the_tracker_fits_the_line_through_a_stretch_s_samples() {
        let mut tracker = SegmentTracker::new(MAX_GAP, MAX_JUMP_RATE);
        // A cooling stretch, one sample a minute, each 0.1 °C below the last.
        for i in 0..5u64 {
            let t = 19.0 - f64::from(u32::try_from(i).unwrap_or(u32::MAX)) * 0.1;
            assert_eq!(tracker.sample(i * 60_000, Some(t), Some(5.0), false), None);
        }
        let cooled = tracker
            .sample(5 * 60_000, Some(18.5), Some(5.0), true)
            .unwrap();
        assert_eq!(
            cooled.fit.map(Fit::samples),
            Some(6),
            "the sample that flips the demand closes the stretch it belongs to"
        );
        assert!(cooled.well_fitted(&Thresholds::default()));
        assert!(
            cooled
                .fit
                .is_some_and(|fit| fit.r2().is_some_and(|r2| r2 > 0.99)),
            "a house that slid down evenly reads as a line"
        );
        assert!(
            cooled
                .fit
                .is_some_and(|fit| fit.jumps() == 0.0 && fit.slope().is_some_and(|s| s < 0.0)),
            "0.1 °C a minute is drift, not a step"
        );
    }

    #[test]
    fn a_segment_counts_when_it_ran_long_moved_far_and_the_outside_was_known() {
        let good = segment(true, 30, 16.0, 18.0, Some(5.0));
        assert!(good.valid_heating(&Thresholds::default()));
        let short = segment(true, 5, 16.0, 18.0, Some(5.0));
        assert!(!short.valid_heating(&Thresholds::default()), "too short");
        let flat = segment(true, 30, 16.0, 16.2, Some(5.0));
        assert!(!flat.valid_heating(&Thresholds::default()), "too flat");
        let blind = segment(true, 30, 16.0, 18.0, None);
        assert!(
            !blind.valid_heating(&Thresholds::default()),
            "outside unknown"
        );
        let cooled = segment(false, 30, 18.0, 17.6, Some(5.0));
        assert!(cooled.valid_cooling(&Thresholds::default()));
        assert!(!cooled.valid_heating(&Thresholds::default()));
        // Colder than the outside: nothing cooled, nothing learned.
        let warm_outside = segment(false, 30, 8.0, 7.0, Some(10.0));
        assert!(!warm_outside.valid_cooling(&Thresholds::default()));
    }

    #[test]
    fn the_first_observation_seeds_the_coefficient_the_next_smooths() {
        let mut model = ThermalModel::default();
        // A heating segment: up 1.5 °C in a half hour, against a 10 °C gap,
        // no loss learned yet: heat = 3 °C/h + 0.
        assert!(model.absorb(
            segment(true, 30, 16.0, 17.5, Some(5.0)),
            &Thresholds::default()
        ));
        assert_eq!(model.heat_samples(), 1);
        assert!((model.heat() - 3.0).abs() < 1e-9, "{}", model.heat());
        // A second, weaker one: the average, not the latest, rules.
        assert!(model.absorb(
            segment(true, 30, 16.0, 17.0, Some(5.0)),
            &Thresholds::default()
        ));
        // The second cycle is half an hour long, and the model has watched
        // half an hour: the floor of two hours is what it weighs itself
        // against — a fifth of the way.
        let share = 0.5 / (0.5 + MEMORY_HOURS.max(0.5));
        let expected = share * 2.0 + (1.0 - share) * 3.0;
        assert!((model.heat() - expected).abs() < 1e-9, "{}", model.heat());
    }

    /// A house does not gain two degrees in fifteen minutes, and the shared
    /// average does it in less when a sensor drops out of the mean. Those
    /// samples make a perfect line — which is exactly why the slope, and not
    /// the fit, has to be the one to refuse them.
    #[test]
    fn a_line_steeper_than_a_house_rises_teaches_nothing() {
        // 8 °C/h for three quarters of an hour: R² 1.0, and no house climbs it.
        let steep: Vec<(u64, f64)> = (0..46u64)
            .map(|m| {
                (
                    m,
                    16.0 + f64::from(u32::try_from(m).unwrap_or(u32::MAX)) * 8.0 / 60.0,
                )
            })
            .collect();
        let rising = stretched(true, &steep, Some(4.0));
        let over = Thresholds::default();
        assert!(rising.well_fitted(&over), "its samples do make a line");
        assert!(rising.shares_shape(&over), "and it looks like a cycle");
        assert!(!rising.moves_like_a_house(&over));
        assert_eq!(rising.why_refused(&over), Some("no house moves that fast"));
        let mut model = ThermalModel::default();
        assert!(!model.absorb(rising, &over));
        assert_eq!(model.heat_samples(), 0);
        assert_eq!(model.heat(), 0.0, "the house is none the wiser");
    }

    /// The same on the way down: 0.38 /h is what a fifteen-minute fluke of a
    /// stepped sensor taught the model once, against the 0.026 a house really
    /// measured over its own night.
    #[test]
    fn a_line_cooling_faster_than_a_house_loses_teaches_nothing() {
        // 4 °C/h down against a 14 °C gap: a loss of 0.28, three times what
        // a building is capable of.
        let steep: Vec<(u64, f64)> = (0..46u64)
            .map(|m| {
                (
                    m,
                    18.8 - f64::from(u32::try_from(m).unwrap_or(u32::MAX)) * 4.0 / 60.0,
                )
            })
            .collect();
        let falling = stretched(false, &steep, Some(4.0));
        let over = Thresholds::default();
        assert!(falling.well_fitted(&over));
        assert!(falling.shares_shape(&over));
        assert!(!falling.moves_like_a_house(&over));
        assert_eq!(falling.why_refused(&over), Some("no house moves that fast"));
        let mut model = ThermalModel::default();
        assert!(!model.absorb(falling, &over));
        assert_eq!(model.loss_samples(), 0);
    }

    /// A night of four hours and a quarter of an hour are not the same
    /// witness: the long one watched the house the whole time, the short one
    /// watched a sensor. The lesson is weighted by how long it was learned.
    #[test]
    fn a_long_cycle_carries_the_model_a_short_one_barely_moves_it() {
        let over = Thresholds {
            min_segment: Duration::ZERO,
            min_delta: 0.0,
            min_fit: 0.0,
            min_fit_samples: 0,
            max_jump_rate: f64::INFINITY,
            max_rise: f64::INFINITY,
            max_loss: f64::INFINITY,
            ..Thresholds::default()
        };
        let mut model = ThermalModel::default();
        // Four hours at 2.25 °C/h seed the model with what they saw.
        assert!(model.absorb(segment(true, 240, 16.0, 25.0, Some(4.0)), &over));
        assert!((model.heat() - 2.25).abs() < 1e-9, "{}", model.heat());
        // A quarter of an hour insisting on 12 °C/h: a seventeenth of the way
        // there, against the four hours already watched. An even average would
        // have jumped thirty.
        assert!(model.absorb(segment(true, 15, 16.0, 19.0, Some(4.0)), &over));
        assert!(
            model.heat() > 2.25 && model.heat() < 3.0,
            "a quarter-hour barely touched it: {}",
            model.heat()
        );
        // Four hours saying 6 °C/h are worth everything watched so far: half
        // the model, at once.
        assert!(model.absorb(segment(true, 240, 16.0, 40.0, Some(4.0)), &over));
        assert!(
            model.heat() > 4.0,
            "four hours weigh half of it: {}",
            model.heat()
        );
        assert_eq!(model.heat_samples(), 3);
    }

    #[test]
    fn a_model_that_has_watched_a_winter_still_listens() {
        let over = Thresholds {
            min_segment: Duration::ZERO,
            min_delta: 0.0,
            min_fit: 0.0,
            min_fit_samples: 0,
            max_jump_rate: f64::INFINITY,
            max_rise: f64::INFINITY,
            max_loss: f64::INFINITY,
            memory_hours: 0.0,
        };
        let mut model = ThermalModel::default();
        // Six four-hour nights saying the same thing: twenty-four hours
        // watched, and the coefficient is what those nights said.
        for _ in 0..6 {
            assert!(model.absorb(segment(true, 240, 16.0, 25.0, Some(4.0)), &over));
        }
        assert!((model.heat() - 2.25).abs() < 1e-9, "{}", model.heat());
        assert!((model.heat_hours() - 24.0).abs() < 1e-9);
        // A night of four hours is worth a sixth of a model that has watched
        // twenty-four.
        let previous = model.heat();
        assert!(model.absorb(segment(true, 240, 16.0, 40.0, Some(4.0)), &over));
        let expected = previous + 4.0 / (4.0 + 24.0) * (6.0 - previous);
        assert!(
            (model.heat() - expected).abs() < 1e-9,
            "{} vs {expected}",
            model.heat()
        );
        // And the ceiling: two days of watched cycles is as much memory as the
        // model is allowed to have, so a house that ages is still learned. A
        // model with no ceiling would be deaf by then — a night would move it
        // by a hundredth, and a heat pump wearing out would never be noticed.
        for _ in 0..24 {
            assert!(model.absorb(segment(true, 240, 16.0, 25.0, Some(4.0)), &over));
        }
        assert!(model.heat_hours() > MAX_MEMORY_HOURS);
        let previous = model.heat();
        assert!(model.absorb(segment(true, 240, 16.0, 40.0, Some(4.0)), &over));
        let expected = previous + 4.0 / (4.0 + MAX_MEMORY_HOURS) * (6.0 - previous);
        assert!(
            (model.heat() - expected).abs() < 1e-9,
            "{} vs {expected}",
            model.heat()
        );
        assert!(
            model.heat() > previous + 0.2,
            "a night still moves a watched model: {previous} -> {}",
            model.heat()
        );
    }

    #[test]
    fn a_cooling_segment_teaches_the_loss() {
        let mut model = ThermalModel::default();
        // Down 1.0 °C in a half hour, mean house 18.5 against a 5 °C
        // outside (gap 13.5): loss = (2 °C/h) / 13.5.
        assert!(model.absorb(
            segment(false, 30, 19.0, 18.0, Some(5.0)),
            &Thresholds::default()
        ));
        assert_eq!(model.loss_samples(), 1);
        let expected = 2.0 / 13.5;
        assert!((model.loss() - expected).abs() < 1e-9, "{}", model.loss());
    }

    #[test]
    fn the_line_through_the_samples_agrees_with_the_ends_of_a_house_that_cooled() {
        // Three hours of an evening: down 1.24 °C against a 4 °C outside, the
        // samples of a house that really cooled. The line through the samples
        // teaches what the line through the two ends teaches — the fit is a
        // guard, not a different reading of a good stretch.
        let curve = stretched(false, &an_easy_evening(), Some(4.0));
        assert_eq!(curve.fit.map(Fit::samples), Some(12));
        assert!(
            curve
                .fit
                .is_some_and(|fit| fit.r2().is_some_and(|r2| r2 > 0.99))
        );
        let mut learned = ThermalModel::default();
        assert!(learned.absorb(curve, &Thresholds::default()));
        let ends = segment(false, 165, 18.875, 17.6375, Some(4.0));
        let mut remembered = ThermalModel::default();
        assert!(remembered.absorb(ends, &Thresholds::default()));
        // (−0.45 °C/h) over the 14.26 °C gap the samples average.
        assert!(
            (learned.loss() - 0.45 / 14.256_25).abs() < 1e-6,
            "{}",
            learned.loss()
        );
        assert!(
            (learned.loss() - remembered.loss()).abs() < 1e-9,
            "the fit and the ends: {} vs {}",
            learned.loss(),
            remembered.loss()
        );
    }

    #[test]
    fn a_sensor_that_stepped_teaches_nothing() {
        // The shared thermometer's flaw, seen in a real house: two of its
        // members go quiet and the house's average loses 0.9 °C at once.
        // Forty minutes like that are a house cooling at 1.35 °C/h — a loss
        // coefficient of 0.093, three times the 0.026 the same house measured
        // over its own night. Read as the curve it is, two flat halves and a
        // step in between, the stretch teaches nothing.
        let stepped = stretched(
            false,
            &[
                (0, 19.0),
                (8, 19.0),
                (16, 19.0),
                (24, 18.1),
                (32, 18.1),
                (40, 18.1),
            ],
            Some(4.0),
        );
        assert!(stepped.delta() < -0.89, "the ends see a cliff");
        assert!(
            stepped.fit.is_some_and(|fit| fit.jumps() > 0.89),
            "the step is counted as a step"
        );
        assert!(!stepped.well_fitted(&Thresholds::default()));
        assert_eq!(
            stepped.why_refused(&Thresholds::default()),
            Some("the move arrived in jumps"),
            "and the house says so, rather than the model going quiet"
        );
        let mut model = ThermalModel::default();
        assert!(!model.absorb(stepped, &Thresholds::default()));
        assert_eq!(model.loss_samples(), 0, "the house keeps what it knew");
        // The same stretch through its two ends is the bug, kept honest here.
        let mut fooled = ThermalModel::default();
        assert!(fooled.absorb(
            segment(false, 40, 19.0, 18.1, Some(4.0)),
            &Thresholds::default()
        ));
        assert!((fooled.loss() - 0.093).abs() < 0.002, "{}", fooled.loss());
    }

    #[test]
    fn samples_that_chatter_about_a_trend_teach_nothing() {
        // A sensor that goes back and forth by half a degree while the house
        // drifts down: a slope is always there to be read (0.74 °C/h), but no
        // line explains those samples, and most of the move arrives in jumps.
        let chattering = stretched(
            false,
            &[
                (0, 18.0),
                (10, 18.6),
                (20, 18.2),
                (30, 18.8),
                (40, 18.4),
                (50, 19.0),
                (60, 18.6),
                (70, 19.2),
            ],
            Some(5.0),
        );
        assert!(
            chattering.drift() >= MIN_DELTA,
            "the flatness gate is not what refuses it: {}",
            chattering.drift()
        );
        assert!(
            chattering
                .fit
                .is_some_and(|fit| fit.r2().is_some_and(|r2| r2 < MIN_FIT)),
            "a line explains little of it"
        );
        let mut model = ThermalModel::default();
        assert!(!model.absorb(chattering, &Thresholds::default()));
        assert_eq!(model.loss_samples(), 0);
    }

    #[test]
    fn two_samples_are_not_a_curve() {
        // Two ends and nothing between them: any slope fits. The model asks
        // for MIN_FIT_SAMPLES before it believes one.
        let thin = stretched(false, &[(0, 19.0), (30, 18.0)], Some(4.0));
        assert_eq!(thin.fit.map(Fit::samples), Some(2));
        assert!(!thin.well_fitted(&Thresholds::default()));
        let mut model = ThermalModel::default();
        assert!(!model.absorb(thin, &Thresholds::default()));
        // A driver that takes thin stretches anyway — a house whose sensors
        // report once an hour — still learns from them.
        let relaxed = Thresholds {
            min_fit_samples: 2,
            min_fit: 0.0,
            max_jump_rate: f64::INFINITY,
            ..Thresholds::default()
        };
        assert!(model.absorb(thin, &relaxed));
        assert!((model.loss() - 2.0 / 14.5).abs() < 1e-9, "{}", model.loss());
    }

    #[test]
    fn the_fit_reads_a_straight_line_and_nothing_else() {
        let mut fit = Fit::default();
        fit.push(0.0, 10.0, MAX_JUMP_RATE);
        assert_eq!(fit.slope(), None, "one sample is not a line");
        assert_eq!(fit.r2(), None);
        assert_eq!(fit.mean(), Some(10.0));
        let mut rising = Fit::default();
        for (hour, t) in [(0.0, 16.0), (1.0, 18.0), (2.0, 20.0)] {
            rising.push(hour, t, f64::INFINITY);
        }
        assert_eq!(rising.samples(), 3);
        assert!((rising.slope().unwrap() - 2.0).abs() < 1e-9);
        assert!((rising.mean().unwrap() - 18.0).abs() < 1e-9);
        assert!(rising.r2().is_some_and(|r2| (r2 - 1.0).abs() < 1e-9));
        // A flat stretch never moved: no R² to judge it by.
        let mut flat = Fit::default();
        for hour in [0.0, 1.0, 2.0] {
            flat.push(hour, 18.0, f64::INFINITY);
        }
        assert_eq!(flat.slope(), Some(0.0));
        assert_eq!(flat.r2(), None);
        // A jump the sensor's own rounding does not count: under MIN_DELTA it
        // is rounding, whatever its rate.
        let mut rounding = Fit::default();
        for (hour, t) in [(0.0, 18.0), (0.05, 18.1), (0.1, 18.0)] {
            rounding.push(hour, t, MAX_JUMP_RATE);
        }
        assert_eq!(rounding.jumps(), 0.0, "0.1 °C is the sensor's step");
    }

    #[test]
    fn the_coefficients_are_bounded_and_a_short_segment_teaches_nothing() {
        let mut model = ThermalModel::default();
        // Down 6 °C in a minute against a 7 °C gap: the bound says 0.5. The
        // ceiling that believes the house is asked before the bound, so this
        // one relaxes it too — the bound is the backstop a restored state has
        // to pass, not the filter a live stretch does.
        assert!(model.absorb(
            segment(false, 1, 20.0, 14.0, Some(10.0)),
            &Thresholds {
                min_segment: Duration::ZERO,
                min_delta: 0.0,
                max_loss: f64::INFINITY,
                ..Thresholds::default()
            },
        ));
        assert_eq!(model.loss(), LOSS_RANGE.1);
        // Five minutes, however valid it looks: too short for the default.
        assert!(!model.absorb(
            segment(true, 5, 16.0, 20.0, Some(5.0)),
            &Thresholds::default()
        ));
        assert_eq!(model.heat_samples(), 0);
        // And nothing to say about it: a stretch too short to be a cycle is
        // the house being itself, not a cycle the filter refused.
        assert_eq!(
            segment(true, 5, 16.0, 20.0, Some(5.0)).why_refused(&Thresholds::default()),
            None
        );
    }

    #[test]
    fn the_model_is_ready_only_when_both_kinds_were_learned_enough() {
        let mut model = ThermalModel::default();
        assert!(!model.ready());
        for _ in 0..MIN_HEAT_SEGMENTS {
            let _ = model.absorb(
                segment(true, 30, 16.0, 17.5, Some(5.0)),
                &Thresholds::default(),
            );
        }
        assert!(!model.ready(), "cooling missing");
        for _ in 0..MIN_LOSS_SEGMENTS {
            let _ = model.absorb(
                segment(false, 30, 19.0, 18.0, Some(5.0)),
                &Thresholds::default(),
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
                &Thresholds::default(),
            );
        }
        for _ in 0..MIN_LOSS_SEGMENTS {
            let _ = model.absorb(
                segment(false, 30, 19.0, 18.0, Some(5.0)),
                &Thresholds::default(),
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
