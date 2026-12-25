//! Open-loop load: requests arrive at a rate whatever the server does, and
//! every one of them is accounted for.
//!
//! One level is a warm-up that runs straight into a measurement window at the
//! same rate, then a bounded drain:
//!
//! ```text
//! start ── warm-up ── t0 ─────── window ─────── t1 ── drain ── end
//! ```
//!
//! Two different questions are answered from two different sets of requests:
//!
//! * **Latency, errors and completion** are about the *cohort*: requests whose
//!   arrival fell in the window, however late they finished (drain included).
//!   Slow requests are therefore never cut off at the edge.
//! * **Throughput** is about the *window*: successful completions, and tokens
//!   received, between `t0` and `t1`, whenever the request arrived. In a steady
//!   state the requests carried in from the warm-up balance the ones carried
//!   out into the drain, and the drain itself never adds throughput.
//!
//! [`analyze`] is a pure function of the log, so it is tested without a server.
//! [`OpenLoop`] produces the log.

use crate::api::{Cancelled, Generator, RunOptions, Target, Workload};
use crate::benchmark::{BenchmarkEvent, Event};
use crate::hist::Hist;
use crate::record::RequestRecord;
use crate::requests::{
    ErrorKind, OpenAITextGenerationBackend, RequestError, TextGenerationAggregatedResponse,
    TextGenerationBackend, TextGenerationRequest, TokenizeOptions,
};
use crate::scheduler::ExecutorType;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokenizers::Tokenizer;
use tokio::sync::{broadcast, mpsc};
use tokio::task::JoinSet;
use tokio::time::Instant;

/// How arrivals are spaced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arrivals {
    /// Independent arrivals (exponential gaps), like separate users.
    #[default]
    Poisson,
    /// The same gap between any two.
    Constant,
}

/// The arrival times of one level, as offsets from its start. The same seed
/// and rate always give the same times.
pub struct ArrivalTimes {
    arrivals: Arrivals,
    rate: f64,
    rng: StdRng,
    at: f64,
}

impl ArrivalTimes {
    pub fn new(arrivals: Arrivals, rate: f64, seed: u64) -> Self {
        Self {
            arrivals,
            rate,
            rng: StdRng::seed_from_u64(seed),
            at: 0.0,
        }
    }
}

impl Iterator for ArrivalTimes {
    type Item = Duration;

    fn next(&mut self) -> Option<Duration> {
        let gap = match self.arrivals {
            Arrivals::Constant => 1.0 / self.rate,
            // 1 - u is in (0, 1], so the logarithm is finite
            Arrivals::Poisson => -(1.0 - self.rng.random::<f64>()).ln() / self.rate,
        };
        self.at += gap;
        Duration::try_from_secs_f64(self.at).ok()
    }
}

/// A dispatch later than this after its arrival time (p99) means the load
/// generator, not the server, shaped the traffic.
pub const MAX_LATE_MS: f64 = 50.0;

/// What the executor saw that no response carries.
#[derive(Clone, Debug)]
pub struct OpenLoopLog {
    pub rate: f64,
    pub arrivals: Arrivals,
    pub seed: u64,
    /// Most requests open at once.
    pub ceiling: u64,
    pub start: Instant,
    /// The measurement window.
    pub t0: Instant,
    pub t1: Instant,
    /// When the last request ended or the drain was given up.
    pub end: Instant,
    /// Arrivals in the window.
    pub scheduled: u64,
    /// Arrivals in the window that were not sent: the ceiling was reached.
    pub skipped: u64,
    /// Dispatch times of window arrivals still open when the drain ended.
    pub outstanding: Vec<Instant>,
    /// How late each window arrival was sent.
    pub late: Vec<Duration>,
}

/// One level's accounting and distributions. Merge the repetitions of a level
/// with [`OpenLoopResult::merge`]; percentiles are never averaged.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenLoopResult {
    pub target_rps: f64,
    pub arrivals: Arrivals,
    pub seeds: Vec<u64>,
    pub ceiling: u64,
    pub warmup_ms: u64,
    pub measured_ms: u64,
    pub drain_ms: u64,
    /// Arrivals in the window.
    pub scheduled: u64,
    pub dispatched: u64,
    pub skipped: u64,
    /// Cohort: how the window's arrivals ended.
    pub succeeded: u64,
    pub failed: u64,
    pub timed_out: u64,
    pub outstanding: u64,
    /// Of `succeeded`, those that finished after the window.
    pub completed_in_drain: u64,
    /// Window: successful completions, whenever they arrived.
    pub completed_in_window: u64,
    pub output_tokens_in_window: f64,
    pub input_tokens_in_window: u64,
    /// Requests open, averaged over the window and over its first and last third.
    pub in_flight_avg: f64,
    pub in_flight_max: u64,
    pub in_flight_first: f64,
    pub in_flight_last: f64,
    /// Received stream chunks of the cohort, and the tokens they carried.
    pub chunks: u64,
    pub chunk_tokens: u64,
    pub late: Hist,
    pub ttft: Hist,
    /// Gaps between received chunks, every gap a sample.
    pub itl: Hist,
    /// Per request: (total − first token) ÷ (tokens − 1).
    pub tpot: Hist,
    pub e2e: Hist,
    /// Repetitions whose backlog grew.
    pub growing: u32,
    pub repetitions: u32,
}

fn per_sec(n: f64, ms: u64) -> f64 {
    if ms == 0 {
        0.0
    } else {
        n * 1000.0 / ms as f64
    }
}

fn share(n: u64, of: u64) -> f64 {
    if of == 0 {
        0.0
    } else {
        n as f64 / of as f64
    }
}

impl OpenLoopResult {
    pub fn offered_rps(&self) -> f64 {
        per_sec(self.scheduled as f64, self.measured_ms)
    }
    pub fn dispatched_rps(&self) -> f64 {
        per_sec(self.dispatched as f64, self.measured_ms)
    }
    pub fn achieved_rps(&self) -> f64 {
        per_sec(self.completed_in_window as f64, self.measured_ms)
    }
    pub fn output_tok_s(&self) -> f64 {
        per_sec(self.output_tokens_in_window, self.measured_ms)
    }
    pub fn input_tok_s(&self) -> f64 {
        per_sec(self.input_tokens_in_window as f64, self.measured_ms)
    }
    /// Successful share of the window's arrivals. Measured against the
    /// arrivals that really happened, so a quiet random draw costs nothing.
    pub fn completion_ratio(&self) -> f64 {
        share(self.succeeded, self.scheduled)
    }
    /// Failed share of the requests sent.
    pub fn error_rate(&self) -> f64 {
        share(self.failed, self.dispatched)
    }
    /// The backlog grew in most repetitions.
    pub fn queue_growing(&self) -> bool {
        self.growing * 2 > self.repetitions
    }
    /// Requests left the generator late: it could not keep the schedule.
    pub fn generator_late(&self) -> bool {
        self.late
            .percentile(0.99)
            .is_some_and(|ms| ms > MAX_LATE_MS)
    }

    /// Several repetitions of one level as one measurement: counts and
    /// distributions add up. `None` for none, or for levels of different rates.
    pub fn merge(parts: &[OpenLoopResult]) -> Option<OpenLoopResult> {
        let (first, rest) = parts.split_first()?;
        let mut m = first.clone();
        for p in rest {
            if p.target_rps != m.target_rps || p.arrivals != m.arrivals {
                return None;
            }
            let (a, b) = (m.measured_ms as f64, p.measured_ms as f64);
            let mean = |x: f64, y: f64| {
                if a + b > 0.0 {
                    (x * a + y * b) / (a + b)
                } else {
                    0.0
                }
            };
            m.in_flight_avg = mean(m.in_flight_avg, p.in_flight_avg);
            m.in_flight_first = mean(m.in_flight_first, p.in_flight_first);
            m.in_flight_last = mean(m.in_flight_last, p.in_flight_last);
            m.in_flight_max = m.in_flight_max.max(p.in_flight_max);
            m.ceiling = m.ceiling.min(p.ceiling);
            m.seeds.extend(&p.seeds);
            m.warmup_ms += p.warmup_ms;
            m.measured_ms += p.measured_ms;
            m.drain_ms += p.drain_ms;
            m.scheduled += p.scheduled;
            m.dispatched += p.dispatched;
            m.skipped += p.skipped;
            m.succeeded += p.succeeded;
            m.failed += p.failed;
            m.timed_out += p.timed_out;
            m.outstanding += p.outstanding;
            m.completed_in_drain += p.completed_in_drain;
            m.completed_in_window += p.completed_in_window;
            m.output_tokens_in_window += p.output_tokens_in_window;
            m.input_tokens_in_window += p.input_tokens_in_window;
            m.chunks += p.chunks;
            m.chunk_tokens += p.chunk_tokens;
            m.late.merge(&p.late);
            m.ttft.merge(&p.ttft);
            m.itl.merge(&p.itl);
            m.tpot.merge(&p.tpot);
            m.e2e.merge(&p.e2e);
            m.growing += p.growing;
            m.repetitions += p.repetitions;
        }
        Some(m)
    }
}

/// Whether requests pile up: the last third of the window holds clearly more
/// open requests than the first. The margin is what random arrivals alone can
/// do (three standard deviations of a Poisson count), at least a quarter and
/// at least five requests.
pub fn backlog_grew(first: f64, last: f64) -> bool {
    last - first > (3.0 * first.max(0.0).sqrt()).max(0.25 * first).max(5.0)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// Average number of open requests between `a` and `b`.
fn open_between(spans: &[(Instant, Instant)], a: Instant, b: Instant) -> f64 {
    let len = b.saturating_duration_since(a).as_secs_f64();
    if len <= 0.0 {
        return 0.0;
    }
    let open: f64 = spans
        .iter()
        .map(|(s, e)| {
            (*e).min(b)
                .saturating_duration_since((*s).max(a))
                .as_secs_f64()
        })
        .sum();
    open / len
}

/// Most requests open at one moment between `a` and `b`.
fn most_open(spans: &[(Instant, Instant)], a: Instant, b: Instant) -> u64 {
    let mut edges: Vec<(Instant, i64)> = Vec::with_capacity(spans.len() * 2);
    for (s, e) in spans.iter().filter(|(s, e)| *s < b && *e > a) {
        edges.push(((*s).max(a), 1));
        edges.push((*e, -1));
    }
    // at one instant an end comes before a start
    edges.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
    let (mut open, mut most) = (0i64, 0i64);
    for (_, d) in edges {
        open += d;
        most = most.max(open);
    }
    most.max(0) as u64
}

/// Account for one level. `cohort` are the finished requests that arrived in
/// the window, `warmup` those that arrived before it.
pub fn analyze(
    log: &OpenLoopLog,
    cohort: &[TextGenerationAggregatedResponse],
    warmup: &[TextGenerationAggregatedResponse],
) -> OpenLoopResult {
    let mut r = OpenLoopResult {
        target_rps: log.rate,
        arrivals: log.arrivals,
        seeds: vec![log.seed],
        ceiling: log.ceiling,
        warmup_ms: (log.t0 - log.start).as_millis() as u64,
        measured_ms: (log.t1 - log.t0).as_millis() as u64,
        drain_ms: log.end.saturating_duration_since(log.t1).as_millis() as u64,
        scheduled: log.scheduled,
        skipped: log.skipped,
        dispatched: log.scheduled - log.skipped.min(log.scheduled),
        outstanding: log.outstanding.len() as u64,
        repetitions: 1,
        ..Default::default()
    };
    for d in &log.late {
        r.late.record(ms(*d));
    }
    let mut spans: Vec<(Instant, Instant)> =
        log.outstanding.iter().map(|s| (*s, log.end)).collect();
    let in_window = |t: Instant| t >= log.t0 && t < log.t1;
    for (response, measured) in cohort
        .iter()
        .map(|x| (x, true))
        .chain(warmup.iter().map(|x| (x, false)))
    {
        let (Some(start), Some(end)) = (response.start_time, response.end_time) else {
            continue;
        };
        spans.push((start, end));
        if !response.failed {
            if in_window(end) {
                r.completed_in_window += 1;
                r.input_tokens_in_window += response.prompt_tokens();
            }
            // tokens are credited when they arrive; a chunk carries the
            // answer's tokens in equal parts, as the server counted them
            let chunks = response.times_to_tokens.len();
            let mut at = start;
            let received = response
                .times_to_tokens
                .iter()
                .filter(|gap| {
                    at += **gap;
                    in_window(at)
                })
                .count();
            if chunks > 0 {
                r.output_tokens_in_window +=
                    response.num_generated_tokens as f64 * received as f64 / chunks as f64;
            }
        }
        if !measured {
            continue;
        }
        if response.failed {
            r.failed += 1;
            if response
                .error
                .as_ref()
                .is_some_and(|e| e.kind == ErrorKind::Timeout)
            {
                r.timed_out += 1;
            }
            continue;
        }
        r.succeeded += 1;
        if end >= log.t1 {
            r.completed_in_drain += 1;
        }
        r.chunks += response.times_to_tokens.len() as u64;
        r.chunk_tokens += response.num_generated_tokens;
        if let Some(d) = response.time_to_first_token() {
            r.ttft.record(ms(d));
        }
        for gap in response.times_to_tokens.iter().skip(1) {
            r.itl.record(ms(*gap));
        }
        if response.num_generated_tokens > 1 {
            if let Some(d) = response.inter_token_latency() {
                r.tpot.record(ms(d));
            }
        }
        r.e2e.record(ms(end - start));
    }
    let third = (log.t1 - log.t0) / 3;
    r.in_flight_avg = open_between(&spans, log.t0, log.t1);
    r.in_flight_first = open_between(&spans, log.t0, log.t0 + third);
    r.in_flight_last = open_between(&spans, log.t1 - third, log.t1);
    r.in_flight_max = most_open(&spans, log.t0, log.t1);
    r.growing = u32::from(backlog_grew(r.in_flight_first, r.in_flight_last));
    r
}

/// One level: `warmup` and then `duration` at `rate`, then at most `drain`.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenLoopLevel {
    /// Arrivals per second; fractions are fine.
    pub rate: f64,
    pub arrivals: Arrivals,
    pub seed: u64,
    pub warmup: Duration,
    pub duration: Duration,
    /// How long requests may finish after the window. What is still open then
    /// is closed and counted as `outstanding`.
    pub drain: Duration,
    /// Most requests open at once, a safety limit: arrivals above it are
    /// counted as `skipped`, never sent late.
    pub ceiling: u64,
}

impl OpenLoopLevel {
    pub fn validate(&self) -> anyhow::Result<()> {
        if !self.rate.is_finite() || self.rate <= 0.0 {
            return Err(anyhow::anyhow!("rate must be greater than 0"));
        }
        if self.duration.is_zero() {
            return Err(anyhow::anyhow!("duration must be greater than 0"));
        }
        if self.ceiling == 0 {
            return Err(anyhow::anyhow!("ceiling must be greater than 0"));
        }
        Ok(())
    }
}

/// Threads that prepare generated prompts: tokenizing a long one takes
/// milliseconds, which must not delay the schedule.
const PROMPT_THREADS: usize = 4;

/// A server and a workload, ready to be measured at one rate after another.
pub struct OpenLoop {
    backend: Box<dyn TextGenerationBackend + Send + Sync>,
    generators: Vec<Generator>,
}

/// What one request task hands back.
struct Done {
    id: u64,
    response: TextGenerationAggregatedResponse,
}

/// A request that is still open.
struct Open {
    due: Instant,
    sent: Instant,
    measured: bool,
}

impl OpenLoop {
    pub async fn new(
        target: Target,
        workload: Workload,
        tokenizer: Arc<Tokenizer>,
        prompt_options: Option<TokenizeOptions>,
        decode_options: Option<TokenizeOptions>,
        request_timeout: Duration,
    ) -> anyhow::Result<Self> {
        let backend = OpenAITextGenerationBackend::try_new(
            target.api_key,
            target.url,
            target.model,
            tokenizer.clone(),
            request_timeout,
        )?;
        let generators = tokio::task::spawn_blocking(move || {
            let copies = match workload {
                Workload::Synthetic => PROMPT_THREADS,
                _ => 1,
            };
            let build = |workload| {
                crate::api::build_workload(
                    workload,
                    tokenizer.clone(),
                    prompt_options.clone(),
                    decode_options.clone(),
                    false,
                )
                .map(|(generator, _)| generator)
            };
            let mut generators = vec![build(workload)?];
            for _ in 1..copies {
                generators.push(build(Workload::Synthetic)?);
            }
            anyhow::Ok(generators)
        })
        .await??;
        Ok(Self {
            backend: Box::new(backend),
            generators,
        })
    }

    #[cfg(test)]
    fn with_backend(
        backend: Box<dyn TextGenerationBackend + Send + Sync>,
        generator: Generator,
    ) -> Self {
        Self {
            backend,
            generators: vec![generator],
        }
    }

    /// Prompts, prepared ahead of the schedule. Ends when the receiver is dropped.
    async fn prompts(&self, rate: f64) -> mpsc::Receiver<TextGenerationRequest> {
        // five seconds of arrivals
        let ahead = (rate * 5.0).ceil().clamp(4.0, 512.0) as usize;
        let (tx, rx) = mpsc::channel(ahead);
        for generator in &self.generators {
            let (generator, tx) = (generator.clone(), tx.clone());
            tokio::task::spawn_blocking(move || loop {
                let request = generator.blocking_lock().generate_request();
                if tx.blocking_send(request).is_err() {
                    return;
                }
            });
        }
        while rx.len() < ahead && !rx.is_closed() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        rx
    }

    /// Measure one level. Returns [`Cancelled`] (via `anyhow`) when stopped. A
    /// level where every request failed is a result, not an error.
    pub async fn run(
        &self,
        id: &str,
        level: &OpenLoopLevel,
        options: RunOptions,
        stop: &broadcast::Sender<()>,
    ) -> anyhow::Result<OpenLoopResult> {
        level.validate()?;
        let mut stopped = stop.subscribe();
        let events = options.events;
        let emit = |event| {
            if let Some(events) = &events {
                // best effort: nobody has to listen
                let _ = events.send(event);
            }
        };
        let kind = ExecutorType::ConstantArrivalRate;
        emit(Event::BenchmarkStart(BenchmarkEvent::started(
            id,
            kind.clone(),
        )));
        let mut prompts = tokio::select! {
            prompts = self.prompts(level.rate) => prompts,
            _ = stopped.recv() => return Err(Cancelled { partial: None }.into()),
        };

        let start = Instant::now();
        let t0 = start + level.warmup;
        let t1 = t0 + level.duration;
        let deadline = t1 + level.drain;
        let mut log = OpenLoopLog {
            rate: level.rate,
            arrivals: level.arrivals,
            seed: level.seed,
            ceiling: level.ceiling,
            start,
            t0,
            t1,
            end: t1,
            scheduled: 0,
            skipped: 0,
            outstanding: Vec::new(),
            late: Vec::new(),
        };
        let mut arrivals = ArrivalTimes::new(level.arrivals, level.rate, level.seed)
            .map(|at| start + at)
            .take_while(|at| *at < t1);
        let mut next = arrivals.next();
        let mut open: HashMap<u64, Open> = HashMap::new();
        let mut tasks: JoinSet<Done> = JoinSet::new();
        let (mut cohort, mut warmup) = (Vec::new(), Vec::new());
        let (mut ids, mut ok, mut failed) = (0u64, 0u64, 0u64);
        let mut ticks = tokio::time::interval(Duration::from_millis(500));
        loop {
            if next.is_none() && tasks.is_empty() && Instant::now() >= t1 {
                break;
            }
            tokio::select! {
                // an arrival that is due goes before any bookkeeping
                biased;
                _ = stopped.recv() => return Err(Cancelled { partial: None }.into()),
                _ = tokio::time::sleep_until(next.unwrap_or(t1)), if next.is_some() => {
                    let Some(due) = next else { continue };
                    next = arrivals.next();
                    let measured = due >= t0;
                    log.scheduled += u64::from(measured);
                    if open.len() as u64 >= level.ceiling {
                        log.skipped += u64::from(measured);
                        continue;
                    }
                    let Some(request) = prompts.recv().await else {
                        return Err(anyhow::anyhow!("the workload ran out of requests"));
                    };
                    let task = RequestTask {
                        id: ids,
                        step: if measured { id.to_string() } else { "warmup".to_string() },
                        backend: self.backend.clone(),
                        generator: self.generators.first().cloned(),
                        records: options.records.clone(),
                    };
                    open.insert(ids, Open { due, sent: Instant::now(), measured });
                    ids += 1;
                    tasks.spawn(task.send(Arc::new(request)));
                }
                Some(done) = tasks.join_next(), if !tasks.is_empty() => {
                    // a panicked request task stays open and counts as outstanding
                    let Ok(done) = done else { continue };
                    let Some(was) = open.remove(&done.id) else { continue };
                    if done.response.failed { failed += 1 } else { ok += 1 }
                    if was.measured {
                        let sent = done.response.start_time.unwrap_or(was.sent);
                        log.late.push(sent.saturating_duration_since(was.due));
                        cohort.push(done.response);
                    } else {
                        warmup.push(done.response);
                    }
                }
                _ = ticks.tick() => {
                    let total = (level.warmup + level.duration).as_secs_f64();
                    let mut event = BenchmarkEvent::started(id, kind.clone());
                    event.progress = (100.0 * start.elapsed().as_secs_f64() / total).min(100.0);
                    event.successful_requests = ok;
                    event.failed_requests = failed;
                    emit(Event::BenchmarkProgress(event));
                }
                _ = tokio::time::sleep_until(deadline) => break,
            }
        }
        log.end = Instant::now().max(t1);
        // closes the connections, so the server can drop the requests
        tasks.abort_all();
        for o in open.values().filter(|o| o.measured) {
            log.late.push(o.sent.saturating_duration_since(o.due));
            log.outstanding.push(o.sent);
        }
        let result = tokio::task::spawn_blocking(move || analyze(&log, &cohort, &warmup)).await?;
        let mut event = BenchmarkEvent::started(id, kind);
        event.progress = 100.0;
        event.request_throughput = Some(result.achieved_rps());
        event.successful_requests = ok;
        event.failed_requests = failed;
        emit(Event::BenchmarkEnd(event));
        Ok(result)
    }
}

struct RequestTask {
    id: u64,
    step: String,
    backend: Box<dyn TextGenerationBackend + Send + Sync>,
    generator: Option<Generator>,
    records: Option<crate::record::RecordSink>,
}

impl RequestTask {
    async fn send(self, request: Arc<TextGenerationRequest>) -> Done {
        let (tx, mut rx) = mpsc::channel(1);
        let (_, response) = tokio::join!(self.backend.generate(request.clone(), tx), rx.recv());
        let mut response = response.unwrap_or_else(|| {
            let mut r = TextGenerationAggregatedResponse::new(request.clone());
            r.fail(RequestError::new(
                ErrorKind::Stream,
                "no response".to_string(),
            ));
            r
        });
        if let (false, Some(generator)) = (response.failed, &self.generator) {
            // the next turn of a conversation carries this answer
            if request.id.is_some() {
                let text = response.response.as_deref().unwrap_or_default();
                generator.lock().await.callback(request.clone(), text);
            }
        }
        if let Some(sink) = &self.records {
            let record = RequestRecord::from_response(&self.step, &response, sink.include_text);
            let _ = sink.tx.send(record).await;
        }
        // a level may hold thousands of answers: keep the numbers only
        response.num_prompt_tokens = Some(response.prompt_tokens());
        response.request = None;
        response.response = None;
        Done {
            id: self.id,
            response,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn secs(s: f64) -> Duration {
        Duration::from_secs_f64(s)
    }

    fn log(scheduled: u64) -> OpenLoopLog {
        let start = Instant::now();
        OpenLoopLog {
            rate: 1.0,
            arrivals: Arrivals::Constant,
            seed: 1,
            ceiling: 100,
            start,
            t0: start + secs(10.0),
            t1: start + secs(40.0),
            end: start + secs(50.0),
            scheduled,
            skipped: 0,
            outstanding: vec![],
            late: vec![],
        }
    }

    /// Sent at `at` after the start, first token after `ttft`, then `gaps`.
    fn answer(
        l: &OpenLoopLog,
        at: f64,
        ttft: f64,
        gaps: &[f64],
        tokens: u64,
    ) -> TextGenerationAggregatedResponse {
        let mut r = TextGenerationAggregatedResponse::new(Arc::new(TextGenerationRequest {
            num_prompt_tokens: 7,
            ..Default::default()
        }));
        let start = l.start + secs(at);
        r.start_time = Some(start);
        r.times_to_tokens = std::iter::once(ttft)
            .chain(gaps.iter().copied())
            .map(secs)
            .collect();
        r.end_time = Some(start + r.times_to_tokens.iter().sum::<Duration>());
        r.num_generated_tokens = tokens;
        r
    }

    #[test]
    fn a_seed_fixes_the_arrivals_and_poisson_keeps_the_rate_and_the_spread() {
        let times = |seed| {
            ArrivalTimes::new(Arrivals::Poisson, 20.0, seed)
                .take(20_000)
                .collect::<Vec<_>>()
        };
        assert_eq!(times(7), times(7));
        assert_ne!(times(7), times(8));
        let t = times(7);
        assert!(t.windows(2).all(|w| w[0] <= w[1]));
        let gaps: Vec<f64> = t.windows(2).map(|w| (w[1] - w[0]).as_secs_f64()).collect();
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let sd = (gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / gaps.len() as f64).sqrt();
        assert!((mean - 0.05).abs() < 0.002, "mean gap {mean}");
        assert!(
            (sd / mean - 1.0).abs() < 0.05,
            "an exponential's deviation is its mean"
        );
        let even: Vec<_> = ArrivalTimes::new(Arrivals::Constant, 0.25, 1)
            .take(3)
            .collect();
        assert_eq!(even, [secs(4.0), secs(8.0), secs(12.0)]);
    }

    #[test]
    fn throughput_is_the_window_and_latency_is_the_cohort() {
        let l = log(2);
        // carried in from the warm-up: ends in the window, not in the latencies
        let warm = answer(&l, 5.0, 1.0, &[5.0], 2); // tokens at 6 s and 11 s
        let inside = answer(&l, 20.0, 1.0, &[1.0, 1.0], 6); // 3 chunks of 2 tokens
        let late = answer(&l, 39.0, 0.5, &[5.0], 2); // tokens at 39.5 s and 44.5 s
        let r = analyze(&l, &[inside, late], &[warm]);
        assert_eq!(
            (r.completed_in_window, r.completed_in_drain, r.succeeded),
            (2, 1, 2)
        );
        assert_eq!(r.output_tokens_in_window, 1.0 + 6.0 + 1.0);
        assert_eq!(r.completion_ratio(), 1.0, "a slow finish is still a finish");
        assert_eq!(r.ttft.count(), 2, "the warm-up is not measured");
        assert_eq!(r.itl.count(), 3);
        assert!(
            (r.e2e.max() - 5_500.0).abs() < 1.0,
            "the slow one counts in full"
        );
        assert_eq!((r.chunks, r.chunk_tokens), (5, 8));
        assert!((r.achieved_rps() - 2.0 / 30.0).abs() < 1e-9);
    }

    #[test]
    fn every_arrival_ends_in_exactly_one_count() {
        let mut l = log(6);
        l.skipped = 1;
        l.outstanding = vec![l.start + secs(38.0)];
        let ok = answer(&l, 12.0, 0.1, &[0.1], 2);
        let mut timeout = answer(&l, 13.0, 0.1, &[], 1);
        timeout.fail(RequestError::new(ErrorKind::Timeout, "t".into()));
        let mut http = answer(&l, 14.0, 0.1, &[], 1);
        http.fail(RequestError::new(ErrorKind::Http, "500".into()));
        let r = analyze(&l, &[ok.clone(), ok, timeout, http], &[]);
        assert_eq!(
            r.scheduled,
            r.skipped + r.succeeded + r.failed + r.outstanding
        );
        assert_eq!((r.dispatched, r.failed, r.timed_out), (5, 2, 1));
        assert!((r.completion_ratio() - 2.0 / 6.0).abs() < 1e-9);
        assert!((r.error_rate() - 0.4).abs() < 1e-9);
    }

    #[test]
    fn a_growing_backlog_is_told_from_random_arrivals() {
        assert!(!backlog_grew(0.0, 5.0));
        assert!(!backlog_grew(60.0, 80.0), "within three deviations");
        assert!(backlog_grew(60.0, 90.0));
        assert!(backlog_grew(1.0, 20.0));
        assert!(!backlog_grew(90.0, 60.0));
        // served at half the arrival rate: one more open every 2 s
        let l = log(30);
        let slow: Vec<_> = (0..30)
            .map(|i| answer(&l, 10.0 + i as f64, 0.1, &[i as f64], 2))
            .collect();
        assert!(analyze(&l, &slow, &[]).queue_growing());
        let steady: Vec<_> = (0..30)
            .map(|i| answer(&l, 10.0 + i as f64, 0.1, &[3.0], 2))
            .collect();
        let r = analyze(&l, &steady, &[]);
        assert!(!r.queue_growing());
        assert!((2..=4).contains(&r.in_flight_max), "{}", r.in_flight_max);
    }

    #[test]
    fn repetitions_merge_into_the_run_they_would_have_been() {
        let l = log(2);
        let a = analyze(
            &l,
            &[
                answer(&l, 12.0, 0.1, &[0.2], 2),
                answer(&l, 15.0, 0.3, &[0.2], 2),
            ],
            &[],
        );
        let b = analyze(
            &l,
            &[
                answer(&l, 12.0, 9.0, &[0.2], 2),
                answer(&l, 15.0, 0.2, &[0.2], 2),
            ],
            &[],
        );
        let both = analyze(
            &l,
            &[
                answer(&l, 12.0, 0.1, &[0.2], 2),
                answer(&l, 15.0, 0.3, &[0.2], 2),
                answer(&l, 12.0, 9.0, &[0.2], 2),
                answer(&l, 15.0, 0.2, &[0.2], 2),
            ],
            &[],
        );
        let m = OpenLoopResult::merge(&[a.clone(), b]).unwrap();
        assert_eq!(
            m.ttft, both.ttft,
            "the same samples, so the same percentiles"
        );
        assert_eq!((m.scheduled, m.repetitions, m.measured_ms), (4, 2, 60_000));
        assert!(
            (m.achieved_rps() - a.achieved_rps()).abs() < 1e-9,
            "a rate does not double"
        );
        assert!(OpenLoopResult::merge(&[]).is_none());
        let other = OpenLoopResult {
            target_rps: 2.0,
            ..a.clone()
        };
        assert!(
            OpenLoopResult::merge(&[a, other]).is_none(),
            "levels do not mix"
        );
    }

    #[test]
    fn late_dispatch_is_the_generators_fault() {
        let mut l = log(100);
        l.late = vec![Duration::from_millis(1); 100];
        assert!(!analyze(&l, &[], &[]).generator_late());
        l.late = vec![Duration::from_millis(80); 100];
        assert!(analyze(&l, &[], &[]).generator_late());
    }

    fn dummy(ms: u64) -> OpenLoop {
        OpenLoop::with_backend(
            Box::new(crate::requests::DummyTextGenerationBackend::new(
                Duration::from_millis(ms),
            )),
            Arc::new(tokio::sync::Mutex::new(
                crate::requests::DummyTextRequestGenerator::new(),
            )),
        )
    }

    fn level(rate: f64, ceiling: u64) -> OpenLoopLevel {
        OpenLoopLevel {
            rate,
            arrivals: Arrivals::Poisson,
            seed: 3,
            warmup: secs(0.5),
            duration: secs(2.0),
            drain: secs(2.0),
            ceiling,
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_level_sends_the_schedule_and_counts_everything() {
        let (stop, _) = broadcast::channel(1);
        let (tx, mut records) = mpsc::channel(4096);
        let options = RunOptions {
            events: None,
            records: Some(crate::record::RecordSink {
                tx,
                include_text: false,
            }),
        };
        let r = dummy(200)
            .run("r50", &level(50.0, 1000), options, &stop)
            .await
            .unwrap();
        // the schedule is known in advance
        let due = ArrivalTimes::new(Arrivals::Poisson, 50.0, 3)
            .take_while(|t| *t < secs(2.5))
            .filter(|t| *t >= secs(0.5))
            .count() as u64;
        assert_eq!(
            (r.scheduled, r.succeeded, r.skipped, r.outstanding),
            (due, due, 0, 0)
        );
        assert_eq!(r.completion_ratio(), 1.0);
        assert!(!r.queue_growing() && !r.generator_late());
        // 10 tokens in 200 ms
        let itl = r.itl.percentile(0.5).unwrap();
        assert!((18.0..30.0).contains(&itl), "{itl}");
        assert_eq!(r.itl.count(), due * 9);
        assert!((r.output_tok_s() / 10.0 - r.achieved_rps()).abs() < 3.0);
        let mut steps = HashMap::new();
        while let Some(record) = records.recv().await {
            *steps.entry(record.step_id).or_insert(0u64) += 1;
        }
        assert_eq!(steps["r50"], due);
        assert!(steps["warmup"] > 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_ceiling_skips_and_the_drain_is_bounded() {
        let (stop, _) = broadcast::channel(1);
        let r = dummy(60_000)
            .run("x", &level(20.0, 5), RunOptions::default(), &stop)
            .await
            .unwrap();
        assert!(r.skipped > 0);
        assert_eq!(r.in_flight_max, r.outstanding.max(r.in_flight_max).min(5));
        assert_eq!(
            r.scheduled,
            r.skipped + r.outstanding,
            "nothing finished, nothing lost"
        );
        assert!((1_900..2_500).contains(&r.drain_ms), "{}", r.drain_ms);
        assert_eq!((r.succeeded, r.achieved_rps()), (0, 0.0));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn stopping_ends_a_level_at_once() {
        let (stop, _) = broadcast::channel(1);
        let stopper = stop.clone();
        tokio::spawn(async move {
            tokio::time::sleep(secs(0.3)).await;
            let _ = stopper.send(());
        });
        let began = Instant::now();
        let e = dummy(50)
            .run("x", &level(5.0, 5), RunOptions::default(), &stop)
            .await
            .unwrap_err();
        assert!(e.downcast_ref::<Cancelled>().is_some());
        assert!(began.elapsed() < secs(1.0));
        for bad in [level(0.0, 1), level(f64::NAN, 1), level(1.0, 0)] {
            assert!(bad.validate().is_err());
        }
    }
}
